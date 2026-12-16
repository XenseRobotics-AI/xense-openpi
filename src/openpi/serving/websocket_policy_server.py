import asyncio
import http
import logging
import time
import traceback

import websockets.asyncio.server as _server
import websockets.frames
from xense_client import base_policy as _base_policy
from xense_client import msgpack_numpy

logger = logging.getLogger(__name__)


def _memory_hist_horizon(policy: _base_policy.BasePolicy, metadata: dict) -> int:
    """Return the sliding-window length the policy advertises (1 means stateless)."""
    for source in (getattr(policy, "metadata", None), metadata):
        if not isinstance(source, dict):
            continue
        memory = source.get("memory")
        if not isinstance(memory, dict):
            continue
        horizon = memory.get("hist_horizon", 1)
        if isinstance(horizon, int) and not isinstance(horizon, bool) and horizon >= 1:
            return horizon
    return 1


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Currently only implements the `load` and `infer` methods.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        # Memory policies carry episode state, so they serve one client at a time.
        self._single_client = _memory_hist_horizon(policy, self._metadata) > 1
        self._active_client: _server.ServerConnection | None = None
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")
        if not self._single_client:
            await self._serve_client(websocket)
            return

        # Single-client contract: a second connection must never observe or
        # disturb the running episode, so it is refused before touching the policy.
        if self._active_client is not None:
            logger.warning(f"Rejecting {websocket.remote_address}: memory policy already serves a client")
            await websocket.close(
                code=websockets.frames.CloseCode.TRY_AGAIN_LATER,
                reason="Memory policy serves a single client at a time",
            )
            return

        self._active_client = websocket
        try:
            # A reconnect must not inherit the previous episode's sliding window.
            self._start_new_episode()
            await self._serve_client(websocket)
        finally:
            # Released on every exit path (clean close, exception, cancellation)
            # so a dead client cannot lock the server out.
            if self._active_client is websocket:
                self._active_client = None
            logger.info(f"Memory client slot released by {websocket.remote_address}")

    def _start_new_episode(self) -> None:
        reset = getattr(self._policy, "reset_memory_state", None)
        if reset is None:
            logger.warning("Memory policy exposes no reset_memory_state(); episode state may leak across clients")
            return
        reset()

    async def _serve_client(self, websocket: _server.ServerConnection):
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                message = await websocket.recv()
                logger.info(f"Received message of size {len(message)} bytes from {websocket.remote_address}")
                obs = msgpack_numpy.unpackb(message)
                logger.info(f"Unpacked observation keys: {list(obs.keys())}")

                # Extract RTC kwargs if present
                rtc_kwargs = {}
                if isinstance(obs, dict) and "__rtc_kwargs__" in obs:
                    rtc_kwargs = obs.pop("__rtc_kwargs__")

                start = time.perf_counter()
                action = self._policy.infer(obs, **rtc_kwargs)
                infer_time = time.perf_counter() - start
                logger.info(f"Inference took {infer_time * 1000:.2f} ms")

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                error_msg = traceback.format_exc()
                logger.error(f"Error processing request from {websocket.remote_address}: {error_msg}")
                await websocket.send(error_msg)
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None
