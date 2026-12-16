from typing import override

import numpy as np
from xense_client.base_policy import BasePolicy


class RollingActionChunkBroker(BasePolicy):
    """Execute the first replan window of each chunk and advance the memory step."""

    def __init__(self, inner: BasePolicy, replan_steps: int, action_horizon: int):
        if replan_steps < 1:
            raise ValueError("replan_steps must be positive")
        if replan_steps > action_horizon:
            raise ValueError("replan_steps must not exceed action_horizon")
        self._inner = inner
        self._replan_steps = replan_steps
        self.reset()

    @override
    def infer(self, obs: dict) -> dict:
        if self._chunk is None or self._offset >= self._replan_steps:
            # The websocket client adds inference kwargs to the observation in place.
            response = self._inner.infer(obs.copy(), step=self._step, reset_memory=self._reset_pending)
            chunk = np.asarray(response["actions"])
            chunk_horizon = chunk.shape[0] if chunk.ndim else 0
            if chunk_horizon < self._replan_steps or chunk_horizon % self._replan_steps:
                raise ValueError(
                    f"Server action chunk length {chunk_horizon} must be a positive multiple of "
                    f"replan_steps ({self._replan_steps})"
                )
            self._chunk = chunk
            self._offset = 0
            self._step += 1
            self._reset_pending = False

        action = self._chunk[self._offset]
        self._offset += 1
        return {"actions": action}

    @override
    def warmup(self, obs: dict) -> None:
        """Pay the first inference (JIT compile) before the control loop starts.

        The response is discarded: the real first step sends step 0 with
        reset_memory again, so the warmup cannot leak into the episode.
        """
        if not self._warmup_pending:
            return
        self._warmup_pending = False
        self._inner.infer(obs.copy(), step=0, reset_memory=True)

    @override
    def reset(self) -> None:
        self._chunk: np.ndarray | None = None
        self._offset = 0
        self._step = 0
        self._reset_pending = True
        self._warmup_pending = True
