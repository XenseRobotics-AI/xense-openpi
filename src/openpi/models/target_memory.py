"""Fixed-capacity cross-step memory for the action expert.

A small, statically shaped recurrent state lives outside the model weights and is carried
across inference steps / training windows: 16 target tokens + 4 phase slots updated by gated
cross-attention, 4 compressed keyframes written round-robin on content change, and one
read-out token injected as a residual into the action expert.

`MemoryState` is a plain pytree of arrays with static shapes, so it works as a `jax.lax.scan`
carry and through `jax.jit`; nothing in it is ever written to the checkpoint. Attention never
sees an all-masked row (empty keyframe slots hold a learnable embedding), so no NaN and no
dead softmax; `valid` only gates state writes. Reads of a fresh or reset state are exactly zero.
"""

import math

import flax.linen.initializers as nn_init
import flax.nnx as nnx
import flax.struct as struct
import jax
import jax.numpy as jnp

import openpi.shared.array_typing as at

# Number of target tokens.
NUM_TARGETS = 16
# Number of phase slots.
NUM_PHASE = 4
# Number of compressed keyframes.
NUM_KEYFRAMES = 4
# Inner width of every memory tensor.
INNER_WIDTH = 128
# Attention heads used by the update and read-out blocks.
NUM_HEADS = 4
# NNX stores Linear initializers in the static graph. Share each callable so
# eval_shape and the compiled training initializer produce equal graph definitions.
# Mean absolute change in the normalized pooled features. On the B601 cup
# replay adjacent frames typically differ by ~0.016, scene changes by >0.08.
# Both the bias and the feature weights are trainable.
NOVELTY_BIAS_INIT = nn_init.constant(-0.08)
NOVELTY_KERNEL_INIT = nn_init.constant(1.0 / INNER_WIDTH)
# Logit added for the first valid frame of an episode, which always seeds keyframe slot 0.
FIRST_FRAME_LOGIT = 10.0
# Bias of the slot update gate: negative, so the bank moves slowly towards its candidate.
UPDATE_GATE_BIAS_INIT = nn_init.constant(-2.0)
READ_KERNEL_INIT = nn_init.normal(stddev=0.01)
# Small non-zero read-out scale, so the injected residual starts small but trainable.
READ_SCALE_INIT = 0.1


@struct.dataclass
class MemoryState:
    """Explicit, statically shaped recurrent memory state.

    All leaves are arrays; the state is never part of the model parameters.
    """

    # [B, NUM_TARGETS, INNER_WIDTH] target tokens.
    targets: at.Array
    # [B, NUM_PHASE, INNER_WIDTH] phase slots.
    phases: at.Array
    # [B, NUM_KEYFRAMES, INNER_WIDTH] compressed keyframes (FIFO over content-change events).
    keyframes: at.Array
    # [B, NUM_KEYFRAMES] float 0/1 occupancy of the keyframe slots.
    keyframe_filled: at.Array
    # [B] int32 round-robin write pointer into the keyframe slots.
    keyframe_ptr: at.Array
    # [B, INNER_WIDTH] compressed embedding of the last written frame (novelty reference).
    last_frame: at.Array
    # [B] int32 number of valid frames seen so far.
    steps: at.Array


class TargetMemory(nnx.Module):
    """Cross-step memory bank updated from head visual tokens.

    Args:
        visual_dim: width of the head visual tokens that drive the update.
        expert_dim: width of the action expert, i.e. the width of the read-out residual.
        rngs: NNX rngs used to initialise the parameters.
        num_heads: attention heads of the update / read-out blocks.
    """

    def __init__(self, visual_dim: int, expert_dim: int, *, rngs: nnx.Rngs, num_heads: int = NUM_HEADS):
        if visual_dim <= 0 or expert_dim <= 0:
            raise ValueError(f"visual_dim and expert_dim must be positive, got {visual_dim} and {expert_dim}.")
        if INNER_WIDTH % num_heads != 0:
            raise ValueError(f"INNER_WIDTH ({INNER_WIDTH}) must be divisible by num_heads ({num_heads}).")

        self.visual_dim = visual_dim
        self.expert_dim = expert_dim
        self.width = INNER_WIDTH
        self.num_heads = num_heads
        width = INNER_WIDTH

        # Frame compression: [B, P, visual_dim] -> [B, 1, INNER_WIDTH].
        self.frame_in = nnx.Linear(visual_dim, width, rngs=rngs)
        self.pool_query = nnx.Param(nn_init.normal(stddev=0.02)(rngs.params(), (1, 1, width)))
        self.frame_norm = nnx.LayerNorm(width, rngs=rngs)

        # Content-change gate that decides whether a keyframe slot is retained or updated.
        self.novelty = nnx.Linear(
            width,
            1,
            kernel_init=NOVELTY_KERNEL_INIT,
            bias_init=NOVELTY_BIAS_INIT,
            rngs=rngs,
        )

        # Learnable contents of a fresh bank (the state itself is derived, never stored).
        self.target_init = nnx.Param(nn_init.normal(stddev=0.02)(rngs.params(), (NUM_TARGETS, width)))
        self.phase_init = nnx.Param(nn_init.normal(stddev=0.02)(rngs.params(), (NUM_PHASE, width)))
        self.keyframe_init = nnx.Param(nn_init.normal(stddev=0.02)(rngs.params(), (NUM_KEYFRAMES, width)))

        # Gated cross-attention that updates the target tokens and the phase slots.
        self.update_norm = nnx.LayerNorm(width, rngs=rngs)
        self.update_q = nnx.Linear(width, width, rngs=rngs)
        self.update_k = nnx.Linear(width, width, rngs=rngs)
        self.update_v = nnx.Linear(width, width, rngs=rngs)
        self.update_out = nnx.Linear(width, width, rngs=rngs)
        self.update_gate = nnx.Linear(width, width, bias_init=UPDATE_GATE_BIAS_INIT, rngs=rngs)

        # Read-out: a learnable query attends over the whole bank -> one residual token.
        self.read_query = nnx.Param(nn_init.normal(stddev=0.02)(rngs.params(), (1, 1, width)))
        self.read_norm = nnx.LayerNorm(width, rngs=rngs)
        self.read_q = nnx.Linear(width, width, rngs=rngs)
        self.read_k = nnx.Linear(width, width, rngs=rngs)
        self.read_v = nnx.Linear(width, width, rngs=rngs)
        # Small non-zero init: the residual starts small but every parameter gets gradient.
        self.read_out = nnx.Linear(width, expert_dim, kernel_init=READ_KERNEL_INIT, rngs=rngs)
        self.read_scale = nnx.Param(jnp.asarray(READ_SCALE_INIT, jnp.float32))

    # ------------------------------------------------------------------ state

    def init_state(self, batch_size: int, dtype=jnp.float32) -> MemoryState:
        """Returns a fresh memory state for `batch_size` sequences (episode start / reset)."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        width = self.width
        return MemoryState(
            targets=jnp.broadcast_to(self.target_init.value.astype(dtype), (batch_size, NUM_TARGETS, width)),
            phases=jnp.broadcast_to(self.phase_init.value.astype(dtype), (batch_size, NUM_PHASE, width)),
            keyframes=jnp.broadcast_to(self.keyframe_init.value.astype(dtype), (batch_size, NUM_KEYFRAMES, width)),
            keyframe_filled=jnp.zeros((batch_size, NUM_KEYFRAMES), dtype),
            keyframe_ptr=jnp.zeros((batch_size,), jnp.int32),
            last_frame=jnp.zeros((batch_size, width), dtype),
            steps=jnp.zeros((batch_size,), jnp.int32),
        )

    def reset(self, state: MemoryState, keep) -> MemoryState:
        """Re-initialises the batch elements where the [B] boolean `keep` is False."""
        keep = jnp.asarray(keep).reshape(-1)
        fresh = self.init_state(keep.shape[0], dtype=state.targets.dtype)
        keep_f = keep.astype(state.targets.dtype)

        def _select(old, new):
            if old.dtype in (jnp.int32, jnp.int64):
                shape = (-1,) + (1,) * (old.ndim - 1)
                return jnp.where(keep.reshape(shape) > 0, old, new).astype(old.dtype)
            shape = (-1,) + (1,) * (old.ndim - 1)
            return jnp.where(keep_f.reshape(shape) > 0, old, new).astype(old.dtype)

        return jax.tree_util.tree_map(_select, state, fresh)

    # ----------------------------------------------------------------- update

    def update(self, state: MemoryState, head_tokens, valid) -> MemoryState:
        """Folds one frame into the bank.

        Args:
            state: current memory state.
            head_tokens: [B, P, visual_dim] head visual tokens of the frame.
            valid: [B] boolean/float flag; invalid frames leave the state untouched.

        Returns:
            The updated state (same shapes and dtypes as `state`).
        """
        tokens_in = jnp.asarray(head_tokens, jnp.float32)
        if tokens_in.ndim != 3:
            raise ValueError(f"head_tokens must be [B, P, visual_dim], got shape {tokens_in.shape}.")
        batch, _, _ = tokens_in.shape
        if tokens_in.shape[-1] != self.visual_dim:
            raise ValueError(f"Expected visual_dim={self.visual_dim}, got {tokens_in.shape[-1]}.")

        valid_arr = jnp.asarray(valid).reshape(-1)
        if valid_arr.shape[0] != batch:
            raise ValueError(f"valid must have {batch} entries, got {valid_arr.shape[0]}.")
        valid_f = valid_arr.astype(jnp.float32)
        # Masks gating every write, so invalid frames stay bit-identical.
        keep = (valid_f > 0).astype(jnp.float32)[:, None, None]
        keep_2d = (valid_f > 0).astype(jnp.float32)[:, None]

        # Compress the frame by attention pooling over all P tokens (never masked).
        tokens = self.frame_in(tokens_in)  # [B, P, W]
        query = self.pool_query.value.astype(jnp.float32)  # [1, 1, W]
        pool_logits = jnp.einsum("bpd,od->bpo", tokens, query[0]) / math.sqrt(self.width)
        pool_weights = jax.nn.softmax(pool_logits, axis=1)
        frame = self.frame_norm(jnp.einsum("bpo,bpd->bod", pool_weights, tokens))  # [B, 1, W]

        # Content change against the last committed frame; the first valid frame always writes.
        last_frame = state.last_frame.astype(jnp.float32)[:, None, :]
        has_last = (state.steps > 0).astype(jnp.float32)[:, None, None]
        alpha = jax.nn.sigmoid(self.novelty(jnp.abs(frame - last_frame)) + (1.0 - has_last) * FIRST_FRAME_LOGIT)
        changed = jnp.any(frame != last_frame, axis=-1, keepdims=True)
        fire = (((alpha > 0.5) & changed) | (has_last == 0)).astype(jnp.float32)
        # Straight-through: the value is the hard decision, the gradient is the soft blend.
        fire_ste = fire + (alpha - jax.lax.stop_gradient(alpha))

        ptr = jnp.mod(state.keyframe_ptr, NUM_KEYFRAMES)
        slot_mask = jax.nn.one_hot(ptr, NUM_KEYFRAMES, dtype=jnp.float32)[:, :, None]  # [B, K, 1]
        current = state.keyframes.astype(jnp.float32)
        slot = jnp.sum(current * slot_mask, axis=1, keepdims=True)  # [B, 1, W]
        blended = (1.0 - fire_ste) * slot + fire_ste * frame
        blended = jnp.where(keep > 0, blended, slot)
        keyframes = current * (1.0 - slot_mask) + blended * slot_mask

        # Reference, occupancy and pointer only move when a keyframe is actually written.
        written = (keep_2d[:, 0] > 0) & (fire[:, 0, 0] > 0)
        written_f = written.astype(jnp.float32)[:, None]
        filled = jnp.maximum(state.keyframe_filled.astype(jnp.float32), slot_mask[:, :, 0])
        keyframe_filled = jnp.where(written_f > 0, filled, state.keyframe_filled.astype(jnp.float32))
        keyframe_ptr = jnp.mod(ptr + written.astype(jnp.int32), NUM_KEYFRAMES).astype(jnp.int32)
        last_new = jnp.where(written_f > 0, frame[:, 0, :], state.last_frame.astype(jnp.float32))
        steps = (state.steps + (keep_2d[:, 0] > 0).astype(jnp.int32)).astype(jnp.int32)

        # Bounded gated interpolation towards a tanh candidate: the bank cannot drift away.
        slots = jnp.concatenate([state.targets.astype(jnp.float32), state.phases.astype(jnp.float32)], axis=1)
        kv = jnp.concatenate([tokens, keyframes], axis=1)  # [B, P + K, W]
        normed = self.update_norm(slots)
        attn = self._attend(self.update_q(normed), self.update_k(kv), self.update_v(kv))
        gate = jax.nn.sigmoid(self.update_gate(normed))
        slots_new = (1.0 - gate) * slots + gate * jnp.tanh(self.update_out(attn))
        slots_new = jnp.where(keep > 0, slots_new, slots)

        return MemoryState(
            targets=slots_new[:, :NUM_TARGETS].astype(state.targets.dtype),
            phases=slots_new[:, NUM_TARGETS:].astype(state.phases.dtype),
            keyframes=keyframes.astype(state.keyframes.dtype),
            keyframe_filled=keyframe_filled.astype(state.keyframe_filled.dtype),
            keyframe_ptr=keyframe_ptr,
            last_frame=last_new.astype(state.last_frame.dtype),
            steps=steps,
        )

    def scan(self, state: MemoryState, head_tokens, valid) -> MemoryState:
        """Sequentially folds [B, K, P, visual_dim] frames into the bank.

        Uses `jax.lax.scan` (reverse-mode differentiable, unlike `while_loop`) and calls
        `update` per step, so training and inference share exactly the same recurrence.
        """
        tokens = jnp.asarray(head_tokens)
        if tokens.ndim != 4:
            raise ValueError(f"head_tokens must be [B, K, P, visual_dim], got shape {tokens.shape}.")
        valid_arr = jnp.asarray(valid)
        if valid_arr.shape != tokens.shape[:2]:
            raise ValueError(f"valid must be [B, K] = {tokens.shape[:2]}, got {valid_arr.shape}.")

        frames = jnp.swapaxes(tokens, 0, 1)  # [K, B, P, visual_dim]
        flags = jnp.swapaxes(valid_arr, 0, 1)  # [K, B]

        def body(carry, inputs):
            return self.update(carry, inputs[0], inputs[1]), None

        final_state, _ = jax.lax.scan(body, state, (frames, flags))
        return final_state

    # ------------------------------------------------------------------- read

    def read(self, state: MemoryState) -> at.Array:
        """Returns the [B, 1, expert_dim] residual to add to the action expert tokens.

        Exactly zero while no valid frame has been written (fresh or reset state).
        """
        kv = jnp.concatenate(
            [
                state.targets.astype(jnp.float32),
                state.phases.astype(jnp.float32),
                state.keyframes.astype(jnp.float32),
            ],
            axis=1,
        )  # [B, 20 + K, W]
        normed = self.read_norm(kv)
        query = jnp.broadcast_to(self.read_query.value.astype(jnp.float32), (kv.shape[0], 1, self.width))
        query = self.read_norm(query)
        attn = self._attend(self.read_q(query), self.read_k(normed), self.read_v(normed))
        out = self.read_out(attn) * self.read_scale.value.astype(jnp.float32)
        # Empty bank -> exactly zero.
        occupied = (jnp.sum(state.keyframe_filled.astype(jnp.float32), axis=-1) > 0).astype(jnp.float32)
        return out * occupied[:, None, None]

    # ---------------------------------------------------------------- helpers

    def _attend(self, query, key, value):
        """Multi-head scaled dot-product attention without masks (no all-masked rows)."""
        batch, num_queries, _ = query.shape
        num_keys = key.shape[1]
        heads = self.num_heads
        head_dim = self.width // heads

        q = query.reshape(batch, num_queries, heads, head_dim).transpose(0, 2, 1, 3)
        k = key.reshape(batch, num_keys, heads, head_dim).transpose(0, 2, 1, 3)
        v = value.reshape(batch, num_keys, heads, head_dim).transpose(0, 2, 1, 3)

        logits = jnp.einsum("bhnd,bhmd->bhnm", q, k) / math.sqrt(head_dim)
        weights = jax.nn.softmax(logits, axis=-1)
        out = jnp.einsum("bhnm,bhmd->bhnd", weights, v)
        return out.transpose(0, 2, 1, 3).reshape(batch, num_queries, heads * head_dim)
