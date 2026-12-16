"""Static-shape batched sliding window for Pi0 streaming inference.

The window always holds the ``T`` most recent observation units *including the
current one* (StreamPI eq. 2).  A cached key/value only depends on the units
that precede it, so the cache of unit ``t-1`` inside the window
``[t-2, t-1, t]`` is **not** the same tensor as inside ``[t-1, t]``: a window
that starts one unit later has to be rebuilt from its own start.  We therefore
keep ``T-1`` staggered-start branches in memory and extend all of them plus one
fresh branch in a single batched LLM call per step, which reproduces a full
window recompute exactly (not approximately).

Layout invariants (all shapes static, so one JIT trace serves every step):

* each stored branch holds right-aligned units in ``capacity = (T-1) * unit_len``
  columns. A unit can contain masked cameras or prompt padding.
* the batched call appends the freshly encoded unit at the end of each branch
  (``capacity + unit_len`` keys), and committing drops the oldest
  ``unit_len`` columns, which is a pure FIFO shift by exactly one unit;
* the denoising branch (branch 0 of the batched call) is the full ``T``-unit
  window and is consumed on the spot, never stored.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp

KVCache = tuple[jax.Array, jax.Array]


@dataclasses.dataclass(frozen=True)
class WindowSpec:
    """Shapes of the streaming window.

    Attributes:
      horizon: ``T``, number of units in the denoising window, current included.
      unit_len: ``U``, tokens of one unit (all camera views + the prompt).
    """

    horizon: int
    unit_len: int

    def __post_init__(self):
        if self.horizon < 2:
            raise ValueError(f"Sliding window needs hist_horizon >= 2, got {self.horizon}.")
        if self.unit_len < 1:
            raise ValueError(f"Sliding window needs a positive unit length, got {self.unit_len}.")

    @property
    def branch_count(self) -> int:
        """Number of staggered-start branches kept between steps (``T-1``)."""
        return self.horizon - 1

    @property
    def batched_branch_count(self) -> int:
        """Branches computed per step: ``T-1`` extensions plus one fresh branch."""
        return self.horizon

    @property
    def capacity(self) -> int:
        """Token columns of every stored branch (``(T-1) * U``)."""
        return self.branch_count * self.unit_len


class WindowState(NamedTuple):
    """Fully static streaming state.

    ``kv_cache`` leaves are ``[depth, branch_count * B, capacity, kv_heads, head_dim]``
    (branch-major on the batch axis), ``prefix_mask`` is ``[branch_count, B, capacity]``
    and marks the valid tokens of every branch, including padding within each unit.
    """

    kv_cache: KVCache
    prefix_mask: jax.Array
    unit_count: jax.Array


def init_state(
    spec: WindowSpec,
    *,
    depth: int,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: jnp.dtype,
) -> WindowState:
    """Returns an empty window with every shape fixed for the whole episode."""
    shape = (depth, spec.branch_count * batch_size, spec.capacity, num_kv_heads, head_dim)
    cache = (jnp.zeros(shape, dtype), jnp.zeros(shape, dtype))
    mask = jnp.zeros((spec.branch_count, batch_size, spec.capacity), jnp.bool_)
    return WindowState(cache, mask, jnp.zeros((), jnp.int32))


class _Extension(NamedTuple):
    tokens: jax.Array  # [T*B, U, D]
    positions: jax.Array  # [T*B, U]
    attn_mask: jax.Array  # [T*B, U, C+U]
    kv_cache: KVCache  # [depth, T*B, C, K, H]
    prefix_mask: jax.Array  # [T*B, C+U]


def extension_inputs(
    spec: WindowSpec,
    state: WindowState,
    unit_tokens: jax.Array,
    unit_mask: jax.Array,
) -> _Extension:
    """Builds the inputs of the single batched prefix call.

    The current unit is encoded once by the caller; here it is replicated over
    the ``T`` branches, each of which attends to a different amount of context.
    Branch ``i`` extends stored branch ``i`` and the last branch starts from an
    empty context, which is what makes the fresh single-unit branch exact.
    """
    batch_size = unit_tokens.shape[0]
    branches = spec.batched_branch_count
    flat_mask = state.prefix_mask.reshape((spec.branch_count * batch_size, spec.capacity))
    empty = jnp.zeros((batch_size, spec.capacity), jnp.bool_)
    cache_mask = jnp.concatenate([flat_mask, empty], axis=0)
    cache = jax.tree.map(lambda c: jnp.concatenate([c, jnp.zeros_like(c[:, :batch_size])], axis=1), state.kv_cache)

    tokens = jnp.tile(unit_tokens, (branches, 1, 1))
    mask = jnp.tile(unit_mask, (branches, 1))
    prefix_mask = jnp.concatenate([cache_mask, mask], axis=-1)
    positions = jnp.cumsum(prefix_mask, axis=-1)[:, -spec.unit_len :] - 1
    # All queries belong to the newest unit. It sees the entire visible
    # prefix, including its own tokens, while padded queries see nothing.
    attn_mask = mask[:, :, None] & prefix_mask[:, None, :]
    return _Extension(tokens, positions, attn_mask, cache, prefix_mask)


def commit(
    spec: WindowSpec,
    state: WindowState,
    extended_kv_cache: KVCache,
    extended_prefix_mask: jax.Array,
) -> tuple[WindowState, KVCache, jax.Array]:
    """Splits the batched call output into the new state and the denoise branch.

    Returns ``(new_state, denoise_kv_cache, denoise_prefix_mask)``.  Branch 0 of
    the batched call is the full ``T``-unit window used for denoising; branches
    ``1..T-1`` become the new stored branches after dropping their oldest unit.
    """
    batch_size = extended_prefix_mask.shape[0] // spec.batched_branch_count
    new_cache = jax.tree.map(lambda c: c[:, batch_size:, spec.unit_len :], extended_kv_cache)
    new_mask = extended_prefix_mask[batch_size:, spec.unit_len :].reshape(
        (spec.branch_count, batch_size, spec.capacity)
    )
    denoise_cache = jax.tree.map(lambda c: c[:, :batch_size], extended_kv_cache)
    denoise_mask = extended_prefix_mask[:batch_size]
    new_state = WindowState(new_cache, new_mask, state.unit_count + 1)
    return new_state, denoise_cache, denoise_mask
