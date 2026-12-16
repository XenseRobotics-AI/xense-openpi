"""CPU tests for the cross-step target memory bank."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import target_memory as _tm

VISUAL_DIM = 32
EXPERT_DIM = 8
BATCH = 2
TOKENS = 6
# Width and patch count of the real head visual tokens, used by the long static test.
REAL_VISUAL_DIM = 2048
REAL_TOKENS = 256
STATIC_STEPS = 256


@pytest.fixture
def memory():
    return _tm.TargetMemory(VISUAL_DIM, EXPERT_DIM, rngs=nnx.Rngs(0))


def test_training_shape_and_fresh_model_share_static_graph(memory):
    # init_train_state uses the abstract graph as part of the JIT output sharding.
    abstract = nnx.eval_shape(lambda: _tm.TargetMemory(VISUAL_DIM, EXPERT_DIM, rngs=nnx.Rngs(1)))
    assert nnx.graphdef(abstract) == nnx.graphdef(memory)


def _frames(key, batch=BATCH, length=1, tokens=TOKENS, dim=VISUAL_DIM, dtype=jnp.float32):
    return jax.random.normal(key, (batch, length, tokens, dim), dtype=dtype)


def _all_valid(batch=BATCH, length=1):
    return jnp.ones((batch, length), dtype=jnp.bool_)


def _leaves(state):
    return jax.tree_util.tree_leaves(state)


def _assert_state_equal(a, b):
    for x, y in zip(_leaves(a), _leaves(b), strict=True):
        assert x.shape == y.shape
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _assert_state_close(a, b, rtol=1e-6, atol=1e-6):
    for x, y in zip(_leaves(a), _leaves(b), strict=True):
        assert x.shape == y.shape
        assert x.dtype == y.dtype
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol)


def _run_sequence(memory, state, frames, valid, *, compiled=False):
    """Reference recurrence: one `update` call per frame."""
    update = jax.jit(memory.update) if compiled else memory.update
    for step in range(frames.shape[1]):
        state = update(state, frames[:, step], valid[:, step])
    return state


def _flat_arrays(state):
    """Maps pytree paths of an NNX state to plain arrays."""
    return {path: jnp.asarray(getattr(var, "value", var)) for path, var in state.flat_state().items()}


def test_init_state_is_static_pytree(memory):
    state = memory.init_state(BATCH)

    assert isinstance(state, _tm.MemoryState)
    assert state.targets.shape == (BATCH, _tm.NUM_TARGETS, _tm.INNER_WIDTH)
    assert state.phases.shape == (BATCH, _tm.NUM_PHASE, _tm.INNER_WIDTH)
    assert state.keyframes.shape == (BATCH, _tm.NUM_KEYFRAMES, _tm.INNER_WIDTH)
    assert state.keyframe_filled.shape == (BATCH, _tm.NUM_KEYFRAMES)
    assert state.keyframe_ptr.shape == (BATCH,)
    assert state.last_frame.shape == (BATCH, _tm.INNER_WIDTH)
    assert state.steps.shape == (BATCH,)
    assert all(isinstance(leaf, jax.Array) for leaf in _leaves(state))

    # Shapes must be static, i.e. usable as a jit/scan carry without re-tracing.
    abstract = jax.eval_shape(lambda: memory.init_state(BATCH))
    for leaf in _leaves(abstract):
        assert leaf.shape == jnp.zeros(leaf.shape).shape


def test_empty_read_is_exactly_zero(memory):
    state = memory.init_state(BATCH)
    out = memory.read(state)

    assert out.shape == (BATCH, 1, EXPERT_DIM)
    assert jnp.all(out == 0.0)
    assert jnp.all(jnp.isfinite(out))


def test_read_shape_and_finite_after_update(memory):
    state = memory.init_state(BATCH)
    frame = _frames(jax.random.key(0))[:, 0]
    state = memory.update(state, frame, jnp.ones((BATCH,), dtype=jnp.bool_))
    out = memory.read(state)

    assert out.shape == (BATCH, 1, EXPERT_DIM)
    assert jnp.all(jnp.isfinite(out))
    assert jnp.any(out != 0.0)


def test_jit_update_scan_read(memory):
    frames = _frames(jax.random.key(1), length=5)
    valid = _all_valid(length=5)
    state0 = memory.init_state(BATCH)

    eager_scan = memory.scan(state0, frames, valid)
    jit_scan = jax.jit(memory.scan)(state0, frames, valid)
    _assert_state_close(eager_scan, jit_scan)
    # Second call with the same shapes must reuse the compiled function.
    _assert_state_close(jit_scan, jax.jit(memory.scan)(state0, frames, valid))

    eager_update = memory.update(state0, frames[:, 0], valid[:, 0])
    _assert_state_close(eager_update, jax.jit(memory.update)(state0, frames[:, 0], valid[:, 0]))

    read_jit = jax.jit(memory.read)(eager_scan)
    assert read_jit.shape == (BATCH, 1, EXPERT_DIM)
    np.testing.assert_allclose(np.asarray(read_jit), np.asarray(memory.read(eager_scan)), rtol=1e-6, atol=1e-6)


def test_scan_matches_step_by_step_long_sequence(memory):
    frames = _frames(jax.random.key(2), length=48)
    valid = _all_valid(length=48)
    state0 = memory.init_state(BATCH)

    scanned = memory.scan(state0, frames, valid)
    compiled_step = _run_sequence(memory, state0, frames, valid, compiled=True)
    stepped = _run_sequence(memory, state0, frames, valid)
    # The scan body is fused by XLA while the step-by-step loop dispatches op by op, so float
    # rounding differs slightly and accumulates over 48 steps; the discrete state must match
    # exactly, and the continuous state must stay well within 1e-4.
    _assert_state_close(scanned, compiled_step, rtol=1e-4, atol=1e-4)
    _assert_state_close(scanned, stepped, rtol=1e-4, atol=1e-4)
    for name in ("keyframe_ptr", "steps", "keyframe_filled"):
        np.testing.assert_array_equal(np.asarray(getattr(scanned, name)), np.asarray(getattr(stepped, name)))
    np.testing.assert_allclose(np.asarray(memory.read(scanned)), np.asarray(memory.read(stepped)), rtol=1e-6, atol=1e-6)

    # A long sequence must stay finite and keep writing keyframes.
    assert jnp.all(jnp.isfinite(memory.read(scanned)))
    assert jnp.all(scanned.keyframe_filled > 0)
    assert jnp.all(scanned.steps == 48)


def test_scan_of_single_frame(memory):
    frames = _frames(jax.random.key(3), length=1)
    valid = _all_valid(length=1)
    state0 = memory.init_state(BATCH)

    _assert_state_close(memory.scan(state0, frames, valid), memory.update(state0, frames[:, 0], valid[:, 0]))


def test_history_changes_the_read(memory):
    """Two different pasts with the same current frame must read out differently."""
    state0 = memory.init_state(BATCH)
    history_a = _frames(jax.random.key(4), length=6)
    history_b = _frames(jax.random.key(5), length=6)
    current = _frames(jax.random.key(6), length=1)
    valid = _all_valid(length=6)
    valid_now = _all_valid(length=1)

    state_a = memory.update(memory.scan(state0, history_a, valid), current[:, 0], valid_now[:, 0])
    state_b = memory.update(memory.scan(state0, history_b, valid), current[:, 0], valid_now[:, 0])

    read_a, read_b = memory.read(state_a), memory.read(state_b)
    assert jnp.all(jnp.isfinite(read_a))
    assert jnp.all(jnp.isfinite(read_b))
    assert float(jnp.max(jnp.abs(read_a - read_b))) > 1e-6

    # The bank is not redundant with the current frame: dropping the history changes the read.
    only_current = memory.update(state0, current[:, 0], valid_now[:, 0])
    assert float(jnp.max(jnp.abs(memory.read(only_current) - read_a))) > 1e-6


def test_cross_window_history_survives_a_window_boundary(memory):
    """State written in an earlier window still affects the read in a later window."""
    state0 = memory.init_state(BATCH)
    window_1 = _frames(jax.random.key(7), length=8)
    window_2 = _frames(jax.random.key(8), length=8)
    valid = _all_valid(length=8)

    with_history = memory.scan(memory.scan(state0, window_1, valid), window_2, valid)
    without_history = memory.scan(state0, window_2, valid)

    diff = float(jnp.max(jnp.abs(memory.read(with_history) - memory.read(without_history))))
    assert diff > 1e-6


def test_invalid_frames_are_skipped(memory):
    state0 = memory.init_state(BATCH)
    frames = _frames(jax.random.key(9), length=6)
    invalid = jnp.zeros((BATCH, 6), dtype=jnp.bool_)

    # A fully invalid sequence leaves the state bit-identical and the read exactly zero.
    _assert_state_equal(memory.scan(state0, frames, invalid), state0)
    assert jnp.all(memory.read(memory.scan(state0, frames, invalid)) == 0.0)
    _assert_state_equal(memory.update(state0, frames[:, 0], invalid[:, 0]), state0)

    # Mixed validity must equal folding only the valid frames, in the same order.
    mixed = jnp.array([[True, False, True, False, True, False], [False, True, True, False, False, True]])
    expected = state0
    for step in range(frames.shape[1]):
        if bool(mixed[0, step]) or bool(mixed[1, step]):
            expected = memory.update(expected, frames[:, step], mixed[:, step])
    _assert_state_equal(_run_sequence(memory, state0, frames, mixed), expected)
    _assert_state_close(memory.scan(state0, frames, mixed), expected, rtol=1e-5, atol=1e-5)


def test_no_nan_when_all_frames_are_invalid(memory):
    state0 = memory.init_state(BATCH)
    frames = _frames(jax.random.key(10), length=4)
    invalid = jnp.zeros((BATCH, 4), dtype=jnp.bool_)

    state = memory.scan(state0, frames, invalid)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in _leaves(state))
    assert jnp.all(memory.read(state) == 0.0)


def test_reset_restores_empty_bank(memory):
    state0 = memory.init_state(BATCH)
    frames = _frames(jax.random.key(11), length=4)
    valid = _all_valid(length=4)
    written = memory.scan(state0, frames, valid)
    assert jnp.any(memory.read(written) != 0.0)

    keep = jnp.array([True, False])
    partially_reset = memory.reset(written, keep)

    # Kept element is untouched, reset element is a fresh bank with an exactly zero read.
    np.testing.assert_array_equal(np.asarray(partially_reset.targets[0]), np.asarray(written.targets[0]))
    np.testing.assert_array_equal(np.asarray(partially_reset.targets[1]), np.asarray(state0.targets[1]))
    np.testing.assert_array_equal(np.asarray(partially_reset.steps[0]), np.asarray(written.steps[0]))
    assert jnp.all(memory.read(partially_reset)[1] == 0.0)
    assert jnp.any(memory.read(partially_reset)[0] != 0.0)

    fully_reset = memory.reset(written, jnp.zeros((BATCH,), dtype=jnp.bool_))
    _assert_state_equal(fully_reset, state0)
    assert jnp.all(memory.read(fully_reset) == 0.0)


def test_state_never_leaks_into_parameters(memory):
    params_before = jax.tree_util.tree_leaves(nnx.state(memory, nnx.Param))
    frames = _frames(jax.random.key(12), length=3)
    state = memory.scan(memory.init_state(BATCH), frames, _all_valid(length=3))
    assert jnp.any(state.targets != 0.0)

    params_after = jax.tree_util.tree_leaves(nnx.state(memory, nnx.Param))
    assert len(params_before) == len(params_after)
    for before, after in zip(params_before, params_after, strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))


def test_batch_elements_are_independent(memory):
    frames = _frames(jax.random.key(13), length=5)
    valid = _all_valid(length=5)
    state0 = memory.init_state(BATCH)
    batched = memory.read(memory.scan(state0, frames, valid))

    for index in range(BATCH):
        single_state = memory.init_state(1)
        single = memory.read(memory.scan(single_state, frames[index : index + 1], valid[index : index + 1]))
        np.testing.assert_allclose(np.asarray(single[0]), np.asarray(batched[index]), rtol=1e-6, atol=1e-6)


def test_bfloat16_inputs(memory):
    frames = _frames(jax.random.key(14), length=4, dtype=jnp.bfloat16)
    valid = _all_valid(length=4)
    state0 = memory.init_state(BATCH)
    state = memory.scan(state0, frames, valid)

    assert all(bool(jnp.all(jnp.isfinite(leaf.astype(jnp.float32)))) for leaf in _leaves(state))
    out = memory.read(state)
    assert out.shape == (BATCH, 1, EXPERT_DIM)
    assert jnp.all(jnp.isfinite(out))
    assert jnp.any(out != 0.0)

    # A bfloat16 state keeps its dtype and stays finite.
    half_state0 = memory.init_state(BATCH, dtype=jnp.bfloat16)
    half_state = memory.scan(half_state0, frames, valid)
    assert half_state.targets.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(memory.read(half_state)))


def test_bfloat16_gradients_are_finite(memory):
    graphdef, params = nnx.split(memory)
    frames = _frames(jax.random.key(15), length=4, dtype=jnp.bfloat16)
    valid = _all_valid(length=4)

    def loss(state):
        module = nnx.merge(graphdef, state)
        memory_state = module.scan(module.init_state(BATCH), frames, valid)
        return jnp.mean(module.read(memory_state).astype(jnp.float32) ** 2)

    grads = jax.grad(loss)(params)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert bool(jnp.all(jnp.isfinite(leaf.astype(jnp.float32))))


def _grads_of_read(memory, frames, valid):
    graphdef, params = nnx.split(memory)

    def loss(state):
        module = nnx.merge(graphdef, state)
        memory_state = module.scan(module.init_state(frames.shape[0]), frames, valid)
        return jnp.mean(module.read(memory_state) ** 2)

    return params, jax.grad(loss)(params)


def test_gradients_reach_every_parameter(memory):
    frames = _frames(jax.random.key(16), length=6)
    valid = _all_valid(length=6)
    params, grads = _grads_of_read(memory, frames, valid)

    flat_params = _flat_arrays(params)
    flat_grads = _flat_arrays(grads)
    assert set(flat_params) == set(flat_grads)

    zero_paths = []
    for path, grad in flat_grads.items():
        assert bool(jnp.all(jnp.isfinite(grad)))
        if not bool(jnp.any(grad != 0.0)):
            zero_paths.append(path)
    assert not zero_paths, f"parameters without gradient: {zero_paths}"


def test_gradients_survive_invalid_frames(memory):
    frames = _frames(jax.random.key(17), length=6)
    valid = jnp.array([[True, False, True, True, False, True], [False, True, True, False, True, True]])
    _, grads = _grads_of_read(memory, frames, valid)

    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves)


def test_gradients_are_zero_but_finite_without_valid_frames(memory):
    frames = _frames(jax.random.key(18), length=4)
    valid = jnp.zeros((BATCH, 4), dtype=jnp.bool_)
    _, grads = _grads_of_read(memory, frames, valid)

    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert all(bool(jnp.all(leaf == 0.0)) for leaf in leaves)


def test_gradients_flow_through_a_long_sequence(memory):
    frames = _frames(jax.random.key(19), length=40)
    valid = _all_valid(length=40)
    _, grads = _grads_of_read(memory, frames, valid)

    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert all(bool(jnp.any(leaf != 0.0)) for leaf in leaves)


def test_keyframes_are_written_and_evicted(memory):
    state0 = memory.init_state(BATCH)
    frames = _frames(jax.random.key(20), length=12)
    state = memory.scan(state0, frames, _all_valid(length=12))

    assert jnp.all(state.keyframe_filled == 1.0)
    assert jnp.all(state.keyframe_ptr >= 0)
    assert jnp.all(state.keyframe_ptr < _tm.NUM_KEYFRAMES)
    # Slots hold distinct content, i.e. the bank is not collapsed onto one embedding.
    slot = state.keyframes[0]
    distances = jnp.linalg.norm(slot[:, None, :] - slot[None, :, :], axis=-1)
    off_diagonal = distances + jnp.eye(_tm.NUM_KEYFRAMES) * 1e6
    assert float(jnp.min(off_diagonal)) > 0.0


def test_rejects_bad_shapes(memory):
    state0 = memory.init_state(BATCH)
    with pytest.raises(ValueError, match="head_tokens must be"):
        memory.update(state0, jnp.zeros((BATCH, TOKENS)), jnp.ones((BATCH,), dtype=jnp.bool_))
    with pytest.raises(ValueError, match="Expected visual_dim"):
        memory.update(state0, jnp.zeros((BATCH, TOKENS, VISUAL_DIM + 1)), jnp.ones((BATCH,), dtype=jnp.bool_))
    with pytest.raises(ValueError, match="valid must have"):
        memory.update(state0, jnp.zeros((BATCH, TOKENS, VISUAL_DIM)), jnp.ones((BATCH + 1,), dtype=jnp.bool_))
    with pytest.raises(ValueError, match="head_tokens must be"):
        memory.scan(state0, jnp.zeros((BATCH, TOKENS, VISUAL_DIM)), jnp.ones((BATCH, 2), dtype=jnp.bool_))
    with pytest.raises(ValueError, match="batch_size must be positive"):
        memory.init_state(0)


def test_static_repetition_stays_bounded_and_never_writes():
    """256 identical frames at the real visual width: no drift, no extra occupied slot."""
    memory = _tm.TargetMemory(REAL_VISUAL_DIM, EXPERT_DIM, rngs=nnx.Rngs(1))
    frame = _frames(jax.random.key(30), batch=1, length=1, tokens=REAL_TOKENS, dim=REAL_VISUAL_DIM)
    valid = _all_valid(batch=1, length=1)
    state0 = memory.init_state(1)

    # Keep one real-size frame resident instead of materializing a 512 MiB stack.
    step = jax.jit(memory.update)
    state = state0
    for _ in range(STATIC_STEPS):
        state = step(state, frame[:, 0], valid[:, 0])
    after_first = memory.update(state0, frame[:, 0], valid[:, 0])

    # Only the forced first write happened: the pointer moved once and never again.
    np.testing.assert_array_equal(np.asarray(state.keyframe_filled), np.array([[1.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(np.asarray(state.keyframe_ptr), np.array([1], dtype=np.int32))
    np.testing.assert_allclose(np.asarray(state.keyframes), np.asarray(after_first.keyframes), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(state.last_frame), np.asarray(after_first.last_frame), rtol=1e-5, atol=1e-6)
    assert int(state.steps[0]) == STATIC_STEPS

    # The bounded interpolation keeps every slot inside [-1, 1] however long the sequence is.
    for leaf in (state.targets, state.phases):
        values = np.asarray(leaf)
        assert np.all(np.isfinite(values))
        assert float(np.max(np.abs(values))) <= 1.0 + 1e-5
        assert float(np.sqrt(np.mean(values**2))) <= 1.0

    out = memory.read(state)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.any(out != 0.0))


def test_content_change_triggers_a_write(memory):
    """A real change writes the next slot; a repeat or a tiny drift does not."""
    state0 = memory.init_state(BATCH)
    valid = jnp.ones((BATCH,), dtype=jnp.bool_)
    frame_a = _frames(jax.random.key(31))[:, 0]
    frame_b = _frames(jax.random.key(32))[:, 0]

    after_a = memory.update(state0, frame_a, valid)
    after_b = memory.update(after_a, frame_b, valid)
    np.testing.assert_array_equal(
        np.asarray(after_b.keyframe_filled),
        np.tile(np.array([1.0, 1.0, 0.0, 0.0]), (BATCH, 1)),
    )
    np.testing.assert_array_equal(np.asarray(after_b.keyframe_ptr), np.full((BATCH,), 2, dtype=np.int32))
    reference_b = memory.update(state0, frame_b, valid).last_frame
    np.testing.assert_allclose(np.asarray(after_b.last_frame), np.asarray(reference_b), rtol=1e-5, atol=1e-6)

    drift = frame_b + 1e-3 * jax.random.normal(jax.random.key(33), frame_b.shape)
    for unchanged in (frame_b, drift):
        static = memory.update(after_b, unchanged, valid)
        np.testing.assert_array_equal(np.asarray(static.keyframe_filled), np.asarray(after_b.keyframe_filled))
        np.testing.assert_array_equal(np.asarray(static.keyframe_ptr), np.asarray(after_b.keyframe_ptr))
        np.testing.assert_allclose(np.asarray(static.last_frame), np.asarray(after_b.last_frame), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(static.keyframes), np.asarray(after_b.keyframes), rtol=1e-5, atol=1e-6)


def test_novelty_gradient_survives_a_static_sequence(memory):
    """The straight-through surrogate keeps the gate trainable when nothing is written."""
    frames = jnp.repeat(_frames(jax.random.key(34), length=1), 6, axis=1)
    _, grads = _grads_of_read(memory, frames, _all_valid(length=6))

    novelty = {path: grad for path, grad in _flat_arrays(grads).items() if path[0] == "novelty"}
    assert set(novelty) == {("novelty", "bias"), ("novelty", "kernel")}
    for path, grad in novelty.items():
        assert bool(jnp.all(jnp.isfinite(grad))), path
        assert bool(jnp.any(grad != 0.0)), path
