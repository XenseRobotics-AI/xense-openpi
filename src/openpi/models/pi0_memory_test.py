import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.pi0 as _pi0
import openpi.models.siglip as _siglip
from openpi.shared import nnx_utils


@pytest.fixture
def make_model(monkeypatch):
    siglip_module = _siglip.Module

    def make_image_encoder(*, variant, **kwargs):
        # Keep the real SigLIP path with a small encoder and nonzero image embeddings.
        return siglip_module(variant="mu/112", head_zeroinit=False, **kwargs)

    monkeypatch.setattr(_siglip, "Module", make_image_encoder)

    def make(*, hist_horizon=1, batch_image_views=True, pi05=False, memory_history=0):
        config = pi0_config.Pi0Config(
            dtype="float32",
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_dim=3,
            action_horizon=2,
            max_token_len=4,
            hist_horizon=hist_horizon,
            batch_image_views=batch_image_views,
            pi05=pi05,
            memory_history=memory_history,
        )
        return config, config.create(jax.random.key(0))

    return make


def _observations(config, batch_size=2):
    observation = config.fake_obs(batch_size)
    keys = jax.random.split(jax.random.key(1), len(observation.images))
    prompt = observation.tokenized_prompt
    return observation.replace(
        images={
            name: jax.random.uniform(key, image.shape, minval=-1.0, maxval=1.0)
            for (name, image), key in zip(observation.images.items(), keys, strict=True)
        },
        state=jax.random.normal(jax.random.key(2), observation.state.shape),
        # Distinct ids per sample and per unit, keeping the shape the spec asks for.
        tokenized_prompt=jnp.arange(prompt.size, dtype=jnp.int32).reshape(prompt.shape),
    )


def _legacy_embed_prefix(model, observation):
    tokens = []
    input_mask = []
    ar_mask = []
    batched_image_tokens = (
        _pi0._encode_image_views_as_batch(model.PaliGemma.img, observation.images) if model._batch_image_views else None
    )
    for name in observation.images:
        if batched_image_tokens is None:
            image_tokens, _ = model.PaliGemma.img(observation.images[name], train=False)
        else:
            image_tokens = batched_image_tokens[name]
        tokens.append(image_tokens)
        input_mask.append(einops.repeat(observation.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
        ar_mask += [False] * image_tokens.shape[1]

    if observation.tokenized_prompt is not None:
        tokenized_inputs = model.PaliGemma.llm(observation.tokenized_prompt, method="embed")
        tokens.append(tokenized_inputs)
        input_mask.append(observation.tokenized_prompt_mask)
        ar_mask += [False] * tokenized_inputs.shape[1]
    return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask)


def _legacy_compute_loss(model, rng, observation, actions):
    preprocess_rng, loss_rng = jax.random.split(rng)
    observation = _model.preprocess_observation(preprocess_rng, observation, train=True)
    noise_rng, time_rng = jax.random.split(loss_rng)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
    x_t = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
    u_t = noise - actions

    prefix_tokens, prefix_mask, prefix_ar_mask = _legacy_embed_prefix(model, observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    (_, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=_pi0.make_attn_mask(input_mask, ar_mask),
        positions=jnp.cumsum(input_mask, axis=1) - 1,
        adarms_cond=[None, adarms_cond],
    )
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
    return jnp.mean(jnp.square(v_t - u_t), axis=-1)


def _legacy_sample_actions(model, rng, observation, num_steps):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = _legacy_embed_prefix(model, observation)
    _, kv_cache = model.PaliGemma.llm(
        [prefix_tokens, None],
        mask=_pi0.make_attn_mask(prefix_mask, prefix_ar_mask),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    actions, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return actions


@pytest.mark.parametrize("batch_image_views", [False, True])
def test_single_unit_matches_legacy(make_model, batch_image_views):
    config, model = make_model(batch_image_views=batch_image_views)
    obs = _observations(config)
    obs = obs.replace(tokenized_prompt_mask=obs.tokenized_prompt_mask.at[0, -1].set(False))
    rng = jax.random.key(3)
    actions = jax.random.normal(jax.random.key(4), (2, config.action_horizon, config.action_dim))

    assert obs.images["base_0_rgb"].shape == (2, 224, 224, 3)
    graphdef, state = nnx.split(model)
    legacy_loss = jax.jit(
        lambda state, rng, obs, actions: _legacy_compute_loss(nnx.merge(graphdef, state), rng, obs, actions)
    )
    loss = nnx_utils.module_jit(model.compute_loss, static_argnames=("train",))
    expected_loss = legacy_loss(state, rng, obs, actions)
    assert expected_loss.dtype == jnp.float32
    np.testing.assert_array_equal(loss(rng, obs, actions, train=True), expected_loss)

    legacy_sample = jax.jit(lambda state, rng, obs: _legacy_sample_actions(nnx.merge(graphdef, state), rng, obs, 2))
    sample = nnx_utils.module_jit(model.sample_actions)
    np.testing.assert_allclose(sample(rng, obs, num_steps=2), legacy_sample(state, rng, obs), atol=1e-6, rtol=0)


def test_history_and_training_time_rtc_are_incompatible():
    with pytest.raises(ValueError, match="incompatible with training-time RTC"):
        pi0_config.Pi0Config(hist_horizon=2, enable_training_time_rtc=True)


@pytest.mark.parametrize("unit_count", [1, 3])
def test_preprocess_history_uses_the_same_augmentation_for_each_time_step(unit_count):
    batch_size = 2
    name = "base_0_rgb"
    rng = jax.random.key(5)
    images = jax.random.uniform(rng, (batch_size, unit_count, 8, 6, 3), minval=-1.0, maxval=1.0)
    obs = _model.Observation.from_dict({"image": {name: images}, "image_mask": {}, "state": jnp.zeros((batch_size, 3))})
    obs = obs.replace(memory_images=images[:, :1])
    kwargs = {"train": True, "image_keys": (name,), "image_resolution": (12, 12)}
    actual = _model.preprocess_observation(rng, obs, **kwargs)
    for i in range(unit_count):
        unit = obs.replace(images={name: images[:, i]}, memory_images=None)
        expected = _model.preprocess_observation(rng, unit, **kwargs)
        np.testing.assert_allclose(actual.images[name][:, i], expected.images[name], atol=1e-6)
    np.testing.assert_allclose(actual.memory_images[:, 0], actual.images[name][:, 0], atol=1e-6)
    np.testing.assert_array_equal(actual.image_masks[name], np.ones((batch_size,), dtype=bool))


def _slice_units(observation, indices):
    """Keeps the units of `indices` (oldest first) and slices every per-unit field."""
    updates = {"images": {name: image[:, indices] for name, image in observation.images.items()}}
    if observation.tokenized_prompt is not None and observation.tokenized_prompt.ndim == 3:
        updates["tokenized_prompt"] = observation.tokenized_prompt[:, indices]
        updates["tokenized_prompt_mask"] = observation.tokenized_prompt_mask[:, indices]
    if observation.history_mask is not None:
        updates["history_mask"] = observation.history_mask[:, indices]
    return observation.replace(**updates)


def _one_unit(observation, time_index):
    """One unit as the streaming path receives it: 4-D images, no pre-window memory frames."""
    updates = {"images": {name: image[:, time_index] for name, image in observation.images.items()}}
    if observation.tokenized_prompt is not None and observation.tokenized_prompt.ndim == 3:
        updates["tokenized_prompt"] = observation.tokenized_prompt[:, time_index]
        updates["tokenized_prompt_mask"] = observation.tokenized_prompt_mask[:, time_index]
    if observation.history_mask is not None:
        updates["history_mask"] = observation.history_mask[:, time_index : time_index + 1]
    if observation.memory_images is not None:
        # Online inference folds the current head frame only; pre-window frames are training-only.
        updates["memory_images"] = None
        updates["memory_mask"] = None
    return observation.replace(**updates)


def test_temporal_attention_and_batched_image_order(make_model, monkeypatch):
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    assert obs.images["base_0_rgb"].shape == (2, config.hist_horizon, 224, 224, 3)
    encoder = model.PaliGemma.img
    encoder_cls = type(encoder)
    encode = encoder_cls.__call__
    batch_shapes = []

    def record_encode(module, images, **kwargs):
        if module is encoder:
            batch_shapes.append(images.shape)
        return encode(module, images, **kwargs)

    monkeypatch.setattr(encoder_cls, "__call__", record_encode)
    tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    assert batch_shapes == [(2 * config.hist_horizon * len(obs.images), 224, 224, 3)]
    model._batch_image_views = False
    units = [model.embed_prefix(_one_unit(obs, index))[0] for index in range(config.hist_horizon)]
    # One fused (b*T*V) SigLIP call and per-view calls differ by ~1e-6 in
    # float32 because XLA fuses the batches differently; 1e-6 is too tight.
    np.testing.assert_allclose(tokens, jnp.concatenate(units, axis=1), atol=1e-5, rtol=0)

    unit_len = units[0].shape[1]
    prefix_len = prefix_mask.shape[1]
    assert unit_len == 4 * len(obs.images) + config.max_token_len
    np.testing.assert_array_equal(prefix_ar_mask, np.arange(prefix_len) % unit_len == 0)
    actions = config.fake_act(2)
    _, suffix_mask, suffix_ar_mask, _ = model.embed_suffix(obs, actions, jnp.ones((2,)))
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask])
    attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
    for index in range(config.hist_horizon):
        unit_start = index * unit_len
        unit_end = unit_start + unit_len
        assert attn_mask[:, unit_start:unit_end, :unit_end].all()
        assert not attn_mask[:, unit_start:unit_end, unit_end:].any()
    assert attn_mask[:, prefix_len:, :prefix_len].all()

    observed_masks = []
    make_attn_mask = _pi0.make_attn_mask

    def record_attention_mask(input_mask, ar_mask):
        result = make_attn_mask(input_mask, ar_mask)
        observed_masks.append(result)
        return result

    monkeypatch.setattr(_pi0, "make_attn_mask", record_attention_mask)
    # Pick a key which draws k=2 from the loss's single scalar random draw.
    for seed in range(100):
        rng = jax.random.key(seed)
        _, loss_rng = jax.random.split(rng)
        _, _, mask_rng = jax.random.split(loss_rng, 3)
        if jax.random.randint(mask_rng, (), 0, config.hist_horizon) == 2:
            break
    else:
        pytest.fail("No seed produced k=2")
    model.compute_loss(rng, obs, actions)
    (masked_attn,) = observed_masks
    assert not masked_attn[:, :, : 2 * unit_len].any()
    assert masked_attn[:, prefix_len:, 2 * unit_len : prefix_len].all()
    np.testing.assert_array_equal(masked_attn[:, prefix_len:, prefix_len:], attn_mask[:, prefix_len:, prefix_len:])


def _replay_cache(model, observation, masked_tokens):
    obs = _model.preprocess_observation(None, observation, train=False)
    tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    prefix_mask = prefix_mask & (jnp.arange(prefix_mask.shape[1]) >= masked_tokens)
    _, cache = model.PaliGemma.llm(
        [tokens, None],
        mask=_pi0.make_attn_mask(prefix_mask, prefix_ar_mask),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )
    return prefix_mask, cache


def _window(observation, indices):
    """Observation holding the units of `indices`, oldest first."""
    return _slice_units(observation, indices)


def _unit_indices(step, horizon):
    """Time-axis indices of the newest `horizon` units at `step`, oldest first."""
    return [index % 3 for index in range(max(0, step - horizon + 1), step + 1)]


@jax.default_matmul_precision("float32")
def test_sliding_window_matches_full_window_recompute(make_model):
    """Nine streaming steps each equal a full recompute of the T newest units."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    rng = jax.random.key(6)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    offline_sample = nnx_utils.module_jit(model.sample_actions)
    stream_sample = nnx_utils.module_jit(model.sample_actions_with_memory)
    graphdef, state = nnx.split(model)
    replay_cache = jax.jit(lambda state, obs: _replay_cache(nnx.merge(graphdef, state), obs, 0))

    # The padded observation exercises per-view and per-prompt padding inside a unit.
    padded_obs = obs.replace(
        image_masks={**obs.image_masks, "left_wrist_0_rgb": jnp.array([False, True])},
        tokenized_prompt_mask=obs.tokenized_prompt_mask.at[1, -1, -1].set(False),
    )
    for replay_obs in (obs, padded_obs):
        memory = model.init_memory(2)
        for step in range(9):
            actions, memory = stream_sample(
                rng, _one_unit(replay_obs, step % config.hist_horizon), memory, num_steps=2, noise=noise
            )
            expected = offline_sample(
                rng, _window(replay_obs, _unit_indices(step, config.hist_horizon)), num_steps=2, noise=noise
            )
            np.testing.assert_allclose(actions, expected, atol=1e-5, rtol=0)

            # The longest stored branch equals a replay of its own window, not of a longer one.
            branch_mask = memory["memory_prefix_mask"][0]
            capacity = branch_mask.shape[-1]
            assert capacity == (config.hist_horizon - 1) * model._unit_len
            expected_mask, expected_cache = replay_cache(
                state, _window(replay_obs, _unit_indices(step, config.hist_horizon - 1))
            )
            # Stored branches keep their valid tokens in a suffix of the fixed capacity.
            start = capacity - expected_mask.shape[1]
            np.testing.assert_array_equal(branch_mask[:, start:], expected_mask)
            visible = np.asarray(expected_mask)[None, :, :, None, None]
            for actual, wanted in zip(
                jax.tree.leaves(memory["memory_kv_cache"]), jax.tree.leaves(expected_cache), strict=True
            ):
                actual = np.asarray(actual)[:, :2][:, :, start:]
                # Padded entries are never attended to; compare only the visible ones.
                np.testing.assert_allclose(
                    np.where(visible, actual, 0.0), np.where(visible, np.asarray(wanted), 0.0), atol=1e-5, rtol=0
                )


@jax.default_matmul_precision("float32")
def test_first_eviction_drops_the_oldest_unit(make_model):
    """At step T the oldest unit leaves the window for the first time."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    rng = jax.random.key(7)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    offline_sample = nnx_utils.module_jit(model.sample_actions)
    stream_sample = nnx_utils.module_jit(model.sample_actions_with_memory)

    memory = model.init_memory(2)
    for step in range(config.hist_horizon):
        _, memory = stream_sample(rng, _one_unit(obs, step), memory, num_steps=2, noise=noise)
    assert int(memory["memory_unit_count"]) == config.hist_horizon

    evicted, memory = stream_sample(rng, _one_unit(obs, 0), memory, num_steps=2, noise=noise)
    kept = offline_sample(rng, _window(obs, [1, 2, 0]), num_steps=2, noise=noise)
    stale = offline_sample(rng, _window(obs, [0, 1, 2]), num_steps=2, noise=noise)
    np.testing.assert_allclose(evicted, kept, atol=1e-5, rtol=0)
    assert np.abs(np.asarray(evicted - stale)).max() > 1e-4
    assert int(memory["memory_unit_count"]) == config.hist_horizon + 1


@jax.default_matmul_precision("float32")
def test_memory_shapes_are_static_and_trace_once(make_model):
    """One compiled trace serves every step, every reset and every episode."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    rng = jax.random.key(8)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    graphdef, state = nnx.split(model)
    traces = []

    def fun(state, rng, observation, memory, noise):
        traces.append(1)
        return nnx.merge(graphdef, state).sample_actions_with_memory(rng, observation, memory, num_steps=2, noise=noise)

    jitted = jax.jit(fun)
    memory = model.init_memory(2)
    signature = jax.tree.map(lambda x: (x.shape, x.dtype), memory)
    for step in range(9):
        _, memory = jitted(state, rng, _one_unit(obs, step % config.hist_horizon), memory, noise)
        assert jax.tree.map(lambda x: (x.shape, x.dtype), memory) == signature
    assert len(traces) == 1

    # A reset returns exactly the same static memory, so the next episode reuses the trace.
    reset = model.init_memory(2)
    assert jax.tree.map(lambda x: (x.shape, x.dtype), reset) == signature
    jax.tree.map(np.testing.assert_array_equal, reset, model.init_memory(2))
    jitted(state, rng, _one_unit(obs, 0), reset, noise)
    assert len(traces) == 1

    # The unit length comes from the real encoder, never from a hardcoded token count.
    assert model._unit_len == len(obs.images) * model._image_token_count + config.max_token_len
    assert memory["memory_prefix_mask"].shape[-1] == (config.hist_horizon - 1) * model._unit_len


@jax.default_matmul_precision("float32")
def test_reset_and_padding(make_model):
    """Reset restarts the window, and a fully invalid unit contributes nothing."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    rng = jax.random.key(9)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    offline_sample = nnx_utils.module_jit(model.sample_actions)
    stream_sample = nnx_utils.module_jit(model.sample_actions_with_memory)

    first_actions, first_memory = stream_sample(rng, _one_unit(obs, 0), model.init_memory(2), num_steps=2, noise=noise)
    memory = first_memory
    for step in (1, 2):
        _, memory = stream_sample(rng, _one_unit(obs, step), memory, num_steps=2, noise=noise)
    reset_actions, reset_memory = stream_sample(rng, _one_unit(obs, 0), model.init_memory(2), num_steps=2, noise=noise)
    np.testing.assert_array_equal(reset_actions, first_actions)
    jax.tree.map(np.testing.assert_array_equal, reset_memory, first_memory)

    # A unit whose views and prompt are all masked must behave like an absent unit.
    unit = _one_unit(obs, 0)
    invalid = unit.replace(
        image_masks={name: jnp.zeros(2, dtype=jnp.bool_) for name in unit.image_masks},
        tokenized_prompt_mask=jnp.zeros_like(unit.tokenized_prompt_mask),
    )
    padded = _window(obs, [0, 1]).replace(history_mask=jnp.array([[False, True], [False, True]]))
    memory = model.init_memory(2)
    _, memory = stream_sample(rng, invalid, memory, num_steps=2, noise=noise)
    actions, _ = stream_sample(rng, _one_unit(obs, 1), memory, num_steps=2, noise=noise)
    expected = offline_sample(rng, padded, num_steps=2, noise=noise)
    np.testing.assert_allclose(actions, expected, atol=1e-5, rtol=0)


@jax.default_matmul_precision("float32")
def test_per_frame_prompt_and_shared_prompt_agree(make_model):
    """Per-frame prompts [b, t, l] build the same units as one prompt per unit."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    horizon = config.hist_horizon
    # The spec already ships one prompt and one mask per unit: [b, t, l].
    assert obs.tokenized_prompt.shape == (2, horizon, config.max_token_len)
    per_frame = obs.replace(tokenized_prompt_mask=obs.tokenized_prompt_mask.at[0, 0, -1].set(False))

    tokens, mask, ar_mask = model.embed_prefix(per_frame)
    units = [model.embed_prefix(_one_unit(per_frame, index)) for index in range(horizon)]
    np.testing.assert_allclose(tokens, jnp.concatenate([unit[0] for unit in units], axis=1), atol=1e-5, rtol=0)
    np.testing.assert_array_equal(mask, jnp.concatenate([unit[1] for unit in units], axis=1))
    np.testing.assert_array_equal(ar_mask, jnp.tile(units[0][2], horizon))

    # A shared prompt (and its mask) is broadcast to every unit.
    shared = per_frame.replace(
        tokenized_prompt=per_frame.tokenized_prompt[:, 0],
        tokenized_prompt_mask=per_frame.tokenized_prompt_mask[:, 0],
    )
    shared_tokens, shared_mask, _ = model.embed_prefix(shared)
    shared_units = [model.embed_prefix(_one_unit(shared, index)) for index in range(horizon)]
    np.testing.assert_allclose(
        shared_tokens, jnp.concatenate([unit[0] for unit in shared_units], axis=1), atol=1e-5, rtol=0
    )
    np.testing.assert_array_equal(shared_mask, jnp.concatenate([unit[1] for unit in shared_units], axis=1))


def test_history_mask_hides_whole_units(make_model):
    """history_mask [b, t] masks entire units while the newest unit stays visible."""
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    history_mask = jnp.array([[False, True, True], [True, True, True]])
    masked = obs.replace(history_mask=history_mask)
    tokens, mask, _ = model.embed_prefix(masked)
    unit_len = mask.shape[1] // config.hist_horizon
    unit_mask = mask.reshape(2, config.hist_horizon, unit_len)
    np.testing.assert_array_equal(unit_mask[0, 0], jnp.zeros(unit_len, dtype=jnp.bool_))
    np.testing.assert_array_equal(unit_mask[0, 1:], jnp.ones((2, unit_len), dtype=jnp.bool_))
    np.testing.assert_array_equal(unit_mask[1], jnp.ones((config.hist_horizon, unit_len), dtype=jnp.bool_))
    assert tokens.shape[1] == config.hist_horizon * unit_len


@jax.default_matmul_precision("float32")
def test_target_memory_updates_once_per_frame(make_model):
    """Online: one update per frame from the head tokens, and the residual moves the actions."""
    config, model = make_model(hist_horizon=3, pi05=True, memory_history=2)
    assert model.target_memory is not None
    obs = _observations(config)
    rng = jax.random.key(10)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    stream_sample = nnx_utils.module_jit(model.sample_actions_with_memory)

    memory = model.init_memory(2)
    expected = model.target_memory.init_state(2)
    for step in range(3):
        unit = _one_unit(obs, step)
        head_tokens = model._embed_units(unit).head_tokens[:, 0]
        expected = model.target_memory.update(expected, head_tokens, obs.image_masks["base_0_rgb"])
        _, memory = stream_sample(rng, unit, memory, num_steps=2, noise=noise)
        for actual, wanted in zip(
            jax.tree.leaves(memory["memory_target_state"]), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(wanted), atol=1e-5, rtol=1e-5)

    # The residual reaches the action tokens: the same stream without target memory differs.
    _, plain_model = make_model(hist_horizon=3, pi05=True)
    plain_actions, _ = nnx_utils.module_jit(plain_model.sample_actions_with_memory)(
        rng, _one_unit(obs, 0), plain_model.init_memory(2), num_steps=2, noise=noise
    )
    streamed, _ = stream_sample(rng, _one_unit(obs, 0), model.init_memory(2), num_steps=2, noise=noise)
    assert np.abs(np.asarray(streamed - plain_actions)).max() > 1e-6


@jax.default_matmul_precision("float32")
def test_target_memory_training_scans_in_time_order(make_model):
    """Training: pre-write frames first, then the window frames, with the real masks."""
    config, model = make_model(hist_horizon=3, pi05=True, memory_history=2)
    obs = _model.preprocess_observation(jax.random.key(11), _observations(config), train=False)
    obs = obs.replace(memory_images=None, memory_mask=None)
    actions = jax.random.normal(jax.random.key(12), (2, config.action_horizon, config.action_dim))
    frames = jax.random.uniform(jax.random.key(13), (2, 2, 224, 224, 3), minval=-1.0, maxval=1.0)
    memory_mask = jnp.array([[True, False], [True, True]])
    with_memory = obs.replace(memory_images=frames, memory_mask=memory_mask)

    seen = []
    original_read = model.target_memory.read

    def recording_read(state):
        seen.append(state)
        return original_read(state)

    model.target_memory.read = recording_read
    loss = model._compute_loss_standard(jax.random.key(14), with_memory, actions)
    assert len(seen) == 1

    # The state is the pre-write frames followed by the window frames, in time order.
    memory = model.target_memory
    prewrite = model._encode_head_images(frames)
    window_tokens = model._embed_units(obs).head_tokens
    # Validity comes from the head mask and the real history_mask only: the random
    # prefix dropout of the loss must not interrupt the head-frame stream.
    valid = model._head_validity(obs, config.hist_horizon)
    expected = memory.scan(memory.scan(memory.init_state(2), prewrite, memory_mask), window_tokens, valid)
    for actual, wanted in zip(jax.tree.leaves(seen[0]), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(wanted), atol=1e-5, rtol=1e-5)
    reversed_state = memory.scan(memory.scan(memory.init_state(2), window_tokens, valid), prewrite, memory_mask)
    assert float(jnp.max(jnp.abs(original_read(seen[0]) - original_read(reversed_state)))) > 1e-6

    # Without the pre-write frames the loss changes; masked pre-write frames change nothing.
    assert np.abs(np.asarray(loss - model._compute_loss_standard(jax.random.key(14), obs, actions))).max() > 1e-6
    masked_out = with_memory.replace(
        memory_images=jnp.where(memory_mask[..., None, None, None], frames, jnp.zeros_like(frames))
    )
    np.testing.assert_allclose(
        np.asarray(model._compute_loss_standard(jax.random.key(14), masked_out, actions)),
        np.asarray(loss),
        atol=1e-5,
        rtol=0,
    )

    # Pre-write frames stay out of the LLM and carry no encoder gradient.
    grad = jax.grad(
        lambda images: jnp.sum(
            model._compute_loss_standard(jax.random.key(14), with_memory.replace(memory_images=images), actions)
        )
    )(frames)
    np.testing.assert_array_equal(np.asarray(grad), np.zeros_like(np.asarray(grad)))


@jax.default_matmul_precision("float32")
def test_reset_after_restore_keeps_sharding_and_single_trace(make_model):
    """A checkpoint-restored model keeps one trace across reset and the next step."""
    config, model = make_model(hist_horizon=3)
    graphdef, state = nnx.split(model)
    # restore_params hands back replicated NamedSharding even on a single CPU device.
    sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(jax.devices(), ("x",)), jax.sharding.PartitionSpec())
    params = jax.tree.map(lambda x: jax.device_put(x, sharding), state.to_pure_dict())
    restored = config.load(params)
    obs = _observations(config)
    rng = jax.random.key(15)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    graphdef, state = nnx.split(restored)
    traces = []

    def fun(state, rng, observation, memory, noise):
        traces.append(1)
        return nnx.merge(graphdef, state).sample_actions_with_memory(rng, observation, memory, num_steps=2, noise=noise)

    jitted = jax.jit(fun)
    memory = restored.init_memory(2)
    signature = jax.tree.map(lambda x: (x.sharding, x.committed), memory)
    for step in range(3):
        _, memory = jitted(state, rng, _one_unit(obs, step), memory, noise)
    assert len(traces) == 1

    # A reset must return the same placement as the running state, or step 1 recompiles.
    reset = restored.init_memory(2)
    assert jax.tree.map(lambda x: (x.sharding, x.committed), reset) == signature
    assert jax.tree.map(lambda x: (x.sharding, x.committed), memory) == signature
    jitted(state, rng, _one_unit(obs, 0), reset, noise)
    assert len(traces) == 1


@jax.default_matmul_precision("float32")
def test_target_memory_receives_gradients_from_prewrite_frames(make_model):
    """compute_loss back-propagates finite, non-zero gradients into the target memory."""
    config, model = make_model(hist_horizon=3, pi05=True, memory_history=2)
    obs = _observations(config)
    assert obs.memory_images is not None
    assert obs.memory_mask is not None
    actions = jax.random.normal(jax.random.key(17), (2, config.action_horizon, config.action_dim))

    def loss_fn(m):
        return jnp.sum(m.compute_loss(jax.random.key(18), obs, actions, train=False))

    diff = nnx.DiffState(0, nnx_utils.PathRegex("target_memory/.*"))
    grads = nnx.grad(loss_fn, argnums=diff)(model).flat_state()
    assert grads, "no target_memory parameters were differentiated"
    arrays = {path: np.asarray(getattr(value, "value", value)) for path, value in grads.items()}
    for path, array in arrays.items():
        assert np.all(np.isfinite(array)), f"non-finite gradient at {path}"
    assert any(np.any(array != 0.0) for array in arrays.values())
