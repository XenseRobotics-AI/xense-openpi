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

    def make(*, hist_horizon=1, batch_image_views=True):
        config = pi0_config.Pi0Config(
            dtype="float32",
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_dim=3,
            action_horizon=2,
            max_token_len=4,
            hist_horizon=hist_horizon,
            batch_image_views=batch_image_views,
        )
        return config, config.create(jax.random.key(0))

    return make


def _observations(config, batch_size=2):
    observation = config.fake_obs(batch_size)
    keys = jax.random.split(jax.random.key(1), len(observation.images))
    return observation.replace(
        images={
            name: jax.random.uniform(key, image.shape, minval=-1.0, maxval=1.0)
            for (name, image), key in zip(observation.images.items(), keys, strict=True)
        },
        state=jax.random.normal(jax.random.key(2), observation.state.shape),
        tokenized_prompt=jnp.arange(batch_size * config.max_token_len, dtype=jnp.int32).reshape(
            batch_size, config.max_token_len
        ),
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
def test_preprocess_history_matches_flattened_preprocessing(unit_count):
    batch_size = 2
    name = "base_0_rgb"
    rng = jax.random.key(5)
    images = jax.random.uniform(rng, (batch_size, unit_count, 8, 6, 3), minval=-1.0, maxval=1.0)
    obs = _model.Observation.from_dict({"image": {name: images}, "image_mask": {}, "state": jnp.zeros((batch_size, 3))})
    flat_obs = obs.replace(
        images={name: images.reshape(batch_size * unit_count, 8, 6, 3)},
        state=jnp.repeat(obs.state, unit_count, axis=0),
    )
    kwargs = {"train": True, "image_keys": (name,), "image_resolution": (12, 12)}
    actual = _model.preprocess_observation(rng, obs, **kwargs)
    expected = _model.preprocess_observation(rng, flat_obs, **kwargs)
    np.testing.assert_array_equal(actual.images[name], expected.images[name].reshape(batch_size, unit_count, 12, 12, 3))
    np.testing.assert_array_equal(actual.image_masks[name], np.ones((batch_size,), dtype=bool))


def _one_unit(observation, time_index):
    return observation.replace(images={name: image[:, time_index] for name, image in observation.images.items()})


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


@jax.default_matmul_precision("float32")
def test_streaming_matches_full_replay_and_reset(make_model):
    config, model = make_model(hist_horizon=3)
    obs = _observations(config)
    rng = jax.random.key(6)
    noise = jax.random.normal(rng, (2, config.action_horizon, config.action_dim))
    offline_sample = nnx_utils.module_jit(model.sample_actions)
    stream_sample = nnx_utils.module_jit(model.sample_actions_with_memory)
    graphdef, state = nnx.split(model)
    replay_cache = jax.jit(
        lambda state, obs, masked_tokens=0: _replay_cache(nnx.merge(graphdef, state), obs, masked_tokens)
    )
    empty_memory = {"memory_kv_cache": None, "memory_prefix_mask": None, "memory_unit_count": 0}

    # Check every cached key/value with full inputs and visible entries with padding.
    padded_obs = obs.replace(
        image_masks={**obs.image_masks, "left_wrist_0_rgb": jnp.array([False, True])},
        tokenized_prompt_mask=obs.tokenized_prompt_mask.at[1, -1].set(False),
    )
    for replay_obs in (obs, padded_obs):
        memory = empty_memory
        for index in range(config.hist_horizon):
            previous_memory = memory
            actions, memory = stream_sample(rng, _one_unit(replay_obs, index), memory, num_steps=2, noise=noise)
            assert previous_memory["memory_unit_count"] == index
            assert memory["memory_unit_count"] == index + 1
            if index == 0:
                first_actions, first_memory = actions, memory

        assert memory.keys() == empty_memory.keys()
        expected_actions = offline_sample(rng, replay_obs, num_steps=2, noise=noise)
        np.testing.assert_allclose(actions, expected_actions, atol=1e-5, rtol=0)
        expected_mask, expected_cache = replay_cache(state, replay_obs)
        np.testing.assert_array_equal(memory["memory_prefix_mask"], expected_mask)
        assert jax.tree.structure(memory["memory_kv_cache"]) == jax.tree.structure(expected_cache)
        visible = np.asarray(expected_mask)
        for actual, expected in zip(
            jax.tree.leaves(memory["memory_kv_cache"]), jax.tree.leaves(expected_cache), strict=True
        ):
            if replay_obs is padded_obs:
                actual, expected = np.asarray(actual)[:, visible], np.asarray(expected)[:, visible]
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)

        reset = model.reset_memory(memory)
        assert reset == empty_memory
        assert memory == empty_memory
        reset_actions, reset_memory = stream_sample(rng, _one_unit(replay_obs, 0), reset, num_steps=2, noise=noise)
        np.testing.assert_array_equal(reset_actions, first_actions)
        jax.tree.map(np.testing.assert_array_equal, reset_memory, first_memory)

    newest = _one_unit(obs, config.hist_horizon - 1)
    newest_actions, newest_memory = stream_sample(rng, newest, empty_memory, num_steps=2, noise=noise)
    unit_len = newest_memory["memory_prefix_mask"].shape[1]
    masked_tokens = (config.hist_horizon - 1) * unit_len
    newest_only_mask, newest_only_cache = replay_cache(state, obs, masked_tokens)
    denoise = nnx_utils.module_jit(model._denoise_actions)
    newest_only_actions = denoise(obs, noise, 2, newest_only_mask, newest_only_cache)
    np.testing.assert_allclose(newest_actions, newest_only_actions, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(newest_memory["memory_prefix_mask"], newest_only_mask[:, masked_tokens:])
    for actual, expected in zip(
        jax.tree.leaves(newest_memory["memory_kv_cache"]), jax.tree.leaves(newest_only_cache), strict=True
    ):
        np.testing.assert_allclose(actual, expected[:, :, masked_tokens:], atol=1e-5, rtol=0)
