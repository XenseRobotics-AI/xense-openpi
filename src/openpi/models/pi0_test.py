from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import pytest

import openpi.models.gemma as _gemma
import openpi.models.model as _model
import openpi.models.pi0 as _pi0
import openpi.models.pi0_config as _pi0_config


class _FakeImageEncoder:
    def __call__(self, images, *, train):
        assert train is False
        return jnp.mean(images, axis=(1, 2))[:, None, :], None


def test_encode_image_views_as_batch_matches_separate_calls():
    images = {
        "base": jnp.arange(2 * 4 * 4 * 3, dtype=jnp.float32).reshape(2, 4, 4, 3),
        "left": jnp.full((2, 4, 4, 3), 2.0),
        "right": jnp.full((2, 4, 4, 3), 3.0),
    }
    encoder = _FakeImageEncoder()

    actual = _pi0._encode_image_views_as_batch(encoder, images)
    expected = {name: encoder(image, train=False)[0] for name, image in images.items()}

    assert actual.keys() == expected.keys()
    for name in images:
        assert jnp.array_equal(actual[name], expected[name])


@pytest.mark.parametrize("batch_image_views", [False, True])
def test_embed_prefix_masks_head_per_sample(batch_image_views):
    encoder = _FakeImageEncoder()

    def encode_two_tokens(images, *, train):
        tokens, _ = encoder(images, train=train)
        return jnp.repeat(tokens, 2, axis=1), None

    model = SimpleNamespace(_batch_image_views=batch_image_views, PaliGemma=SimpleNamespace(img=encode_two_tokens))
    wrists_valid = jnp.array([True, True])
    observation = _model.Observation(
        images={key: jnp.ones((2, 4, 4, 3)) for key in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")},
        image_masks={
            "base_0_rgb": jnp.array([False, True]),
            "left_wrist_0_rgb": wrists_valid,
            "right_wrist_0_rgb": wrists_valid,
        },
        state=jnp.zeros((2, 20)),
    )

    _, prefix_mask, ar_mask = _pi0.Pi0.embed_prefix(model, observation)
    assert jnp.array_equal(prefix_mask, jnp.array([[False, False, True, True, True, True], [True] * 6]))

    attention = _pi0.make_attn_mask(prefix_mask, ar_mask)
    assert not attention[0, :2, :].any()
    assert not attention[0, :, :2].any()
    assert attention[0, 2:, 2:].all()
    assert attention[1].all()


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)


def test_posemb_sincos_supports_tokenwise_positions():
    pos = jnp.array([[0.0, 0.25, 0.5], [0.75, 1.0, 0.5]], dtype=jnp.float32)
    emb = _pi0.posemb_sincos(pos, embedding_dim=8, min_period=4e-3, max_period=4.0)

    assert emb.shape == (2, 3, 8)


def test_rmsnorm_supports_tokenwise_adarms_conditioning():
    x = jnp.ones((2, 3, 4), dtype=jnp.float32)
    cond = jnp.ones((2, 3, 4), dtype=jnp.float32)

    rmsnorm = _gemma.RMSNorm()
    variables = rmsnorm.init(jax.random.key(0), x, cond)
    y, gate = rmsnorm.apply(variables, x, cond)

    assert y.shape == x.shape
    assert gate.shape == x.shape
