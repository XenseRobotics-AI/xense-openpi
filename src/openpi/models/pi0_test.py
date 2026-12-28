from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.gemma as _gemma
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


def test_training_time_rtc_loss_averages_postfix_equally_in_jax_and_pytorch(monkeypatch):
    import torch

    from openpi.models_pytorch import pi0_pytorch

    # Distinct errors across action dimensions and steps expose both reductions.
    # The last row exercises an empty postfix without changing the batch shape.
    delays = np.array([0, 3, 4], dtype=np.int32)
    predictions = np.tile(np.array([[[1, 3], [2, 4], [3, 5], [4, 6]]], dtype=np.float32), (3, 1, 1))
    expected = np.array([[5, 10, 17, 26], [0, 0, 0, 104], [0, 0, 0, 0]], dtype=np.float32)
    batch, horizon, _ = predictions.shape

    with jax.default_device(jax.devices("cpu")[0]):
        monkeypatch.setattr(jax.random, "randint", lambda *args: jnp.asarray(delays))
        monkeypatch.setattr(jax.random, "normal", lambda _, shape: jnp.zeros(shape))
        jax_model = SimpleNamespace(
            _max_delay=horizon + 1,
            action_horizon=horizon,
            embed_prefix=lambda _: (None, jnp.ones((batch, 1), dtype=bool), jnp.zeros(1, dtype=bool)),
            embed_suffix=lambda *_: (None, jnp.ones((batch, horizon), dtype=bool), jnp.ones(horizon, dtype=bool), None),
            PaliGemma=SimpleNamespace(llm=lambda *args, **kwargs: ((None, jnp.asarray(predictions)), None)),
            action_out_proj=lambda x: x,
        )
        jax_loss = _pi0.Pi0._compute_loss_training_time_rtc(
            jax_model, jax.random.key(0), None, jnp.zeros_like(predictions)
        )

    monkeypatch.setattr(torch, "randint", lambda **kwargs: torch.as_tensor(delays, device=kwargs["device"]))
    torch_model = SimpleNamespace(
        _max_delay=horizon + 1,
        embed_prefix=lambda *_: (None, None, None),
        embed_suffix=lambda *_: (None, None, None, None),
        _run_prefix_suffix=lambda *_: torch.from_numpy(predictions),
    )
    zeros = torch.zeros_like(torch.from_numpy(predictions))
    torch_loss = pi0_pytorch.PI0Pytorch._compute_loss_training_time_rtc(
        torch_model, None, None, None, None, None, zeros, noise=zeros
    )

    for loss in (np.asarray(jax_loss), torch_loss.numpy()):
        assert loss.shape == (batch, horizon)
        np.testing.assert_array_equal(loss, expected)
        # A batch with delays 0 and ah - 1 gives each sample the same weight.
        assert loss[:2].mean() == (14.5 + 26.0) / 2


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
