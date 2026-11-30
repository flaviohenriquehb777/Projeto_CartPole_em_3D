"""Testes do ambiente CartPole 3D (MuJoCo)."""

from __future__ import annotations

import numpy as np
import pytest

from cartpole3d import config as cfg
from cartpole3d.env import CartPole3DEnv


def test_reset_returns_valid_observation() -> None:
    env = CartPole3DEnv()
    obs, info = env.reset(seed=cfg.SEED)
    assert obs.shape == (4,)
    assert env.observation_space.contains(obs)
    assert {"x", "x_dot", "theta", "theta_dot", "steps", "cumulative_reward"} <= set(info)
    env.close()


def test_step_respects_gymnasium_contract() -> None:
    env = CartPole3DEnv()
    env.reset(seed=cfg.SEED)
    obs, reward, terminated, truncated, info = env.step(1)
    assert obs.shape == (4,)
    assert reward == 1.0
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["action"] == 1
    assert info["steps"] == 1
    env.close()


def test_is_deterministic_for_fixed_seed() -> None:
    def rollout() -> np.ndarray:
        env = CartPole3DEnv()
        env.reset(seed=cfg.SEED)
        trajectory = [env.step(1)[0] for _ in range(25)]
        env.close()
        return np.asarray(trajectory)

    assert np.allclose(rollout(), rollout())


def test_pd_controller_survives_full_horizon() -> None:
    """Garante que a física é controlável (regressão dos parâmetros do modelo)."""
    env = CartPole3DEnv()
    env.reset(seed=cfg.SEED)
    terminated = truncated = False
    for _ in range(cfg.MAX_STEPS):
        x, x_dot, theta, theta_dot = env.state
        theta_ref = -0.2 * x - 0.05 * x_dot
        action = 1 if (theta - theta_ref) + 0.35 * theta_dot > 0 else 0
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    assert not terminated, "a haste caiu com o controlador PD"
    assert truncated, "o episódio não atingiu o horizonte máximo"
    env.close()


def test_terminates_when_out_of_bounds() -> None:
    env = CartPole3DEnv()
    env.reset(seed=cfg.SEED)
    terminated = truncated = False
    for _ in range(cfg.MAX_STEPS):
        _, _, terminated, truncated, _ = env.step(0)  # força constante -> sistema sai dos limites
        if terminated or truncated:
            break
    assert terminated, "o episódio deveria terminar ao sair dos limites"
    env.close()


def test_render_returns_rgb_frame() -> None:
    env = CartPole3DEnv(render_mode="rgb_array")
    env.reset(seed=cfg.SEED)
    try:
        frame = env.render()
    except Exception as exc:  # pragma: no cover - depende do driver GL do ambiente
        pytest.skip(f"render offscreen indisponível neste ambiente: {exc}")
    assert frame.shape == (cfg.CANVAS_SIZE[1], cfg.CANVAS_SIZE[0], 3)
    assert frame.dtype == np.uint8
    assert frame.max() > frame.min(), "o frame renderizado está uniforme (vazio)"
    env.close()
