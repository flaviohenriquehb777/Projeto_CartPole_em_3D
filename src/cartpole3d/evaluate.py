"""Avaliação do agente PPO treinado contra baselines (aleatório e PD heurístico).

Mede o retorno médio por episódio em modo determinístico, o que sustenta a
narrativa quantitativa usada no vídeo e no README.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from . import config as cfg
from .env import CartPole3DEnv


def evaluate_policy(model: PPO | None, n_episodes: int, seed: int) -> dict[str, Any]:
    """Roda N episódios. Se ``model`` for None, usa ações aleatórias."""
    env = CartPole3DEnv()
    returns: list[float] = []
    for episode in range(n_episodes):
        env.reset(seed=seed + episode)
        total = 0.0
        done = False
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(env.state, deterministic=True)
            _, reward, terminated, truncated, _ = env.step(int(action))
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()

    arr = np.asarray(returns, dtype=float)
    return {
        "n_episodes": n_episodes,
        "mean_return": float(arr.mean()),
        "std_return": float(arr.std()),
        "min_return": float(arr.min()),
        "max_return": float(arr.max()),
    }


def evaluate_pd_baseline(n_episodes: int, seed: int) -> dict[str, Any]:
    """Baseline de controle clássico (proporcional-derivativo)."""
    env = CartPole3DEnv()
    returns: list[float] = []
    for episode in range(n_episodes):
        env.reset(seed=seed + episode)
        total = 0.0
        done = False
        while not done:
            x, x_dot, theta, theta_dot = env.state
            theta_ref = -0.2 * x - 0.05 * x_dot
            signal = (theta - theta_ref) + 0.35 * theta_dot
            action = 1 if signal > 0 else 0
            _, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()

    arr = np.asarray(returns, dtype=float)
    return {
        "n_episodes": n_episodes,
        "mean_return": float(arr.mean()),
        "std_return": float(arr.std()),
        "min_return": float(arr.min()),
        "max_return": float(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o agente PPO no CartPole 3D.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    args = parser.parse_args()

    model = PPO.load(str(cfg.PPO_MODEL_PATH), device="cpu")

    results = {
        "random": evaluate_policy(None, args.episodes, args.seed),
        "pd_baseline": evaluate_pd_baseline(args.episodes, args.seed),
        "ppo_agent": evaluate_policy(model, args.episodes, args.seed),
        "max_steps": cfg.MAX_STEPS,
    }

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.REPORTS_DIR / "evaluation.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nAvaliação ({args.episodes} episódios por política, teto = {cfg.MAX_STEPS}):")
    for name, res in results.items():
        if isinstance(res, dict):
            print(
                f"  {name:<12} retorno médio = {res['mean_return']:7.1f} "
                f"± {res['std_return']:5.1f}"
                f"  (min {res['min_return']:.0f} / max {res['max_return']:.0f})"
            )


if __name__ == "__main__":
    main()
