"""Treino do agente PPO (Stable-Baselines3) para o CartPole 3D.

Executa o treinamento de forma reprodutível (seed fixo), registra a curva de
aprendizado e persiste o modelo treinado em ``models/``.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

import matplotlib

matplotlib.use("Agg")  # backend headless (sem display)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from . import config as cfg  # noqa: E402
from .env import CartPole3DEnv  # noqa: E402


class EpisodeRecorder(BaseCallback):
    """Registra o retorno de cada episódio para reconstruir a curva de aprendizado."""

    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[int] = []
        self.returns: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is not None:
                self.timesteps.append(int(self.num_timesteps))
                self.returns.append(float(episode["r"]))
        return True


def build_env(n_envs: int, seed: int) -> DummyVecEnv:
    """Cria um vetor de ambientes com Monitor (estatísticas de episódio)."""

    def _factory(rank: int):
        def _init():
            env = CartPole3DEnv()
            env.reset(seed=seed + rank)
            return Monitor(env)

        return _init

    return DummyVecEnv([_factory(rank) for rank in range(n_envs)])


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))


def plot_learning_curve(recorder: EpisodeRecorder, out_path) -> None:
    """Gera a curva de retorno por episódio com média móvel."""
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    fig.patch.set_facecolor("#0a0d14")
    ax.set_facecolor("#0a0d14")

    returns = np.asarray(recorder.returns, dtype=float)
    steps = np.asarray(recorder.timesteps, dtype=float)
    ax.plot(steps, returns, color="#3b4a63", lw=1.0, alpha=0.85, label="Retorno por episódio")

    if returns.size >= 10:
        window = max(10, returns.size // 40)
        kernel = np.ones(window) / window
        smooth = np.convolve(returns, kernel, mode="valid")
        ax.plot(
            steps[window - 1 :],
            smooth,
            color="#42a5f5",
            lw=2.4,
            label=f"Média móvel ({window} ep.)",
        )

    ax.axhline(
        cfg.MAX_STEPS, color="#66bb6a", ls="--", lw=1.2, label=f"Máximo teórico ({cfg.MAX_STEPS})"
    )
    ax.set_title("Curva de Aprendizado — PPO no CartPole 3D", color="#eef2f8", fontsize=13, pad=12)
    ax.set_xlabel("Passos de treino", color="#8a96aa")
    ax.set_ylabel("Retorno do episódio", color="#8a96aa")
    ax.tick_params(colors="#8a96aa")
    for spine in ax.spines.values():
        spine.set_color("#222836")
    ax.grid(True, color="#161c28", lw=0.8)
    ax.legend(facecolor="#121826", edgecolor="#222836", labelcolor="#eef2f8", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def train(
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = cfg.SEED,
    verbose: int = 1,
) -> dict[str, Any]:
    """Treina o agente PPO e devolve um resumo dos resultados."""
    set_global_seeds(seed)
    env = build_env(n_envs, seed)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs={"net_arch": [64, 64]},
        seed=seed,
        device="cpu",
        verbose=verbose,
    )

    recorder = EpisodeRecorder()
    model.learn(total_timesteps=total_timesteps, callback=recorder, progress_bar=False)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(cfg.PPO_MODEL_PATH))
    env.close()

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    curve_path = cfg.LEARNING_CURVE_PATH
    plot_learning_curve(recorder, curve_path)

    returns = np.asarray(recorder.returns, dtype=float)
    summary = {
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
        "seed": seed,
        "episodes": int(returns.size),
        "final_mean_return_100ep": float(returns[-100:].mean()) if returns.size else 0.0,
        "best_return": float(returns.max()) if returns.size else 0.0,
        "model_path": str(cfg.PPO_MODEL_PATH) + ".zip",
        "learning_curve_path": str(curve_path),
    }
    (cfg.REPORTS_DIR / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina o agente PPO no CartPole 3D (MuJoCo).")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    args = parser.parse_args()

    summary = train(total_timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed)
    print("\nResumo do treino:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
