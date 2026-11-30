"""Ambiente CartPole 3D em MuJoCo compatível com a API do Gymnasium.

O sistema é modelado como corpos rígidos reais (carrinho em junta prismática +
haste em junta de revolução) sob gravidade, mantendo as mesmas regras de
recompensa e terminação do clássico ``CartPole-v1``.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import config as cfg

# Tamanho do framebuffer offscreen (precisa cobrir o maior render do projeto)
_OFFSCREEN = max(cfg.CANVAS_SIZE[0], cfg.PANEL_SIZE[0]), max(cfg.CANVAS_SIZE[1], cfg.PANEL_SIZE[1])

# Cena MJCF: arena, trilho, carrinho com rodas e haste com massa na ponta.
_MODEL_XML = f"""
<mujoco model="cartpole3d">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg.DT}" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="{_OFFSCREEN[0]}" offheight="{_OFFSCREEN[1]}"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.32 0.32 0.36" diffuse="0.62 0.62 0.62" specular="0.20 0.20 0.20"/>
    <map znear="0.05" zfar="80"/>
    <rgba haze="0.09 0.12 0.20 1"/>
  </visual>
  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" width="512" height="3072"
             rgb1="0.08 0.11 0.19" rgb2="0.01 0.01 0.03"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.15 0.17 0.22" rgb2="0.09 0.11 0.15"/>
    <material name="grid" texture="grid" texrepeat="12 12" texuniform="true" reflectance="0.12"/>
    <material name="rail_mat" rgba="0.30 0.34 0.42 1" reflectance="0.5" shininess="0.6"/>
    <material name="cart_mat" rgba="0.18 0.58 0.90 1" reflectance="0.25" shininess="0.5"/>
    <material name="cart_top" rgba="0.40 0.74 0.98 1" reflectance="0.3" shininess="0.7"/>
    <material name="wheel_mat" rgba="0.13 0.14 0.17 1" reflectance="0.15" shininess="0.35"/>
    <material name="pole_mat" rgba="0.24 0.82 0.38 1" reflectance="0.2" shininess="0.6"/>
    <material name="tip_mat" rgba="1.0 0.80 0.16 1" reflectance="0.35" shininess="0.9"/>
    <material name="joint_mat" rgba="0.09 0.09 0.12 1" reflectance="0.4" shininess="0.8"/>
  </asset>
  <worldbody>
    <light name="key" pos="3 -4 6" dir="-0.35 0.5 -1" directional="true"
           diffuse="1.0 0.96 0.88" specular="0.5 0.5 0.5" castshadow="true"/>
    <light name="fill" pos="-4 3 4" dir="0.5 -0.4 -1" directional="false"
           diffuse="0.25 0.30 0.42" specular="0.10 0.10 0.10"/>
    <geom name="floor" type="plane" size="25 25 0.1" material="grid"/>
    <geom name="rail" type="box" pos="0 0 0.045" size="3.6 0.018 0.012"
          material="rail_mat" contype="0" conaffinity="0"/>
    <body name="cart" pos="0 0 0.16">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.0"/>
      <geom name="cart_body" type="box" size="0.20 0.12 0.085"
            material="cart_mat" mass="{cfg.CART_MASS}"/>
      <geom name="cart_top" type="box" pos="0 0 0.095" size="0.17 0.10 0.012"
            material="cart_top" mass="0.02" contype="0" conaffinity="0"/>
      <geom name="wheel_fl" type="cylinder" pos="0.115 0.135 -0.075"
            euler="1.5707963 0 0" size="0.055 0.022" material="wheel_mat"
            mass="0.01" contype="0" conaffinity="0"/>
      <geom name="wheel_fr" type="cylinder" pos="0.115 -0.135 -0.075"
            euler="1.5707963 0 0" size="0.055 0.022" material="wheel_mat"
            mass="0.01" contype="0" conaffinity="0"/>
      <geom name="wheel_bl" type="cylinder" pos="-0.115 0.135 -0.075"
            euler="1.5707963 0 0" size="0.055 0.022" material="wheel_mat"
            mass="0.01" contype="0" conaffinity="0"/>
      <geom name="wheel_br" type="cylinder" pos="-0.115 -0.135 -0.075"
            euler="1.5707963 0 0" size="0.055 0.022" material="wheel_mat"
            mass="0.01" contype="0" conaffinity="0"/>
      <body name="pole" pos="0 0 0.085">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.0"/>
        <geom name="pole_link" type="capsule" fromto="0 0 0 0 0 {cfg.POLE_LENGTH}"
              size="0.028" material="pole_mat" mass="0.10"/>
        <geom name="hub" type="sphere" size="0.05" material="joint_mat"
              mass="0.01" contype="0" conaffinity="0"/>
        <body name="tip" pos="0 0 {cfg.POLE_LENGTH}">
          <geom name="tip_geom" type="sphere" size="0.075" material="tip_mat" mass="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="slider" ctrlrange="-{cfg.FORCE_MAG} {cfg.FORCE_MAG}" gear="1"/>
  </actuator>
</mujoco>
"""


class CartPole3DEnv(gym.Env[np.ndarray, int]):
    """CartPole em 3D (MuJoCo) com a mesma semântica de observação do CartPole-v1.

    Observação (4,): ``[x, x_dot, theta, theta_dot]``.
    Ação: ``Discrete(2)`` — 0 empurra o carrinho para a esquerda, 1 para a direita.
    Recompensa: +1.0 por passo enquanto a haste e o carrinho permanecem nos limites.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": int(round(1.0 / cfg.DT))}

    def __init__(self, render_mode: str | None = None) -> None:
        super().__init__()
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_string(_MODEL_XML)
        self.data = mujoco.MjData(self.model)

        # Índices das juntas -> acesso direto a posição/velocidade generalizadas
        self._slider_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slider")
        self._hinge_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
        self._slider_qadr = int(self.model.jnt_qposadr[self._slider_jid])
        self._slider_vadr = int(self.model.jnt_dofadr[self._slider_jid])
        self._hinge_qadr = int(self.model.jnt_qposadr[self._hinge_jid])
        self._hinge_vadr = int(self.model.jnt_dofadr[self._hinge_jid])

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self._elapsed_steps = 0
        self._cumulative_reward = 0.0
        self._last_action = 0
        self._renderer: mujoco.Renderer | None = None

    # ------------------------------------------------------------------
    # Núcleo de simulação
    # ------------------------------------------------------------------
    def _get_state(self) -> np.ndarray:
        """Retorna o vetor de estado ``[x, x_dot, theta, theta_dot]``."""
        return np.array(
            [
                self.data.qpos[self._slider_qadr],
                self.data.qvel[self._slider_vadr],
                self.data.qpos[self._hinge_qadr],
                self.data.qvel[self._hinge_vadr],
            ],
            dtype=np.float32,
        )

    def _set_state(self, state: np.ndarray) -> None:
        self.data.qpos[self._slider_qadr] = state[0]
        self.data.qvel[self._slider_vadr] = state[1]
        self.data.qpos[self._hinge_qadr] = state[2]
        self.data.qvel[self._hinge_vadr] = state[3]
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        state = self.np_random.uniform(low=-cfg.INIT_NOISE, high=cfg.INIT_NOISE, size=(4,))
        # Pequeno empurrão inicial determinístico para evitar equilíbrio degenerado perfeito
        state[3] += self.np_random.uniform(low=-0.01, high=0.01)
        self._set_state(state.astype(np.float32))

        self._elapsed_steps = 0
        self._cumulative_reward = 0.0
        self._last_action = 0

        return self._get_state(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        self.data.ctrl[0] = cfg.FORCE_MAG if action == 1 else -cfg.FORCE_MAG
        mujoco.mj_step(self.model, self.data)

        state = self._get_state()
        x, _, theta, _ = state

        self._elapsed_steps += 1
        self._last_action = action

        terminated = bool(abs(x) > cfg.X_THRESHOLD or abs(theta) > cfg.THETA_THRESHOLD)
        truncated = self._elapsed_steps >= cfg.MAX_STEPS

        reward = 1.0
        self._cumulative_reward += reward

        return state, reward, terminated, truncated, self._info()

    # ------------------------------------------------------------------
    # Telemetria e render
    # ------------------------------------------------------------------
    def _info(self) -> dict[str, Any]:
        x, x_dot, theta, theta_dot = self._get_state()
        return {
            "x": float(x),
            "x_dot": float(x_dot),
            "theta": float(theta),
            "theta_dot": float(theta_dot),
            "action": int(self._last_action),
            "steps": self._elapsed_steps,
            "cumulative_reward": float(self._cumulative_reward),
        }

    @property
    def cumulative_reward(self) -> float:
        return self._cumulative_reward

    @property
    def state(self) -> np.ndarray:
        """Estado atual ``[x, x_dot, theta, theta_dot]`` (atalho público)."""
        return self._get_state()

    @property
    def info(self) -> dict[str, Any]:
        """Telemetria do passo atual (atalho público para o renderizador)."""
        return self._info()

    def ensure_renderer(self, height: int, width: int) -> mujoco.Renderer:
        """Cria (ou recria) o renderizador offscreen para a resolução pedida."""
        if (
            self._renderer is None
            or self._renderer.height != height
            or self._renderer.width != width
        ):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderer

    def render(self) -> np.ndarray:
        if self.render_mode != "rgb_array":
            raise RuntimeError("render() requer render_mode='rgb_array'")
        renderer = self.ensure_renderer(*cfg.CANVAS_SIZE)
        renderer.update_scene(self.data)
        return renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
