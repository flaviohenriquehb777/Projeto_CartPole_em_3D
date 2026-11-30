"""Configurações globais, constantes de domínio e paleta visual do projeto.

Centraliza os parâmetros de física (que espelham o CartPole clássico do
Gymnasium), os caminhos de artefatos e a identidade visual usada no render.
"""

from __future__ import annotations

import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Reprodutibilidade
# ---------------------------------------------------------------------------
SEED: int = 42

# ---------------------------------------------------------------------------
# Domínio físico (espelha o CartPole-v1 clássico, agora em corpos rígidos 3D)
# ---------------------------------------------------------------------------
DT: float = 0.02  # passo de integração (s) -> 50 Hz
FORCE_MAG: float = 15.0  # magnitude da força aplicada ao carrinho (N)
X_THRESHOLD: float = 2.4  # deslocamento horizontal máximo tolerado (m)
THETA_THRESHOLD: float = 12 * math.pi / 180  # ~0.2095 rad (~12 graus)
MAX_STEPS: int = 500  # horizonte máximo de um episódio
INIT_NOISE: float = 0.05  # amplitude do ruído uniforme no estado inicial

# Limites geométricos usados apenas na validação/telemetria
POLE_LENGTH: float = 1.0  # comprimento da haste (m)
CART_MASS: float = 1.0  # massa do carrinho (kg)
POLE_MASS: float = 0.15  # massa total da haste + massa da ponta (kg)

# ---------------------------------------------------------------------------
# Caminhos de artefatos
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
MEDIA_DIR: Path = ROOT_DIR / "media"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"

# Nomes canônicos dos artefatos gerados pelo pipeline
PPO_MODEL_PATH: Path = MODELS_DIR / "ppo_cartpole3d"
VIDEO_PATH: Path = MEDIA_DIR / "cartpole3d_ppo_vs_random.mp4"
GIF_PREVIEW_PATH: Path = MEDIA_DIR / "cartpole3d_preview.gif"
POSTER_PATH: Path = MEDIA_DIR / "cartpole3d_poster.png"
LEARNING_CURVE_PATH: Path = MEDIA_DIR / "learning_curve.png"

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
CANVAS_SIZE: tuple[int, int] = (1080, 1080)  # formato final quadrado (LinkedIn)
PANEL_SIZE: tuple[int, int] = (1080, 384)  # cada painel do split-screen
FPS: int = 50  # 1 frame = 1 passo de física (tempo real)
PANEL_FRAMES: int = 500  # 500 passos a 50 Hz = 10 s de vídeo
FAIL_FREEZE_FRAMES: int = 18  # congelamento visual após uma falha (~0.36 s)

# Layout vertical do canvas (px), total = 1080
HEADER_HEIGHT: int = 92
DIVIDER_HEIGHT: int = 56
FOOTER_HEIGHT: int = 164

# Exportação do GIF de pré-visualização (README)
GIF_SIZE: tuple[int, int] = (640, 640)
GIF_FPS: int = 14
GIF_COLORS: int = 128  # tamanho da paleta global do FFmpeg (palettegen)

# ---------------------------------------------------------------------------
# Paleta (RGB) — interface escura com acentos vivos
# ---------------------------------------------------------------------------
COLOR_BG: tuple[int, int, int] = (10, 13, 20)
COLOR_BG_ALT: tuple[int, int, int] = (16, 20, 30)
COLOR_TEXT: tuple[int, int, int] = (238, 242, 248)
COLOR_TEXT_MUTED: tuple[int, int, int] = (138, 150, 170)
COLOR_ACCENT: tuple[int, int, int] = (66, 165, 245)  # azul (agente PPO)
COLOR_DANGER: tuple[int, int, int] = (239, 83, 80)  # vermelho (aleatório)
COLOR_SUCCESS: tuple[int, int, int] = (102, 187, 106)  # verde (estabilidade)
COLOR_GOLD: tuple[int, int, int] = (255, 205, 60)
COLOR_DIVIDER: tuple[int, int, int] = (34, 40, 54)

# Fontes candidatas (resolução portável); fallback para a fonte padrão do Pillow
FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
FONT_CANDIDATES_REGULAR: tuple[str, ...] = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
