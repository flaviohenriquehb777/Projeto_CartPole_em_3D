"""Render cinematográfico do CartPole 3D em split-screen (aleatório vs. PPO).

Gera um vídeo MP4 1080x1080 com dois painéis sincronizados — à esquerda do
tempo, um agente aleatório falhando repetidamente e, abaixo, o agente PPO
treinado mantendo a haste em pé — além de HUD de telemetria, dashboard
comparativo e um GIF de pré-visualização para o README.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from . import config as cfg
from .env import CartPole3DEnv

# ---------------------------------------------------------------------------
# Tipografia
# ---------------------------------------------------------------------------
_FONT_SIZES = {
    "title": 46,
    "subtitle": 19,
    "badge": 16,
    "label": 26,
    "hud": 19,
    "hud_small": 16,
    "value": 24,
    "brand": 17,
}


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - fallback defensivo
        return ImageFont.load_default()


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    fonts: dict[str, ImageFont.FreeTypeFont] = {}
    for name, size in _FONT_SIZES.items():
        candidates = (
            cfg.FONT_CANDIDATES_BOLD
            if name in {"title", "label", "value"}
            else cfg.FONT_CANDIDATES_REGULAR
        )
        fonts[name] = _load_font(candidates, size)
    return fonts


# ---------------------------------------------------------------------------
# Primitivas de desenho
# ---------------------------------------------------------------------------
def _alpha_layer(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    text_color: tuple[int, int, int],
    accent: tuple[int, int, int],
    padding: int = 14,
) -> None:
    """Desenha uma etiqueta arredondada com uma bolinha de acento colorida."""
    tw = draw.textlength(text, font=font)
    height = font.size + padding
    x, y = xy
    box = (x, y, x + int(tw) + padding * 3 + 12, y + height)
    draw.rounded_rectangle(
        box, radius=height // 2, fill=(13, 17, 26, 205), outline=accent + (255,), width=2
    )
    cy = y + height // 2
    draw.ellipse((x + padding, cy - 6, x + padding + 12, cy + 6), fill=accent + (255,))
    draw.text((x + padding + 24, cy), text, font=font, fill=text_color + (255,), anchor="lm")


def _stat_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    value: str,
    font: ImageFont.FreeTypeFont,
    value_color: tuple[int, int, int],
) -> None:
    draw.text((x, y), label, font=font, fill=cfg.COLOR_TEXT_MUTED + (235,), anchor="lm")
    draw.text((x + 96, y), value, font=font, fill=value_color + (255,), anchor="lm")


def _bar(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fraction: float,
    color: tuple[int, int, int],
    radius: int = 11,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=radius, fill=(24, 29, 41, 255))
    width = int((x1 - x0) * float(np.clip(fraction, 0.0, 1.0)))
    if width > 2:
        draw.rounded_rectangle((x0, y0, x0 + width, y1), radius=radius, fill=color + (255,))


# ---------------------------------------------------------------------------
# Estado de cada painel
# ---------------------------------------------------------------------------
@dataclass
class Panel:
    env: CartPole3DEnv
    mode: str  # "random" | "ppo"
    label: str
    accent: tuple[int, int, int]
    episode: int = 0
    steps: int = 0
    best: float = 0.0
    state: str = "running"  # "running" | "failed"
    freeze: int = 0
    flash: int = 0

    def reset(self, seed: int) -> None:
        self.env.reset(seed=seed)
        self.steps = 0
        self.state = "running"
        self.freeze = 0

    def advance(self, model: PPO | None) -> None:
        """Avança um passo de física respeitando o congelamento pós-falha."""
        if self.state == "failed":
            self.freeze -= 1
            self.flash = max(0, self.flash - 1)
            if self.freeze <= 0:
                self.episode += 1
                self.reset(seed=cfg.SEED + self.episode * 1000 + 7)
            return

        if self.mode == "random":
            action = int(self.env.action_space.sample())
        else:
            action = int(model.predict(self.env.state, deterministic=True)[0])  # type: ignore[union-attr]

        _, _, terminated, truncated, info = self.env.step(action)
        self.steps = int(info["steps"])

        if terminated or truncated:
            self.best = max(self.best, float(info["cumulative_reward"]))
            self.state = "failed"
            self.freeze = cfg.FAIL_FREEZE_FRAMES
            self.flash = 6


# ---------------------------------------------------------------------------
# Composição dos quadros
# ---------------------------------------------------------------------------
def _draw_header(canvas: Image.Image, fonts: dict[str, ImageFont.FreeTypeFont]) -> None:
    layer = _alpha_layer(canvas.size)
    draw = ImageDraw.Draw(layer)
    draw.rectangle((0, 0, canvas.width, cfg.HEADER_HEIGHT), fill=cfg.COLOR_BG + (255,))

    draw.text(
        (40, cfg.HEADER_HEIGHT // 2),
        "CARTPOLE 3D",
        font=fonts["title"],
        fill=cfg.COLOR_TEXT + (255,),
        anchor="lm",
    )
    title_w = draw.textlength("CARTPOLE 3D", font=fonts["title"])
    draw.text(
        (40 + title_w + 22, cfg.HEADER_HEIGHT // 2 + 4),
        "agente de Reinforcement Learning em física real (MuJoCo)",
        font=fonts["subtitle"],
        fill=cfg.COLOR_TEXT_MUTED + (255,),
        anchor="lm",
    )

    badge = "PPO · Stable-Baselines3 · PyTorch · 50 Hz"
    bw = draw.textlength(badge, font=fonts["badge"])
    bx1 = canvas.width - 40
    bx0 = bx1 - int(bw) - 34
    draw.rounded_rectangle(
        (bx0, 20, bx1, cfg.HEADER_HEIGHT - 20),
        radius=16,
        fill=(19, 24, 36, 255),
        outline=(38, 46, 62, 255),
        width=1,
    )
    draw.text(
        ((bx0 + bx1) // 2, cfg.HEADER_HEIGHT // 2),
        badge,
        font=fonts["badge"],
        fill=cfg.COLOR_ACCENT + (255,),
        anchor="mm",
    )

    draw.line(
        (0, cfg.HEADER_HEIGHT, canvas.width, cfg.HEADER_HEIGHT),
        fill=cfg.COLOR_DIVIDER + (255,),
        width=2,
    )
    canvas.alpha_composite(layer)


def _draw_panel_overlay(
    canvas: Image.Image,
    offset_y: int,
    panel: Panel,
    fonts: dict[str, ImageFont.FreeTypeFont],
) -> None:
    layer = _alpha_layer(canvas.size)
    draw = ImageDraw.Draw(layer)

    # Etiqueta do agente (canto superior esquerdo do painel)
    _pill(draw, (28, offset_y + 22), panel.label, fonts["label"], cfg.COLOR_TEXT, panel.accent)

    # Cartão de telemetria (canto superior direito do painel)
    card_w, card_h = 250, 150
    cx1 = canvas.width - 28
    cx0 = cx1 - card_w
    cy0 = offset_y + 22
    draw.rounded_rectangle(
        (cx0, cy0, cx1, cy0 + card_h),
        radius=16,
        fill=(10, 13, 20, 200),
        outline=(38, 46, 62, 255),
        width=1,
    )

    info = panel.env.info
    theta_deg = abs(float(info["theta"])) * 180.0 / np.pi
    arrow = "→" if int(info["action"]) == 1 else "←"
    rows = [
        ("passos", f"{panel.steps:>3d}"),
        ("retorno", f"{info['cumulative_reward']:>3.0f}"),
        ("|θ| (°)", f"{theta_deg:>4.1f}"),
        ("ação", arrow),
    ]
    ty = cy0 + 26
    for label, value in rows:
        _stat_line(draw, cx0 + 20, ty, label, value, fonts["hud"], panel.accent)
        ty += 32

    # Flash translúcido quando o painel falha
    if panel.flash > 0:
        alpha = int(90 * panel.flash / 6)
        draw.rectangle(
            (0, offset_y, canvas.width, offset_y + cfg.PANEL_SIZE[1]),
            fill=cfg.COLOR_DANGER + (alpha,),
        )

    canvas.alpha_composite(layer)


def _draw_divider(canvas: Image.Image, y: int, fonts: dict[str, ImageFont.FreeTypeFont]) -> None:
    layer = _alpha_layer(canvas.size)
    draw = ImageDraw.Draw(layer)
    draw.rectangle((0, y, canvas.width, y + cfg.DIVIDER_HEIGHT), fill=cfg.COLOR_BG_ALT + (255,))

    text = "REFERÊNCIA"
    tw = draw.textlength(text, font=fonts["badge"])
    draw.text(
        (28, y + cfg.DIVIDER_HEIGHT // 2),
        text,
        font=fonts["badge"],
        fill=cfg.COLOR_TEXT_MUTED + (255,),
        anchor="lm",
    )
    draw.line(
        (
            28 + int(tw) + 18,
            y + cfg.DIVIDER_HEIGHT // 2,
            canvas.width - 28,
            y + cfg.DIVIDER_HEIGHT // 2,
        ),
        fill=cfg.COLOR_DIVIDER + (255,),
        width=1,
    )

    # Selo "VS" central
    cxc = canvas.width // 2
    cyc = y + cfg.DIVIDER_HEIGHT // 2
    draw.ellipse(
        (cxc - 24, cyc - 24, cxc + 24, cyc + 24),
        fill=cfg.COLOR_BG + (255,),
        outline=(48, 58, 78, 255),
        width=2,
    )
    draw.text((cxc, cyc), "VS", font=fonts["badge"], fill=cfg.COLOR_GOLD + (255,), anchor="mm")

    canvas.alpha_composite(layer)


def _draw_footer(
    canvas: Image.Image,
    panels: list[Panel],
    fonts: dict[str, ImageFont.FreeTypeFont],
) -> None:
    layer = _alpha_layer(canvas.size)
    draw = ImageDraw.Draw(layer)
    y0 = canvas.height - cfg.FOOTER_HEIGHT
    draw.rectangle((0, y0, canvas.width, canvas.height), fill=cfg.COLOR_BG + (255,))
    draw.line((0, y0, canvas.width, y0), fill=cfg.COLOR_DIVIDER + (255,), width=2)

    bar_x0, bar_x1 = 232, 828
    row_y = y0 + 22
    for panel in panels:
        fraction = panel.steps / cfg.MAX_STEPS
        draw.text(
            (28, row_y + 14),
            panel.label.split(" (")[0],
            font=fonts["value"],
            fill=panel.accent + (255,),
            anchor="lm",
        )
        _bar(draw, (bar_x0, row_y, bar_x1, row_y + 28), fraction, panel.accent)

        if panel.mode == "random":
            detail = f"tentativas {panel.episode + 1:>2d}  ·  melhor {int(panel.best):>3d}"
        else:
            detail = "sem falhas" if panel.state == "running" else "FALHA"
        draw.text(
            (bar_x1 + 22, row_y + 14),
            detail,
            font=fonts["hud"],
            fill=cfg.COLOR_TEXT_MUTED + (255,),
            anchor="lm",
        )
        row_y += 50

    draw.text(
        (28, canvas.height - 22),
        "Flávio Henrique Barbosa  ·  Machine Learning & Data Science",
        font=fonts["brand"],
        fill=cfg.COLOR_TEXT_MUTED + (255,),
        anchor="lm",
    )
    draw.text(
        (canvas.width - 28, canvas.height - 22),
        f"passo {panels[1].steps:>3d} / {cfg.MAX_STEPS}",
        font=fonts["brand"],
        fill=cfg.COLOR_TEXT_MUTED + (255,),
        anchor="rm",
    )

    canvas.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Pipeline de render
# ---------------------------------------------------------------------------
def _export_gif(mp4_path: Path, gif_path: Path) -> None:
    """Converte o MP4 final em GIF usando uma paleta global adaptativa.

    O encoder padrão do Pillow grava uma paleta local por quadro, o que infla
    o arquivo (a cena é fotoreal e quase todo pixel muda a cada quadro). O
    filtro ``palettegen`` do FFmpeg gera uma única paleta global compartilhada
    por todos os quadros, permitindo que o ``paletteuse`` diferencie quadros
    consecutivos — reduzindo o GIF em ~3x sem perda visual perceptível.
    """
    filters = (
        f"fps={cfg.GIF_FPS},scale={cfg.GIF_SIZE[0]}:-1:flags=lanczos,split[s0][s1];"
        f"[s0]palettegen=stats_mode=diff:max_colors={cfg.GIF_COLORS}[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(mp4_path),
            "-vf",
            filters,
            "-loop",
            "0",
            str(gif_path),
        ],
        check=True,
        capture_output=True,
    )


def render_video(
    model_path: Path = cfg.PPO_MODEL_PATH,
    out_path: Path = cfg.VIDEO_PATH,
    gif_path: Path | None = cfg.GIF_PREVIEW_PATH,
    poster_path: Path | None = None,
    frames: int = cfg.PANEL_FRAMES,
    show_progress: bool = True,
) -> dict[str, object]:
    """Renderiza o vídeo split-screen e retorna metadados dos artefatos."""
    model = PPO.load(str(model_path), device="cpu")
    fonts = load_fonts()

    panel_h, panel_w = cfg.PANEL_SIZE[1], cfg.PANEL_SIZE[0]
    panels = [
        Panel(
            env=CartPole3DEnv(), mode="random", label="AGENTE ALEATÓRIO", accent=cfg.COLOR_DANGER
        ),
        Panel(
            env=CartPole3DEnv(), mode="ppo", label="AGENTE PPO (TREINADO)", accent=cfg.COLOR_ACCENT
        ),
    ]
    for panel in panels:
        panel.env.ensure_renderer(panel_h, panel_w)
        panel.reset(seed=cfg.SEED)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, 0.56]
    cam.distance = 3.15
    cam.elevation = -7.0

    offsets = [cfg.HEADER_HEIGHT, cfg.HEADER_HEIGHT + panel_h + cfg.DIVIDER_HEIGHT]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    poster: Image.Image | None = None
    poster_frame = 0

    writer = imageio.get_writer(
        str(out_path),
        fps=cfg.FPS,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=[
            "-crf",
            "17",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ],
    )

    progress = None
    if show_progress:
        from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

        progress = Progress(
            TextColumn("[bold cyan]render"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
        )
        progress.start()
        task = progress.add_task("render", total=frames)

    try:
        for frame_idx in range(frames):
            for panel in panels:
                panel.advance(model)

            # Órbita sutil e sincronizada (mesma câmera para os dois painéis)
            cam.azimuth = 90.0 + 4.0 * np.sin(2 * np.pi * frame_idx / frames)

            canvas = Image.new("RGBA", cfg.CANVAS_SIZE, cfg.COLOR_BG + (255,))
            for panel, offset_y in zip(panels, offsets, strict=False):
                renderer = panel.env.ensure_renderer(panel_h, panel_w)
                renderer.update_scene(panel.env.data, camera=cam)
                image = Image.fromarray(renderer.render()).convert("RGBA")
                canvas.alpha_composite(image, (0, offset_y))

            _draw_header(canvas, fonts)
            for panel, offset_y in zip(panels, offsets, strict=False):
                _draw_panel_overlay(canvas, offset_y, panel, fonts)
            _draw_divider(canvas, offsets[1] - cfg.DIVIDER_HEIGHT, fonts)
            _draw_footer(canvas, panels, fonts)

            frame_rgb = canvas.convert("RGB")
            writer.append_data(np.asarray(frame_rgb))

            if (
                poster is None
                and frame_idx >= 60
                and panels[0].state == "running"
                and panels[0].steps >= 8
            ):
                poster = frame_rgb.copy()
                poster_frame = frame_idx

            if progress is not None:
                progress.advance(task)
    finally:
        writer.close()
        if progress is not None:
            progress.stop()
        for panel in panels:
            panel.env.close()

    if gif_path is not None:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        _export_gif(out_path, gif_path)

    if poster_path is not None and poster is not None:
        poster_path.parent.mkdir(parents=True, exist_ok=True)
        poster.save(poster_path)

    return {
        "video": str(out_path),
        "gif": str(gif_path) if gif_path else None,
        "poster": str(poster_path) if (poster is not None and poster_path) else None,
        "poster_frame": poster_frame,
        "frames": frames,
        "fps": cfg.FPS,
        "duration_s": frames / cfg.FPS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Renderiza o vídeo split-screen do CartPole 3D.")
    parser.add_argument("--model", type=Path, default=cfg.PPO_MODEL_PATH)
    parser.add_argument("--out", type=Path, default=cfg.VIDEO_PATH)
    parser.add_argument("--frames", type=int, default=cfg.PANEL_FRAMES)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-poster", action="store_true")
    args = parser.parse_args()

    result = render_video(
        model_path=args.model,
        out_path=args.out,
        gif_path=None if args.no_gif else cfg.GIF_PREVIEW_PATH,
        poster_path=None if args.no_poster else cfg.POSTER_PATH,
        frames=args.frames,
    )
    print("\nArtefatos gerados:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
