"""Testes das constantes de configuração e do layout do vídeo."""

from __future__ import annotations

from cartpole3d import config as cfg


def test_seed_is_fixed() -> None:
    assert cfg.SEED == 42


def test_layout_fills_canvas_height() -> None:
    total = cfg.HEADER_HEIGHT + 2 * cfg.PANEL_SIZE[1] + cfg.DIVIDER_HEIGHT + cfg.FOOTER_HEIGHT
    assert total == cfg.CANVAS_SIZE[1]


def test_panel_width_matches_canvas() -> None:
    assert cfg.PANEL_SIZE[0] == cfg.CANVAS_SIZE[0]


def test_physics_thresholds_are_sane() -> None:
    assert cfg.X_THRESHOLD > 0
    assert 0 < cfg.THETA_THRESHOLD < 0.5
    assert cfg.MAX_STEPS > 0
    assert cfg.DT > 0


def test_video_is_real_time() -> None:
    # 1 frame = 1 passo de física
    assert abs(cfg.FPS * cfg.DT - 1.0) < 1e-9
