#!/usr/bin/env python3
"""Render a mobile-portrait Top-Down Nested 3-Tier Rally-Car OODA Infographic (640x1604, 2x supersampled).

Architecture: EVERY tier runs its own complete O -> O -> D -> A loop at its own time horizon:
  - Tier 1 · Planner  (0.1–1 Hz, Strategist): full cams/joints -> Sim Twin -> verified Roadmap
  - Tier 2 · Navigator (1–5 Hz, Co-Driver): live cams vs Roadmap -> turn-by-turn cues
  - Tier 3 · Driver   (20+ Hz, Race Driver): immediate local state (<50 ms) -> steering controls
  - Emerald dashed feedback rail escalates drift/slip/results upward to Navigator & Planner
  - External Safety Guard sits outside all 3 tiers and cannot be bypassed

Zero hardcoded home paths. Zero arm motion.
"""

from __future__ import annotations

import math
import os
import pathlib

from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DOC = PROJECT_DIR / "docs" / "3t-ooda" / "architecture_3t_ooda_infographic.png"
ART_DIR = pathlib.Path(os.environ.get("ZK0_ARTIFACT_DIR", str(PROJECT_DIR / "docs" / "3t-ooda")))
OUT_ART = ART_DIR / "architecture_3t_ooda_infographic.png"

S = 2
FW, FH = 640, 1604
W, H = FW * S, FH * S

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _f(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = FONT_BOLD if bold else FONT_REG
    if pathlib.Path(font_path).is_file():
        return ImageFont.truetype(font_path, size * S)
    return ImageFont.load_default()


def _rr(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    r: int,
    fill: str,
    outline: str | None = None,
    width: int = 2,
) -> None:
    d.rounded_rectangle(
        [v * S for v in box],
        radius=r * S,
        fill=fill,
        outline=outline,
        width=width * S if outline else 0,
    )


def _txt(
    d: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
    anchor: str | None = None,
) -> None:
    if anchor:
        d.text((xy[0] * S, xy[1] * S), text, font=font, fill=fill, anchor=anchor)
    else:
        d.text((xy[0] * S, xy[1] * S), text, font=font, fill=fill)


def _pill(
    d: ImageDraw.ImageDraw,
    x_right: int,
    y_top: int,
    label: str,
    fg: str,
    bg: str,
    size: int = 15,
    pad_x: int = 12,
    pad_y: int = 6,
    outline: str | None = None,
) -> tuple[int, int]:
    font = _f(size, bold=True)
    bb = d.textbbox((0, 0), label, font=font)
    tw = (bb[2] - bb[0]) // S
    pw, ph = tw + pad_x * 2, size + pad_y * 2
    x0 = x_right - pw
    _rr(d, (x0, y_top, x_right, y_top + ph), r=ph // 2, fill=bg, outline=outline, width=2)
    _txt(d, (x0 + pw // 2, y_top + ph // 2), label, font, fg, anchor="mm")
    return x0, y_top + ph


def _pill_center(
    d: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    label: str,
    fg: str,
    bg: str,
    outline: str,
    size: int = 15,
    pad_x: int = 14,
    pad_y: int = 5,
) -> None:
    font = _f(size, bold=True)
    bb = d.textbbox((0, 0), label, font=font)
    tw = (bb[2] - bb[0]) // S
    pw, ph = tw + pad_x * 2, size + pad_y * 2
    x0, y0 = cx - pw // 2, cy - ph // 2
    _rr(d, (x0, y0, x0 + pw, y0 + ph), r=ph // 2, fill=bg, outline=outline, width=2)
    _txt(d, (cx, cy), label, font, fg, anchor="mm")


def _arrow(
    d: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: str,
    width: int = 4,
    head: int = 13,
) -> None:
    x0, y0, x1, y1 = p0[0] * S, p0[1] * S, p1[0] * S, p1[1] * S
    d.line([x0, y0, x1, y1], fill=color, width=width * S)
    ang = math.atan2(y1 - y0, x1 - x0)
    hs = head * S
    d.polygon(
        [
            (x1, y1),
            (x1 - hs * math.cos(ang - 0.50), y1 - hs * math.sin(ang - 0.50)),
            (x1 - hs * math.cos(ang + 0.50), y1 - hs * math.sin(ang + 0.50)),
        ],
        fill=color,
    )


def _dashed_seg(
    d: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: str,
    width: int = 4,
    dash: int = 11,
    gap: int = 7,
) -> None:
    x0, y0, x1, y1 = p0[0] * S, p0[1] * S, p1[0] * S, p1[1] * S
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash * S)
        d.line(
            [x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end],
            fill=color,
            width=width * S,
        )
        pos += (dash + gap) * S


def _draw_tier(
    d: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y0: int,
    accent: str,
    bg: str,
    border: str,
    card_bg: str,
    title: str,
    role: str,
    hz: str,
    badge: tuple[str, str, str],
    rows: list[tuple[str, str, str]],
) -> tuple[int, int]:
    """Draw a complete nested O -> O -> D -> A tier box; returns (y1, mid_y)."""
    row_h = 72
    row_gap = 8
    header_h = 60
    pad_b = 18
    total_h = header_h + len(rows) * row_h + (len(rows) - 1) * row_gap + pad_b
    y1 = y0 + total_h

    _rr(d, (x0, y0, x1, y1), r=20, fill=bg, outline=border, width=2)
    _txt(d, (x0 + 18, y0 + 24), title, _f(21, bold=True), accent, anchor="lm")
    _txt(d, (x0 + 18, y0 + 46), role, _f(15, bold=False), "#CBD5E1", anchor="lm")
    _pill(d, x1 - 16, y0 + 14, hz, accent, "#0B1220", size=14, pad_x=11, pad_y=6)

    ry = y0 + header_h + 2
    cx0, cx1 = x0 + 14, x1 - 14
    for idx, (letter, step_lbl, desc) in enumerate(rows):
        _rr(d, (cx0, ry, cx1, ry + row_h), r=14, fill=card_bg, outline=border, width=2)
        # Letter circle pill
        lx, ly = cx0 + 30, ry + row_h // 2
        _rr(d, (lx - 18, ly - 18, lx + 18, ly + 18), r=18, fill=accent)
        _txt(d, (lx, ly), letter, _f(20, bold=True), "#0B1220", anchor="mm")
        # Step name (top) + concise crisp body (bottom)
        _txt(d, (cx0 + 62, ry + 22), step_lbl, _f(15, bold=True), accent, anchor="lm")
        if idx == len(rows) - 1:
            _pill(d, cx1 - 12, ry + 11, badge[0], badge[1], badge[2], size=12, pad_x=9, pad_y=4)
        _txt(d, (cx0 + 62, ry + 49), desc, _f(20, bold=False), "#F8FAFC", anchor="lm")
        ry += row_h + row_gap

    return y1, (y0 + y1) // 2


def main() -> None:
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), "#0B1220")
    d = ImageDraw.Draw(img)

    TX0, TX1 = 48, 622
    MID_X = (TX0 + TX1) // 2

    # ===== HEADER (y=18..104) =====
    _rr(d, (20, 18, 622, 104), r=20, fill="#111A2C", outline="#283852", width=2)
    _txt(d, (38, 52), "zk0.bot · Nested 3T OODA", _f(27, bold=True), "#F8FAFC", anchor="lm")
    _txt(d, (38, 82), "Every tier runs its own O → O → D → A loop", _f(16, bold=False), "#94A3B8", anchor="lm")
    _pill(d, 606, 36, "SO-101 · 23°C", "#38BDF8", "#172554", size=14, pad_x=11, pad_y=6)

    # ===== TIER 1 · PLANNER (Strategist) =====
    t1_y1, t1_mid = _draw_tier(
        d,
        TX0,
        TX1,
        128,
        accent="#A78BFA",
        bg="#17142E",
        border="#5B46A8",
        card_bg="#211C42",
        title="TIER 1 · PLANNER",
        role="Strategist — builds Sim Twin & Roadmap",
        hz="0.1–1 Hz",
        badge=("TWIN LIVE · LLM BAKE-OFF", "#FCD34D", "#451A03"),
        rows=[
            ("O", "OBSERVE", "Cams, joints, goal & memory"),
            ("O", "ORIENT", "Build & test MuJoCo Sim Twin"),
            ("D", "DECIDE", "Glimmer / Qwen + Arasan (MIT)"),
            ("A", "ACT", "Send Roadmap to Navigator"),
        ],
    )

    # Connector: ROADMAP
    t2_y0 = t1_y1 + 56
    _arrow(d, (MID_X, t1_y1), (MID_X, t2_y0), "#A78BFA", width=4, head=13)
    _pill_center(d, MID_X, (t1_y1 + t2_y0) // 2, "ROADMAP ↓", "#E9D5FF", "#2E1065", "#A78BFA", size=14)

    # ===== TIER 2 · NAVIGATOR (Co-Driver) =====
    t2_y1, t2_mid = _draw_tier(
        d,
        TX0,
        TX1,
        t2_y0,
        accent="#22D3EE",
        bg="#0E202C",
        border="#1E6A85",
        card_bg="#132D3D",
        title="TIER 2 · NAVIGATOR",
        role="Co-Driver — checks reality vs. Roadmap",
        hz="1–5 Hz",
        badge=("LIVE · 0.92 IoU", "#34D399", "#064E3B"),
        rows=[
            ("O", "OBSERVE", "Live cams · Guard · SAM 2.1"),
            ("O", "ORIENT", "Check reality vs. Roadmap"),
            ("D", "DECIDE", "Placo IK + Gate 3b (-2mm, 52%)"),
            ("A", "ACT", "Feed turn-by-turn cues"),
        ],
    )

    # Connector: TURN-BY-TURN CUES
    t3_y0 = t2_y1 + 56
    _arrow(d, (MID_X, t2_y1), (MID_X, t3_y0), "#22D3EE", width=4, head=13)
    _pill_center(d, MID_X, (t2_y1 + t3_y0) // 2, "TURN-BY-TURN CUES ↓", "#CFFAFE", "#083344", "#22D3EE", size=14)

    # ===== TIER 3 · DRIVER (Race Driver) =====
    t3_y1, t3_mid = _draw_tier(
        d,
        TX0,
        TX1,
        t3_y0,
        accent="#FBBF24",
        bg="#211B11",
        border="#8A611C",
        card_bg="#2E2516",
        title="TIER 3 · DRIVER",
        role="Race Driver — immediate local control",
        hz="20+ Hz",
        badge=("LIVE · 13 mA", "#34D399", "#064E3B"),
        rows=[
            ("O", "OBSERVE", "Immediate joints, mA & touch"),
            ("O", "ORIENT", "Fast micro-check (<50 ms)"),
            ("D", "DECIDE", "Smooth steering (≤10°/s)"),
            ("A", "ACT", "Drive STS3215 motors"),
        ],
    )

    # ===== UPWARD FEEDBACK RAIL (left margin x=18) =====
    rx = 18
    _dashed_seg(d, (TX0, t3_mid), (rx, t3_mid), "#34D399", width=4)
    _dashed_seg(d, (rx, t3_mid), (rx, t1_mid), "#34D399", width=4)
    _arrow(d, (rx, t2_mid), (TX0, t2_mid), "#34D399", width=4, head=11)
    _arrow(d, (rx, t1_mid), (TX0, t1_mid), "#34D399", width=4, head=11)

    # Rotated rail label ("FEEDBACK · DRIFT · T1→T2") in left strip? Put crisp top note just below header
    lbl_font = _f(12, bold=True)
    # Render vertical label on small transparent canvas and paste on left rail background pill
    rail_txt = "FEEDBACK  ·  DRIFT  ·  MEMORY  ▲"
    bb = d.textbbox((0, 0), rail_txt, font=lbl_font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    strip = Image.new("RGBA", (tw + 20 * S, th + 10 * S), (11, 18, 32, 235))
    sd = ImageDraw.Draw(strip)
    sd.text(((strip.width) // 2, (strip.height) // 2), rail_txt, font=lbl_font, fill="#34D399", anchor="mm")
    rot = strip.rotate(90, expand=True)
    ry_mid = ((t2_mid + t3_mid) // 2) * S - rot.height // 2
    img.paste(rot, (rx * S - rot.width // 2, ry_mid), rot)

    # ===== EXTERNAL SAFETY GUARD =====
    gy0 = t3_y1 + 26
    gy1 = gy0 + 156
    _rr(d, (20, gy0, 622, gy1), r=20, fill="#0D2822", outline="#10B981", width=3)
    _txt(d, (40, gy0 + 30), "EXTERNAL SAFETY GUARD", _f(21, bold=True), "#34D399", anchor="lm")
    _txt(d, (604, gy0 + 30), "Outside All 3 Tiers", _f(15, bold=True), "#6EE7B7", anchor="rm")

    chips = [
        ("SRAM accel=6", "#10B981", 40, 310, gy0 + 54),
        ("Pan 350/450 mA", "#F59E0B", 328, 602, gy0 + 54),
        ("42°C Cutoff", "#EF4444", 40, 310, gy0 + 104),
        ("Fold-Up Park", "#A78BFA", 328, 602, gy0 + 104),
    ]
    f_ch = _f(19, bold=True)
    for lbl, col, x0, x1, y0 in chips:
        _rr(d, (x0, y0, x1, y0 + 38), r=19, fill="#0B1220", outline=col, width=2)
        _txt(d, ((x0 + x1) // 2, y0 + 19), lbl, f_ch, "#F8FAFC", anchor="mm")

    # Trim canvas cleanly if gy1 differs slightly from FH
    final_h = gy1 + 18
    cropped = img.crop((0, 0, W, final_h * S))
    final = cropped.resize((FW, final_h), Image.Resampling.LANCZOS)
    final.save(str(OUT_DOC), format="PNG", optimize=True)
    if OUT_ART != OUT_DOC:
        final.save(str(OUT_ART), format="PNG", optimize=True)
    print(f"SAVED: {OUT_DOC} ({OUT_DOC.stat().st_size // 1024} KB, {FW}x{final_h})")


if __name__ == "__main__":
    main()
