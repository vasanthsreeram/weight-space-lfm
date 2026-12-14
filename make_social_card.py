#!/usr/bin/env python3
import math
import os
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/home/vasanth/projects/personalbrand/video-style/theme/fonts"
HERO_PATH = "/home/vasanth/projects/weight-space-lfm/artifacts/brain_surgery_cartoon_raw.jpg"
OUT_PATH = "/home/vasanth/projects/weight-space-lfm/artifacts/brain_surgery_social_card.png"

S = 2
W, H = 1600 * S, 900 * S

BG = (244, 242, 236)
WHITE = (255, 255, 255)
SOFT = (247, 245, 239)
INK = (24, 25, 22)
INK2 = (66, 68, 63)
SLATE = (112, 114, 108)
RULE = (218, 214, 204)
BAR_BG = (234, 231, 222)
BASE_BAR = (165, 166, 158)
LIME = (182, 238, 58)
NEON_CYAN = (72, 236, 224)
GEMINI_BLUE = (92, 148, 255)
GEMINI_PURP = (164, 120, 255)
LIQUID_BLUE = (46, 126, 232)


def load_font(name, size, weight=None):
    path = os.path.join(FONT_DIR, name)
    f = ImageFont.truetype(path, size * S)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def rounded_rect(draw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius * S, fill=fill, outline=outline, width=width * S)


def draw_gemini_sparkle(draw, cx, cy, r, fill):
    pts = []
    n = 48
    for i in range(n):
        t = 2 * math.pi * i / n
        # Astroid-like smooth 4-point Gemini star
        ct, st = math.cos(t), math.sin(t)
        x = cx + r * (abs(ct) ** 2.6) * (1 if ct >= 0 else -1)
        y = cy + r * (abs(st) ** 2.6) * (1 if st >= 0 else -1)
        pts.append((x, y))
    draw.polygon(pts, fill=fill)


def draw_neon_bolt(draw, cx, cy, r, fill):
    # Clean stylized neon N-bolt / geometric spark mark
    pts = [
        (cx + 0.15 * r, cy - r),
        (cx - 0.65 * r, cy + 0.1 * r),
        (cx - 0.05 * r, cy + 0.1 * r),
        (cx - 0.25 * r, cy + r),
        (cx + 0.65 * r, cy - 0.12 * r),
        (cx + 0.05 * r, cy - 0.12 * r),
    ]
    draw.polygon(pts, fill=fill)


def draw_liquid_droplet(draw, cx, cy, r, fill):
    pts = []
    # Smooth geometric upward teardrop (Liquid AI style)
    steps = 40
    for i in range(steps + 1):
        u = i / steps
        ang = math.pi * u  # 0 (top) to pi (bottom)
        # Right half
        if u < 0.45:
            t = u / 0.45
            x = cx + r * 0.72 * (t ** 1.35)
            y = cy - r + 1.15 * r * t
        else:
            t = (u - 0.45) / 0.55
            a = t * (math.pi / 2)
            x = cx + r * 0.72 * math.cos(a)
            y = cy + 0.15 * r + 0.72 * r * math.sin(a)
        pts.append((x, y))
    for i in range(steps, -1, -1):
        x, y = pts[i]
        pts.append((2 * cx - x, y))
    draw.polygon(pts, fill=fill)
    # Crisp inner highlight dot
    draw.ellipse((cx - 0.28 * r, cy + 0.05 * r, cx - 0.08 * r, cy + 0.35 * r), fill=WHITE)


def main():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_mono_xs = load_font("JetBrainsMono.ttf", 13, 700)
    f_mono_sm = load_font("JetBrainsMono.ttf", 15, 700)
    f_mono_md = load_font("JetBrainsMono.ttf", 19, 700)
    f_mono_lg = load_font("JetBrainsMono.ttf", 46, 700)
    f_mono_xl = load_font("JetBrainsMono.ttf", 56, 800)
    f_sans_xs = load_font("Inter.ttf", 14, 600)
    f_sans_sm = load_font("Inter.ttf", 16, 500)
    f_sans_md = load_font("Inter.ttf", 19, 600)
    f_sans_sb = load_font("Inter.ttf", 18, 700)
    f_serif_h1 = load_font("Newsreader.ttf", 44, 700)
    f_serif_it = load_font("Newsreader-Italic.ttf", 44, 700)

    pad = 46 * S

    # Top bar
    pill_txt = "ZERO-GRADIENT WEIGHT SURGERY"
    pb = draw.textbbox((0, 0), pill_txt, font=f_mono_xs)
    pill_w = (pb[2] - pb[0]) + 34 * S
    rounded_rect(draw, (pad, 32 * S, pad + pill_w, 64 * S), 16, fill=INK)
    draw.text((pad + 17 * S, 41 * S), pill_txt, font=f_mono_xs, fill=LIME)

    meta_txt = "GEMINI NEON  →  LIQUID AI LFM2.5-8B-A1B  ·  0 TRAINING  ·  $0 CLOUD"
    mb = draw.textbbox((0, 0), meta_txt, font=f_mono_xs)
    draw.text((W - pad - (mb[2] - mb[0]), 41 * S), meta_txt, font=f_mono_xs, fill=SLATE)

    draw.line([(pad, 80 * S), (W - pad, 80 * S)], fill=RULE, width=1 * S)

    # Left column: Headline + Cartoon Hero with Gemini/Neon & LFM Badges
    left_x = pad
    left_w = 794 * S

    y0 = 98 * S
    p0_pre = "AI "
    p0_hi = "brain surgery"
    p0_post = " on an open 8.5B model"
    w0_pre = draw.textbbox((0, 0), p0_pre, font=f_serif_h1)[2]
    w0_hi = draw.textbbox((0, 0), p0_hi, font=f_serif_it)[2]
    draw.text((left_x, y0), p0_pre, font=f_serif_h1, fill=INK)
    draw.rounded_rectangle(
        (left_x + w0_pre - 4 * S, y0 + 27 * S, left_x + w0_pre + w0_hi + 8 * S, y0 + 48 * S),
        radius=6 * S,
        fill=LIME,
    )
    draw.text((left_x + w0_pre, y0), p0_hi, font=f_serif_it, fill=INK)
    draw.text((left_x + w0_pre + w0_hi + 4 * S, y0), p0_post, font=f_serif_h1, fill=INK)

    y1 = y0 + 52 * S
    draw.text((left_x, y1), "0.0046% weights shifted. Zero training.", font=f_serif_h1, fill=INK)

    sub = "Architect: Gemini Neon  ·  Receiving Model: Liquid AI LFM2.5-8B-A1B (open weights)"
    draw.text((left_x, y1 + 56 * S), sub, font=f_sans_sm, fill=INK2)

    # Cartoon card
    hero_top = 256 * S
    hero_h = 562 * S
    rounded_rect(draw, (left_x, hero_top, left_x + left_w, hero_top + hero_h), 22, fill=(247, 243, 236), outline=RULE, width=2)

    hero = Image.open(HERO_PATH).convert("RGB")
    hw, hh = hero.size
    # Keep generous top space for clean role/logo badges, trim outer margins slightly
    crop_box = (int(hw * 0.14), int(hh * 0.00), int(hw * 0.87), int(hh * 0.99))
    hero_c = hero.crop(crop_box)
    inner_w = left_w - 16 * S
    inner_h = hero_h - 16 * S
    bg_sample = hero_c.getpixel((10, 10))
    canvas_inner = Image.new("RGB", (inner_w, inner_h), bg_sample)
    avail_h = inner_h - 94 * S
    scale = min(inner_w / hero_c.width, avail_h / hero_c.height)
    nw, nh = int(round(hero_c.width * scale)), int(round(hero_c.height * scale))
    hero_r = hero_c.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (inner_w - nw) // 2
    oy = inner_h - nh
    canvas_inner.paste(hero_r, (ox, oy))

    mask = Image.new("L", (inner_w, inner_h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, inner_w, inner_h), radius=16 * S, fill=255)
    img.paste(canvas_inner, (left_x + 8 * S, hero_top + 8 * S), mask)

    # === ARCHITECT BADGE (TOP-LEFT OVER SURGEON): GEMINI SPARKLE + NEON LOGO ===
    bx1 = left_x + 28 * S
    by1 = hero_top + 18 * S
    bw1 = 304 * S
    bh1 = 64 * S
    rounded_rect(draw, (bx1, by1, bx1 + bw1, by1 + bh1), 15, fill=INK, outline=LIME, width=2)
    draw_gemini_sparkle(draw, bx1 + 28 * S, by1 + 32 * S, 15 * S, GEMINI_BLUE)
    draw_gemini_sparkle(draw, bx1 + 28 * S, by1 + 32 * S, 8 * S, NEON_CYAN)
    draw_neon_bolt(draw, bx1 + 56 * S, by1 + 32 * S, 13 * S, LIME)
    draw.text((bx1 + 78 * S, by1 + 10 * S), "GEMINI · NEON", font=f_sans_sb, fill=WHITE)
    draw.text((bx1 + 78 * S, by1 + 36 * S), "ARCHITECT AGENT", font=f_mono_xs, fill=LIME)

    # === RECEIVING MODEL BADGE (TOP-RIGHT OVER LFM ROBOT): LIQUID AI DROPLET + LFM ===
    bw2 = 310 * S
    bh2 = 64 * S
    bx2 = left_x + left_w - 28 * S - bw2
    by2 = hero_top + 18 * S
    rounded_rect(draw, (bx2, by2, bx2 + bw2, by2 + bh2), 15, fill=WHITE, outline=INK, width=2)
    draw_liquid_droplet(draw, bx2 + 30 * S, by2 + 33 * S, 15 * S, INK)
    draw.text((bx2 + 54 * S, by2 + 10 * S), "LFM 2.5 (8B-A1B)", font=f_sans_sb, fill=INK)
    draw.text((bx2 + 54 * S, by2 + 36 * S), "OPEN-SOURCE RECEIVER", font=f_mono_xs, fill=SLATE)

    # Crisp arrow between Architect -> Receiver badges
    arr_y = by1 + bh1 // 2
    draw.line([(bx1 + bw1 + 12 * S, arr_y), (bx2 - 14 * S, arr_y)], fill=INK, width=3 * S)
    draw.polygon([
        (bx2 - 10 * S, arr_y),
        (bx2 - 22 * S, arr_y - 7 * S),
        (bx2 - 22 * S, arr_y + 7 * S),
    ], fill=INK)

    # Bottom pill inside hero
    cap_txt = "389,924 weights nudged (0.0046%) · 2,299 tensors untouched"
    cb = draw.textbbox((0, 0), cap_txt, font=f_mono_xs)
    cw = cb[2] - cb[0] + 28 * S
    rounded_rect(draw, (left_x + 24 * S, hero_top + hero_h - 46 * S, left_x + 24 * S + cw, hero_top + hero_h - 18 * S), 10, fill=INK)
    draw.text((left_x + 38 * S, hero_top + hero_h - 39 * S), cap_txt, font=f_mono_xs, fill=LIME)

    # === RIGHT COLUMN: PERFORMANCE PROOF CARD ===
    rx = left_x + left_w + 30 * S
    rw = W - pad - rx
    ry = 98 * S
    rh = hero_top + hero_h - ry
    rounded_rect(draw, (rx, ry, rx + rw, ry + rh), 22, fill=WHITE, outline=RULE, width=2)

    cx0 = rx + 28 * S
    cw0 = rw - 56 * S

    draw.text((cx0, ry + 24 * S), "STRICTLY HELD-OUT BENCHMARK (n = 120)", font=f_mono_xs, fill=SLATE)
    draw.text((cx0, ry + 45 * S), "Greedy 1,024 tok · unfinished </think> = 0", font=f_sans_sm, fill=SLATE)

    # Big Hero Stat
    sy = ry + 86 * S
    draw.text((cx0, sy + 10 * S), "61.7%", font=f_mono_lg, fill=SLATE)
    b_old = draw.textbbox((0, 0), "61.7%", font=f_mono_lg)
    ax = cx0 + (b_old[2] - b_old[0]) + 14 * S
    draw.text((ax, sy + 12 * S), "→", font=f_mono_lg, fill=SLATE)
    b_arr = draw.textbbox((0, 0), "→", font=f_mono_lg)
    nx = ax + (b_arr[2] - b_arr[0]) + 12 * S
    draw.text((nx, sy), "67.5%", font=f_mono_xl, fill=INK)
    b_new = draw.textbbox((0, 0), "67.5%", font=f_mono_xl)

    dx = nx + (b_new[2] - b_new[0]) + 14 * S
    rounded_rect(draw, (dx, sy + 13 * S, dx + 114 * S, sy + 50 * S), 10, fill=LIME)
    draw.text((dx + 14 * S, sy + 21 * S), "+5.83pp", font=f_mono_md, fill=INK)

    draw.text((cx0, sy + 70 * S), "Zero task regressions · 3.2×–5.8× vs LFM3-1.7B", font=f_sans_sm, fill=INK2)
    draw.line([(cx0, sy + 104 * S), (cx0 + cw0, sy + 104 * S)], fill=RULE, width=1 * S)

    tasks = [
        ("IFEval (Fast Redirect)", 56.7, 76.7, "+20.0pp", "97.5% closed · 1.9× faster · -25.5% tokens"),
        ("GSM8K (Champion r2a)", 86.7, 93.3, "+6.7pp", "28 / 30 solved · 0.0046% weights"),
        ("IFEval (Champion r2a)", 56.7, 70.0, "+13.3pp", "Zero regressions across all 4 tasks"),
        ("Tool-Use (Champion r2a)", 56.7, 60.0, "+3.3pp", "MATH-500 held 46.7% (50% w/ WiSE-FT)"),
    ]

    ty = sy + 122 * S
    for label, v0, v1, delta, note in tasks:
        draw.text((cx0, ty), label, font=f_sans_md, fill=INK)
        val_str = f"{v0:.1f}% → {v1:.1f}%"
        vb = draw.textbbox((0, 0), val_str, font=f_mono_sm)
        badge_w = 90 * S
        val_x = cx0 + cw0 - badge_w - 10 * S - (vb[2] - vb[0])
        draw.text((val_x, ty + 2 * S), val_str, font=f_mono_sm, fill=INK2)

        rounded_rect(draw, (cx0 + cw0 - badge_w, ty - 2 * S, cx0 + cw0, ty + 25 * S), 8, fill=LIME)
        db = draw.textbbox((0, 0), delta, font=f_mono_xs)
        draw.text((cx0 + cw0 - badge_w + (badge_w - (db[2] - db[0])) // 2, ty + 4 * S), delta, font=f_mono_xs, fill=INK)

        by = ty + 32 * S
        bh = 15 * S
        rounded_rect(draw, (cx0, by, cx0 + cw0, by + bh), 6, fill=BAR_BG)
        w0 = int(cw0 * (v0 / 100.0))
        w1 = int(cw0 * (v1 / 100.0))
        rounded_rect(draw, (cx0, by, cx0 + w0, by + bh), 6, fill=BASE_BAR)
        if w1 > w0:
            rounded_rect(draw, (cx0 + max(0, w0 - 6 * S), by, cx0 + w1, by + bh), 6, fill=LIME)
            draw.line([(cx0 + w0, by), (cx0 + w0, by + bh)], fill=WHITE, width=2 * S)

        draw.text((cx0, by + 20 * S), note, font=f_mono_xs, fill=SLATE)
        ty += 81 * S

    # Control & Rigor Strip
    ctrl_y = ty + 10 * S
    ctrl_h = (ry + rh) - ctrl_y - 22 * S
    rounded_rect(draw, (cx0, ctrl_y, cx0 + cw0, ctrl_y + ctrl_h), 14, fill=SOFT, outline=RULE, width=1)
    draw.text((cx0 + 18 * S, ctrl_y + 16 * S), "CAUSAL PROOF & 14-ROUND BENCHMARK", font=f_mono_xs, fill=SLATE)
    draw.text((cx0 + 18 * S, ctrl_y + 44 * S), "• Random edit (same 3 layers, matched norm): 60.8% (-0.8pp)", font=f_sans_sm, fill=INK)
    draw.text((cx0 + 18 * S, ctrl_y + 72 * S), "• Truncations cut -61% (30% → 11.7%) on fast redirect", font=f_sans_sm, fill=INK)
    draw.text((cx0 + 18 * S, ctrl_y + 100 * S), "• Beat 6 global tricks (ExPO, WiSE-FT, RYS, LASER SVD, norms)", font=f_sans_sm, fill=INK2)

    # Footer
    fy = 844 * S
    draw.text((pad, fy), "vas.sh/research/weight-space-surgery", font=f_mono_sm, fill=INK)
    right_f = "HF: vasanth009/LFM2.5-8B-A1B-weight-surgery  ·  GH: vasanthsreeram/weight-space-lfm"
    fb = draw.textbbox((0, 0), right_f, font=f_mono_xs)
    draw.text((W - pad - (fb[2] - fb[0]), fy + 2 * S), right_f, font=f_mono_xs, fill=SLATE)

    final = img.resize((1600, 900), Image.Resampling.LANCZOS)
    final.save(OUT_PATH, optimize=True)
    print(f"Saved {OUT_PATH} ({final.size})")


if __name__ == "__main__":
    main()
