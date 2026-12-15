#!/usr/bin/env python3
import math
import os
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/home/vasanth/projects/personalbrand/video-style/theme/fonts"
HERO_PATH = "/home/vasanth/projects/weight-space-lfm/artifacts/brain_surgery_cartoon_raw.jpg"
OUT_PATH = "/home/vasanth/projects/weight-space-lfm/artifacts/brain_surgery_linkedin_square.png"

S = 2
W, H = 1200 * S, 1200 * S

BG = (244, 242, 236)
WHITE = (255, 255, 255)
SOFT = (247, 245, 239)
INK = (24, 25, 22)
INK2 = (66, 68, 63)
SLATE = (112, 114, 108)
RULE = (218, 214, 204)
BAR_BG = (234, 231, 222)
BASE_BAR = (165, 166, 158)
DARK_BAR = (78, 80, 75)
LIME = (182, 238, 58)
NEON_CYAN = (72, 236, 224)
GEMINI_BLUE = (92, 148, 255)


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
        ct, st = math.cos(t), math.sin(t)
        x = cx + r * (abs(ct) ** 2.6) * (1 if ct >= 0 else -1)
        y = cy + r * (abs(st) ** 2.6) * (1 if st >= 0 else -1)
        pts.append((x, y))
    draw.polygon(pts, fill=fill)


def draw_neon_bolt(draw, cx, cy, r, fill):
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
    steps = 40
    for i in range(steps + 1):
        u = i / steps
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
    draw.ellipse((cx - 0.28 * r, cy + 0.05 * r, cx - 0.08 * r, cy + 0.35 * r), fill=WHITE)


def main():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_mono_xs = load_font("JetBrainsMono.ttf", 12, 700)
    f_mono_sm = load_font("JetBrainsMono.ttf", 14, 700)
    f_mono_md = load_font("JetBrainsMono.ttf", 18, 700)
    f_mono_lg = load_font("JetBrainsMono.ttf", 38, 700)
    f_mono_xl = load_font("JetBrainsMono.ttf", 46, 800)
    f_sans_sm = load_font("Inter.ttf", 15, 500)
    f_sans_md = load_font("Inter.ttf", 17, 600)
    f_sans_sb = load_font("Inter.ttf", 18, 700)
    f_serif_h1 = load_font("Newsreader.ttf", 41, 700)
    f_serif_it = load_font("Newsreader-Italic.ttf", 41, 700)

    pad = 44 * S
    inner_full = W - 2 * pad

    # === TOP BAR ===
    pill_txt = "ZERO-GRADIENT WEIGHT SURGERY"
    pb = draw.textbbox((0, 0), pill_txt, font=f_mono_xs)
    pill_w = (pb[2] - pb[0]) + 32 * S
    rounded_rect(draw, (pad, 30 * S, pad + pill_w, 60 * S), 15, fill=INK)
    draw.text((pad + 16 * S, 38 * S), pill_txt, font=f_mono_xs, fill=LIME)

    meta_txt = "GEMINI NEON  →  LIQUID AI LFM2.5  ·  0 GRADIENTS  ·  $0 CLOUD"
    mb = draw.textbbox((0, 0), meta_txt, font=f_mono_xs)
    draw.text((W - pad - (mb[2] - mb[0]), 38 * S), meta_txt, font=f_mono_xs, fill=SLATE)

    draw.line([(pad, 76 * S), (W - pad, 76 * S)], fill=RULE, width=1 * S)

    # === HEADLINE ===
    y0 = 96 * S
    p0_pre = "Neon performs "
    p0_hi = "brain surgery"
    p0_post = " on an open 8.5B model."
    w0_pre = draw.textbbox((0, 0), p0_pre, font=f_serif_h1)[2]
    w0_hi = draw.textbbox((0, 0), p0_hi, font=f_serif_it)[2]
    draw.text((pad, y0), p0_pre, font=f_serif_h1, fill=INK)
    draw.rounded_rectangle(
        (pad + w0_pre - 4 * S, y0 + 24 * S, pad + w0_pre + w0_hi + 8 * S, y0 + 44 * S),
        radius=6 * S,
        fill=LIME,
    )
    draw.text((pad + w0_pre, y0), p0_hi, font=f_serif_it, fill=INK)
    draw.text((pad + w0_pre + w0_hi + 4 * S, y0), p0_post, font=f_serif_h1, fill=INK)

    sub = "Shifted 0.0046% of Liquid AI LFM2.5's weights (389,924 / 8.47B) across 3 matrices. Zero training. Zero backprop."
    draw.text((pad, y0 + 56 * S), sub, font=f_sans_md, fill=INK2)

    # === CARTOON ILLUSTRATION CARD ===
    hero_top = 192 * S
    hero_h = 468 * S
    rounded_rect(draw, (pad, hero_top, pad + inner_full, hero_top + hero_h), 22, fill=(247, 243, 236), outline=RULE, width=2)

    hero = Image.open(HERO_PATH).convert("RGB")
    hw, hh = hero.size
    crop_box = (int(hw * 0.14), int(hh * 0.02), int(hw * 0.87), int(hh * 0.99))
    hero_c = hero.crop(crop_box)
    bg_sample = hero_c.getpixel((10, 10))
    iw = inner_full - 16 * S
    ih = hero_h - 16 * S
    canvas_in = Image.new("RGB", (iw, ih), bg_sample)
    avail_h = ih - 86 * S
    sc = min(iw / hero_c.width, avail_h / hero_c.height)
    nw, nh = int(round(hero_c.width * sc)), int(round(hero_c.height * sc))
    hero_r = hero_c.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas_in.paste(hero_r, ((iw - nw) // 2, ih - nh))

    mask = Image.new("L", (iw, ih), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, iw, ih), radius=16 * S, fill=255)
    img.paste(canvas_in, (pad + 8 * S, hero_top + 8 * S), mask)

    # Badges floating cleanly in top margin of cartoon card
    bx1 = pad + 34 * S
    by1 = hero_top + 18 * S
    bw1 = 330 * S
    bh1 = 62 * S
    rounded_rect(draw, (bx1, by1, bx1 + bw1, by1 + bh1), 15, fill=INK, outline=LIME, width=2)
    draw_gemini_sparkle(draw, bx1 + 30 * S, by1 + 31 * S, 15 * S, GEMINI_BLUE)
    draw_gemini_sparkle(draw, bx1 + 30 * S, by1 + 31 * S, 8 * S, NEON_CYAN)
    draw_neon_bolt(draw, bx1 + 58 * S, by1 + 31 * S, 13 * S, LIME)
    draw.text((bx1 + 82 * S, by1 + 10 * S), "GEMINI · NEON", font=f_sans_sb, fill=WHITE)
    draw.text((bx1 + 82 * S, by1 + 36 * S), "ARCHITECT AGENT", font=f_mono_xs, fill=LIME)

    bw2 = 340 * S
    bh2 = 62 * S
    bx2 = pad + inner_full - 34 * S - bw2
    by2 = hero_top + 18 * S
    rounded_rect(draw, (bx2, by2, bx2 + bw2, by2 + bh2), 15, fill=WHITE, outline=INK, width=2)
    draw_liquid_droplet(draw, bx2 + 30 * S, by2 + 32 * S, 15 * S, INK)
    draw.text((bx2 + 54 * S, by2 + 10 * S), "LFM 2.5 (8B-A1B)", font=f_sans_sb, fill=INK)
    draw.text((bx2 + 54 * S, by2 + 36 * S), "OPEN-SOURCE RECEIVER", font=f_mono_xs, fill=SLATE)

    # Arrow between badges
    ay = by1 + bh1 // 2
    ax1 = bx1 + bw1 + 24 * S
    ax2 = bx2 - 24 * S
    draw.line([(ax1, ay), (ax2 - 10 * S, ay)], fill=INK, width=3 * S)
    draw.polygon([(ax2, ay), (ax2 - 14 * S, ay - 8 * S), (ax2 - 14 * S, ay + 8 * S)], fill=INK)
    mid_lbl = "0.0046% EDITED"
    mlb = draw.textbbox((0, 0), mid_lbl, font=f_mono_xs)
    draw.text(((ax1 + ax2 - (mlb[2] - mlb[0])) // 2, ay - 22 * S), mid_lbl, font=f_mono_xs, fill=SLATE)

    # Bottom caption pill on cartoon
    cap = "3 matrices shifted · 2,299 tensors untouched"
    cb = draw.textbbox((0, 0), cap, font=f_mono_xs)
    cw = cb[2] - cb[0] + 26 * S
    rounded_rect(draw, (pad + 22 * S, hero_top + hero_h - 44 * S, pad + 22 * S + cw, hero_top + hero_h - 18 * S), 10, fill=INK)
    draw.text((pad + 35 * S, hero_top + hero_h - 38 * S), cap, font=f_mono_xs, fill=LIME)

    # === BOTTOM 2-COLUMN DATA CARDS ===
    cards_top = hero_top + hero_h + 22 * S
    cards_h = 462 * S
    gap = 22 * S
    col_w = (inner_full - gap) // 2

    # --- LEFT CARD: BEFORE -> AFTER SURGERY ---
    lx = pad
    rounded_rect(draw, (lx, cards_top, lx + col_w, cards_top + cards_h), 22, fill=WHITE, outline=RULE, width=2)
    lcx = lx + 26 * S
    lcw = col_w - 52 * S

    draw.text((lcx, cards_top + 22 * S), "SURGERY IMPACT · HELD-OUT (n = 120)", font=f_mono_xs, fill=SLATE)
    sy = cards_top + 48 * S
    draw.text((lcx, sy + 7 * S), "61.7%", font=f_mono_lg, fill=SLATE)
    w_o = draw.textbbox((0, 0), "61.7%", font=f_mono_lg)[2]
    draw.text((lcx + w_o + 10 * S, sy + 9 * S), "→", font=f_mono_lg, fill=SLATE)
    w_a = draw.textbbox((0, 0), "→", font=f_mono_lg)[2]
    nx = lcx + w_o + w_a + 20 * S
    draw.text((nx, sy), "67.5%", font=f_mono_xl, fill=INK)
    w_n = draw.textbbox((0, 0), "67.5%", font=f_mono_xl)[2]
    dx = nx + w_n + 12 * S
    rounded_rect(draw, (dx, sy + 10 * S, dx + 102 * S, sy + 44 * S), 9, fill=LIME)
    draw.text((dx + 12 * S, sy + 17 * S), "+5.83pp", font=f_mono_md, fill=INK)
    draw.text((lcx, sy + 58 * S), "Zero task regressions across all 4 benchmarks", font=f_sans_sm, fill=INK2)
    draw.line([(lcx, sy + 88 * S), (lcx + lcw, sy + 88 * S)], fill=RULE, width=1 * S)

    gains = [
        ("IFEval (Fast 0.0085%)", 56.7, 76.7, "+20.0pp", "-61% timeouts · 97.5% closed · 1.9× faster"),
        ("GSM8K (0.0046% r2a)", 86.7, 93.3, "+6.7pp", "Errors cut in half (28/30 solved)"),
        ("IFEval (0.0046% r2a)", 56.7, 70.0, "+13.3pp", "Tool-Use +3.3pp · MATH-500 held 46.7% (50% w/ WiSE-FT)"),
    ]
    ty = sy + 104 * S
    for label, v0, v1, delta, note in gains:
        draw.text((lcx, ty), label, font=f_sans_md, fill=INK)
        bw_d = 84 * S
        rounded_rect(draw, (lcx + lcw - bw_d, ty - 2 * S, lcx + lcw, ty + 23 * S), 7, fill=LIME)
        db = draw.textbbox((0, 0), delta, font=f_mono_xs)
        draw.text((lcx + lcw - bw_d + (bw_d - (db[2] - db[0])) // 2, ty + 4 * S), delta, font=f_mono_xs, fill=INK)

        val_s = f"{v0:.1f}%→{v1:.1f}%"
        vb = draw.textbbox((0, 0), val_s, font=f_mono_sm)
        draw.text((lcx + lcw - bw_d - 10 * S - (vb[2] - vb[0]), ty + 2 * S), val_s, font=f_mono_sm, fill=INK2)

        by = ty + 28 * S
        bh = 14 * S
        rounded_rect(draw, (lcx, by, lcx + lcw, by + bh), 6, fill=BAR_BG)
        w0 = int(lcw * (v0 / 100.0))
        w1 = int(lcw * (v1 / 100.0))
        rounded_rect(draw, (lcx, by, lcx + w0, by + bh), 6, fill=BASE_BAR)
        rounded_rect(draw, (lcx + max(0, w0 - 5 * S), by, lcx + w1, by + bh), 6, fill=LIME)
        draw.line([(lcx + w0, by), (lcx + w0, by + bh)], fill=WHITE, width=2 * S)
        draw.text((lcx, by + 18 * S), note, font=f_mono_xs, fill=SLATE)
        ty += 76 * S

    # Random control strip
    rc_y = cards_top + cards_h - 68 * S
    rounded_rect(draw, (lcx, rc_y, lcx + lcw, rc_y + 46 * S), 11, fill=SOFT, outline=RULE, width=1)
    draw.text((lcx + 14 * S, rc_y + 14 * S), "Random control (same 3 layers): 60.8% (-0.8pp)", font=f_mono_sm, fill=INK)

    # --- RIGHT CARD: 7 ZERO-GRADIENT TRICKS TESTED (14 ROUNDS) ---
    rx = lx + col_w + gap
    rounded_rect(draw, (rx, cards_top, rx + col_w, cards_top + cards_h), 22, fill=WHITE, outline=RULE, width=2)
    rcx = rx + 26 * S
    rcw = col_w - 52 * S

    draw.text((rcx, cards_top + 22 * S), "7 ZERO-GRADIENT TRICKS · DEV BENCH (n = 84)", font=f_mono_xs, fill=SLATE)
    draw.text((rcx, sy), "0.0046%", font=f_mono_xl, fill=INK)
    w_m = draw.textbbox((0, 0), "0.0046%", font=f_mono_xl)[2]
    px = rcx + w_m + 14 * S
    badge_txt = "BEAT 6 GLOBAL EDITS"
    bb = draw.textbbox((0, 0), badge_txt, font=f_mono_xs)
    bw_r = (bb[2] - bb[0]) + 22 * S
    rounded_rect(draw, (px, sy + 12 * S, px + bw_r, sy + 44 * S), 9, fill=INK)
    draw.text((px + 11 * S, sy + 20 * S), badge_txt, font=f_mono_xs, fill=LIME)
    draw.text((rcx, sy + 58 * S), "Precision 3-layer surgery beat every global trick", font=f_sans_sm, fill=INK2)
    draw.line([(rcx, sy + 88 * S), (rcx + rcw, sy + 88 * S)], fill=RULE, width=1 * S)

    comp = [
        ("Fast Redirect (0.0085% r6b)", 75.0, True, "96.4% closed · -61% timeouts"),
        ("Surgical Clean (0.0046% r2a)", 72.6, True, "67.5% held-out · 0 regressions"),
        ("Base / Router & Norm Scaling", 69.1, "base", ""),
        ("RYS Layer Dup (24→28 layers)", 66.7, False, ""),
        ("LASER SVD MoE Denoising", 63.1, False, ""),
    ]
    cy = sy + 98 * S
    for label, val, kind, tag in comp:
        is_hi = (kind is True)
        draw.text((rcx, cy), label, font=f_sans_md if is_hi else f_sans_sm, fill=INK if is_hi else INK2)
        vs = f"{val:.1f}%"
        vb = draw.textbbox((0, 0), vs, font=f_mono_sm)
        draw.text((rcx + rcw - (vb[2] - vb[0]), cy + 1 * S), vs, font=f_mono_sm, fill=INK if is_hi else SLATE)

        by = cy + 23 * S
        bh = 16 * S
        rounded_rect(draw, (rcx, by, rcx + rcw, by + bh), 6, fill=BAR_BG)
        bw_v = max(14 * S, int(rcw * (val / 82.0)))
        col = LIME if is_hi else (DARK_BAR if kind == "base" else BASE_BAR)
        rounded_rect(draw, (rcx, by, rcx + bw_v, by + bh), 6, fill=col)
        if is_hi and tag:
            draw.text((rcx + 10 * S, by + 1 * S), tag, font=f_mono_xs, fill=INK)
        cy += 48 * S

    # Bottom strip on right card
    rounded_rect(draw, (rcx, rc_y, rcx + rcw, rc_y + 46 * S), 11, fill=SOFT, outline=RULE, width=1)
    draw.text((rcx + 14 * S, rc_y + 14 * S), "ExPO (65.5% dev) & WiSE-FT (62.5% test) also trailed.", font=f_mono_xs, fill=INK2)

    # === FOOTER ===
    fy = 1154 * S
    draw.text((pad, fy), "vas.sh/research/weight-space-surgery", font=f_mono_sm, fill=INK)
    rf = "HF: vasanth009/LFM2.5-8B-A1B-weight-surgery  ·  GH: vasanthsreeram/weight-space-lfm"
    fb = draw.textbbox((0, 0), rf, font=f_mono_xs)
    draw.text((W - pad - (fb[2] - fb[0]), fy + 2 * S), rf, font=f_mono_xs, fill=SLATE)

    final = img.resize((1200, 1200), Image.Resampling.LANCZOS)
    final.save(OUT_PATH, optimize=True)
    print(f"Saved {OUT_PATH} ({final.size})")


if __name__ == "__main__":
    main()
