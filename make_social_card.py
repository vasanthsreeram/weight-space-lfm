#!/usr/bin/env python3
import os
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/home/vasanth/projects/personalbrand/video-style/theme/fonts"
HERO_PATH = "/home/vasanth/projects/weight-space-lfm/artifacts/brain_surgery_hero.jpg"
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
LIME_DARK = (92, 134, 12)
LIME_SOFT = (236, 248, 200)
RED_SOFT = (180, 68, 52)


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


def main():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_mono_xs = load_font("JetBrainsMono.ttf", 14, 600)
    f_mono_sm = load_font("JetBrainsMono.ttf", 16, 600)
    f_mono_md = load_font("JetBrainsMono.ttf", 20, 700)
    f_mono_lg = load_font("JetBrainsMono.ttf", 48, 700)
    f_mono_xl = load_font("JetBrainsMono.ttf", 58, 800)
    f_sans_sm = load_font("Inter.ttf", 17, 500)
    f_sans_md = load_font("Inter.ttf", 20, 600)
    f_sans_sb = load_font("Inter.ttf", 22, 700)
    f_serif_h1 = load_font("Newsreader.ttf", 46, 700)
    f_serif_it = load_font("Newsreader-Italic.ttf", 46, 700)

    pad = 48 * S

    # Top bar
    pill_txt = "ZERO-GRADIENT WEIGHT SURGERY"
    pb = draw.textbbox((0, 0), pill_txt, font=f_mono_xs)
    pill_w = (pb[2] - pb[0]) + 36 * S
    pill_box = (pad, 34 * S, pad + pill_w, 68 * S)
    rounded_rect(draw, pill_box, 17, fill=INK)
    draw.text((pad + 18 * S, 43 * S), pill_txt, font=f_mono_xs, fill=LIME)

    meta_txt = "GEMINI × LIQUID AI LFM2.5-8B-A1B  ·  0 GRADIENTS  ·  $0 CLOUD"
    mb = draw.textbbox((0, 0), meta_txt, font=f_mono_xs)
    draw.text((W - pad - (mb[2] - mb[0]), 43 * S), meta_txt, font=f_mono_xs, fill=SLATE)

    draw.line([(pad, 84 * S), (W - pad, 84 * S)], fill=RULE, width=1 * S)

    # Left column: Headline + Brain Surgery Hero
    left_x = pad
    left_w = 790 * S

    y0 = 104 * S
    p0_pre = "AI "
    p0_hi = "brain surgery"
    p0_post = " on an 8.5B model"
    w0_pre = draw.textbbox((0, 0), p0_pre, font=f_serif_h1)[2]
    w0_hi = draw.textbbox((0, 0), p0_hi, font=f_serif_it)[2]
    draw.text((left_x, y0), p0_pre, font=f_serif_h1, fill=INK)
    draw.rounded_rectangle(
        (left_x + w0_pre - 4 * S, y0 + 28 * S, left_x + w0_pre + w0_hi + 8 * S, y0 + 50 * S),
        radius=6 * S,
        fill=LIME,
    )
    draw.text((left_x + w0_pre, y0), p0_hi, font=f_serif_it, fill=INK)
    draw.text((left_x + w0_pre + w0_hi + 4 * S, y0), p0_post, font=f_serif_h1, fill=INK)

    y1 = y0 + 54 * S
    draw.text((left_x, y1), "0.0046% weights shifted. Zero training.", font=f_serif_h1, fill=INK)

    sub = "389,924 of 8.47B weights edited across 3 matrices. No fine-tuning, no RL, no backprop."
    draw.text((left_x, y1 + 60 * S), sub, font=f_sans_sm, fill=INK2)

    # Hero illustration framed cleanly
    hero_top = 266 * S
    hero_h = 548 * S
    hero_box = (left_x, hero_top, left_x + left_w, hero_top + hero_h)
    rounded_rect(draw, hero_box, 20, fill=WHITE, outline=RULE, width=2)

    hero = Image.open(HERO_PATH).convert("RGB")
    hw, hh = hero.size
    # Crop tight around the surgeon and glowing cutaway brain
    crop_box = (int(hw * 0.06), int(hh * 0.03), int(hw * 0.94), int(hh * 0.97))
    hero_c = hero.crop(crop_box)
    inner_w = left_w - 16 * S
    inner_h = hero_h - 16 * S
    scale = max(inner_w / hero_c.width, inner_h / hero_c.height)
    nw, nh = int(round(hero_c.width * scale)), int(round(hero_c.height * scale))
    hero_r = hero_c.resize((nw, nh), Image.Resampling.LANCZOS)
    cx = (nw - inner_w) // 2
    cy = (nh - inner_h) // 2
    hero_r = hero_r.crop((cx, cy, cx + inner_w, cy + inner_h))

    mask = Image.new("L", (inner_w, inner_h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, inner_w, inner_h), radius=14 * S, fill=255)
    img.paste(hero_r, (left_x + 8 * S, hero_top + 8 * S), mask)

    # Small clean caption pill bottom-left inside hero
    cap_txt = "3 matrices touched · 2,299 tensors untouched"
    cb = draw.textbbox((0, 0), cap_txt, font=f_mono_xs)
    cw = cb[2] - cb[0] + 24 * S
    rounded_rect(draw, (left_x + 22 * S, hero_top + hero_h - 46 * S, left_x + 22 * S + cw, hero_top + hero_h - 18 * S), 10, fill=(24, 25, 22))
    draw.text((left_x + 34 * S, hero_top + hero_h - 40 * S), cap_txt, font=f_mono_xs, fill=LIME)

    # Right column: Performance Proof Card
    rx = left_x + left_w + 32 * S
    rw = W - pad - rx
    ry = 104 * S
    rh = hero_top + hero_h - ry
    rounded_rect(draw, (rx, ry, rx + rw, ry + rh), 22, fill=WHITE, outline=RULE, width=2)

    cx0 = rx + 30 * S
    cw0 = rw - 60 * S

    draw.text((cx0, ry + 26 * S), "STRICTLY HELD-OUT BENCHMARK (n = 120)", font=f_mono_xs, fill=SLATE)
    draw.text((cx0, ry + 48 * S), "Greedy decoding · 1,024 tok · unfinished </think> = 0", font=f_sans_sm, fill=SLATE)

    # Big before -> after hero stat
    sy = ry + 92 * S
    draw.text((cx0, sy + 10 * S), "61.7%", font=f_mono_lg, fill=SLATE)
    b_old = draw.textbbox((0, 0), "61.7%", font=f_mono_lg)
    ax = cx0 + (b_old[2] - b_old[0]) + 16 * S
    draw.text((ax, sy + 14 * S), "→", font=f_mono_lg, fill=SLATE)
    b_arr = draw.textbbox((0, 0), "→", font=f_mono_lg)
    nx = ax + (b_arr[2] - b_arr[0]) + 14 * S
    draw.text((nx, sy), "67.5%", font=f_mono_xl, fill=INK)
    b_new = draw.textbbox((0, 0), "67.5%", font=f_mono_xl)

    # Delta lime badge
    dx = nx + (b_new[2] - b_new[0]) + 16 * S
    rounded_rect(draw, (dx, sy + 14 * S, dx + 114 * S, sy + 52 * S), 10, fill=LIME)
    draw.text((dx + 14 * S, sy + 22 * S), "+5.83pp", font=f_mono_md, fill=INK)

    draw.text((cx0, sy + 72 * S), "Zero task regressions · 3.2×–5.8× vs LFM3-1.7B", font=f_sans_sm, fill=INK2)

    draw.line([(cx0, sy + 108 * S), (cx0 + cw0, sy + 108 * S)], fill=RULE, width=1 * S)

    # Per-task bars
    tasks = [
        ("GSM8K (Math Word)", 86.7, 93.3, "+6.7pp", "28 / 30"),
        ("IFEval (Constraints)", 56.7, 70.0, "+13.3pp", "76.7% (+20pp) on fast redirect"),
        ("Tool-Use (JSON)", 56.7, 60.0, "+3.3pp", "18 / 30"),
        ("MATH-500 (Olympiad)", 46.7, 46.7, "0.0pp", "50.0% w/ WiSE-FT combo"),
    ]

    ty = sy + 124 * S
    for label, v0, v1, delta, note in tasks:
        draw.text((cx0, ty), label, font=f_sans_md, fill=INK)
        val_str = f"{v0:.1f}% → {v1:.1f}%"
        vb = draw.textbbox((0, 0), val_str, font=f_mono_sm)
        badge_w = 88 * S
        val_x = cx0 + cw0 - badge_w - 10 * S - (vb[2] - vb[0])
        draw.text((val_x, ty + 2 * S), val_str, font=f_mono_sm, fill=INK2)

        is_gain = v1 > v0
        bfill = LIME if is_gain else BAR_BG
        rounded_rect(draw, (cx0 + cw0 - badge_w, ty - 2 * S, cx0 + cw0, ty + 26 * S), 8, fill=bfill)
        db = draw.textbbox((0, 0), delta, font=f_mono_xs)
        draw.text((cx0 + cw0 - badge_w + (badge_w - (db[2] - db[0])) // 2, ty + 4 * S), delta, font=f_mono_xs, fill=INK)

        # Horizontal bar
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
        ty += 80 * S

    # Bottom Proof & Control box
    ctrl_y = ty + 10 * S
    ctrl_h = (ry + rh) - ctrl_y - 24 * S
    rounded_rect(draw, (cx0, ctrl_y, cx0 + cw0, ctrl_y + ctrl_h), 14, fill=SOFT, outline=RULE, width=1)

    draw.text((cx0 + 18 * S, ctrl_y + 16 * S), "CAUSAL PROOF & PARETO HIGHLIGHTS", font=f_mono_xs, fill=SLATE)
    draw.text((cx0 + 18 * S, ctrl_y + 44 * S), "• Random control (same 3 layers): 60.8% (-0.8pp vs base)", font=f_sans_sm, fill=INK)
    draw.text((cx0 + 18 * S, ctrl_y + 72 * S), "• Fast redirect (0.0085%): 76.7% IFEval, 97.5% closed, -25% tok", font=f_sans_sm, fill=INK)
    draw.text((cx0 + 18 * S, ctrl_y + 100 * S), "• Beat 6 global tricks (ExPO, WiSE-FT, RYS, LASER SVD, norms)", font=f_sans_sm, fill=INK2)

    # Footer
    fy = 842 * S
    draw.text((pad, fy), "vas.sh/research/weight-space-surgery", font=f_mono_sm, fill=INK)
    right_f = "HF: vasanth009/LFM2.5-8B-A1B-weight-surgery  ·  GH: vasanthsreeram/weight-space-lfm"
    fb = draw.textbbox((0, 0), right_f, font=f_mono_xs)
    draw.text((W - pad - (fb[2] - fb[0]), fy + 2 * S), right_f, font=f_mono_xs, fill=SLATE)

    final = img.resize((1600, 900), Image.Resampling.LANCZOS)
    final.save(OUT_PATH, optimize=True)
    print(f"Saved {OUT_PATH} ({final.size})")


if __name__ == "__main__":
    main()
