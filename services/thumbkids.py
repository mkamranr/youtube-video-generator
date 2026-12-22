"""Poster designs for kids channels: "kids_bubbly", "kids_storybook" and "kids_playground".

Bright candy colours, rounded bubble letters (Luckiest Guy, Fredoka - fonts/cover/), and toy-box
decoration drawn as vector shapes: a rainbow, confetti stars and hearts, clouds, a smiling sun, a
star-burst badge, a ribbon banner, a polka-dot frame. The channel logo sits on a big white sticker.

Same contract as services/thumbposters.py: draw(img, copy, brand, logo, orient, rng) over the
picture fitted to the design canvas, every block placed with thumbmodern.place so long copy
shrinks instead of spilling. The picture itself is the letterless GPU render, composed for the
design by the LLM brief in services/thumbdesigns.py.
"""
import math

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from services.thumbcover import _fit
from services.thumbmodern import (WHITE, _heart, brand_text, comp, crop, draw_icon, logo_mark, place,
                                  rotated, text_img, two_lines, vstack, with_shadow)

LUCKY = "LuckiestGuy-Regular.ttf"      # chunky, rounded all-caps display face
ROUND = "Fredoka-Variable.ttf"         # soft rounded face for smaller text (bold weight)

PINK = (255, 72, 160, 255)
YELLOW = (255, 214, 10, 255)
SKY = (60, 190, 255, 255)
LIME = (120, 215, 40, 255)
ORANGE = (255, 140, 30, 255)
PURPLE = (150, 80, 245, 255)
NAVY = (45, 20, 100, 255)
CANDY = (PINK, YELLOW, SKY, LIME, ORANGE, (190, 120, 255, 255))
RAINBOW = ((255, 70, 70, 255), (255, 150, 30, 255), (255, 220, 40, 255), (90, 210, 70, 255),
           (60, 170, 255, 255), (150, 90, 240, 255))

LOGO_KIDS_PORTRAIT = 220
LOGO_KIDS_LANDSCAPE = 200


def _logo_side(img, orient):
    return LOGO_KIDS_PORTRAIT if orient == "portrait" else int(LOGO_KIDS_LANDSCAPE * img.height / 1080)


def _brighten(img, color=1.28):
    return ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(color)).enhance(1.04)


# ---- lettering ------------------------------------------------------------------------------
def bubble_text(text, font, colors=CANDY, outline=NAVY, inner=WHITE, per="word", shadow=True):
    """Bubble letters: a thick dark outline, a white inner outline and a candy fill that changes
    colour per word (per="word") or per letter (per="letter")."""
    if all(tuple(c) == tuple(inner) for c in colors):    # white on white: drop the inner rim
        inner = outline
    so = max(5, int(font.size * .15))
    si = max(3, int(font.size * .075))
    asc, desc = font.getmetrics()
    pad = so * 2 + 10
    layer = Image.new("RGBA", (int(font.getlength(text)) + 2 * pad, asc + desc + 2 * pad))
    d = ImageDraw.Draw(layer)
    d.text((pad, pad), text, font=font, fill=outline, stroke_width=so, stroke_fill=outline)
    d.text((pad, pad), text, font=font, fill=inner, stroke_width=si, stroke_fill=inner)
    units = text.split(" ") if per == "word" else list(text)
    x, k = pad, 0
    for i, u in enumerate(units):
        if u.strip():
            d.text((x, pad), u, font=font, fill=colors[k % len(colors)])
            k += 1
        x += font.getlength(u + (" " if per == "word" and i < len(units) - 1 else ""))
    layer = crop(layer)
    return with_shadow(layer, 8, (0, 10), 150) if shadow else layer


def tilted_letters(text, font, rng, colors=CANDY, outline=NAVY):
    """Each letter its own candy colour, tilted a little either way and bobbing up and down."""
    so = max(5, int(font.size * .15))
    si = max(3, int(font.size * .075))
    asc, desc = font.getmetrics()
    pad = so * 2 + 10
    pieces, x, k = [], 0.0, 0
    for c in text:
        adv = font.getlength(c)
        if c.strip():
            l = Image.new("RGBA", (int(adv) + 2 * pad, asc + desc + 2 * pad))
            d = ImageDraw.Draw(l)
            d.text((pad, pad), c, font=font, fill=outline, stroke_width=so, stroke_fill=outline)
            d.text((pad, pad), c, font=font, fill=WHITE, stroke_width=si, stroke_fill=WHITE)
            d.text((pad, pad), c, font=font, fill=colors[k % len(colors)])
            k += 1
            ang = (7 if k % 2 else -7) + rng.uniform(-3, 3)
            l = l.rotate(ang, resample=Image.BICUBIC, expand=True)
            pieces.append((l, x + adv / 2, rng.uniform(-.05, .05) * font.size))
        x += adv + so * .7
    if not pieces:
        return None
    pad_x = max(p[0].width for p in pieces)
    h = max(p[0].height for p in pieces) + int(font.size * .12)
    out = Image.new("RGBA", (int(x) + 2 * pad_x, h))
    for l, cx, dy in pieces:
        comp(out, l, pad_x + cx - l.width / 2, (h - l.height) / 2 + dy)
    return with_shadow(crop(out), 8, (0, 10), 150)


def _title_block(text, maxw, max_size, rng, letters=False):
    lines = two_lines(text.upper(), 10)
    f = min((_fit(ln, LUCKY, maxw, max_size, 50) for ln in lines), key=lambda f: f.size)
    if letters:
        imgs = [tilted_letters(ln, f, rng) for ln in lines]
    else:
        imgs = [bubble_text(ln, f, colors=CANDY[i * 2:] + CANDY[:i * 2]) for i, ln in enumerate(lines)]
    return vstack(imgs, align="center", gap=-int(f.size * .12))


# ---- decoration -----------------------------------------------------------------------------
def _star(d, cx, cy, r, fill, outline=WHITE, width=4):
    pts = [(cx + (r if i % 2 == 0 else r * .45) * math.cos(-math.pi / 2 + math.pi * i / 5),
            cy + (r if i % 2 == 0 else r * .45) * math.sin(-math.pi / 2 + math.pi * i / 5)) for i in range(10)]
    d.polygon(pts, fill=fill, outline=outline, width=width)


def confetti(img, rng, regions, n=14):
    """Stars, hearts and dots in candy colours scattered over the given (x0, y0, x1, y1) boxes."""
    layer = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(layer)
    for k in range(n):
        x0, y0, x1, y1 = regions[k % len(regions)]
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        r = rng.uniform(16, 34)
        col = CANDY[rng.randrange(len(CANDY))]
        kind = k % 3
        if kind == 0:
            _star(d, cx, cy, r, col)
        elif kind == 1:
            _heart(d, cx, cy, r * .8, col, WHITE, 4)
        else:
            d.ellipse((cx - r * .45, cy - r * .45, cx + r * .45, cy + r * .45), fill=col, outline=WHITE, width=3)
    img.alpha_composite(with_shadow(layer, 4, (0, 4), 110).crop((16, 16, 16 + img.width, 16 + img.height)))


def rainbow(img, cx, cy, r_out, band):
    layer = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(layer)
    for i, c in enumerate(RAINBOW):
        rr = r_out - i * band
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), 180, 360, fill=c, width=band + 2)
    for ex in (cx - r_out + band * 3, cx + r_out - band * 3):   # a cloud on each foot
        cloud(d, ex, cy - band, band * 2.4)
    img.alpha_composite(layer)


def cloud(d, cx, cy, s, fill=WHITE):
    for dx, dy, rr in ((-.9, .15, .55), (-.35, -.25, .7), (.35, -.15, .65), (.9, .2, .5), (0, .25, .6)):
        d.ellipse((cx + dx * s - rr * s, cy + dy * s - rr * s, cx + dx * s + rr * s, cy + dy * s + rr * s), fill=fill)


def starburst(badge: dict, r=150, fill=YELLOW, outline=ORANGE, text_fill=PINK, angle=-10) -> Image.Image:
    """A spiky "Sing Along!" burst: icon on top, 1-2 lines of bubble text under it."""
    size = int(2 * r + 40)
    c = size / 2
    blk = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(blk)
    n = 18
    pts = [(c + (r if i % 2 == 0 else r * .8) * math.cos(math.pi * i / n),
            c + (r if i % 2 == 0 else r * .8) * math.sin(math.pi * i / n)) for i in range(2 * n)]
    d.polygon(pts, fill=fill, outline=outline, width=max(6, r // 18))
    draw_icon(d, badge["icon"], c, c - r * .38, r * .5)
    lines = two_lines(badge["text"].upper(), 9)
    f = min((_fit(ln, LUCKY, r * 1.3, int(r * .36), 16) for ln in lines), key=lambda f: f.size)
    txt = vstack([bubble_text(ln, f, colors=(text_fill,), outline=NAVY, shadow=False) for ln in lines], gap=-4)
    place(blk, txt, (c - r * .72, c - r * .08, c + r * .72, c + r * .62), align="center", valign="middle")
    return with_shadow(rotated(blk, angle), 10, (4, 8), 160)


def candy_pill(text, maxw, fill=PINK, max_size=110) -> Image.Image:
    """White bubble words on a fat candy pill with a white rim."""
    s = text.upper()
    f = _fit(s, LUCKY, maxw - 110, max_size, 40)
    t = bubble_text(s, f, colors=(WHITE,), outline=NAVY, inner=NAVY, shadow=False)
    w, h = t.width + 110, t.height + 56
    blk = Image.new("RGBA", (w, h))
    ImageDraw.Draw(blk).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill, outline=WHITE, width=10)
    comp(blk, t, (w - t.width) / 2, (h - t.height) / 2)
    return with_shadow(rotated(blk, -2), 10, (0, 10), 160)


def ribbon(title_img, fill=PINK, dark=(200, 30, 110, 255), fold=(140, 15, 80, 255)) -> Image.Image:
    """A banner ribbon with notched tails behind its ends, the title on it."""
    padx, pady = 70, 26
    bw, bh = title_img.width + 2 * padx, title_img.height + 2 * pady
    tail = int(bh * .7)
    dy = int(bh * .3)
    w, h = bw + 2 * tail, bh + dy
    blk = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(blk)
    d.polygon([(0, dy), (tail + 30, dy), (tail + 30, h), (0, h), (tail * .45, dy + bh / 2)], fill=dark)
    d.polygon([(w, dy), (w - tail - 30, dy), (w - tail - 30, h), (w, h), (w - tail * .45, dy + bh / 2)], fill=dark)
    d.polygon([(tail, bh), (tail + 30, bh), (tail + 30, h)], fill=fold)
    d.polygon([(w - tail, bh), (w - tail - 30, bh), (w - tail - 30, h)], fill=fold)
    d.rounded_rectangle((tail, 0, tail + bw, bh), radius=18, fill=fill, outline=WHITE, width=6)
    comp(blk, title_img, tail + padx, pady)
    return with_shadow(blk, 10, (0, 10), 150)


def _round_sticker(badge: dict, r=125, fill=YELLOW, text_fill=PINK, angle=8) -> Image.Image:
    size = 2 * r + 20
    c = size / 2
    blk = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(blk)
    d.ellipse((10, 10, size - 10, size - 10), fill=fill, outline=WHITE, width=10)
    draw_icon(d, badge["icon"], c, c - r * .4, r * .48)
    lines = two_lines(badge["text"].upper(), 9)
    f = min((_fit(ln, LUCKY, r * 1.4, int(r * .32), 14) for ln in lines), key=lambda f: f.size)
    txt = vstack([bubble_text(ln, f, colors=(text_fill,), outline=NAVY, shadow=False) for ln in lines], gap=-4)
    place(blk, txt, (c - r * .75, c - r * .05, c + r * .75, c + r * .65), align="center", valign="middle")
    return with_shadow(rotated(blk, angle), 10, (4, 8), 160)


def _kid_header(img, brand, logo, orient, color, x=40, y=40, right=None, text_fill=WHITE, stroke=4):
    side = _logo_side(img, orient)
    r = logo_mark(img, logo, x, y, side, "sticker", color=color)
    tx = r[0] + 24 if r else x
    if brand:
        right = right if right is not None else img.width - 40
        brand_text(img, brand, tx, (y + r[1]) / 2 if r else y + 40, right - tx, size=56, font=ROUND,
                   fill=text_fill, stroke=stroke, stroke_fill=NAVY)
    return (r[1] + 24) if r else y + 100


# ---- kids_bubbly: candy colours, rainbow, bubble letters, confetti ---------------------------
def draw_bubbly(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = _brighten(img)
    side = _logo_side(img, orient)
    if portrait:
        rainbow(img, W / 2, 800, 640, 34)
        confetti(img, rng, [(W * .45, 40, W - 40, 250), (30, H * .64, 200, H * .8), (W - 200, H * .5, W - 30, H * .62)])
        title_box = (50, 270, W - 50, 760)
        pill_box = (70, H - 330, W - 70, H - 60)
        burst_at = (W - 190, H - 560)
    else:
        rainbow(img, W * .3, H * .86, H * .66, 26)
        confetti(img, rng, [(W * .3, 20, W * .62, side + 40), (W * .45, H * .7, W * .6, H - 40)])
        title_box = (50, side + 80, W * .58, H * .66)
        pill_box = (50, H * .68, W * .56, H - 30)
        burst_at = (W - 200, 210)
    if copy.get("title"):
        place(img, _title_block(copy["title"], title_box[2] - title_box[0], 210 if portrait else 180, rng),
              title_box, align="center" if portrait else "left", valign="middle")
    if copy.get("strip"):
        place(img, candy_pill(copy["strip"], pill_box[2] - pill_box[0]), pill_box,
              align="center" if portrait else "left", valign="middle")
    if copy.get("badge"):
        b = starburst(copy["badge"], r=150 if portrait else 160)
        comp(img, b, burst_at[0] - b.width / 2, burst_at[1] - b.height / 2)
    _kid_header(img, brand, logo, orient, PINK)
    return img


# ---- kids_storybook: a picture-book page with sky, sun, clouds and a ribbon ------------------
def _sky(size):
    w, h = size
    col = Image.new("RGB", (1, h))
    col.putdata([(int(105 + 110 * y / h), int(198 + 44 * y / h), 255) for y in range(h)])
    return col.resize((w, h)).convert("RGBA")


def _window(picture, box, radius=60, border=18):
    """The picture cropped into a rounded window with a white frame and a soft shadow."""
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = x1 - x0, y1 - y0
    pic = ImageOps.fit(picture, (w, h), Image.LANCZOS)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    framed = Image.new("RGBA", (w + 2 * border, h + 2 * border))
    ImageDraw.Draw(framed).rounded_rectangle((0, 0, w + 2 * border - 1, h + 2 * border - 1),
                                             radius=radius + border, fill=WHITE)
    framed.paste(pic, (border, border), mask)
    return with_shadow(framed, 16, (0, 14), 150), border


def _scallops(img, y, r, fill=WHITE):
    """A row of cloud bumps along y with solid white under it."""
    layer = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(layer)
    x, k = -r * .5, 0
    while x < img.width + r:
        rr = r * (1 if k % 2 == 0 else .78)
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=fill)
        x += r * 1.35
        k += 1
    d.rectangle((0, y, img.width, img.height), fill=fill)
    img.alpha_composite(layer)


def draw_storybook(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    picture = _brighten(img, 1.18)
    page = _sky((W, H))
    side = _logo_side(page, orient)
    puffs = Image.new("RGBA", (W, H))
    pd = ImageDraw.Draw(puffs)
    if portrait:
        for cx, cy, s in ((W * .62, 150, 70), (W * .2, 420, 55), (W * .85, 470, 50)):
            cloud(pd, cx, cy, s, (255, 255, 255, 200))
        win_box = (64, 600, W - 64, 1470)
        ribbon_box = (30, side + 70, W - 30, 590)
        card_box = (90, 1530, W - 90, 1740)
        sun = (W - 150, 150, 230)
        sticker_at = (W - 130, 640)
        scallop_y, scallop_r = H - 95, 80
    else:
        for cx, cy, s in ((W * .3, 90, 60), (W * .08, H * .55, 50)):
            cloud(pd, cx, cy, s, (255, 255, 255, 200))
        win_box = (W * .43, H * .09, W - 56, H * .84)
        ribbon_box = (24, side + 60, W * .41, H * .58)
        card_box = (50, H * .6, W * .4, H * .8)
        sun = (W * .43, H * .1, 190)
        sticker_at = (W - 140, H * .82)
        scallop_y, scallop_r = H - 50, 60
    page.alpha_composite(puffs)
    win, border = _window(picture, win_box)
    m = 16 * 3 + 14
    comp(page, win, win_box[0] - border - m, win_box[1] - border - m)
    sn = Image.new("RGBA", (sun[2] + 40, sun[2] + 40))
    draw_icon(ImageDraw.Draw(sn), "sun", sn.width / 2, sn.height / 2, sun[2])
    comp(page, with_shadow(sn, 6, (0, 5), 110), sun[0] - sn.width / 2 - 23, sun[1] - sn.height / 2 - 23)
    _scallops(page, scallop_y, scallop_r)

    if copy.get("title"):
        bw = ribbon_box[2] - ribbon_box[0] - 260
        lines = two_lines(copy["title"].upper(), 12)
        f = min((_fit(ln, LUCKY, bw, 140 if portrait else 120, 44) for ln in lines), key=lambda f: f.size)
        t = vstack([bubble_text(ln, f, colors=(WHITE,), outline=(140, 15, 80, 255), shadow=False) for ln in lines],
                   gap=-int(f.size * .1))
        place(page, ribbon(t), ribbon_box, align="center", valign="middle" if not portrait else "bottom")
    if copy.get("strip"):
        maxw = card_box[2] - card_box[0]
        f = _fit(copy["strip"], ROUND, maxw - 100, 96, 34)
        t = text_img(copy["strip"], f, NAVY, shadow=False)
        w, h = t.width + 90, t.height + 50
        card = Image.new("RGBA", (w, h))
        ImageDraw.Draw(card).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(255, 248, 225, 255),
                                               outline=YELLOW, width=8)
        comp(card, t, 45, 25)
        place(page, with_shadow(card, 10, (0, 8), 130), card_box, align="center" if portrait else "left",
              valign="middle")
    if copy.get("badge"):
        s = _round_sticker(copy["badge"], r=125 if portrait else 115)
        comp(page, s, sticker_at[0] - s.width / 2, sticker_at[1] - s.height / 2)
    _kid_header(page, brand, logo, orient, SKY, right=(W - 300) if portrait else int(W * .36),
                text_fill=NAVY, stroke=0)
    return page


# ---- kids_playground: polka-dot frame, wavy band, letters in every colour --------------------
def _frame(img, t, color=PURPLE, dot=WHITE):
    W, H = img.size
    mask = Image.new("L", (W, H), 255)
    ImageDraw.Draw(mask).rounded_rectangle((t, t, W - t, H - t), radius=int(t * 1.8), fill=0)
    layer = Image.new("RGBA", (W, H), color)
    layer.putalpha(mask)
    d = ImageDraw.Draw(layer)
    r = max(4, t // 5)
    step = t * 1.15
    for x in [step / 2 + k * step for k in range(int(W / step))]:
        for y in (t / 2, H - t / 2):
            d.ellipse((x - r, y - r, x + r, y + r), fill=dot)
    for y in [step / 2 + k * step for k in range(1, int(H / step) - 1)]:
        for x in (t / 2, W - t / 2):
            d.ellipse((x - r, y - r, x + r, y + r), fill=dot)
    img.alpha_composite(layer)


def _wave(img, base, amp, period, color):
    W, H = img.size
    pts = [(x, base + amp * math.sin(2 * math.pi * x / period)) for x in range(0, W + 20, 20)]
    layer = Image.new("RGBA", (W, H))
    ImageDraw.Draw(layer).polygon(pts + [(W, H), (0, H)], fill=color)
    img.alpha_composite(layer)


def draw_playground(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = _brighten(img, 1.3)
    t = 34 if portrait else int(30 * H / 1080)
    side = _logo_side(img, orient)
    base = H - 280 if portrait else H * .76
    _wave(img, base - 28, 18, 260, PINK)
    _wave(img, base, 22, 300, YELLOW)
    if portrait:
        title_box = (60, side + 100, W - 60, 760)
        strip_box = (70, base + 40, W - 70, H - t - 30)
        burst_at = (W - 200, H - 600)
    else:
        title_box = (50, side + 80, W * .58, base - 50)
        strip_box = (70, base + 30, W * .62, H - t - 16)
        burst_at = (W - 210, 220)
    if copy.get("title"):
        got = place(img, _title_block(copy["title"], title_box[2] - title_box[0], 200 if portrait else 170, rng,
                                      letters=True),
                    title_box, align="center" if portrait else "left", valign="middle")
        if got:
            sl = Image.new("RGBA", (120, 120))
            d = ImageDraw.Draw(sl)
            _star(d, 60, 60, 44, YELLOW, WHITE, 5)
            for sx, sy in ((got[0] - 30, got[1] - 20), (got[2] - 70, got[3] - 50)):
                comp(img, with_shadow(sl, 4, (0, 4), 120), sx - 60, sy - 60)
    if copy.get("strip"):
        s = copy["strip"].upper()
        f = _fit(s, LUCKY, strip_box[2] - strip_box[0], 120 if portrait else 100, 40)
        place(img, bubble_text(s, f, colors=(PINK, PURPLE, SKY)), strip_box,
              align="center" if portrait else "left", valign="middle")
    if copy.get("badge"):
        b = starburst(copy["badge"], r=150 if portrait else 160, fill=LIME, outline=(40, 150, 30, 255),
                      text_fill=WHITE, angle=8)
        comp(img, b, burst_at[0] - b.width / 2, burst_at[1] - b.height / 2)
    _frame(img, t)
    _kid_header(img, brand, logo, orient, PINK, x=t + 22, y=t + 22)
    return img

