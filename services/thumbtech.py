"""Clean poster designs for tech channels: "tech_clean", "tech_split", "tech_glass", "tech_spotlight".

The original "tech" poster (thumbmodern) packs a headline stack, a badge, four cards and a banner
into one frame - informative, but crowded at phone size. These four say ONE thing each: at most a
small kicker, a big title and an accent line, in white plus one accent colour, with the picture
doing the rest. Same contract as the other design modules: draw(img, copy, brand, logo, orient,
rng) over the picture fitted to the design canvas; every text block is placed with
thumbmodern.place, so long copy shrinks instead of spilling.
"""
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from services.thumbcover import BLACK_FONT, BOLD_FONT, XBOLD_FONT, _fit
from services.thumbmodern import (LOGO_LANDSCAPE, LOGO_PORTRAIT, WHITE, _hramp, _vramp, brand_text, comp,
                                  draw_icon, hstack, logo_mark, place, text_img, two_lines, vstack,
                                  with_shadow)

CYAN = (0, 210, 255, 255)
VIOLET = (150, 90, 255, 255)
ELECTRIC = (40, 120, 255, 255)
NAVY = (4, 12, 32)


def _side(img, orient):
    return LOGO_PORTRAIT if orient == "portrait" else int(LOGO_LANDSCAPE * img.height / 1080)


def _ramp(img, fn, axis="y", rgb=NAVY):
    return Image.alpha_composite(img, (_vramp if axis == "y" else _hramp)(fn, rgb=rgb, size=img.size))


def _header(img, brand, logo, orient, color=CYAN, x=56, y=44, right=None):
    """Logo in a glowing ring + the channel name. Returns the y under it."""
    side = _side(img, orient)
    r = logo_mark(img, logo, x, y, side, "ring", color)
    tx = r[0] + 30 if r else x
    if brand:
        brand_text(img, brand.upper(), tx, y + side / 2 if r else y + 40,
                   (right or img.width - 60) - tx, size=50)
    return (y + side + 30) if r else y + 100


def gradient_text(text, font, c1=CYAN, c2=VIOLET, shadow=True, tracking=0):
    """`text` filled with a left-to-right gradient from c1 to c2."""
    mask = text_img(text, font, WHITE, shadow=False, tracking=tracking).getchannel("A")
    w, h = mask.size
    row = Image.new("RGBA", (w, 1))
    row.putdata([tuple(int(c1[k] + (c2[k] - c1[k]) * x / max(1, w - 1)) for k in range(3)) + (255,)
                 for x in range(w)])
    out = row.resize((w, h))
    out.putalpha(mask)
    return with_shadow(out, 10, (0, 6), 170) if shadow else out


def neon_text(text, font, fill=WHITE, glow=CYAN, radius=18):
    """White text with a soft coloured glow around it."""
    t = text_img(text, font, fill, shadow=False)
    m = radius * 3
    out = Image.new("RGBA", (t.width + 2 * m, t.height + 2 * m))
    g = Image.new("RGBA", t.size, glow)
    g.putalpha(t.getchannel("A"))
    halo = Image.new("RGBA", out.size)
    halo.paste(g, (m, m))
    halo = halo.filter(ImageFilter.GaussianBlur(radius))
    out.alpha_composite(halo)
    out.alpha_composite(halo)
    out.alpha_composite(t, (m, m))
    return out


def kicker(text, color=CYAN, size=40, maxw=900):
    """A small, letter-spaced uppercase label with a short accent bar before it."""
    s = text.upper()
    f = _fit(s, BOLD_FONT, maxw - 80, size, 18)
    t = text_img(s, f, color, tracking=int(f.size * .16), shadow=(5, (1, 3), 160))
    bar = Image.new("RGBA", (56, max(6, f.size // 6)), color)
    return hstack([bar, t], gap=18)


def chip(badge, fill=(255, 255, 255, 38), border=(255, 255, 255, 110), color=WHITE):
    """A slim translucent pill: icon + 1-4 words."""
    s = badge["text"].upper()
    f = _fit(s, XBOLD_FONT, 640, 36, 18)
    t = text_img(s, f, color, tracking=3, shadow=False)
    ic = Image.new("RGBA", (64, 64))
    draw_icon(ImageDraw.Draw(ic), badge["icon"], 32, 32, 48)
    inner = hstack([ic, t], gap=12)
    w, h = inner.width + 56, inner.height + 26
    blk = Image.new("RGBA", (w, h))
    ImageDraw.Draw(blk).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill, outline=border, width=3)
    comp(blk, inner, 28, (h - inner.height) / 2)
    return with_shadow(blk, 8, (0, 5), 130)


def _title(text, maxw, max_size, align, fill=WHITE, chars=12):
    lines = two_lines(text, chars)
    f = min((_fit(ln, BLACK_FONT, maxw, max_size, 48) for ln in lines), key=lambda f: f.size)
    return vstack([text_img(ln, f, fill, shadow=(14, (0, 8), 210)) for ln in lines], align=align,
                  gap=-int(f.size * .14))


def _accent(text, maxw, max_size):
    return gradient_text(text, _fit(text, BLACK_FONT, maxw, max_size, 40))


# ---- tech_clean: the picture, one big title, one accent line ---------------------------------
def draw_clean(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = ImageEnhance.Contrast(img).enhance(1.08)
    if portrait:
        img = _ramp(img, lambda y: max(0.0, 1 - y / (H * .16)) * 150
                    + max(0.0, (y - H * .5) / (H * .5)) ** 1.4 * 250)
        top = _header(img, brand, logo, orient)
        box, align, maxw = (60, max(top, H * .6), W - 60, H - 90), "center", W - 120
    else:
        img = _ramp(img, lambda x: max(0.0, 1 - x / (W * .6)) ** 1.3 * 245, axis="x")
        top = _header(img, brand, logo, orient, right=int(W * .55))
        box, align, maxw = (70, top, int(W * .55), H - 60), "left", W * .55 - 70
    items = []
    if copy.get("badge"):
        items.append(kicker(copy["badge"]["text"], maxw=maxw))
    if copy.get("title"):
        items.append((_title(copy["title"], maxw, 190 if portrait else 170, align, chars=12 if portrait else 16), 14))
    if copy.get("strip"):
        items.append((_accent(copy["strip"], maxw, 130 if portrait else 116), 4))
    place(img, vstack(items, align=align), box, align=align, valign="bottom" if portrait else "middle")
    return img


# ---- tech_split: picture on one side, a calm dark panel with the words on the other ----------
def _glow_line(img, p0, p1):
    line = Image.new("RGBA", img.size)
    ImageDraw.Draw(line).line([p0, p1], fill=CYAN, width=5)
    img.alpha_composite(line.filter(ImageFilter.GaussianBlur(10)))
    img.alpha_composite(line)


def draw_split(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    if portrait:
        seam = int(H * .6)
        img = _ramp(img, lambda y: 0 if y < seam - 140 else min(255, (y - seam + 140) / 140 * 255))
        img = _ramp(img, lambda y: max(0.0, 1 - y / (H * .16)) * 140)
        _glow_line(img, (W * .1, seam), (W * .9, seam))
        _header(img, brand, logo, orient)
        box, maxw = (70, seam + 50, W - 70, H - 80), W - 140
    else:
        seam = int(W * .46)
        img = _ramp(img, lambda x: 255 if x < seam - 160 else max(0.0, 1 - (x - seam + 160) / 220) * 255,
                    axis="x")
        _glow_line(img, (seam - 120, H * .12), (seam - 120, H * .88))
        top = _header(img, brand, logo, orient, right=seam - 160)
        box, maxw = (70, top, seam - 170, H - 60), seam - 240
    items = []
    kick = copy.get("line") or (copy.get("badge") or {}).get("text")
    if kick:
        items.append(kicker(kick, maxw=maxw))
    if copy.get("title"):
        items.append((_title(copy["title"], maxw, 170 if portrait else 150, "left", chars=10), 18))
    if copy.get("strip"):
        f = _fit(copy["strip"], BLACK_FONT, maxw, 120 if portrait else 104, 40)
        items.append((text_img(copy["strip"], f, CYAN, shadow=(10, (0, 6), 180)), 6))
    place(img, vstack(items, align="left"), box, align="left", valign="middle")
    return img


# ---- tech_glass: a frosted-glass card over the picture ---------------------------------------
def _frost(img, box, radius=44):
    x0, y0, x1, y1 = [int(v) for v in box]
    region = img.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(28))
    region = ImageEnhance.Brightness(region).enhance(.7)
    region = Image.alpha_composite(region, Image.new("RGBA", region.size, (255, 255, 255, 30)))
    mask = Image.new("L", region.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, region.width - 1, region.height - 1), radius=radius, fill=255)
    card = Image.new("RGBA", region.size)
    card.paste(region, (0, 0), mask)
    ImageDraw.Draw(card).rounded_rectangle((0, 0, region.width - 1, region.height - 1), radius=radius,
                                           outline=(255, 255, 255, 120), width=3)
    m = 22 * 3 + 16
    comp(img, with_shadow(card, 22, (0, 16), 150), x0 - m, y0 - m)


def draw_glass(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = ImageEnhance.Color(img).enhance(1.1)
    img = _ramp(img, lambda y: max(0.0, 1 - y / (H * .18)) * 140)
    maxw = (W - 220) if portrait else W * .42
    items = []
    if copy.get("badge"):
        items.append(chip(copy["badge"]))
    if copy.get("title"):
        items.append((_title(copy["title"], maxw, 160 if portrait else 140, "left", chars=12 if portrait else 16), 16))
    if copy.get("strip"):
        items.append((_accent(copy["strip"], maxw, 110 if portrait else 100), 4))
    block = vstack(items, align="left")
    if block is not None:
        pad = 64
        avail = (W - 120 - 2 * pad, H * .34) if portrait else (W * .48 - 2 * pad, H * .62)
        s = min(1.0, avail[0] / block.width, avail[1] / block.height)
        if s < 1:
            block = block.resize((int(block.width * s), int(block.height * s)), Image.LANCZOS)
        cw, ch = block.width + 2 * pad, block.height + 2 * pad
        x0, y0 = ((W - cw) / 2, H - 110 - ch) if portrait else (70, (H - ch) / 2 + H * .08)
        y0 = max(y0, 44 + _side(img, orient) + 40)          # clear of the logo above it
        _frost(img, (x0, y0, x0 + cw, y0 + ch))
        comp(img, block, x0 + pad, y0 + pad)
    _header(img, brand, logo, orient, right=(None if portrait else int(W * .6)))
    return img


# ---- tech_spotlight: a dark stage, the subject lit, a glowing title ---------------------------
def draw_spotlight(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    spot = (-W * .15, H * .3, W * 1.15, H * .88) if portrait else (W * .38, -H * .1, W * 1.12, H * 1.1)
    v = Image.new("L", (W, H), 255)
    ImageDraw.Draw(v).ellipse(spot, fill=0)
    v = v.filter(ImageFilter.GaussianBlur(min(W, H) * .14))
    dark = Image.new("RGBA", (W, H), NAVY + (0,))
    dark.putalpha(v.point(lambda a: a * 235 // 255))
    img = Image.alpha_composite(ImageEnhance.Contrast(img).enhance(1.1), dark)
    rim = Image.new("RGBA", (W, H))
    ImageDraw.Draw(rim).ellipse(spot, outline=ELECTRIC, width=6)
    img.alpha_composite(rim.filter(ImageFilter.GaussianBlur(26)))

    if portrait:
        top = _header(img, brand, logo, orient)
        box, align, maxw = (60, top, W - 60, H * .36), "center", W - 120
    else:
        top = _header(img, brand, logo, orient, right=int(W * .45))
        box, align, maxw = (70, top, int(W * .45), H - 180), "left", W * .45 - 70
    items = []
    if copy.get("title"):
        lines = two_lines(copy["title"].upper(), 12)
        f = min((_fit(ln, BLACK_FONT, maxw - 100, 170 if portrait else 150, 48) for ln in lines),
                key=lambda f: f.size)
        items.append(vstack([neon_text(ln, f) for ln in lines], align=align, gap=-108 + int(f.size * .04)))   # 108 = the two glow margins
    if copy.get("strip"):
        items.append((kicker(copy["strip"], size=46, maxw=maxw), -30))
    place(img, vstack(items, align=align), box, align=align, valign="middle")
    if copy.get("badge"):
        cb = (60, H - 210, W - 60, H - 60) if portrait else (70, H - 160, W * .45, H - 40)
        place(img, chip(copy["badge"]), cb, align=align, valign="middle")
    return img
