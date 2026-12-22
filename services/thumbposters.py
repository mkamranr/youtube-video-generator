"""Poster designs for general and family channels: "bold", "cinematic" and "howto".

Each draw function takes the picture already fitted to the design canvas (1080x1920 portrait, or
1920 wide for landscape), the cleaned copy (thumbmodern.normalize), the channel name and logo, the
orientation and a seeded Random, and returns the finished canvas. Every block of text is built as
its own image and placed into a box with thumbmodern.place, which shrinks it when the copy runs
long - so a layout never spills off the frame whatever the LLM wrote.
"""
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from services.thumbcover import BLACK_FONT, BOLD_FONT, XBOLD_FONT, _arrow, _fit
from services.thumbmodern import (LOGO_LANDSCAPE, LOGO_PORTRAIT, WHITE, YELLOW, _hramp, _vramp,
                                  brand_text, comp, draw_icon, hstack, logo_mark, place, rotated,
                                  text_img, two_lines, vstack, with_shadow)

RED = (230, 25, 35, 255)
GOLD = (236, 196, 120, 255)
TEAL = (0, 78, 92, 246)
ORANGE = (255, 122, 0, 255)


def _logo_side(img, orient):
    return LOGO_PORTRAIT if orient == "portrait" else int(LOGO_LANDSCAPE * img.height / 1080)


def _ramp(img, fn, axis="y", rgb=(0, 0, 0)):
    maker = _vramp if axis == "y" else _hramp
    return Image.alpha_composite(img, maker(fn, rgb=rgb, size=img.size))


def pill_badge(badge: dict, fill, text_fill=WHITE, icon_bg=WHITE, angle=6, font=BLACK_FONT) -> Image.Image:
    """An icon in a white disc plus 2-4 words on a tilted rounded pill."""
    text = badge["text"].upper()
    f = _fit(text, font, 560, 58, 26)
    t = text_img(text, f, text_fill, shadow=False)
    ic = Image.new("RGBA", (112, 112))
    d = ImageDraw.Draw(ic)
    d.ellipse((4, 4, 108, 108), fill=icon_bg)
    draw_icon(d, badge["icon"], 56, 56, 72)
    inner = hstack([ic, t], gap=20)
    w, h = inner.width + 64, inner.height + 34
    blk = Image.new("RGBA", (w, h))
    ImageDraw.Draw(blk).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill, outline=WHITE, width=6)
    comp(blk, inner, 30, (h - inner.height) / 2)
    return with_shadow(rotated(blk, angle), 10, (4, 8), 170)


def _header(img, brand, logo, orient, color, text_fill=WHITE, stroke=3, right_limit=None):
    """Sticker logo + channel name, top-left. Returns the y under it."""
    side = _logo_side(img, orient)
    x = y = 44
    r = logo_mark(img, logo, x, y, side, "sticker", color=color)
    tx = r[0] + 26 if r else x
    if brand:
        right = right_limit if right_limit is not None else img.width - 40
        brand_text(img, brand.upper(), tx, (y + r[1]) / 2 if r else y + 40, right - tx, size=52,
                   fill=text_fill, stroke=stroke)
    return (r[1] + 30) if r else y + 110


def _yellow_arrow(img, p0, p1, ctrl):
    layer = Image.new("RGBA", img.size)
    _arrow(ImageDraw.Draw(layer), p0, p1, ctrl, YELLOW, width=18)
    img.alpha_composite(layer)


# ---- bold: a creator-style, high-contrast thumbnail ------------------------------------------
def draw_bold(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = ImageEnhance.Color(ImageEnhance.Contrast(img).enhance(1.12)).enhance(1.18)
    if portrait:
        img = _ramp(img, lambda y: max(0.0, (y - H * .48) / (H * .52)) ** 1.25 * 245
                    + max(0.0, 1 - y / (H * .17)) * 140)
    else:
        img = _ramp(img, lambda x: max(0.0, 1 - x / (W * .64)) ** 1.15 * 238, axis="x")
        img = _ramp(img, lambda y: max(0.0, 1 - y / (H * .26)) * 120)

    # portrait: the badge goes under the header row, so the channel name keeps the full width
    top = _header(img, brand, logo, orient, YELLOW, right_limit=None if portrait else W - 680)
    if copy.get("badge"):
        box = (W - 520, top - 10, W - 22, top + 250) if portrait else (W - 640, 26, W - 30, 300)
        place(img, pill_badge(copy["badge"], RED), box, align="right")
        if portrait:
            top += 160

    maxw = (W - 80) if portrait else (W * .6 - 60)
    items = []
    if copy.get("title"):
        lines = two_lines(copy["title"].upper(), 11 if portrait else 16)
        f = min((_fit(ln, BLACK_FONT, maxw, 200 if portrait else 170, 60) for ln in lines), key=lambda f: f.size)
        sw = max(6, f.size // 13)
        items.append(vstack([text_img(ln, f, WHITE, stroke=sw, shadow=(12, (6, 10), 210)) for ln in lines],
                            align="center" if portrait else "left", gap=-int(f.size * .16)))
    if copy.get("strip"):
        s = copy["strip"].upper()
        f = _fit(s, BLACK_FONT, maxw, 150 if portrait else 130, 50)
        items.append((text_img(s, f, YELLOW, stroke=max(5, f.size // 14), italic=.12,
                               shadow=(10, (5, 8), 200)), -8))
    if copy.get("line"):
        s = copy["line"].upper()
        f = _fit(s, XBOLD_FONT, maxw - 100, 84, 32)
        t = text_img(s, f, WHITE, shadow=False)
        w, h = t.width + 64, t.height + 36
        box = Image.new("RGBA", (w, h))
        ImageDraw.Draw(box).rounded_rectangle((0, 0, w - 1, h - 1), radius=18, fill=RED)
        comp(box, t, 32, 18)
        items.append((with_shadow(rotated(box, -2), 10, (4, 8), 180), 10))
    stack = vstack(items, align="center" if portrait else "left")
    if portrait:
        got = place(img, stack, (40, max(top, H * .5), W - 40, H - 60), align="center", valign="bottom")
        if got and got[1] - 380 > top + 40:          # room for an arrow into the picture
            _yellow_arrow(img, (W - 120, got[1] - 30), (W - 290, got[1] - 330), (W - 50, got[1] - 260))
    else:
        got = place(img, stack, (50, top, int(W * .6), H - 40), align="left", valign="middle")
        if got and got[2] + 280 < W:
            _yellow_arrow(img, (got[2] + 20, H * .66), (got[2] + 240, H * .44), (got[2] + 200, H * .74))
    return img


# ---- cinematic: a moody movie-poster look ----------------------------------------------------
def _grade(img):
    W, H = img.size
    img = ImageEnhance.Color(img).enhance(.82)
    img = Image.alpha_composite(img, Image.new("RGBA", img.size, (10, 40, 55, 60)))
    img = ImageEnhance.Contrast(img).enhance(1.12)
    v = Image.new("L", (W, H), 255)
    ImageDraw.Draw(v).ellipse((-W * .2, -H * .12, W * 1.2, H * 1.12), fill=0)
    v = v.filter(ImageFilter.GaussianBlur(min(W, H) * .16))
    vig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vig.putalpha(v.point(lambda a: a * 210 // 255))
    return Image.alpha_composite(img, vig)


def _rule(width, color=GOLD):
    width = max(120, int(width))
    blk = Image.new("RGBA", (width, 30))
    d = ImageDraw.Draw(blk)
    d.line([(0, 15), (width / 2 - 24, 15)], fill=color, width=3)
    d.line([(width / 2 + 24, 15), (width, 15)], fill=color, width=3)
    d.polygon([(width / 2, 4), (width / 2 + 11, 15), (width / 2, 26), (width / 2 - 11, 15)], fill=color)
    return blk


def draw_cinematic(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = _grade(img)
    if portrait:
        img = _ramp(img, lambda y: max(0.0, 1 - y / (H * .22)) * 200
                    + max(0.0, (y - H * .55) / (H * .45)) ** 1.2 * 245)
    else:
        img = _ramp(img, lambda y: max(0.0, (y - H * .35) / (H * .65)) ** 1.3 * 235)
        img = _ramp(img, lambda x: max(0.0, 1 - x / (W * .6)) * 150, axis="x")

    side = _logo_side(img, orient)
    tag = " • ".join(p.strip().upper() for p in (copy.get("tagline") or "").replace("|", "•").split("•")
                     if p.strip())
    if portrait:                                     # logo centred at the top, the name under it
        r = logo_mark(img, logo, (W - side) // 2, 50, side, "ring", color=GOLD)
        y = (r[1] + 24) if r else 70
        head = []
        if brand:
            f = _fit(brand.upper(), XBOLD_FONT, W - 160, 46, 22)
            head.append(text_img(brand.upper(), f, GOLD, tracking=int(f.size * .18), shadow=(6, (2, 4), 170)))
        if tag:
            f = _fit(tag, BOLD_FONT, W - 200, 26, 14)
            head.append((text_img(tag, f, (230, 230, 230, 255), tracking=4, shadow=(4, (1, 3), 150)), 6))
        place(img, vstack(head), (80, y, W - 80, y + 160), align="center")
    else:
        r = logo_mark(img, logo, 56, 44, side, "ring", color=GOLD)
        tx = r[0] + 30 if r else 56
        if brand:
            brand_text(img, brand.upper(), tx, 44 + side / 2 if r else 84, W * .55 - tx, size=48, fill=GOLD,
                       sub=tag, sub_fill=(230, 230, 230, 255))

    maxw = (W - 120) if portrait else (W * .58 - 70)
    items = []
    if copy.get("badge"):
        s = copy["badge"]["text"].upper()
        f = _fit(s, XBOLD_FONT, maxw * .8, 34, 18)
        t = text_img(s, f, GOLD, tracking=6, shadow=False)
        w, h = t.width + 60, t.height + 30
        pill = Image.new("RGBA", (w, h))
        ImageDraw.Draw(pill).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(0, 0, 0, 130),
                                               outline=GOLD, width=3)
        comp(pill, t, 30, 15)
        items.append(pill)
    title = None
    if copy.get("title"):
        lines = two_lines(copy["title"].upper(), 13)
        f = min((_fit(ln, BLACK_FONT, maxw * .9, 150 if portrait else 128, 48) for ln in lines),
                key=lambda f: f.size)
        title = vstack([text_img(ln, f, WHITE, tracking=int(f.size * .06), shadow=(14, (0, 8), 220))
                        for ln in lines], align="center" if portrait else "left", gap=-int(f.size * .1))
    rule_w = min(maxw, (title.width if title else maxw * .6) * .9)
    if items or title:
        items.append((_rule(rule_w), 16))
    if title:
        items.append((title, 12))
    sub = copy.get("line") or copy.get("strip")
    if sub:
        f = _fit(sub, BOLD_FONT, maxw, 72, 30)
        items.append((text_img(sub, f, GOLD, italic=.14, shadow=(8, (2, 5), 200)), 8))
    items.append((_rule(rule_w * .6), 16))
    stack = vstack(items, align="center" if portrait else "left")
    if portrait:
        place(img, stack, (60, H * .56, W - 60, H - 70), align="center", valign="bottom")
    else:
        place(img, stack, (70, H * .36, W * .6, H - 50), align="left", valign="bottom")
    return img


# ---- howto: a tutorial thumbnail with numbered steps -----------------------------------------
def _step(n: int, text: str, f, fnum) -> Image.Image:
    d_ = int(f.size * 1.5)
    disc = Image.new("RGBA", (d_, d_))
    d = ImageDraw.Draw(disc)
    d.ellipse((0, 0, d_ - 1, d_ - 1), fill=ORANGE, outline=WHITE, width=4)
    d.text((d_ / 2, d_ / 2), str(n), font=fnum, fill=WHITE, anchor="mm")
    return hstack([disc, text_img(text, f, WHITE, shadow=(6, (2, 4), 170))], gap=22)


def draw_howto(img, copy, brand, logo, orient, rng):
    W, H = img.size
    portrait = orient == "portrait"
    img = ImageEnhance.Color(img).enhance(1.1)
    panel = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(panel)
    if portrait:
        a, b = H * .56, H * .5
        d.polygon([(0, a), (W, b), (W, H), (0, H)], fill=TEAL)
        d.polygon([(0, a - 18), (W, b - 18), (W, b), (0, a)], fill=ORANGE)
    else:
        a, b = W * .5, W * .42
        d.polygon([(0, 0), (a, 0), (b, H), (0, H)], fill=TEAL)
        d.polygon([(a, 0), (a + 18, 0), (b + 18, H), (b, H)], fill=ORANGE)
    m = 18 * 3
    img.alpha_composite(with_shadow(panel, 18, (0, 0), 140).crop((m, m, m + W, m + H)))

    top = _header(img, brand, logo, orient, ORANGE, right_limit=None if portrait else int(W * .4))
    if copy.get("badge"):
        box = (W - 520, top - 10, W - 22, top + 250) if portrait else (W - 600, 26, W - 30, 280)
        place(img, pill_badge(copy["badge"], ORANGE, angle=-5), box, align="right")
    box = (56, H * .56 + 30, W - 56, H - 50) if portrait else (50, top, int(W * .4), H - 40)

    maxw = box[2] - box[0]
    items = []
    if copy.get("title"):
        lines = two_lines(copy["title"].upper(), 14)
        f = min((_fit(ln, BLACK_FONT, maxw, 140 if portrait else 120, 48) for ln in lines), key=lambda f: f.size)
        items.append(vstack([text_img(ln, f, WHITE, shadow=(8, (3, 6), 200)) for ln in lines], align="left",
                            gap=-int(f.size * .14)))
    if copy.get("strip"):
        s = copy["strip"].upper()
        f = _fit(s, XBOLD_FONT, maxw - 80, 80, 30)
        t = text_img(s, f, WHITE, shadow=False)
        w, h = t.width + 56, t.height + 30
        tag = Image.new("RGBA", (w, h))
        ImageDraw.Draw(tag).rounded_rectangle((0, 0, w - 1, h - 1), radius=16, fill=ORANGE)
        comp(tag, t, 28, 15)
        items.append((with_shadow(tag, 8, (3, 6), 160), 14))
    steps = [c["text"] for c in (copy.get("cards") or [])][:4]
    if steps:
        f = min((_fit(s, BOLD_FONT, maxw - 130, 62, 26) for s in steps), key=lambda f: f.size)
        fnum = _fit("4", BLACK_FONT, 999, int(f.size * .95), 20)
        items.append((vstack([_step(i + 1, s, f, fnum) for i, s in enumerate(steps)], align="left", gap=14), 26))
    place(img, vstack(items, align="left"), box, align="left", valign="middle")
    return img
