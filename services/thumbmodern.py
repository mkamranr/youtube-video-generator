"""Poster ("modern") thumbnails: the copy, the icons, the shared drawing kit and the tech design.

The "classic" thumbnails are the GPU render with one overlay line (services/thumbtext.py) or the
reel cover (services/thumbcover.py). A poster is a designed layout over a render composed for it.
There are several designs (services/thumbdesigns.py holds the registry and picks one per video);
this module holds what they share and the original one, "tech": the channel brand top-left, a
stacked headline (white title, black-on-yellow brush strip with a check mark, a white line, a
yellow + white split line with a red underline), a red-neon feature badge, the rendered scene in
the middle, a row of four icon cards and a yellow brush banner at the bottom.

Same contract as the other layouts: the picture is a letterless GPU render composed for the layout
(services/llm.write_thumbnail_modern), and every word and icon here is Pillow, so the text is
always spelled right. Icons come from a small fixed vocabulary (ICONS) drawn as vector shapes - the
LLM picks names from it - so nothing depends on an emoji font being installed.

Portrait posters are designed on a 1080x1920 canvas, landscape ones on a 1920-wide canvas as tall
as the frame's aspect asks (1080 for 16:9) - see orientation() and canvas_size().
"""
import math
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

import config
from services import thumbcover
from services.thumbcover import BLACK_FONT, BOLD_FONT, XBOLD_FONT, _brush_strip, _fit, _font

DW, DH = thumbcover.DW, thumbcover.DH

NAVY = (0, 19, 47, 255)
NAVY2 = (0, 41, 91, 255)
CYAN = (0, 191, 255, 255)
WHITE = (255, 255, 255, 255)
YELLOW = (255, 217, 0, 255)
ORANGE = (255, 75, 0, 255)
GREEN = (0, 220, 60, 255)
RED = (235, 30, 40, 255)
INK = (8, 8, 14, 255)
BLUE_INK = (6, 69, 192, 255)
PURPLE = (170, 90, 255, 255)

PINK = (255, 72, 160, 255)
SKY = (60, 190, 255, 255)
LIME = (120, 215, 40, 255)

TECH_ICONS = ("shield", "lock", "gear", "check", "terminal", "wifi_off", "cloud", "rocket", "bolt",
              "chip", "server", "code", "globe", "clock", "star", "spark", "download", "chart")
KIDS_ICONS = ("star", "heart", "sun", "rainbow", "balloon", "music", "paw", "crown", "flower",
              "book", "cloud", "rocket", "globe", "spark", "check")
ICONS = TECH_ICONS + tuple(i for i in KIDS_ICONS if i not in TECH_ICONS)

# (max_words, max_chars) per field
LIMITS = {"title": (3, 20), "strip": (3, 16), "line": (3, 16), "split": (2, 12),
          "badge": (4, 22), "card": (4, 24), "banner": (5, 26), "tagline": (7, 32)}


# ---- copy ---------------------------------------------------------------------------
def _clip(text, field: str) -> str:
    words_max, chars_max = LIMITS[field]
    t = re.sub(r"\s+", " ", str(text or "")).replace("*", "").strip().strip("\"'“”‘’").strip()
    t = re.sub(r"[.…]+$", "", t).strip()
    words = t.split()[:words_max]
    while len(words) > 1 and len(" ".join(words)) > chars_max:
        words.pop()
    t = " ".join(words)
    return t[:chars_max].strip()


def _icon(name, default: str) -> str:
    n = re.sub(r"[^a-z_]", "", str(name or "").lower().replace("-", "_").replace(" ", "_"))
    return n if n in ICONS else default


def normalize(raw) -> dict | None:
    """The modern copy the LLM returned, cleaned and capped - or None when it is unusable.

    Needs a title or a strip; everything else is optional and the layout closes up around it."""
    if not isinstance(raw, dict):
        return None
    split = raw.get("split") or []
    if isinstance(split, str):
        split = split.split("|") if "|" in split else [split]
    split = [x for x in (_clip(v, "split") for v in list(split)[:2]) if x]
    badge = raw.get("badge") if isinstance(raw.get("badge"), dict) else {}
    cards = []
    for c in list(raw.get("cards") or [])[:4]:
        if isinstance(c, dict) and _clip(c.get("text"), "card"):
            cards.append({"icon": _icon(c.get("icon"), "check"), "text": _clip(c.get("text"), "card")})
    banner = raw.get("banner") or []
    if isinstance(banner, str):
        banner = [banner]
    out = {
        "title": _clip(raw.get("title"), "title"),
        "title_icon": _icon(raw.get("title_icon"), "") if raw.get("title_icon") else "",
        "strip": _clip(raw.get("strip"), "strip"),
        "line": _clip(raw.get("line"), "line"),
        "split": split,
        "badge": None,
        "cards": cards if len(cards) >= 2 else [],
        "banner": [x for x in (_clip(v, "banner") for v in list(banner)[:2]) if x],
        "banner_icon": _icon(raw.get("banner_icon"), "rocket"),
        "tagline": _clip(raw.get("tagline"), "tagline"),
    }
    if _clip(badge.get("text"), "badge"):
        out["badge"] = {"icon": _icon(badge.get("icon"), "bolt"), "text": _clip(badge.get("text"), "badge")}
    if not (out["title"] or out["strip"]):
        return None
    return out


def summary(copy: dict, name: str = "Modern") -> str:
    """The job page's label for a poster: its design name and its first words."""
    return f"{name}: " + " ".join(x for x in (copy.get("title", ""), copy.get("strip", "")) if x)


# ---- icons ------------------------------------------------------------------------------
def draw_icon(d: ImageDraw.ImageDraw, name: str, cx: float, cy: float, s: float):
    """A colourful flat icon of size ~s centred on (cx, cy)."""
    r = s / 2
    w = max(3, int(s / 12))
    if name == "shield":
        d.polygon([(cx - r * .8, cy - r * .75), (cx, cy - r), (cx + r * .8, cy - r * .75),
                   (cx + r * .75, cy + r * .1), (cx, cy + r), (cx - r * .75, cy + r * .1)],
                  fill=(30, 140, 255, 255), outline=(150, 220, 255, 255), width=w)
        _lock(d, cx, cy + r * .05, r * .5, (230, 245, 255, 255))
    elif name == "lock":
        _lock(d, cx, cy + r * .1, r, (255, 200, 40, 255))
    elif name == "gear":
        teeth = 8
        pts = []
        for i in range(teeth * 2):
            a = math.pi * i / teeth
            rr = r if i % 2 == 0 else r * .74
            for da in (-.17, .17):
                pts.append((cx + rr * math.cos(a + da), cy + rr * math.sin(a + da)))
        d.polygon(pts, fill=PURPLE)
        d.ellipse((cx - r * .32, cy - r * .32, cx + r * .32, cy + r * .32), fill=NAVY)
    elif name == "check":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=GREEN, outline=WHITE, width=w)
        d.line([(cx - r * .45, cy + r * .02), (cx - r * .1, cy + r * .38), (cx + r * .5, cy - r * .38)],
               fill=INK if s < 120 else WHITE, width=max(4, int(r / 4)), joint="curve")
    elif name == "terminal":
        d.rounded_rectangle((cx - r, cy - r * .75, cx + r, cy + r * .75), radius=r * .15,
                            outline=WHITE, width=w)
        d.line([(cx - r * .6, cy - r * .35), (cx - r * .15, cy), (cx - r * .6, cy + r * .35)],
               fill=WHITE, width=w + 2, joint="curve")
        d.line([(cx, cy + r * .4), (cx + r * .6, cy + r * .4)], fill=WHITE, width=w + 2)
    elif name == "wifi_off":
        for k, rr in enumerate((r * .95, r * .65, r * .35)):
            d.arc((cx - rr, cy - rr + r * .35, cx + rr, cy + rr + r * .35), 220, 320, fill=WHITE, width=w + 2)
        d.ellipse((cx - r * .12, cy + r * .23, cx + r * .12, cy + r * .47), fill=WHITE)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=RED, width=w + 2)
        d.line([(cx - r * .7, cy - r * .7), (cx + r * .7, cy + r * .7)], fill=RED, width=w + 3)
    elif name == "cloud":
        c = (200, 230, 255, 255)
        d.ellipse((cx - r, cy - r * .1, cx - r * .1, cy + r * .6), fill=c)
        d.ellipse((cx - r * .55, cy - r * .6, cx + r * .35, cy + r * .4), fill=c)
        d.ellipse((cx, cy - r * .3, cx + r, cy + r * .6), fill=c)
        d.rectangle((cx - r * .55, cy + r * .1, cx + r * .55, cy + r * .6), fill=c)
    elif name == "rocket":
        _rocket(d, cx, cy, r)
    elif name == "bolt":
        d.polygon([(cx + r * .15, cy - r), (cx - r * .6, cy + r * .1), (cx - r * .05, cy + r * .1),
                   (cx - r * .2, cy + r), (cx + r * .6, cy - r * .15), (cx + r * .05, cy - r * .15)],
                  fill=YELLOW, outline=(255, 150, 0, 255))
    elif name == "chip":
        d.rounded_rectangle((cx - r * .6, cy - r * .6, cx + r * .6, cy + r * .6), radius=r * .1,
                            fill=(40, 60, 90, 255), outline=CYAN, width=w)
        for i in range(4):
            o = -r * .42 + i * r * .28
            for a, b in (((cx + o, cy - r * .6), (cx + o, cy - r * .95)), ((cx + o, cy + r * .6), (cx + o, cy + r * .95)),
                         ((cx - r * .6, cy + o), (cx - r * .95, cy + o)), ((cx + r * .6, cy + o), (cx + r * .95, cy + o))):
                d.line([a, b], fill=CYAN, width=max(2, w - 1))
        d.rectangle((cx - r * .25, cy - r * .25, cx + r * .25, cy + r * .25), fill=CYAN)
    elif name == "server":
        for i in range(3):
            y0 = cy - r + i * r * .7
            d.rounded_rectangle((cx - r * .85, y0, cx + r * .85, y0 + r * .58), radius=r * .08,
                                fill=(30, 40, 60, 255), outline=CYAN, width=max(2, w - 1))
            d.ellipse((cx + r * .5, y0 + r * .2, cx + r * .68, y0 + r * .38), fill=GREEN)
    elif name == "code":
        d.line([(cx - r * .35, cy - r * .6), (cx - r * .9, cy), (cx - r * .35, cy + r * .6)], fill=CYAN, width=w + 2, joint="curve")
        d.line([(cx + r * .35, cy - r * .6), (cx + r * .9, cy), (cx + r * .35, cy + r * .6)], fill=CYAN, width=w + 2, joint="curve")
        d.line([(cx + r * .2, cy - r * .75), (cx - r * .2, cy + r * .75)], fill=WHITE, width=w + 1)
    elif name == "globe":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(20, 110, 220, 255), outline=WHITE, width=w)
        d.ellipse((cx - r * .45, cy - r, cx + r * .45, cy + r), outline=WHITE, width=max(2, w - 1))
        d.line([(cx - r, cy), (cx + r, cy)], fill=WHITE, width=max(2, w - 1))
        d.line([(cx, cy - r), (cx, cy + r)], fill=WHITE, width=max(2, w - 1))
    elif name == "clock":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 170, 30, 255), outline=WHITE, width=w)
        d.line([(cx, cy), (cx, cy - r * .6)], fill=INK, width=w + 1)
        d.line([(cx, cy), (cx + r * .45, cy + r * .2)], fill=INK, width=w + 1)
    elif name == "star":
        pts = [(cx + (r if i % 2 == 0 else r * .42) * math.cos(-math.pi / 2 + math.pi * i / 5),
                cy + (r if i % 2 == 0 else r * .42) * math.sin(-math.pi / 2 + math.pi * i / 5)) for i in range(10)]
        d.polygon(pts, fill=YELLOW, outline=(255, 150, 0, 255))
    elif name == "spark":
        for i in range(12):
            a = math.pi * i / 6 + .13
            d.line([(cx + r * .18 * math.cos(a), cy + r * .18 * math.sin(a)),
                    (cx + r * math.cos(a), cy + r * math.sin(a))], fill=(255, 110, 60, 255), width=int(s / 7))
    elif name == "download":
        d.line([(cx, cy - r), (cx, cy + r * .3)], fill=CYAN, width=w + 3)
        d.polygon([(cx - r * .5, cy - r * .05), (cx + r * .5, cy - r * .05), (cx, cy + r * .5)], fill=CYAN)
        d.line([(cx - r * .85, cy + r * .45), (cx - r * .85, cy + r * .85), (cx + r * .85, cy + r * .85),
                (cx + r * .85, cy + r * .45)], fill=WHITE, width=w + 1, joint="curve")
    elif name == "chart":
        for i, h in enumerate((.5, .9, 1.4)):
            x0 = cx - r * .85 + i * r * .6
            d.rectangle((x0, cy + r * .85 - r * h, x0 + r * .42, cy + r * .85),
                        fill=((0, 200, 255, 255), (120, 120, 255, 255), GREEN)[i])
    elif name == "heart":
        _heart(d, cx, cy, r, PINK, WHITE, w)
    elif name == "sun":
        for i in range(12):
            a = math.pi * i / 6
            d.polygon([(cx + r * .62 * math.cos(a - .18), cy + r * .62 * math.sin(a - .18)),
                       (cx + r * math.cos(a), cy + r * math.sin(a)),
                       (cx + r * .62 * math.cos(a + .18), cy + r * .62 * math.sin(a + .18))], fill=(255, 170, 0, 255))
        d.ellipse((cx - r * .6, cy - r * .6, cx + r * .6, cy + r * .6), fill=YELLOW, outline=(255, 150, 0, 255), width=w)
        _smile(d, cx, cy, r * .6, INK)
    elif name == "rainbow":
        cols = (RED, ORANGE, YELLOW, GREEN, SKY, PURPLE)
        for i, c in enumerate(cols):
            rr = r * (1 - i * .11)
            d.arc((cx - rr, cy - rr + r * .35, cx + rr, cy + rr + r * .35), 180, 360, fill=c, width=max(3, int(r * .12)))
        d.ellipse((cx - r * 1.05, cy + r * .1, cx - r * .35, cy + r * .6), fill=WHITE)
        d.ellipse((cx + r * .35, cy + r * .1, cx + r * 1.05, cy + r * .6), fill=WHITE)
    elif name == "balloon":
        d.line([(cx, cy + r * .55), (cx - r * .15, cy + r * .8), (cx + r * .1, cy + r)], fill=WHITE, width=max(2, w - 1))
        d.ellipse((cx - r * .6, cy - r, cx + r * .6, cy + r * .55), fill=RED, outline=WHITE, width=w)
        d.polygon([(cx - r * .12, cy + r * .62), (cx + r * .12, cy + r * .62), (cx, cy + r * .5)], fill=RED)
        d.ellipse((cx - r * .38, cy - r * .7, cx - r * .15, cy - r * .35), fill=(255, 190, 190, 255))
    elif name == "music":
        c = (150, 80, 255, 255)
        d.line([(cx - r * .35, cy + r * .45), (cx - r * .35, cy - r * .75), (cx + r * .65, cy - r * .95),
                (cx + r * .65, cy + r * .25)], fill=c, width=w + 3, joint="curve")
        d.line([(cx - r * .35, cy - r * .5), (cx + r * .65, cy - r * .7)], fill=c, width=w + 5)
        d.ellipse((cx - r * .85, cy + r * .2, cx - r * .25, cy + r * .7), fill=c)
        d.ellipse((cx + r * .15, cy, cx + r * .75, cy + r * .5), fill=c)
    elif name == "paw":
        c = (255, 140, 60, 255)
        d.ellipse((cx - r * .5, cy - r * .05, cx + r * .5, cy + r * .8), fill=c)
        for dx, dy in ((-.72, -.25), (-.3, -.75), (.3, -.75), (.72, -.25)):
            d.ellipse((cx + r * dx - r * .2, cy + r * dy - r * .24, cx + r * dx + r * .2, cy + r * dy + r * .24), fill=c)
    elif name == "crown":
        d.polygon([(cx - r * .9, cy + r * .55), (cx - r * .95, cy - r * .55), (cx - r * .45, cy - r * .05),
                   (cx, cy - r * .8), (cx + r * .45, cy - r * .05), (cx + r * .95, cy - r * .55),
                   (cx + r * .9, cy + r * .55)], fill=YELLOW, outline=(255, 150, 0, 255), width=w)
        for dx in (-.95, 0, .95):
            d.ellipse((cx + r * dx - r * .13, cy - r * (.8 if dx == 0 else .55) - r * .13,
                       cx + r * dx + r * .13, cy - r * (.8 if dx == 0 else .55) + r * .13), fill=PINK)
    elif name == "flower":
        for i in range(6):
            a = math.pi * i / 3
            px, py = cx + r * .52 * math.cos(a), cy + r * .52 * math.sin(a)
            d.ellipse((px - r * .42, py - r * .42, px + r * .42, py + r * .42), fill=PINK, outline=WHITE, width=max(2, w - 2))
        d.ellipse((cx - r * .38, cy - r * .38, cx + r * .38, cy + r * .38), fill=YELLOW)
    elif name == "book":
        d.polygon([(cx, cy - r * .55), (cx - r * .95, cy - r * .75), (cx - r * .95, cy + r * .6), (cx, cy + r * .8)],
                  fill=SKY, outline=WHITE, width=w)
        d.polygon([(cx, cy - r * .55), (cx + r * .95, cy - r * .75), (cx + r * .95, cy + r * .6), (cx, cy + r * .8)],
                  fill=(90, 210, 255, 255), outline=WHITE, width=w)
        for k in range(3):
            yy = cy - r * .3 + k * r * .3
            d.line([(cx - r * .75, yy - r * .1), (cx - r * .2, yy)], fill=WHITE, width=max(2, w - 2))
            d.line([(cx + r * .2, yy), (cx + r * .75, yy - r * .1)], fill=WHITE, width=max(2, w - 2))


def _heart(d, cx, cy, r, fill, outline=None, width=0):
    """A heart of radius ~r: two circles and a point, outlined by drawing it twice."""
    def shape(rr, col):
        d.ellipse((cx - rr, cy - rr * .75, cx + rr * .05, cy + rr * .25), fill=col)
        d.ellipse((cx - rr * .05, cy - rr * .75, cx + rr, cy + rr * .25), fill=col)
        d.polygon([(cx - rr * .97, cy - rr * .1), (cx + rr * .97, cy - rr * .1), (cx, cy + rr)], fill=col)
    if outline and width:
        shape(r + width, outline)
    shape(r, fill)


def _smile(d, cx, cy, r, col):
    d.ellipse((cx - r * .42, cy - r * .3, cx - r * .22, cy - r * .05), fill=col)
    d.ellipse((cx + r * .22, cy - r * .3, cx + r * .42, cy - r * .05), fill=col)
    d.arc((cx - r * .5, cy - r * .35, cx + r * .5, cy + r * .55), 20, 160, fill=col, width=max(2, int(r / 8)))


def _lock(d, cx, cy, r, color):
    d.arc((cx - r * .45, cy - r * .95, cx + r * .45, cy - r * .05), 180, 360, fill=color, width=max(3, int(r / 5)))
    d.rounded_rectangle((cx - r * .65, cy - r * .45, cx + r * .65, cy + r * .55), radius=r * .12, fill=color)
    d.ellipse((cx - r * .12, cy - r * .1, cx + r * .12, cy + r * .14), fill=NAVY)


def _rocket(d, cx, cy, r):
    """A rocket flying up-right: body, window, fins and a flame, rotated 45 degrees."""
    a = math.radians(-45)

    def p(x, y):
        return (cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a))
    d.polygon([p(-r * .9, -r * .22), p(-r * 1.3, 0), p(-r * .9, r * .22)], fill=(255, 140, 0, 255))
    d.polygon([p(-r * .9, -r * .12), p(-r * 1.1, 0), p(-r * .9, r * .12)], fill=YELLOW)
    d.polygon([p(-r * .55, -r * .25), p(-r * .95, -r * .6), p(-r * .8, -r * .2)], fill=RED)
    d.polygon([p(-r * .55, r * .25), p(-r * .95, r * .6), p(-r * .8, r * .2)], fill=RED)
    d.polygon([p(-r * .85, -r * .27), p(r * .35, -r * .3), p(r, 0), p(r * .35, r * .3), p(-r * .85, r * .27)],
              fill=(235, 240, 250, 255), outline=(150, 160, 180, 255))
    d.polygon([p(r * .55, -r * .2), p(r, 0), p(r * .55, r * .2)], fill=RED)
    wx, wy = p(r * .15, 0)
    d.ellipse((wx - r * .17, wy - r * .17, wx + r * .17, wy + r * .17), fill=(40, 140, 255, 255),
              outline=(90, 100, 120, 255), width=max(2, int(r / 14)))


# ---- drawing helpers ----------------------------------------------------------------------
def _italic(layer: Image.Image, shear: float = 0.18) -> Image.Image:
    """Fake italic: shear the layer right about its vertical centre (Poppins ships no italic)."""
    return layer.transform(layer.size, Image.AFFINE, (1, shear, -shear * layer.height / 2, 0, 1, 0),
                           resample=Image.BICUBIC)


def _text_layer(text, font, fill, stroke=0, stroke_fill=INK, pad=24):
    """A tight RGBA layer with `text` on it; returns (layer, text_width)."""
    w = int(font.getlength(text)) + 2 * pad
    asc, desc = font.getmetrics()
    layer = Image.new("RGBA", (w, asc + desc + 2 * pad))
    ImageDraw.Draw(layer).text((pad, pad), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return layer, w - 2 * pad


def _paste_shadow(canvas, layer, pos, blur=10, offset=(5, 8), opacity=200):
    thumbcover._shadow_under(canvas, layer, (int(pos[0]), int(pos[1])), blur=blur, offset=offset, opacity=opacity)


def _glow_rect(canvas, box, radius, color, width=4, glow=16, fill=None):
    """A rounded rectangle with a neon outline that glows."""
    g = Image.new("RGBA", canvas.size)
    ImageDraw.Draw(g).rounded_rectangle(box, radius=radius, outline=color, width=width + 6)
    canvas.alpha_composite(g.filter(ImageFilter.GaussianBlur(glow)))
    s = Image.new("RGBA", canvas.size)
    ImageDraw.Draw(s).rounded_rectangle(box, radius=radius, fill=fill, outline=color, width=width)
    canvas.alpha_composite(s)


def _underline(d, x0, x1, y, color, width=10, rng=None):
    rng = rng or random.Random(3)
    pts = [(x0 + (x1 - x0) * t, y + math.sin(t * math.pi) * -6 + t * 8 + rng.uniform(-1.5, 1.5))
           for t in [i / 30 for i in range(31)]]
    d.line(pts, fill=color, width=width, joint="curve")
    d.line([(x1 - 6, y + 6), (x1 + 30, y + 2)], fill=color, width=max(3, width // 2))


def _vramp(alpha_at, rgb=(0, 12, 34), size=(DW, DH)) -> Image.Image:
    """A size-d layer of colour `rgb` whose alpha at row y is alpha_at(y)."""
    w, h = size
    col = Image.new("L", (1, h))
    col.putdata([max(0, min(255, int(alpha_at(y)))) for y in range(h)])
    layer = Image.new("RGBA", (w, h), rgb + (0,))
    layer.putalpha(col.resize((w, h)))
    return layer


def _hramp(alpha_at, rgb=(0, 12, 34), size=(DW, DH)) -> Image.Image:
    """Like _vramp, along x: the alpha at column x is alpha_at(x)."""
    w, h = size
    row = Image.new("L", (w, 1))
    row.putdata([max(0, min(255, int(alpha_at(x)))) for x in range(w)])
    layer = Image.new("RGBA", (w, h), rgb + (0,))
    layer.putalpha(row.resize((w, h)))
    return layer


def _backdrop(img: Image.Image) -> Image.Image:
    """Navy/electric-blue grade, dark scrims behind the headline and the bottom panels, glows."""
    tint = Image.new("RGBA", (DW, DH), (0, 40, 110, 60))
    img = Image.alpha_composite(img, tint)
    img = Image.alpha_composite(img, _vramp(
        lambda y: max(0.0, 1 - y / 980) ** 1.2 * 225 + max(0.0, (y - 1300) / 620) ** 1.1 * 215))
    glow = Image.new("RGBA", (DW, DH))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((700, 300, 1400, 1100), fill=(0, 140, 255, 70))
    gd.ellipse((-300, 900, 380, 1500), fill=(0, 90, 255, 55))
    return Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(150)))


def _backdrop_landscape(img: Image.Image) -> Image.Image:
    """The tech grade for a wide frame: the scrim sits behind the text column on the left."""
    W, H = img.size
    img = Image.alpha_composite(img, Image.new("RGBA", (W, H), (0, 40, 110, 60)))
    img = Image.alpha_composite(img, _hramp(lambda x: max(0.0, 1 - x / (W * .64)) ** 1.1 * 238, size=(W, H)))
    img = Image.alpha_composite(img, _vramp(lambda y: max(0.0, (y - H * .7) / (H * .3)) * 150, size=(W, H)))
    glow = Image.new("RGBA", (W, H))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((W * .55, -H * .2, W * 1.1, H * .9), fill=(0, 140, 255, 70))
    return Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(150)))


# ---- the shared kit: orientation, canvases, text blocks, the logo ------------------------
LANDSCAPE_W = 1920          # landscape design canvas width; its height follows the frame's aspect
LOGO_PORTRAIT = 200         # channel logo side on the 1080-wide portrait canvas
LOGO_LANDSCAPE = 184        # ... and on the 1920-wide landscape canvas (at 1080 tall)


def orientation(size) -> str | None:
    """"portrait" for a 9:16-ish frame, "landscape" for 16:9 and wider, None for anything squarer
    (1:1, 4:3, 3:2...), which keeps the classic thumbnails."""
    w, h = size
    if w <= 0 or h <= 0:
        return None
    if h / w >= thumbcover.MIN_RATIO:
        return "portrait"
    if w / h >= thumbcover.MIN_RATIO:
        return "landscape"
    return None


def orientation_for_aspect(aspect_ratio: str) -> str | None:
    return orientation(config.THUMB_SIZES.get(aspect_ratio, (1280, 720)))


def canvas_size(size, orient: str) -> tuple:
    if orient == "portrait":
        return (DW, DH)
    w, h = size
    return (LANDSCAPE_W, max(600, round(LANDSCAPE_W * h / w)))


def comp(canvas: Image.Image, layer: Image.Image, x, y):
    """alpha_composite `layer` at (x, y), clipped to the canvas on every side."""
    x, y = int(round(x)), int(round(y))
    l, t = max(0, -x), max(0, -y)
    r = min(layer.width, canvas.width - x)
    b = min(layer.height, canvas.height - y)
    if r <= l or b <= t:
        return
    if (l, t, r, b) != (0, 0, layer.width, layer.height):
        layer = layer.crop((l, t, r, b))
    canvas.alpha_composite(layer, (x + l, y + t))


def crop(layer: Image.Image) -> Image.Image:
    bb = layer.getbbox()
    return layer.crop(bb) if bb else Image.new("RGBA", (1, 1))


def with_shadow(layer: Image.Image, blur=10, offset=(5, 8), opacity=190, color=(0, 0, 0)) -> Image.Image:
    """`layer` on a larger transparent layer with a soft drop shadow under it."""
    m = blur * 3 + max(abs(offset[0]), abs(offset[1]))
    a = layer.getchannel("A").point(lambda v: v * opacity // 255)
    sh = Image.new("RGBA", layer.size, tuple(color) + (255,))
    sh.putalpha(a)
    out = Image.new("RGBA", (layer.width + 2 * m, layer.height + 2 * m))
    out.paste(sh, (m + offset[0], m + offset[1]))
    out = out.filter(ImageFilter.GaussianBlur(blur))
    out.alpha_composite(layer, (m, m))
    return out


def text_img(text, font, fill, stroke=0, stroke_fill=INK, italic=0.0, shadow=True, tracking=0):
    """`text` as a tight RGBA block (optionally italic, letter-spaced and drop-shadowed).

    shadow: True for the default soft shadow, a (blur, offset, opacity) tuple, or False."""
    asc, desc = font.getmetrics()
    pad = stroke * 2 + int(font.size * (0.12 + italic)) + 8
    chars = list(text)
    w = (sum(font.getlength(c) for c in chars) + tracking * (len(chars) - 1)) if tracking else font.getlength(text)
    layer = Image.new("RGBA", (int(w) + 2 * pad, asc + desc + 2 * pad))
    d = ImageDraw.Draw(layer)
    if tracking:
        x = pad
        for c in chars:
            d.text((x, pad), c, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
            x += font.getlength(c) + tracking
    else:
        d.text((pad, pad), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    if italic:
        layer = _italic(layer, italic)
    layer = crop(layer)
    if shadow:
        layer = with_shadow(layer, *((10, (5, 8), 190) if shadow is True else shadow))
    return layer


def vstack(items, align="center", gap=0):
    """Stack images top to bottom. An item is an image or (image, extra gap above it); None is
    skipped. Returns one RGBA, or None when there is nothing to stack."""
    norm = [(it, 0) if isinstance(it, Image.Image) else it for it in items if it is not None]
    norm = [(im, g) for im, g in norm if im is not None]
    if not norm:
        return None
    w = max(im.width for im, _ in norm)
    ys, y = [], 0
    for i, (im, g) in enumerate(norm):
        if i:
            y += gap + g
        ys.append(y)
        y += im.height
    top = min(ys)
    out = Image.new("RGBA", (w, max(1, max(yy + im.height for yy, (im, _) in zip(ys, norm)) - top)))
    for yy, (im, _) in zip(ys, norm):
        x = {"left": 0, "center": (w - im.width) // 2, "right": w - im.width}[align]
        out.alpha_composite(im, (x, yy - top))
    return out


def hstack(items, gap=0, valign="center"):
    items = [im for im in items if im is not None]
    if not items:
        return None
    h = max(im.height for im in items)
    out = Image.new("RGBA", (max(1, sum(im.width for im in items) + gap * (len(items) - 1)), h))
    x = 0
    for im in items:
        y = {"top": 0, "center": (h - im.height) // 2, "bottom": h - im.height}[valign]
        comp(out, im, x, y)
        x += im.width + gap
    return out


def place(canvas, layer, box, align="center", valign="top"):
    """Paste `layer` inside `box`, shrunk (never grown) to fit; returns the box it took, or None."""
    if layer is None:
        return None
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    s = min(1.0, bw / layer.width, bh / layer.height)
    if s < 1:
        layer = layer.resize((max(1, int(layer.width * s)), max(1, int(layer.height * s))), Image.LANCZOS)
    x = x0 + {"left": 0, "center": (bw - layer.width) / 2, "right": bw - layer.width}[align]
    y = y0 + {"top": 0, "middle": (bh - layer.height) / 2, "bottom": bh - layer.height}[valign]
    comp(canvas, layer, x, y)
    return (int(x), int(y), int(x) + layer.width, int(y) + layer.height)


def rotated(layer, angle):
    return layer.rotate(angle, resample=Image.BICUBIC, expand=True)


def two_lines(text: str, max_chars: int = 12) -> list:
    """A short headline as one line, or two balanced lines when it is long."""
    words = text.split()
    if len(text) <= max_chars or len(words) < 2:
        return [text]
    best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
    return [" ".join(words[:best]), " ".join(words[best:])]


def fit_logo(logo, side: int):
    """The channel logo scaled to fit a side x side box, or None when there is none."""
    if not logo or not Path(logo).exists():
        return None
    try:
        with Image.open(logo) as lg:
            lg = lg.convert("RGBA")
    except OSError:
        return None
    s = side / max(lg.width, lg.height)
    return lg.resize((max(1, round(lg.width * s)), max(1, round(lg.height * s))), Image.LANCZOS)


def logo_mark(canvas, logo, x, y, side, style="ring", color=CYAN, card=WHITE):
    """The channel logo in a side x side box at (x, y): "ring" (a neon ring glows behind it) or
    "sticker" (on a rounded white card with a coloured border and a drop shadow).

    Returns the (right, bottom) of what was drawn, or None without a logo."""
    lg = fit_logo(logo, side)
    if lg is None:
        return None
    if style == "sticker":
        pad = int(side * .08)
        tot = side + 2 * pad
        st = Image.new("RGBA", (tot, tot))
        ImageDraw.Draw(st).rounded_rectangle((0, 0, tot - 1, tot - 1), radius=int(tot * .22), fill=card,
                                             outline=color, width=max(6, side // 20))
        st.alpha_composite(lg, (pad + (side - lg.width) // 2, pad + (side - lg.height) // 2))
        blur, off = 12, (0, 10)
        m = blur * 3 + off[1]
        comp(canvas, with_shadow(st, blur, off, 150), x - m, y - m)
        return (x + tot, y + tot)
    ring = Image.new("RGBA", (side + 80, side + 80))
    ImageDraw.Draw(ring).ellipse((32, 32, side + 48, side + 48), outline=color, width=max(5, side // 25))
    comp(canvas, ring.filter(ImageFilter.GaussianBlur(8)), x - 40, y - 40)
    comp(canvas, lg, x + (side - lg.width) // 2, y + (side - lg.height) // 2)
    return (x + side, y + side)


def brand_text(canvas, text, x, cy, max_w, size=48, fill=WHITE, font=XBOLD_FONT, stroke=0,
               stroke_fill=INK, sub="", sub_fill=(190, 225, 255, 255)):
    """The channel name (and an optional small line under it), left-aligned, centred on cy."""
    if not text or max_w < 80:
        return
    t = text_img(text, _fit(text, font, max_w, size, 22), fill, stroke=stroke, stroke_fill=stroke_fill,
                 shadow=(6, (2, 4), 160))
    s = text_img(sub, _fit(sub, BOLD_FONT, max_w, max(16, int(size * .56)), 14), sub_fill,
                 shadow=(4, (1, 3), 150)) if sub else None
    block = vstack([t, (s, 2)] if s else [t], align="left")
    place(canvas, block, (x, cy - block.height / 2, x + max_w, cy + block.height / 2 + 2), align="left",
          valign="middle")


def spaced_tagline(tagline: str) -> str:
    return " • ".join(p.strip().upper() for p in re.split(r"[•·|,]", tagline or "") if p.strip())


# ---- the tech design ------------------------------------------------------------------------
def _tech_header(img, copy, brand, logo, side):
    """Logo (ring) + channel name + tagline, top-left. Returns the y under it."""
    x, y = 56, 44
    r = logo_mark(img, logo, x, y, side, "ring", CYAN)
    tx = r[0] + 30 if r else x
    if brand:
        right = img.width * (.6 if img.width > img.height else 1) - 60
        brand_text(img, brand.upper(), tx, y + (side / 2 if r else 50), right - tx,
                   size=52 if r else 48, sub=spaced_tagline(copy.get("tagline", "")))
    return (y + side + 40) if r else 205


def _tech_portrait(img: Image.Image, copy: dict, brand: str, logo, rng) -> Image.Image:
    img = _backdrop(img)
    y = _tech_header(img, copy, brand, logo, LOGO_PORTRAIT)

    # -- title (white, optional icon on the left)
    if copy.get("title"):
        icon = copy.get("title_icon")
        max_w = DW - 120 - (150 if icon else 0)
        f = _fit(copy["title"], BLACK_FONT, max_w, 140, 60)
        layer, tw = _text_layer(copy["title"], f, WHITE)
        total = tw + (150 if icon else 0)
        x0 = DW / 2 - total / 2
        if icon:
            ic = Image.new("RGBA", (180, 180))
            draw_icon(ImageDraw.Draw(ic), icon, 90, 90, min(150, f.size * 1.05))
            _paste_shadow(img, ic, (x0 - 30, y + f.size * .62 - 90 + 24))
        _paste_shadow(img, layer, (x0 + (150 if icon else 0) - 24, y - 24))
        asc, desc = f.getmetrics()
        y += asc + desc - 10

    # -- the strip: black italic on a yellow brush stroke, green check on the right
    if copy.get("strip"):
        f = _fit(copy["strip"], BLACK_FONT, DW - 280, 168, 70)
        asc, desc = f.getmetrics()
        tw = f.getlength(copy["strip"])
        x0 = DW / 2 - tw / 2 - 40
        strip = Image.new("RGBA", (DW, DH))
        _brush_strip(ImageDraw.Draw(strip), (max(30, x0 - 50), y + 26, min(DW - 30, x0 + tw + 90),
                                             y + asc + desc - 6), YELLOW, rng, rough=18)
        strip = strip.rotate(-2, resample=Image.BICUBIC, center=(DW / 2, y + (asc + desc) / 2))
        img = Image.alpha_composite(img, strip)
        layer, _ = _text_layer(copy["strip"], f, INK)
        comp(img, _italic(layer), x0 - 24, y - 24)
        ck = Image.new("RGBA", (150, 150))
        draw_icon(ImageDraw.Draw(ck), "check", 75, 75, 104)
        _paste_shadow(img, ck, (min(DW - 150, x0 + tw + 50), y + (asc + desc) / 2 - 55))
        y += asc + desc - 4

    # -- the follow-up line (white italic)
    if copy.get("line"):
        f = _fit(copy["line"], BLACK_FONT, DW - 160, 130, 56)
        layer, tw = _text_layer(copy["line"], f, WHITE, stroke=3)
        _paste_shadow(img, _italic(layer), (DW / 2 - tw / 2 - 24, y - 24))
        asc, desc = f.getmetrics()
        y += asc + desc - 14

    # -- the split line: yellow left part, white right part with a red underline
    split = copy.get("split") or []
    if split:
        left, right = (split + [""])[:2]
        gap = 30 if right else 0
        f = _fit(f"{left} {right}".strip(), BLACK_FONT, DW - 140, 120, 52)
        lw, rw = f.getlength(left), f.getlength(right) if right else 0
        x0 = DW / 2 - (lw + gap + rw) / 2
        asc, desc = f.getmetrics()
        under = Image.new("RGBA", (DW, DH))
        if right:
            _underline(ImageDraw.Draw(under), x0 + lw + gap + 10, x0 + lw + gap + rw + 10, y + asc + desc + 4,
                       RED, width=11, rng=rng)
        img.alpha_composite(under)
        ll, _ = _text_layer(left, f, YELLOW, stroke=3)
        _paste_shadow(img, _italic(ll), (x0 - 24, y - 24))
        if right:
            rl, _ = _text_layer(right, f, WHITE, stroke=3)
            _paste_shadow(img, _italic(rl), (x0 + lw + gap - 24, y - 24))
        y += asc + desc + 20

    # -- the badge, right side under the headline
    if copy.get("badge"):
        comp(img, _badge_block(copy["badge"]), DW - 50 - 470 - 40, max(y + 20, 800) - 40)

    # -- the four feature cards
    cards = copy.get("cards") or []
    banner = copy.get("banner") or []
    cards_top = 1400 if banner else 1560
    if cards:
        n = len(cards)
        gap, margin = 18, 36
        cw = (DW - 2 * margin - gap * (n - 1)) / n
        for i, c in enumerate(cards):
            comp(img, _card_block(c, int(cw), 210), margin + i * (cw + gap) - 30, cards_top - 30)

    # -- the bottom banner: yellow brush, icon on the left, two-tone italic lines
    if banner:
        top = 1640
        bh = 230
        layer = Image.new("RGBA", (DW, DH))
        _brush_strip(ImageDraw.Draw(layer), (60, top + 18, DW - 60, top + bh - 18), YELLOW, rng, rough=26)
        layer = layer.rotate(-1.5, resample=Image.BICUBIC, center=(DW / 2, top + bh / 2))
        _paste_shadow(img, layer, (0, 0), blur=16, offset=(0, 10), opacity=150)
        ic = Image.new("RGBA", (220, 220))
        draw_icon(ImageDraw.Draw(ic), copy.get("banner_icon") or "rocket", 110, 110, 150)
        _paste_shadow(img, ic, (30, top + bh / 2 - 120))
        tx0, tx1 = 230, DW - 70
        colors = (INK, BLUE_INK)
        fs = min((_fit(ln, BLACK_FONT, tx1 - tx0, 70, 30) for ln in banner), key=lambda f: f.size)
        line_h = fs.size * 1.12
        yy = top + bh / 2 - line_h * len(banner) / 2
        for i, ln in enumerate(banner):
            tl, tw = _text_layer(ln, fs, colors[i % 2])
            comp(img, _italic(tl, 0.16), (tx0 + tx1) / 2 - tw / 2 - 24, yy - 24)
            if i == len(banner) - 1:
                ul = Image.new("RGBA", (DW, DH))
                _underline(ImageDraw.Draw(ul), (tx0 + tx1) / 2 - tw / 2 + 20, (tx0 + tx1) / 2 + tw / 2 - 20,
                           yy + fs.size * 1.2, RED, width=8, rng=rng)
                img.alpha_composite(ul)
            yy += line_h
    return img


def _badge_block(badge: dict, bw=470, bh=160) -> Image.Image:
    """The red-neon feature badge as a block with a 40 px glow margin on every side."""
    m = 40
    blk = Image.new("RGBA", (bw + 2 * m, bh + 2 * m))
    _glow_rect(blk, (m, m, m + bw, m + bh), 34, RED, width=6, glow=14, fill=(6, 6, 12, 235))
    d = ImageDraw.Draw(blk)
    d.ellipse((m + 26, m + 26, m + 134, m + 134), fill=(20, 20, 30, 255))
    draw_icon(d, badge["icon"], m + 80, m + 80, 96)
    words = badge["text"].split()
    cut = (len(words) + 1) // 2
    lines = [" ".join(words[:cut]), " ".join(words[cut:])] if len(words) > 1 else [badge["text"]]
    tl = Image.new("RGBA", (bw - 150, bh))
    tdr = ImageDraw.Draw(tl)
    fs = min((_fit(ln, XBOLD_FONT, bw - 190, 54, 28) for ln in lines), key=lambda f: f.size)
    for i, ln in enumerate(lines):
        yy = bh / 2 + (i - (len(lines) - 1) / 2) * fs.size * 1.1
        tdr.text(((bw - 150) / 2, yy), ln, font=fs, fill=WHITE, anchor="mm")
    blk.alpha_composite(_italic(tl, 0.14), (m + 140, m))
    return blk


def _card_block(c: dict, cw: int, ch: int) -> Image.Image:
    """One cyan-neon feature card as a block with a 30 px glow margin."""
    m = 30
    blk = Image.new("RGBA", (cw + 2 * m, ch + 2 * m))
    _glow_rect(blk, (m, m, m + cw, m + ch), 24, CYAN, width=4, glow=10, fill=(0, 26, 66, 205))
    d = ImageDraw.Draw(blk)
    draw_icon(d, c["icon"], m + cw / 2, m + ch * .3, min(78, ch * .37))
    words = c["text"].split()
    cut = (len(words) + 1) // 2
    lines = [" ".join(words[:cut]), " ".join(words[cut:])] if len(words) > 1 else [c["text"]]
    f = min((_fit(ln, BOLD_FONT, cw - 26, 34, 18) for ln in lines), key=lambda f: f.size)
    for k, ln in enumerate(lines):
        d.text((m + cw / 2, m + ch * .66 + k * (f.size + 4) - (len(lines) - 1) * (f.size + 4) / 2 + 8),
               ln, font=f, fill=WHITE, anchor="mm")
    return blk


def _strip_block(text: str, max_w: float, max_size: int, rng) -> Image.Image:
    """Black italic words on a yellow brush stroke with a green check on the right."""
    f = _fit(text, BLACK_FONT, max_w - 220, max_size, 48)
    t = text_img(text, f, INK, italic=.18, shadow=False)
    w, h = t.width + 230, t.height + 70
    blk = Image.new("RGBA", (w, h))
    _brush_strip(ImageDraw.Draw(blk), (40, 26, w - 120, h - 22), YELLOW, rng, rough=16)
    blk = blk.rotate(-1.5, resample=Image.BICUBIC)
    blk.alpha_composite(t, (60, (h - t.height) // 2))
    ck = Image.new("RGBA", (130, 130))
    draw_icon(ImageDraw.Draw(ck), "check", 65, 65, min(100, h * .7))
    comp(blk, with_shadow(ck, 6, (3, 5), 170), w - 150 - 23, (h - 130) / 2 - 23)
    return blk


def _tech_landscape(img: Image.Image, copy: dict, brand: str, logo, rng) -> Image.Image:
    img = _backdrop_landscape(img)
    W, H = img.size
    side = int(LOGO_LANDSCAPE * H / 1080)
    top = _tech_header(img, copy, brand, logo, side)
    cards = copy.get("cards") or []
    banner = copy.get("banner") or []
    col_r = int(W * .58)
    bottom_band = H * .77 if (cards or banner) else H - 40
    items = []
    if copy.get("title"):
        f = _fit(copy["title"], BLACK_FONT, col_r - 200, 140, 56)
        t = text_img(copy["title"], f, WHITE)
        if copy.get("title_icon"):
            ic = Image.new("RGBA", (180, 180))
            draw_icon(ImageDraw.Draw(ic), copy["title_icon"], 90, 90, min(150, f.size * 1.05))
            t = hstack([with_shadow(ic, 8, (4, 6), 170), t], gap=0)
        items.append(t)
    if copy.get("strip"):
        items.append((_strip_block(copy["strip"], col_r - 60, 150, rng), -6))
    if copy.get("line"):
        items.append((text_img(copy["line"], _fit(copy["line"], BLACK_FONT, col_r - 120, 110, 44), WHITE,
                               stroke=3, italic=.18), -4))
    split = copy.get("split") or []
    if split:
        left, right = (split + [""])[:2]
        f = _fit(f"{left} {right}".strip(), BLACK_FONT, col_r - 160, 104, 44)
        lt = text_img(left, f, YELLOW, stroke=3, italic=.18)
        rt = None
        if right:
            rt = text_img(right, f, WHITE, stroke=3, italic=.18)
            ul = Image.new("RGBA", (rt.width + 60, 40))
            _underline(ImageDraw.Draw(ul), 14, rt.width - 30, 14, RED, width=11, rng=rng)
            rt = vstack([rt, (ul, -30)], align="left")
        items.append((hstack([lt, rt], gap=6, valign="top"), 4))
    place(img, vstack(items, align="left"), (50, top - 10, col_r, bottom_band - 10), align="left", valign="middle")

    if copy.get("badge"):
        place(img, _badge_block(copy["badge"]), (W - 50 - 560, 20, W - 20, 20 + 250), align="right")
    if cards:
        n = len(cards)
        gap = 14
        cw = int((col_r + 60 - 50 - gap * (n - 1)) / n)
        row = hstack([_card_block(c, cw, 210) for c in cards], gap=gap - 60)
        place(img, row, (20, bottom_band - 20, col_r + 90, H - 6), align="left", valign="middle")
    elif banner:
        f = min((_fit(ln, BLACK_FONT, col_r - 260, 70, 30) for ln in banner), key=lambda f: f.size)
        lines = [text_img(ln, f, (INK, BLUE_INK)[i % 2], italic=.16, shadow=False) for i, ln in enumerate(banner)]
        txt = vstack(lines, align="center", gap=4)
        w, h = txt.width + 300, txt.height + 70
        blk = Image.new("RGBA", (w, h))
        _brush_strip(ImageDraw.Draw(blk), (30, 20, w - 30, h - 20), YELLOW, rng, rough=22)
        ic = Image.new("RGBA", (180, 180))
        draw_icon(ImageDraw.Draw(ic), copy.get("banner_icon") or "rocket", 90, 90, min(140, h * .8))
        comp(blk, ic, 30, (h - 180) / 2)
        comp(blk, txt, 230, (h - txt.height) / 2)
        place(img, with_shadow(blk, 14, (0, 10), 150), (20, bottom_band - 10, col_r + 120, H - 6),
              align="left", valign="middle")
    return img


def draw_tech(img: Image.Image, copy: dict, brand: str, logo, orient: str, rng) -> Image.Image:
    """The tech design over a design-canvas-sized picture (see thumbdesigns.render)."""
    if orient == "portrait":
        return _tech_portrait(img, copy, brand, logo, rng)
    return _tech_landscape(img, copy, brand, logo, rng)


# ---- entry points ---------------------------------------------------------------------------
def draw(base: Image.Image, copy: dict, brand: str = "", logo=None, seed: int = 11) -> Image.Image:
    """The tech poster drawn over `base` (any portrait or landscape size); same-size RGBA back."""
    orient = orientation(base.size) or "portrait"
    img = ImageOps.fit(base.convert("RGBA"), canvas_size(base.size, orient), Image.LANCZOS)
    return draw_tech(img, copy, brand, logo, orient, random.Random(seed)).resize(base.size, Image.LANCZOS)


def render(base_jpg, out_jpg, copy: dict, brand: str = "", logo=None, design: str = "tech") -> Path:
    """Draw the poster `design` over a copy of base_jpg and save it as out_jpg (same size, JPEG).

    The base is rendered WITHOUT the channel logo: every design places it itself, larger."""
    from services import thumbdesigns   # the registry imports this module
    return thumbdesigns.render(base_jpg, out_jpg, copy, brand=brand, logo=logo, design=design)
