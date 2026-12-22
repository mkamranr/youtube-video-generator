"""The poster-thumbnail design registry: which designs exist, which channels get which, and the
rotation that gives each new video a different design from the one before it.

A design is a layout (a draw function in thumbmodern / thumbposters / thumbkids) plus the brief the
LLM gets for it (services/llm.write_thumbnail_modern): how the picture must be composed so the
layout's text lands on calm areas, the look of the scene, and which copy fields it uses.

Pools: kids channels get only the kids designs; family channels the storybook one plus the
general ones that suit them; everyone else the designs tagged with the channel's video type.
The rotation remembers the last design per channel in output/thumb_design_rotation.json, so
consecutive videos of a channel walk through its pool instead of repeating one look.
"""
import json
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

import config
from services import thumbkids, thumbmodern, thumbposters, thumbtech

ALL_TYPES = tuple(config.VIDEO_TYPES)

NO_TEXT = 'It must end with: "No text, letters, numbers, captions, logos or watermarks. No black bars, no letterbox, no border."'

# what each copy field means, unless a design says otherwise
FIELD_DOCS = {
    "title": '"title": the topic in 1-3 words, at most 20 characters - the hook a viewer reads first.',
    "title_icon": '"title_icon": one icon drawn beside the title, from: {icons} - or "" for none.',
    "strip": '"strip": the core promise, 1-3 words, at most 16 characters, printed huge.',
    "line": '"line": a follow-up qualifier, 1-3 words, at most 16 characters.',
    "split": ('"split": two short parts of the closing headline line, each 1-2 words / at most 12 characters; '
              'the first is printed yellow, the second white with a red underline.'),
    "badge": ('"badge": {{"icon": one icon from: {icons}, "text": 2-4 words / at most 22 characters}} - the '
              'single strongest reason to watch.'),
    "cards": ('"cards": exactly 4 feature cards, each {{"icon": one icon from: {icons}, "text": 2-3 words / '
              'at most 24 characters}} - concrete things the video covers. Use 4 different icons.'),
    "banner": ('"banner": 2 lines of at most 26 characters each for the bottom banner - the payoff, the '
               'second line finishing the first, ending with "!".'),
    "banner_icon": '"banner_icon": one icon from: {icons} (usually "rocket").',
    "tagline": '"tagline": the channel\'s 3-word tagline separated by " • " (e.g. "AI • Tech • Innovation").',
}


@dataclass(frozen=True)
class Design:
    id: str
    name: str
    draw: object
    audiences: tuple
    video_types: tuple
    fields: tuple
    look: str                       # the overall poster look, one paragraph
    scene: str                      # what the picture shows and how it looks
    portrait: str                   # where the subject goes on a tall frame
    landscape: str                  # ... and on a wide one
    icons: tuple = thumbmodern.TECH_ICONS
    docs: dict = field(default_factory=dict)    # per-field overrides of FIELD_DOCS
    rules: str = ""                 # extra copy rules
    seed: int = 11

    @property
    def kids(self) -> bool:
        return self.id.startswith("kids_")


KIDS_RULES = ("Words for small children (ages 2-7) and their parents: simple, happy, friendly words a "
              "4-year-old knows. Nothing scary, no clickbait, no shouting, no \"shocking\".")
KIDS_DOCS = {
    "title": '"title": the video\'s subject in 1-3 simple, happy words, at most 18 characters (e.g. "Baby Animals", "Colors Song").',
    "strip": '"strip": a cheerful call to the child, 1-3 words, at most 16 characters (e.g. "Let\'s Sing!", "Count With Me").',
    "badge": ('"badge": {{"icon": one icon from: {icons}, "text": 1-3 words / at most 16 characters}} - a happy '
              'promise (e.g. {{"icon": "music", "text": "Sing Along"}}).'),
}

TECH_RULES = ("Fewer words is better: a viewer reads this in one second on a phone. Every field is short and "
              "punchy; no filler words.")
TECH_DOCS = {
    "title": '"title": the product, tool or topic, 1-3 words, at most 18 characters (e.g. "Local AI Coder").',
    "strip": ('"strip": the payoff, 1-3 words, at most 16 characters, printed in a glowing accent colour '
              '(e.g. "Runs Offline").'),
    "line": '"line": a tiny kicker above the title, 1-3 words, at most 16 characters (e.g. "Setup Guide").',
    "badge": ('"badge": {{"icon": one icon from: {icons}, "text": 1-3 words / at most 18 characters}} - one '
              'small label (e.g. {{"icon": "bolt", "text": "2x Faster"}}).'),
}
TECH_SCENE = ("ONE striking hero shot of what the video is about, as concrete hardware, devices or objects: "
              "photorealistic, cinematic product photography, sharp details, dramatic blue and cyan rim light, "
              "a dark, clean, uncluttered background, shallow depth of field. Screens show only abstract glowing "
              "shapes, never readable words.")

DESIGNS = {d.id: d for d in (
    # the clean tech designs: one message each, the picture doing the rest (services/thumbtech.py)
    Design(
        id="tech_clean", name="Tech: Clean", draw=thumbtech.draw_clean,
        audiences=("general",), video_types=("tech",),
        fields=("title", "strip", "badge"),
        look=("A clean, premium tech thumbnail: the picture does the talking, with one big white title and one "
              "glowing gradient accent line - nothing else."),
        scene=TECH_SCENE,
        portrait=("This is a TALL vertical frame filled edge to edge: the subject fills the UPPER 55% of the "
                  "frame; the bottom 40% is a calm, dark surface where the title is drawn. Keep the top-left "
                  "corner calm (the channel logo goes there)."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject sits on the RIGHT 45%; the LEFT "
                   "half is calm and dark where the title is drawn. Keep the top-left corner calm."),
        docs=TECH_DOCS, rules=TECH_RULES, seed=81),
    Design(
        id="tech_split", name="Tech: Split", draw=thumbtech.draw_split,
        audiences=("general",), video_types=("tech",),
        fields=("title", "strip", "line"),
        look=("A split tech thumbnail: the picture on one side, a calm dark panel with a glowing cyan edge on "
              "the other holding a small kicker, a big title and one cyan line."),
        scene=TECH_SCENE,
        portrait=("This is a TALL vertical frame filled edge to edge: the subject fills the TOP 55% of the frame "
                  "(a dark panel covers the bottom 40%). Keep the top-left corner calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject sits on the RIGHT 50% of the "
                   "frame (a dark panel covers the left part)."),
        docs=TECH_DOCS, rules=TECH_RULES, seed=82),
    Design(
        id="tech_glass", name="Tech: Glass", draw=thumbtech.draw_glass,
        audiences=("general",), video_types=("tech",),
        fields=("title", "strip", "badge"),
        look=("A modern glassmorphism tech thumbnail: a frosted-glass card over a vivid picture, holding a small "
              "label chip, a white title and a gradient accent line."),
        scene=("ONE sleek, vivid hero shot of what the video is about, as concrete hardware, devices or "
               "objects: photorealistic, rich saturated colours (electric blue, violet, magenta), glowing light "
               "trails and colourful bokeh. Screens show only abstract glowing shapes, never readable words."),
        portrait=("This is a TALL vertical frame filled edge to edge: the subject fills the UPPER 60% of the "
                  "frame; the lower part is a colourful, soft background (a frosted card covers it). Keep the "
                  "top-left corner calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject sits on the RIGHT half; the LEFT "
                   "half is a colourful, soft background (a frosted card covers it)."),
        docs=TECH_DOCS, rules=TECH_RULES, seed=83),
    Design(
        id="tech_spotlight", name="Tech: Spotlight", draw=thumbtech.draw_spotlight,
        audiences=("general",), video_types=("tech",),
        fields=("title", "strip", "badge"),
        look=("A dramatic spotlight tech thumbnail: the subject lit on a dark stage, a glowing neon title "
              "above it and one small label."),
        scene=("The video's subject as concrete hardware, a device or an object, isolated on a dark stage and "
               "lit by one dramatic spotlight from above, a blue rim light, a pure black background, "
               "photorealistic product photography. Screens show only abstract glowing shapes, never readable "
               "words."),
        portrait=("This is a TALL vertical frame filled edge to edge: the subject sits in the LOWER MIDDLE "
                  "(about 40%-85% of the height); the top 35% is pure dark (a glowing title is drawn there)."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the lit subject sits on the RIGHT half; the "
                   "LEFT half is pure dark (a glowing title is drawn there)."),
        docs=TECH_DOCS, rules=TECH_RULES, seed=84),
    # the original, dense tech poster: still selectable on the job page, but out of the automatic
    # rotation (no video type) - at phone size it reads as crowded
    Design(
        id="tech", name="Tech poster (detailed)", draw=thumbmodern.draw_tech,
        audiences=("general",), video_types=(),
        fields=("title", "title_icon", "strip", "line", "split", "badge", "cards", "banner", "banner_icon",
                "tagline"),
        look=("A premium, high-impact cover in the style of a futuristic technology advertising poster (think "
              "product launch ad): dark navy background, electric blue neon light with cyan highlights and "
              "subtle orange accents, ultra-realistic 3D product photography."),
        scene=("ONE hero visual that shows what the video is about - e.g. a premium laptop on a desk next to a "
               "powerful AI server with blue LED lights and glowing cyan light trails between them, a glowing "
               "chip, a phone, a robot arm - whatever the video's subject really is, as concrete hardware or "
               "objects. Photorealistic, cinematic product photography, sharp details, subtle depth of field, "
               "soft cyan reflections. Setting: a modern dark technology lab or server room in deep navy blue, "
               "server racks glowing in the background. Screens show only abstract glowing UI shapes, never "
               "readable words."),
        portrait=("This is a TALL vertical frame filled edge to edge: the hero visual sits in the MIDDLE band "
                  "(about 40%-72% of the height); above it the dark lab continues (ceiling lights, server racks, "
                  "bokeh), below it a reflective desk surface - calm areas where text is drawn afterwards. Keep "
                  "the TOP-LEFT corner calm (the channel brand is placed there)."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the hero visual sits on the RIGHT 45% of the "
                   "frame; the LEFT half is the calm, dark lab (a text column is drawn there). Keep the TOP-LEFT "
                   "corner calm (the channel brand is placed there)."),
        docs={"title": '"title": the product, tool or topic name, 1-3 words, at most 20 characters (e.g. "Local AI Coder").',
              "strip": ('"strip": the core promise, 1-3 words, at most 16 characters, printed huge black on a '
                        'yellow brush stroke (e.g. "Run Offline").'),
              "line": '"line": a follow-up qualifier, 1-3 words, at most 16 characters (e.g. "Air-Gapped").',
              "split": ('"split": two short parts of the closing headline line, each 1-2 words / at most 12 '
                        'characters; the first is printed yellow, the second white with a red underline (e.g. '
                        '["vLLM", "Setup Guide"]).'),
              "badge": ('"badge": {{"icon": one icon from: {icons}, "text": 2-4 words / at most 22 characters}} - '
                        'the single strongest differentiator (e.g. {{"icon": "wifi_off", "text": "No Internet Needed"}}).'),
              "cards": ('"cards": exactly 4 feature cards, each {{"icon": one icon from: {icons}, "text": 2-3 words '
                        '/ at most 24 characters}} - concrete things the video covers (e.g. {{"icon": "shield", '
                        '"text": "Secure & Local"}}). Use 4 different icons.'),
              "banner": ('"banner": 2 lines of at most 26 characters each for the bottom banner - the payoff, the '
                         'second line finishing the first, ending with "!" (e.g. ["Self-Hosted AI Coding", "in '
                         'Restricted Networks!"]).')},
        seed=11),
    Design(
        id="bold", name="Bold", draw=thumbposters.draw_bold,
        audiences=("general", "family"), video_types=ALL_TYPES,
        fields=("title", "strip", "line", "badge"),
        look=("A bold, high-contrast, creator-style YouTube thumbnail: one striking subject, saturated colour, "
              "a huge white headline with a yellow second line and a red label."),
        scene=("ONE striking, emotional hero moment that shows what the video is about, in the video's own "
               "visual style: a big, clear subject (facing the viewer when it is a person or character), bold "
               "saturated colours, dramatic rim light, a simple background."),
        portrait=("This is a TALL vertical frame filled edge to edge: the subject fills the UPPER 55% of the "
                  "frame; the bottom 40% is a calm, darker area (floor, shadow, ground) where a big headline is "
                  "drawn afterwards. Keep the top corners calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject sits on the RIGHT 45%; the LEFT "
                   "half is calm and darker (wall, sky, shadow) where a big headline is drawn afterwards. Keep "
                   "the top corners calm."),
        docs={"title": '"title": the hook in 1-3 punchy words, at most 18 characters (e.g. "Hidden Lake").',
              "strip": '"strip": the payoff in 1-3 words, at most 16 characters (e.g. "Found It").',
              "line": '"line": a short label of 1-3 words, at most 16 characters (e.g. "Day 3").'},
        seed=21),
    Design(
        id="howto", name="How-to", draw=thumbposters.draw_howto,
        audiences=("general",), video_types=("tech", "diy"),
        fields=("title", "strip", "badge", "cards"),
        look="A clear, friendly how-to / tutorial thumbnail: a teal panel with an orange stripe and numbered steps.",
        scene=("The finished result or the key hands-on moment of the video, in the video's own visual style: "
               "the object large and sharp, bright clean even light, a tidy workspace."),
        portrait=("This is a TALL vertical frame filled edge to edge: the subject fills the UPPER 50% of the "
                  "frame (a panel covers the lower half). Keep the top corners calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject sits on the RIGHT 55% of the "
                   "frame (a panel covers the left part). Keep the top-right corner calm."),
        docs={"title": '"title": what is made or done, 1-3 words, at most 20 characters (e.g. "Wooden Shelf").',
              "strip": '"strip": the promise, 1-3 words, at most 16 characters (e.g. "Step By Step").',
              "cards": ('"cards": 3 or 4 steps in order, each {{"icon": one icon from: {icons}, "text": an '
                        'imperative step of 2-3 words / at most 24 characters}} (e.g. {{"icon": "check", "text": '
                        '"Cut The Boards"}}).')},
        seed=31),
    Design(
        id="cinematic", name="Cinematic", draw=thumbposters.draw_cinematic,
        audiences=("general", "family"), video_types=("animated", "real", "diy"),
        fields=("title", "line", "badge", "tagline"),
        look="A cinematic movie-poster thumbnail: moody, atmospheric, a film colour grade, gold lettering.",
        scene=("ONE cinematic, atmospheric key moment of the video in its own visual style: dramatic light, "
               "depth and haze, a rich film colour grade, like a movie-poster still."),
        portrait=("This is a TALL vertical frame filled edge to edge: the subject sits in the MIDDLE (about "
                  "20%-60% of the height); the top 18% and the bottom 38% are calm and dark (sky, shadow, ground) "
                  "where the title is drawn."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the subject on the RIGHT two thirds; the "
                   "lower-left area calm and dark where the title is drawn."),
        docs={"title": '"title": a poster title of 1-3 words, at most 20 characters.',
              "line": '"line": an evocative subtitle, 2-4 words, at most 16 characters.',
              "badge": ('"badge": {{"icon": one icon from: {icons}, "text": 1-3 words / at most 22 characters}} - '
                        'a small label above the title (e.g. {{"icon": "star", "text": "A True Story"}}).')},
        seed=41),
    Design(
        id="kids_bubbly", name="Kids: Bubbly", draw=thumbkids.draw_bubbly,
        audiences=("kids",), video_types=ALL_TYPES,
        fields=("title", "strip", "badge"),
        look=("A joyful, colourful thumbnail for a channel for young children: candy colours, a rainbow, "
              "confetti and bubble letters."),
        scene=("ONE happy, cute moment from the video in its own visual style: the main character(s) big, "
               "smiling and facing the viewer, bright saturated candy colours (pink, yellow, sky blue, lime), "
               "soft sunny light, a simple uncluttered background. Nothing scary, sad or dark."),
        portrait=("This is a TALL vertical frame filled edge to edge: the characters fill the MIDDLE band "
                  "(about 38%-80% of the height); the top 35% is open bright sky or a plain soft background "
                  "(a title is drawn there) and the bottom 15% is calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the characters sit on the RIGHT half; the "
                   "LEFT half is open bright sky or a plain soft background (a title is drawn there)."),
        icons=thumbmodern.KIDS_ICONS, docs=KIDS_DOCS, rules=KIDS_RULES, seed=51),
    Design(
        id="kids_storybook", name="Kids: Storybook", draw=thumbkids.draw_storybook,
        audiences=("kids", "family"), video_types=ALL_TYPES,
        fields=("title", "strip", "badge"),
        look=("A warm picture-book page: sky, a smiling sun and clouds, the picture in a rounded window and the "
              "title on a ribbon."),
        scene=("A warm, cosy storybook moment from the video in its own visual style: the characters big and "
               "smiling, soft friendly colours, gentle light. Nothing scary, sad or dark."),
        portrait=("Only a centred, nearly square part of this tall frame is shown (inside a window), so put the "
                  "characters in the CENTRE of the frame, filling the middle 45% of the height, with a little "
                  "space around them."),
        landscape=("Only the centre of this wide frame is shown (inside a window), so put the characters in "
                   "the CENTRE with a little space around them."),
        icons=thumbmodern.KIDS_ICONS, docs=KIDS_DOCS, rules=KIDS_RULES, seed=61),
    Design(
        id="kids_playground", name="Kids: Playground", draw=thumbkids.draw_playground,
        audiences=("kids",), video_types=ALL_TYPES,
        fields=("title", "strip", "badge"),
        look=("A playful toy-box thumbnail: a polka-dot frame, letters in every colour, a wavy band and a "
              "star-burst badge."),
        scene=("ONE fun, energetic moment from the video in its own visual style: the characters big, smiling "
               "and playing, bright saturated colours, sunny light, a simple background. Nothing scary, sad or "
               "dark."),
        portrait=("This is a TALL vertical frame filled edge to edge: the characters fill the MIDDLE band "
                  "(about 38%-78% of the height); the top 38% is open bright sky or a plain soft background (a "
                  "title is drawn there) and the bottom 15% is calm."),
        landscape=("This is a WIDE 16:9 frame filled edge to edge: the characters sit on the RIGHT half; the "
                   "LEFT half is open bright sky or a plain soft background (a title is drawn there)."),
        icons=thumbmodern.KIDS_ICONS, docs=KIDS_DOCS, rules=KIDS_RULES, seed=71),
)}


def get(design_id: str) -> Design:
    """The design by id; an unknown or empty id (an old plan) is the original tech poster."""
    return DESIGNS.get(design_id or "") or DESIGNS["tech"]


def pool(channel: dict | None) -> list:
    """The design ids a channel's videos rotate through, in rotation order."""
    ch = channel or {}
    audience = str(ch.get("audience") or "general")
    vtype = str(ch.get("video_type") or "animated")
    if audience not in ("kids", "family"):
        audience = "general"
    if vtype not in ALL_TYPES:
        vtype = "animated"
    ids = [d.id for d in DESIGNS.values() if audience in d.audiences and (audience != "general" or vtype in d.video_types)]
    if audience == "family":       # family videos are for everyone: drop the tech-only looks
        ids = [i for i in ids if vtype in DESIGNS[i].video_types] or ids
    return ids or ["bold"]


def listing(channel: dict | None = None) -> list:
    """[{id, name, suggested}] for the job page: the channel's own pool first."""
    own = pool(channel)
    rest = [i for i in DESIGNS if i not in own]
    return [{"id": i, "name": DESIGNS[i].name, "suggested": i in own} for i in own + rest]


_rotation_lock = threading.Lock()


def _rotation_file() -> Path:
    return Path(config.OUTPUT_DIR) / "thumb_design_rotation.json"


def pick(channel: dict | None, key: str = "", avoid: str = "") -> str:
    """The next design in this channel's rotation - never `avoid` (the video's current design) when
    the pool has another - and remember it as the channel's latest."""
    ids = pool(channel)
    key = key or "_default"
    with _rotation_lock:
        f = _rotation_file()
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        last = data.get(key, "")
        i = (ids.index(last) + 1) % len(ids) if last in ids else 0
        choice = ids[i]
        if choice == avoid and len(ids) > 1:
            choice = ids[(i + 1) % len(ids)]
        data[key] = choice
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass                       # the rotation is a nicety; the design is still valid
    return choice


def brief(design_id: str, orient: str) -> dict:
    """The design-specific parts of the LLM prompt: look, scene + composition, and the field list."""
    d = get(design_id)
    icons = ", ".join(d.icons)
    docs = {**FIELD_DOCS, **d.docs}
    fields = "\n".join("  " + docs[f].format(icons=icons) for f in d.fields)
    comp = d.landscape if orient == "landscape" else d.portrait
    return {"look": d.look, "scene": f"{d.scene} {comp} {NO_TEXT}", "fields": fields, "rules": d.rules,
            "icons": icons}


def summary(copy: dict, design_id: str) -> str:
    return thumbmodern.summary(copy, get(design_id).name)


def render(base_jpg, out_jpg, copy: dict, brand: str = "", logo=None, design: str = "tech") -> Path:
    """Draw `design` over a copy of base_jpg and save it as out_jpg (same size, JPEG).

    The base is rendered WITHOUT the channel logo: every design places it itself."""
    copy = thumbmodern.normalize(copy)
    if not copy:
        raise ValueError("no usable poster copy")
    d = get(design)
    with Image.open(base_jpg) as src:
        original = src.convert("RGBA")
    orient = thumbmodern.orientation(original.size)
    if not orient:
        raise ValueError(f"a poster thumbnail needs a 9:16 or 16:9 frame, not {original.width}x{original.height}")
    canvas = ImageOps.fit(original, thumbmodern.canvas_size(original.size, orient), Image.LANCZOS)
    out = d.draw(canvas, copy, brand, logo, orient, random.Random(d.seed)).resize(original.size, Image.LANCZOS)
    out_jpg = Path(out_jpg)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    out.convert("RGB").save(out_jpg, "JPEG", quality=93)
    return out_jpg
