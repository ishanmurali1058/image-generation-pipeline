import json
import math
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Polygon, Rectangle
from PIL import Image

from pipeline.images import generate_from_layout, generate_image
from pipeline.llm import call_llm

from .common import check, check_answer, check_values_in_notes, make_check

WIDTH, HEIGHT, GROUND_Y, WALL_X = 100, 75, 12, 72
RED = "#B03A2E"
LABEL_BOX = {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}
COMMON_FIELDS = ["overlay", "scene", "background", "units", "unknown"]
OVERLAY_FIELDS = {"right_triangle": ["vertical_object", "base", "height", "slant", "angle"],
                  "grid": ["columns", "rows", "square_size"]}
LAYOUT_METHODS = ("controlnet", "edit")
BACKGROUNDS = ("generated", *LAYOUT_METHODS, "drawn")
WALL_WORDS = ("wall", "tower", "building", "house")
FLYING_WORDS = ("kite", "bird", "balloon", "plane")
DEFAULT_LAYOUT = {"wall_x": WALL_X, "ground_y": GROUND_Y, "top_y": HEIGHT - 9}
NO_TEXT = "No text, letters, numbers, signs or writing anywhere."
NO_EXTRAS = f"No ladder, slide, ramp, string, rope, lines or measurements. {NO_TEXT}"
TRIANGLE_EXTRAS = "any ladder, slide, ramp, rope, string, arrow or measurement line"
GRID_EXTRAS = "any grid lines, arrows or measurement lines"

SKY, GROUND, OBJECT, OBJECT_EDGE = "#BFDDF5", "#8FBF5A", "#C9875E", "#5C3A24"
AREA, AREA_EDGE, WINDOW, WINDOW_EDGE = "#E3D3A1", "#6B5B33", "#F2EBC9", "#3B2A1A"

KITE = "#E0573A"
REGION_SIZE = (64, 48)
MIN_REGIONS = 0.75
MIN_TARGET = 0.7
BLANK_LEVEL = 8
MIN_DETAIL = 0.03
TEXTURE_SIZE = (256, 192)
TEXTURE_LEVEL = 6
CROP_SIZE = (30, 24)

JUDGE_PROMPT = """You check pictures for school questions. The picture is a scene with measurement lines and labels drawn on top.
Reply with ONLY a JSON object, no other text:
{"description": "two sentences on what you see", "aligned": true or false,
 "other_text": "any text in the scene itself, ignoring the measurement labels, or an empty string",
 "defects": ["visible drawing errors in the scene, such as distorted people or merged objects"]}"""

LOCATE_PROMPT = """You find positions in a picture. Give positions as fractions: across from 0 (left edge) to 1 (right edge), and up from 0 (bottom edge) to 1 (top edge).
Reply with ONLY a JSON object, no other text:
{"left_edge": how far across the left side of the object is, "ground": how far up the ground is where the object stands, "top": how far up the top of the object is}"""

SCENE_PROMPT = """You check background pictures for school questions, before any measurements are drawn on them.
Reply with ONLY a JSON object, no other text:
{"description": "two sentences on what you see", "object_shown": true or false,
 "extra_objects": ["each extra object you see, from the list in the message"],
 "other_text": "any text, letters or numbers you see, or an empty string",
 "defects": ["visible drawing errors, such as distorted objects or merged shapes"]}"""

CROP_PROMPT = """You answer one yes-or-no question about a small part of a picture.
Reply with ONLY a JSON object, no other text:
{"answer": true or false, "reason": "one short sentence"}"""


def solve_triangle(spec): #works out the base, height, slant and angle of a right triangle from the given spec
    base, height, slant, angle = (spec[key] for key in ("base", "height", "slant", "angle"))
    if angle is not None:
        if not 0 < angle < 90:
            raise ValueError("the angle must be between 0 and 90 degrees")
        radians = math.radians(angle)
        if slant:
            base, height = slant * math.cos(radians), slant * math.sin(radians)
        elif base:
            height = base * math.tan(radians)
        elif height:
            base = height / math.tan(radians)
        else:
            raise ValueError("an angle alone does not fix the triangle's size; give a length too")
    elif base and slant and slant > base:
        height = math.sqrt(slant ** 2 - base ** 2)
    elif height and slant and slant > height:
        base = math.sqrt(slant ** 2 - height ** 2)
    elif not (base and height):
        raise ValueError("need the angle and one length, or two lengths with the slant the longest")

    if base <= 0 or height <= 0:
        raise ValueError("lengths must be positive")
    return {"base": base, "height": height, "slant": math.hypot(base, height),
            "angle": math.degrees(math.atan2(height, base))}

def grid_size(spec): #gives the length and width of a grid from the given spec
    return spec["columns"] * spec["square_size"], spec["rows"] * spec["square_size"]

def unknown_value(spec): #gives the value of the unknown quantity in the spec and checks that it is a valid unknown
    unknown = spec["unknown"]
    if spec["overlay"] == "right_triangle":
        values = solve_triangle(spec)
    else:
        width, length = grid_size(spec)
        if width <= 0 or length <= 0:
            raise ValueError("columns, rows and square_size must be positive")
        values = {"area": width * length, "perimeter": 2 * (width + length)}
    if unknown is not None and unknown not in values:
        raise ValueError(f"unknown must be one of {list(values)} or null")
    return values.get(unknown)

def check_spec(plan, question): #the checks done on the spec before drawing
    spec = plan["spec"]
    missing = [key for key in COMMON_FIELDS + OVERLAY_FIELDS.get(spec.get("overlay"), []) if key not in spec]
    if spec.get("overlay") not in OVERLAY_FIELDS or missing or spec.get("background") not in BACKGROUNDS:
        return [make_check("spec_format", "fail", "use the layered spec format: overlay right_triangle or grid, "
                                                  f"background generated or drawn; missing fields {missing}")]
    if "dashed" in spec and not isinstance(spec["dashed"], bool):
        return [make_check("spec_format", "fail", "dashed must be true or false")]
    if spec.get("target") is not None and not isinstance(spec["target"], str):
        return [make_check("spec_format", "fail", "target must be text, such as \"window sill\", or null")]
    try:
        value = unknown_value(spec)
    except (ValueError, TypeError) as error:
        return [make_check("spec_format", "fail", str(error))]

    checks = [make_check("spec_format", "pass", "the spec is a valid layered figure")]
    unknown = spec["unknown"]
    if unknown is None:
        checks.append(make_check("answer_consistency", "skipped", "the figure has no unknown"))
    else:
        if spec["overlay"] == "right_triangle":
            checks.append(check("unknown_hidden", spec[unknown] is None,
                                f"the unknown {unknown} has no value, so it is labelled '?'",
                                f"the unknown {unknown} is given the value {spec[unknown]}, which would show the answer"))
        checks.append(check_answer(question, value, f"the {unknown} worked out from the figure"))

    if spec["overlay"] == "right_triangle":
        given = [spec[key] for key in ("base", "height", "slant", "angle") if spec[key] is not None]
    else:
        given = list(grid_size(spec))
    checks.append(check_values_in_notes(given, question))
    return checks

def has_word(spec, words): #checks whether the vertical object's name contains any of the given words
    return any(word in (spec.get("vertical_object") or "").lower() for word in words)

def target_of(spec): #what the slanted line must reach: the spec's target, or the object itself for a kite; None if nothing particular
    if spec["overlay"] != "right_triangle":
        return None
    if spec.get("target"):
        return spec["target"].strip().lower()
    if has_word(spec, FLYING_WORDS):
        return spec["vertical_object"].strip().lower()
    return None

def has_window(spec): #whether the slanted line must reach a window
    target = target_of(spec) or ""
    return "window" in target or "sill" in target

def scene_layout(spec): #the fixed positions used by layout and drawn scenes, kept lower for a window so the window fits on the wall
    if spec["overlay"] == "right_triangle" and has_window(spec):
        return dict(DEFAULT_LAYOUT, top_y=HEIGHT - 16)
    return DEFAULT_LAYOUT

def triangle_points(spec, layout): #works out where the triangle's foot and top go on the drawing grid
    solved = solve_triangle(spec)
    wall_x, ground_y = layout["wall_x"], layout["ground_y"]
    scale = min((wall_x - 8) / solved["base"], (layout["top_y"] - ground_y) / solved["height"])
    foot = (wall_x - solved["base"] * scale, ground_y)
    top = (wall_x, ground_y + solved["height"] * scale)
    return foot, top, solved

def grid_box(spec): #works out where the grid sits on the drawing grid
    columns, rows = spec["columns"], spec["rows"]
    cell = min(80 / columns, 58 / rows)
    left, bottom = (WIDTH - columns * cell) / 2, (HEIGHT - rows * cell) / 2 + 3
    return left, bottom, cell

def draw_shapes(ax, spec): #draws the plain shapes shared by the layout and the drawn scene, and returns where the object and target are
    if spec["overlay"] == "grid":
        left, bottom, cell = grid_box(spec)
        right, upper = left + spec["columns"] * cell, bottom + spec["rows"] * cell
        ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, color=GROUND))
        ax.add_patch(Rectangle((left, bottom), right - left, upper - bottom, facecolor=AREA, edgecolor=AREA_EDGE, linewidth=2))
        return {"object_box": (left, bottom, right, upper), "target_box": None}

    ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, color=SKY))
    ax.add_patch(Rectangle((0, 0), WIDTH, GROUND_Y, color=GROUND))
    _, top, _ = triangle_points(spec, scene_layout(spec))
    target = target_of(spec) or ""

    if has_word(spec, FLYING_WORDS):
        x, y = top
        ax.add_patch(Polygon([(x, y + 6), (x + 4, y), (x, y - 6), (x - 4, y)], facecolor=KITE, edgecolor=OBJECT_EDGE, linewidth=2))
        box = (x - 4, y - 6, x + 4, y + 6)
        return {"object_box": box, "target_box": box}

    window = has_window(spec)
    width = 14 if has_word(spec, WALL_WORDS) or window else 5
    if "top" in target:
        top_y = top[1]
    elif has_word(spec, WALL_WORDS) or window:
        top_y = HEIGHT - 4
    else:
        top_y = min(top[1] + 3, HEIGHT - 2)
    ax.add_patch(Rectangle((WALL_X, GROUND_Y), width, top_y - GROUND_Y, facecolor=OBJECT, edgecolor=OBJECT_EDGE, linewidth=2))
    info = {"object_box": (WALL_X, GROUND_Y, WALL_X + width, top_y), "target_box": None}

    if window:
        ax.add_patch(Rectangle((WALL_X + 2, top[1]), 8, 7, facecolor=WINDOW, edgecolor=WINDOW_EDGE, linewidth=2))
        info["target_box"] = (WALL_X + 2, top[1], WALL_X + 10, top[1] + 7)
    elif "top" in target:
        info["target_box"] = (WALL_X, top[1] - 4, WALL_X + width, top[1] + 4)
    return info

def layout_problems(ax, info): #lists anything in the layout that must not be there: text, lines, or an object outside the picture
    problems = []
    if ax.texts:
        problems.append(f"it contains {len(ax.texts)} piece(s) of text")
    if ax.lines:
        problems.append(f"it contains {len(ax.lines)} line(s)")
    x0, y0, x1, y1 = info["object_box"]
    if x0 < 0 or y0 < 0 or x1 > WIDTH or y1 > HEIGHT:
        problems.append("the object runs off the edge of the picture")
    return problems

def draw_layout(spec, path): #draws the label-free layout that the image-to-image model follows, and checks it before it is used
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    try:
        info = draw_shapes(ax, spec)
        problems = layout_problems(ax, info)
        fig.savefig(path, dpi=128)
    finally:
        plt.close(fig)
    return info, problems

def is_blank(path): #whether an image is almost one colour, which is what a safety-blocked image looks like
    return float(np.array(Image.open(path).convert("L")).std()) < BLANK_LEVEL

def region_labels(sketch_path): #which flat region of the sketch (sky, ground, wall, window, kite or area) each small-size pixel belongs to
    palette = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (SKY, GROUND, OBJECT, WINDOW, AREA, KITE)])
    pixels = np.array(Image.open(sketch_path).convert("RGB").resize(REGION_SIZE, Image.NEAREST)).astype(int)
    distance = ((pixels[:, :, None, :] - palette[None, None, :, :]) ** 2).sum(axis=3)
    return distance.argmin(axis=2)

def box_mask(box, margin=4): #turns a box on the drawing grid into a mask over the small-size picture
    mask = np.zeros((REGION_SIZE[1], REGION_SIZE[0]), dtype=bool)
    x0, y0, x1, y1 = box
    col = lambda x: int(round(min(max(x, 0), WIDTH) / WIDTH * REGION_SIZE[0]))
    row = lambda y: int(round((1 - min(max(y, 0), HEIGHT) / HEIGHT) * REGION_SIZE[1]))
    mask[row(y1 + margin):row(y0 - margin), col(x0 - margin):col(x1 + margin)] = True
    return mask

def region_match(sketch_path, scene_path, box=None): #how well the scene's colours still separate the sketch's regions: 1 is perfect, and about 1 divided by the number of regions is chance
    labels = region_labels(sketch_path)
    colours = np.array(Image.open(scene_path).convert("RGB").resize(REGION_SIZE, Image.BOX)).astype(float)
    regions = [r for r in np.unique(labels) if (labels == r).sum() >= 4]
    if len(regions) < 2:
        return None
    means = np.array([colours[labels == r].mean(axis=0) for r in regions])
    nearest = np.array(regions)[((colours[:, :, None, :] - means[None, None, :, :]) ** 2).sum(axis=3).argmin(axis=2)]
    area = box_mask(box) if box else np.ones(labels.shape, dtype=bool)
    recalls = [(nearest[(labels == r) & area] == r).mean() for r in regions if ((labels == r) & area).sum() >= 2]
    return float(np.mean(recalls)) if len(recalls) >= 2 else None

def layout_prompt(spec, method): #the prompt sent with the layout: for the ControlNet a scene description, for the editing model an instruction to restyle the sketch without moving anything
    triangle = spec["overlay"] == "right_triangle"
    flying = triangle and has_word(spec, FLYING_WORDS)
    if method == "edit":
        if not triangle:
            shapes = (f"the green area is grass, and the light rectangle is {spec['scene']}, seen straight down from above like a map; "
                      "it stays a rectangle with straight edges and square corners")
            banned = NO_TEXT
        else:
            thing = (f"the red diamond is a {spec['vertical_object']} flying in the sky" if flying
                     else f"the brown shape is a {spec['vertical_object']}")
            if has_window(spec):
                thing += ", and the small light rectangle on it is a window"
            shapes = f"the blue area is the sky, the green strip is grass, {thing}"
            banned = f"No people, animals, ladders, slides, ramps, strings, ropes, lines, arrows or measurements. {NO_TEXT}"
        return ("Turn this flat, simple sketch into a detailed, colourful children's book illustration. "
                "Keep the composition exactly the same: every shape keeps its exact position, size and outline, "
                f"and the horizon stays where it is. In the sketch, {shapes}. "
                f"Add natural texture and detail inside each shape, but add nothing new. {banned}")

    keep = "Keep the picture's layout exactly: the sky, the ground line and every shape stay where they are."
    style = "Flat, colourful children's book illustration."
    if not triangle:
        return (f"{spec['scene']} Seen straight down from above, like a map, with the area exactly filling the light rectangle, "
                "a rectangle with straight edges and square corners. "
                f"{keep} {style} No people. {NO_TEXT}")
    if flying:
        prompt = f"A {spec['vertical_object']} flying where the red diamond is, high in a clear blue sky above flat green grass. {keep}"
    else:
        prompt = (f"A {spec['vertical_object']} where the brown shape is, standing on flat green grass under a clear blue sky, "
                  f"seen from the side. {keep}")
    if has_window(spec):
        prompt += " The small light rectangle is a window."
    return f"{prompt} {style} No people or animals. {NO_EXTRAS}"

def flat_inside(sketch_path): #which pixels sit well inside one flat colour of the sketch, away from every shape's outline
    pixels = np.array(Image.open(sketch_path).convert("RGB").resize(TEXTURE_SIZE, Image.NEAREST)).astype(int)
    key = pixels[:, :, 0] * 65536 + pixels[:, :, 1] * 256 + pixels[:, :, 2]
    padded = np.pad(key, 2, mode="edge")
    inside = np.ones(key.shape, dtype=bool)
    for dy in range(5):
        for dx in range(5):
            inside &= padded[dy:dy + key.shape[0], dx:dx + key.shape[1]] == key
    return inside

def detail(sketch_path, scene_path): #how much texture the scene has inside the sketch's flat shapes: the share of those pixels with a clear change in brightness to their neighbours
    grey = np.array(Image.open(scene_path).convert("L").resize(TEXTURE_SIZE, Image.BOX)).astype(float)
    change = np.zeros(grey.shape)
    change[:-1, :-1] = np.abs(np.diff(grey, axis=0))[:, :-1] + np.abs(np.diff(grey, axis=1))[:-1, :]
    inside = flat_inside(sketch_path)
    inside[-1, :] = inside[:, -1] = False
    return float((change[inside] > TEXTURE_LEVEL).mean())

def candidate_score(sketch_path, scene_path, target_box): #how well one candidate kept the layout: whether it passes both region checks, and its worst margin
    margins = []
    for box, needed in ((None, MIN_REGIONS), (target_box, MIN_TARGET)):
        if box is None and needed == MIN_TARGET:
            continue
        match = region_match(sketch_path, scene_path, box)
        if match is not None:
            margins.append(match - needed)
    worst = min(margins) if margins else -1.0
    return worst >= 0, worst

def illustrated(sketch_path, scene_path): #whether the scene added enough detail over the flat sketch to look like an illustration, and the two detail values
    added = detail(sketch_path, scene_path)
    return added >= MIN_DETAIL, added

def scene_from_layout(ax, spec, base, method): #draws the layout, has the ControlNet or editing model turn it into scenes, keeps the most illustrated candidate that kept the layout, and places it on the drawing grid
    sketch_path, scene_path = Path(f"{base}-sketch.png"), Path(f"{base}-scene.png")
    info, problems = draw_layout(spec, sketch_path)
    if problems:
        raise ValueError(f"layout_clean: the layout cannot be used because {'; '.join(problems)}")

    try:
        result = generate_from_layout(layout_prompt(spec, method), sketch_path, method)
    except Exception as error:
        raise ValueError(f"image generation from the layout failed: {error}") from error

    ranked, scores = [], []
    with tempfile.TemporaryDirectory() as folder:
        for image, flagged, name in zip(result["images"], result["flags"], result["labels"]):
            path = Path(folder) / f"{name.replace(' ', '-')}.png"
            image.save(path)
            if flagged or is_blank(path):
                scores.append(f"{name}: flagged or blank")
                continue
            keeps, worst = candidate_score(sketch_path, path, info["target_box"])
            looks_drawn, added = illustrated(sketch_path, path)
            scores.append(f"{name}: {'keeps' if keeps else 'does not keep'} the layout ({worst:+.2f}), "
                          f"{'illustrated' if looks_drawn else 'too close to the sketch'} (detail {added:+.2f})")
            ranked.append(((keeps and looks_drawn, keeps, added if keeps else worst), image, flagged))
    if ranked:
        _, chosen, flagged = max(ranked, key=lambda entry: entry[0])
    else:
        chosen, flagged = result["images"][0], result["flags"][0]
    chosen.save(scene_path)

    ax.imshow(Image.open(scene_path), extent=[0, WIDTH, 0, HEIGHT], aspect="auto")
    return {"cost": result["cost"], "layout": scene_layout(spec), "flagged": flagged, "candidates": scores,
            "sketch": str(sketch_path), "scene": str(scene_path), "target_box": info["target_box"]}

def draw_scene(ax, spec, base): #draws the background: plain shapes by code, an image-to-image scene from a layout, or a text-to-image scene
    if spec["background"] == "drawn":
        info = draw_shapes(ax, spec)
        return {"cost": 0.0, "layout": scene_layout(spec), "target_box": info["target_box"]}
    if spec["background"] in LAYOUT_METHODS:
        return scene_from_layout(ax, spec, base, spec["background"])

    triangle = spec["overlay"] == "right_triangle"
    if triangle:
        layout = (f"A single tall {spec['vertical_object']} stands upright on flat ground in the right half of the picture, "
                  "seen from the side, with plenty of open ground to its left and nothing leaning on it.")
    else:
        layout = "A top-down view, with the area filling the middle of the picture."
    prompt = f"{spec['scene']} {layout} Flat, colourful children's book illustration. {NO_EXTRAS}"

    scene_path = Path(f"{base}-scene.png")
    try:
        result = generate_image(prompt, scene_path)
    except Exception as error:
        raise ValueError(f"image generation failed: {error}") from error
    ax.imshow(Image.open(scene_path), extent=[0, WIDTH, 0, HEIGHT], aspect="auto")
    scene = {"cost": result["cost"], "layout": DEFAULT_LAYOUT, "flagged": result["safety_flagged"], "scene": str(scene_path)}
    if triangle:
        located = call_llm(LOCATE_PROMPT, f"The object is the {spec['vertical_object']}.", max_tokens=1000,
                           image_path=scene_path)
        scene["cost"] += located["cost"]
        scene["layout"] = read_layout(located["text"])
    return scene

def read_layout(text): #reads Claude's positions, checks their sensibility and converts them to the drawing grid
    try:
        found = json.loads(text[text.find("{"):text.rfind("}") + 1])
        x, ground, top = float(found["left_edge"]), float(found["ground"]), float(found["top"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return DEFAULT_LAYOUT
    if not (0.3 <= x <= 0.95 and 0.02 <= ground <= 0.45 and top >= ground + 0.25):
        return DEFAULT_LAYOUT
    return {"wall_x": x * WIDTH, "ground_y": ground * HEIGHT, "top_y": min(top, 0.95) * HEIGHT}

def label(ax, x, y, text): #writes a label at the centre of a white box
    ax.text(x, y, text, ha="center", va="center", fontsize=14, bbox=LABEL_BOX)

def label_text(spec, key): #writes all measurement's labels
    if spec["unknown"] == key:
        return "?"
    if spec[key] is None:
        return None
    return f"{spec[key]:g}°" if key == "angle" else f"{spec[key]:g} {spec['units']}"

def draw_triangle(ax, spec, layout): #draws the right triangle at the layout positions
    foot, top, solved = triangle_points(spec, layout)
    wall_x, ground_y = layout["wall_x"], layout["ground_y"]

    ax.plot([foot[0], wall_x, wall_x], [ground_y, ground_y, top[1]], color=RED, linewidth=3)
    if spec.get("dashed") is True:
        ax.plot([foot[0], top[0]], [foot[1], top[1]], color=RED, linewidth=2.5, linestyle="--")
    else:
        ax.plot([foot[0], top[0]], [foot[1], top[1]], color="#6E4B2A", linewidth=5)
    ax.plot([wall_x - 3, wall_x - 3, wall_x], [ground_y, ground_y + 3, ground_y + 3], color=RED, linewidth=1.5)

    if label_text(spec, "angle"):
        ax.add_patch(Arc(foot, 14, 14, theta1=0, theta2=solved["angle"], color=RED, linewidth=2))
        middle = math.radians(solved["angle"] / 2)
        label(ax, foot[0] + 12 * math.cos(middle), foot[1] + 12 * math.sin(middle), label_text(spec, "angle"))

    positions = {"base": ((foot[0] + wall_x) / 2, ground_y - 5),
                 "height": (wall_x + 7, (ground_y + top[1]) / 2),
                 "slant": ((foot[0] + top[0]) / 2 - 4, (foot[1] + top[1]) / 2 + 4)}
    for key, (x, y) in positions.items():
        if label_text(spec, key):
            label(ax, x, y, label_text(spec, key))
    return {"foot": list(foot), "top": list(top)}

def draw_grid(ax, spec): #draws the grid of squares
    columns, rows = spec["columns"], spec["rows"]
    left, bottom, cell = grid_box(spec)
    for i in range(columns + 1):
        ax.plot([left + i * cell] * 2, [bottom, bottom + rows * cell], color="#333333", linewidth=1.2)
    for j in range(rows + 1):
        ax.plot([left, left + columns * cell], [bottom + j * cell] * 2, color="#333333", linewidth=1.2)
    ax.add_patch(Rectangle((left, bottom), columns * cell, rows * cell, fill=False, edgecolor=RED, linewidth=3))
    size = f"{spec['square_size']:g} {spec['units']}"
    label(ax, WIDTH / 2, bottom - 5, f"Each square is {size} × {size}")

def render(spec, png_path, svg_path): #draws the scene and figure as one PNG; the sketch and raw scene it was built from go in an intermediate folder
    folder = Path(png_path).parent / "intermediate"
    folder.mkdir(exist_ok=True)
    base = folder / Path(png_path).stem

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    try:
        scene = draw_scene(ax, spec, base)
        details = {"cost": scene["cost"], "scene": scene.get("scene"), "sketch": scene.get("sketch"),
                   "scene_flagged": scene.get("flagged", False), "target_box": scene.get("target_box"),
                   "candidates": scene.get("candidates", [])}
        if spec["overlay"] == "right_triangle":
            details["drawn_points"] = draw_triangle(ax, spec, scene["layout"])
        else:
            draw_grid(ax, spec)
        fig.savefig(png_path, dpi=128)
    finally:
        plt.close(fig)
    return details

def scene_check(name, ok, pass_detail, fail_detail): #a check on the scene itself, fixed by drawing a new scene with the same plan
    result = check(name, ok, pass_detail, fail_detail)
    result["fix"] = "redraw"
    return result

def read_reply(text): #reads the JSON object from a judge's reply, or None
    try:
        return json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return None

def ask_about_crop(image_path, box, question): #crops a small area around a box and asks the judge one yes-or-no question about it
    image = Image.open(image_path).convert("RGB")
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half_w, half_h = CROP_SIZE[0] / 2, CROP_SIZE[1] / 2
    left = min(max(cx - half_w, 0), WIDTH - CROP_SIZE[0])
    bottom = min(max(cy - half_h, 0), HEIGHT - CROP_SIZE[1])
    px = lambda x: int(round(x / WIDTH * image.width))
    py = lambda y: int(round((1 - y / HEIGHT) * image.height))
    crop = image.crop((px(left), py(bottom + CROP_SIZE[1]), px(left + CROP_SIZE[0]), py(bottom)))
    with tempfile.TemporaryDirectory() as folder:
        crop_path = Path(folder) / "crop.png"
        crop.save(crop_path)
        result = call_llm(CROP_PROMPT, question, max_tokens=800, image_path=crop_path)
    reply = read_reply(result["text"]) or {}
    return reply.get("answer"), reply.get("reason", "no usable reply"), result["cost"]

def slant_name(spec): #how the judge should recognise the code's slanted line
    if spec.get("dashed") is True:
        return "dashed red line"
    return "thick brown slanted line"

def basic_scene_checks(files): #free checks on the raw scene: the safety checker, and that the scene is not blank
    scene = files.get("scene")
    return [
        scene_check("safety", not files.get("scene_flagged"), "the safety checker did not flag the scene",
                    "the safety checker flagged the scene"),
        scene_check("scene_not_blank", bool(scene) and not is_blank(scene), "the scene is a real picture",
                    "the scene is blank or almost one colour"),
    ]

def layout_scene_checks(spec, files): #free checks comparing the raw scene with the layout it was drawn from
    checks = [make_check("layout_clean", "pass", "the layout had no text or lines, and fitted the picture")]
    if files.get("candidates"):
        checks.append(make_check("best_candidate", "pass", "; ".join(files["candidates"])))
    match = region_match(files["sketch"], files["scene"])
    checks.append(scene_check("structure_kept", match is not None and match >= MIN_REGIONS,
                              f"the scene kept the layout's regions in place ({match:.0%} matched)" if match is not None else "",
                              "the scene did not keep the layout's regions in place"
                              + (f" ({match:.0%} matched, {MIN_REGIONS:.0%} needed)" if match is not None else "")))
    looks_drawn, added = illustrated(files["sketch"], files["scene"])
    checks.append(scene_check("scene_illustrated", looks_drawn,
                              f"the scene added detail over the sketch ({added:+.2f})",
                              f"the scene is too close to the flat sketch to look illustrated ({added:+.2f}); "
                              "the model barely changed the sketch"))
    if files.get("target_box"):
        match = region_match(files["sketch"], files["scene"], files["target_box"])
        checks.append(scene_check("target_kept", match is not None and match >= MIN_TARGET,
                                  f"the scene kept the {target_of(spec)} in place ({match:.0%} matched)" if match is not None else "",
                                  f"the scene did not keep the {target_of(spec)} in place"
                                  + (f" ({match:.0%} matched, {MIN_TARGET:.0%} needed)" if match is not None else "")))
    return checks

def scene_judge_checks(spec, files): #asks the judge about the raw scene, before anything is drawn on it
    if spec["overlay"] == "right_triangle":
        thing = f"a {spec['vertical_object']}"
    else:
        thing = f"an area seen from above, as described: {spec['scene']}"
    extras = TRIANGLE_EXTRAS if spec["overlay"] == "right_triangle" else GRID_EXTRAS
    result = call_llm(SCENE_PROMPT, f"The picture should show {thing}. Set object_shown to whether it clearly does. "
                                    f"Extra objects to list: {extras}.", max_tokens=1500, image_path=files["scene"])
    report = read_reply(result["text"])
    described = scene_check("judge_description", report is not None, (report or {}).get("description", ""),
                            f"the judge's reply was not valid JSON: {result['text'][:200]!r}")
    described["cost"] = result["cost"]
    if report is None:
        return [described]
    return [
        described,
        scene_check("object_correct", report.get("object_shown") is True, f"the scene shows {thing}",
                    f"the scene does not clearly show {thing}"),
        scene_check("no_extra_objects", not report.get("extra_objects"), "the scene has none of the objects the code draws itself",
                    f"the scene has objects the code draws itself: {report.get('extra_objects')}"),
        scene_check("no_text_in_scene", not (report.get("other_text") or "").strip(), "the judge sees no text in the scene",
                    f"the judge sees text in the scene: '{report.get('other_text')}'"),
        scene_check("no_visible_defects", not report.get("defects"), "the judge sees no drawing errors",
                    f"the judge sees drawing errors: {report.get('defects')}"),
    ]

def target_correct_check(spec, files): #asks the judge whether the small area where the target should be really shows it
    target = target_of(spec)
    answer, reason, cost = ask_about_crop(files["scene"], files["target_box"], f"Does this picture show a {target}?")
    result = scene_check("target_correct", answer is True, f"the judge sees a {target} where it should be: {reason}",
                         f"the judge does not see a {target} where it should be: {reason}")
    result["cost"] = cost
    return result

def reaches_target_check(spec, files): #asks the judge whether the code's slanted line really ends at the target
    target = target_of(spec)
    x, y = files["drawn_points"]["top"]
    question = f"Does the end of the {slant_name(spec)} touch the {target}?"
    answer, reason, cost = ask_about_crop(files["png"], (x, y, x, y), question)
    result = scene_check("reaches_target", answer is True, f"the {slant_name(spec)} ends at the {target}: {reason}",
                         f"the {slant_name(spec)} does not end at the {target}: {reason}")
    result["cost"] = cost
    return result

def check_render(plan, files, question=None): #measures the drawn figure, then checks the scene: free checks first, the judge only if they pass
    spec = plan["spec"]
    checks = []
    if spec["overlay"] == "right_triangle":
        foot, top = files["drawn_points"]["foot"], files["drawn_points"]["top"]
        drawn = math.degrees(math.atan2(top[1] - foot[1], top[0] - foot[0]))
        expected = solve_triangle(spec)["angle"]
        checks.append(check("drawn_matches_spec", abs(drawn - expected) < 0.5,
                            f"the drawn angle is {drawn:.1f}°, matching the figure",
                            f"the drawn angle is {drawn:.1f}°, but the figure needs {expected:.1f}°"))
    if spec["background"] == "drawn":
        return checks

    failed = lambda: any(c["result"] == "fail" for c in checks)
    checks.extend(basic_scene_checks(files))
    if spec["background"] in LAYOUT_METHODS and not failed():
        checks.extend(layout_scene_checks(spec, files))
    if failed():
        return checks

    if spec["background"] in LAYOUT_METHODS:
        checks.extend(scene_judge_checks(spec, files))
        if files.get("target_box") and not failed():
            checks.append(target_correct_check(spec, files))
    else:
        checks.extend(judge_checks(plan, files))
    if target_of(spec) and spec["overlay"] == "right_triangle" and not failed():
        checks.append(reaches_target_check(spec, files))
    return checks

def judge_checks(plan, files): #asks the judge LLM whether the figure lines up with the text-to-image scene, and whether the scene has any defects or text
    spec = plan["spec"]
    target = f"the {spec['vertical_object']} and the ground" if spec["overlay"] == "right_triangle" else "the area shown"
    result = call_llm(JUDGE_PROMPT, f"Set aligned to whether the drawn figure lines up with {target}.",
                      max_tokens=1500, image_path=files["png"])
    report = read_reply(result["text"])
    described = scene_check("judge_description", report is not None, (report or {}).get("description", ""),
                            f"the judge's reply was not valid JSON: {result['text'][:200]!r}")
    described["cost"] = result["cost"]
    if report is None:
        return [described]
    return [
        described,
        scene_check("overlay_aligned", report.get("aligned") is True, "the figure lines up with the scene",
                    "the figure does not line up with the scene"),
        scene_check("no_text_in_scene", not (report.get("other_text") or "").strip(), "the judge sees no text in the scene",
                    f"the judge sees text in the scene: '{report.get('other_text')}'"),
        scene_check("no_visible_defects", not report.get("defects"), "the judge sees no drawing errors",
                    f"the judge sees drawing errors: {report.get('defects')}"),
    ]