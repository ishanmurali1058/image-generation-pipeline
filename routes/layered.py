import json
import math
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Polygon, Rectangle
from PIL import Image

from pipeline.figure import FigureError, angle_at, measure, solve
from pipeline.images import edit_image, generate_image
from pipeline.llm import call_llm

from .common import check, check_answer, check_values_in_notes, make_check

WIDTH, HEIGHT, GROUND_Y = 100, 75, 12
SIDE_FRAME = (10, 90, GROUND_Y, HEIGHT - 9)
ROOM_ABOVE = 16
TOP_FRAME = (10, 90, 14, 68)
RED, BROWN = "#B03A2E", "#6E4B2A"
LABEL_BOX = {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}
BACKGROUNDS = ("generated", "edit", "drawn")
SEGMENT_STYLES = ("measure", "sight", "object")
ANCHOR_POINTS = {"upright": 2, "point": 1, "span": 2, "region": None, "round": 1}
SIDE_ONLY = ("upright", "span")
UPRIGHT_WIDTHS = {"narrow": 3, "medium": 8, "wide": 16}
PEOPLE_WORDS = ("person", "man", "woman", "boy", "girl", "child", "people", "observer", "animal", "bird", "dog", "cow")
NO_TEXT = "No text, letters, numbers, signs or writing anywhere."

SKY, GROUND, OBJECT, OBJECT_EDGE = "#BFDDF5", "#8FBF5A", "#C9875E", "#5C3A24"
AREA, AREA_EDGE, WINDOW, WINDOW_EDGE = "#E3D3A1", "#6B5B33", "#F2EBC9", "#3B2A1A"
MARKER, WATER, WATER_EDGE = "#E0573A", "#5B9BD5", "#2E5E8C"
PALETTE = (SKY, GROUND, OBJECT, WINDOW, AREA, MARKER, WATER)

COARSE_SIZE = (64, 48)
ALIGN_SIZE = (128, 96)
CENTRE = (WIDTH / 2, HEIGHT / 2)
ZOOMS = (0.8, 1.2)
MAX_SHIFT = 12
MIN_MATCH = 0.6
MAX_OFFSET = 2.0
TIE = 0.01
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

LOCATE_PROMPT = """You find one object in a picture. Give positions as fractions: across from 0 (left edge) to 1 (right edge), and up from 0 (bottom edge) to 1 (top edge).
Reply with ONLY a JSON object, no other text:
{"left": left side of the object, "right": right side, "bottom": bottom of the object, "top": top of the object}"""

SCENE_PROMPT = """You check background pictures for school questions, before any measurements are drawn on them.
Reply with ONLY a JSON object, no other text:
{"description": "two sentences on what you see",
 "missing": ["each object from the message's list that the picture does not clearly show"],
 "extra_objects": ["each extra object you see, from the message's list of things that must not appear"],
 "other_text": "any text, letters or numbers you see, or an empty string",
 "defects": ["visible drawing errors, such as distorted objects or merged shapes"]}"""

CROP_PROMPT = """You answer one yes-or-no question about a small part of a picture.
Reply with ONLY a JSON object, no other text:
{"answer": true or false, "reason": "one short sentence"}"""


def spec_problems(spec): #lists everything wrong with the parts of a layered spec the solver does not check
    problems = []
    for key in ("view", "points", "facts", "segments", "anchors", "scene", "background", "units", "unknown"):
        if key not in spec:
            problems.append(f"missing field {key}")
    if problems:
        return problems
    points = spec["points"] if isinstance(spec["points"], list) else []
    if not isinstance(spec["facts"], list):
        problems.append("facts must be a list of facts")
    if spec["background"] not in BACKGROUNDS:
        problems.append(f"background must be one of {list(BACKGROUNDS)}")
    for segment in spec["segments"] if isinstance(spec["segments"], list) else [None]:
        ends = segment.get("points") if isinstance(segment, dict) else None
        if not isinstance(ends, list) or len(ends) != 2 or any(p not in points for p in ends):
            problems.append(f"each segment needs \"points\": two point names from the points list, but got {segment}")
        elif segment.get("style", "measure") not in SEGMENT_STYLES:
            problems.append(f"segment {ends} has style {segment.get('style')!r}; use one of {list(SEGMENT_STYLES)}")
    if not isinstance(spec["anchors"], list) or not spec["anchors"]:
        problems.append("anchors must list at least one object in the scene, such as a tower, kite or park")
    centres = {c.get("centre") for c in spec.get("circles") or [] if isinstance(c, dict)}
    for anchor in spec["anchors"] if isinstance(spec["anchors"], list) else []:
        kind, names = anchor.get("kind"), anchor.get("points") if isinstance(anchor, dict) else None
        if not isinstance(anchor, dict) or not isinstance(anchor.get("object"), str) or kind not in ANCHOR_POINTS:
            problems.append(f"each anchor needs \"object\" and \"kind\" (one of {list(ANCHOR_POINTS)}), but got {anchor}")
        elif not isinstance(names, list) or any(p not in points for p in names):
            problems.append(f"the {anchor['object']} anchor's points {names} are not all in the points list")
        elif (ANCHOR_POINTS[kind] and len(names) != ANCHOR_POINTS[kind]) or (kind == "region" and len(names) < 3):
            problems.append(f"a {kind} anchor needs {ANCHOR_POINTS[kind] or 'at least 3'} points, but the {anchor['object']} has {names}")
        elif kind in SIDE_ONLY and spec["view"] != "side":
            problems.append(f"a {kind} anchor only fits a side view")
        elif kind == "round" and names[0] not in centres:
            problems.append(f"the {anchor['object']} is round, so its point must be the centre of a circle in circles")
        elif kind == "upright" and anchor.get("width", "medium") not in UPRIGHT_WIDTHS:
            problems.append(f"the {anchor['object']} width must be one of {list(UPRIGHT_WIDTHS)}")
    grid = spec.get("grid")
    if grid is not None and (spec["view"] != "top" or not isinstance(grid, dict) or not (grid.get("square_size") or 0) > 0):
        problems.append("grid is only for a top view, as {\"square_size\": number}")
    if not isinstance(spec.get("line_objects", []), list):
        problems.append("line_objects must be a list, such as [\"ladder\"]")
    return problems


def segment_keys(spec): #the drawn segments as unordered pairs of point names
    return {frozenset(s["points"]) for s in spec["segments"]}

def unknown_parts(unknown): #the single measurements inside the unknown, opening up sums and differences
    if not unknown:
        return []
    if unknown.get("type") in ("sum", "difference"):
        return [part for item in unknown.get("parts") or [] for part in unknown_parts(item)]
    return [unknown]

def same_angle(a, b): #whether two three-point angle names mean the same angle (same corner, same two ends in either order)
    return a[1] == b[1] and {a[0], a[2]} == {b[0], b[2]}

def unknown_label_problems(spec): #checks that each unknown length is a drawn segment and that no shown fact gives the unknown away
    problems = []
    for part in unknown_parts(spec["unknown"]):
        names = part.get("points") or []
        if part.get("type") == "length" and frozenset(names) not in segment_keys(spec):
            problems.append(f"the unknown length {names} must be one of the drawn segments, so it can be labelled '?'")
        for fact in spec["facts"]:
            if not fact.get("show"):
                continue
            if part.get("type") == "length" == fact["type"] and set(fact["points"]) == set(names):
                problems.append(f"the unknown length {names} is also a shown fact, which would show the answer")
            if part.get("type") == "angle" == fact["type"] and same_angle(fact["points"], names):
                problems.append(f"the unknown angle {names} is also a shown fact, which would show the answer")
    for fact in spec["facts"]:
        if fact.get("show") and fact["type"] == "length" and frozenset(fact["points"]) not in segment_keys(spec):
            problems.append(f"the shown length {fact['points']} must be one of the drawn segments, so its label has a line")
    return problems

def grid_problems(spec, solved): #checks that every point sits on a grid corner, so the student can count squares exactly
    grid = spec.get("grid")
    if not grid:
        return None
    size = grid["square_size"]
    coords = np.array(list(solved["coords"].values()))
    steps = (coords - coords.min(axis=0)) / size
    off = np.abs(steps - np.round(steps)).max()
    return check("grid_aligned", off < 1e-6, f"every point sits on a corner of the {size:g} {spec['units']} grid",
                 f"some points are not on grid corners (off by {off:.2f} squares); every side must be a whole number of squares")

def shown_values(spec): #every number the picture shows: the shown lengths and angles, and the grid's square size
    values = [f["value"] for f in spec["facts"] if f.get("show") and f["type"] in ("length", "angle")]
    if spec.get("grid"):
        values.append(spec["grid"]["square_size"])
    return values

def check_spec(plan, question): #the checks done on the spec before drawing: its format, that the facts fix one figure, that the answer matches, and that nothing gives it away
    spec = plan["spec"]
    problems = spec_problems(spec)
    if problems:
        return [make_check("spec_format", "fail", "; ".join(problems))]
    try:
        solved = solve(spec)
    except FigureError as error:
        return [make_check("spec_format", "pass", "the spec has every field in the right form"),
                make_check("figure_solved", "fail", str(error))]

    checks = [make_check("spec_format", "pass", "the spec has every field in the right form"),
              make_check("figure_solved", "pass", "the facts fix exactly one figure, which the code worked out")]
    hidden = unknown_label_problems(spec)
    checks.append(check("unknown_hidden", not hidden, "the unknown is labelled '?' and no shown value gives it away", "; ".join(hidden)))
    if solved["value"] is None:
        checks.append(make_check("answer_consistency", "skipped", "the figure has no unknown"))
    else:
        checks.append(check_answer(question, solved["value"], "the unknown worked out from the figure"))
    grid = grid_problems(spec, solved)
    if grid:
        checks.append(grid)
    checks.append(check_values_in_notes(shown_values(spec), question))
    return checks


def anchors_of(spec, kind): #the anchors of one kind
    return [a for a in spec["anchors"] if a["kind"] == kind]

def place(spec, solved): #places the solved figure on the 100 by 75 drawing grid: side views stand on the ground line with uprights on the right, top views sit in the middle
    coords = {p: np.array(c, dtype=float) for p, c in solved["coords"].items()}
    circles = {centre: float(np.hypot(*(coords[through] - coords[centre]))) for centre, through in solved["figure"]["circles"].items()}
    uprights = anchors_of(spec, "upright")
    if uprights:
        feet = np.mean([coords[a["points"][1]][0] for a in uprights])
        if feet < np.mean([c[0] for c in coords.values()]):
            coords = {p: c * np.array([-1.0, 1.0]) for p, c in coords.items()}

    xs = [c[0] for c in coords.values()] + [coords[o][0] + s * r for o, r in circles.items() for s in (-1, 1)]
    ys = [c[1] for c in coords.values()] + [coords[o][1] + s * r for o, r in circles.items() for s in (-1, 1)]
    left, right, bottom, top = SIDE_FRAME if spec["view"] == "side" else TOP_FRAME
    if spec["view"] == "side":
        right -= max([UPRIGHT_WIDTHS[a.get("width", "medium")] for a in uprights], default=0)
        if any(a.get("extends_above") for a in uprights) or anchors_of(spec, "point"):
            top = HEIGHT - ROOM_ABOVE
        bottom_value = 0.0
    else:
        bottom_value = min(ys)
    width, height = max(xs) - min(xs), max(ys) - bottom_value
    scale = min((right - left) / width if width > 1e-9 else math.inf, (top - bottom) / height if height > 1e-9 else math.inf)
    x0 = (left + right) / 2 - scale * (min(xs) + max(xs)) / 2
    y0 = GROUND_Y if spec["view"] == "side" else (bottom + top) / 2 - scale * (bottom_value + max(ys)) / 2
    return {"points": {p: (x0 + scale * c[0], y0 + scale * c[1]) for p, c in coords.items()},
            "radii": {o: r * scale for o, r in circles.items()}, "scale": scale}

def move(placed, k, old, new): #scales the placed figure by k about the point old, then shifts it so old lands on new (used to fit a text-to-image scene)
    shift = lambda x, y: (new[0] + k * (x - old[0]), new[1] + k * (y - old[1]))
    return {"points": {p: shift(*c) for p, c in placed["points"].items()},
            "radii": {o: r * k for o, r in placed["radii"].items()}, "scale": placed["scale"] * k}


def upright_side(spec, placed, anchor): #which way an upright's block extends from its line: away from the rest of the figure, or centred if the figure is on both sides
    x = placed["points"][anchor["points"][1]][0]
    others = [c[0] - x for p, c in placed["points"].items() if p not in anchor["points"]]
    if any(d < -1e-6 for d in others) and any(d > 1e-6 for d in others):
        return 0
    return -1 if any(d > 1e-6 for d in others) else 1

def anchor_shapes(spec, placed): #works out the flat shape that stands for each anchor in the sketch: its patch, colour, words for the prompt, and box
    shapes, blocks = [], []
    side = spec["view"] == "side"
    uprights_first = sorted(spec["anchors"], key=lambda a: a["kind"] != "upright")
    for anchor in uprights_first:
        kind, names = anchor["kind"], anchor["points"]
        p = [placed["points"][n] for n in names]
        if kind == "upright":
            width = UPRIGHT_WIDTHS[anchor.get("width", "medium")]
            direction = upright_side(spec, placed, anchor)
            x = p[1][0] - width / 2 if direction == 0 else (p[1][0] if direction > 0 else p[1][0] - width)
            bottom, top = p[1][1], p[0][1]
            if anchor.get("extends_above"):
                top = max(top, HEIGHT - 4)
            box = (x, bottom, x + width, top)
            blocks.append(box)
            patch = Rectangle((x, bottom), width, top - bottom, facecolor=OBJECT, edgecolor=OBJECT_EDGE, linewidth=2)
            words = "brown block"
        elif kind == "point":
            (px, py), on_block = p[0], next((b for b in blocks if b[0] - 0.5 <= p[0][0] <= b[2] + 0.5 and b[1] < p[0][1] <= b[3]), None)
            if on_block:
                inward = 1 if abs(px - on_block[0]) <= abs(px - on_block[2]) else -1
                left = px + 1 if inward > 0 else px - 8
                box = (left, py, left + 7, py + 6)
                patch = Rectangle((left, py), 7, 6, facecolor=WINDOW, edgecolor=WINDOW_EDGE, linewidth=2)
                words = "small light rectangle on the brown block"
            else:
                cy = py + 5 if side and abs(py - GROUND_Y) < 1e-6 else py
                box = (px - 4, cy - 5, px + 4, cy + 5)
                patch = Polygon([(px, cy + 5), (px + 4, cy), (px, cy - 5), (px - 4, cy)], facecolor=MARKER, edgecolor=OBJECT_EDGE, linewidth=2)
                words = "small red diamond"
        elif kind == "span":
            x0, x1 = sorted([p[0][0], p[1][0]])
            box = (x0, GROUND_Y - 6, x1, GROUND_Y)
            patch = Rectangle((x0, GROUND_Y - 6), x1 - x0, 6, facecolor=WATER, edgecolor=WATER_EDGE, linewidth=2)
            words = "blue band along the ground"
        elif kind == "region":
            xs, ys = [c[0] for c in p], [c[1] for c in p]
            box = (min(xs), min(ys), max(xs), max(ys))
            colour, edge = (OBJECT, OBJECT_EDGE) if side else (AREA, AREA_EDGE)
            patch = Polygon(p, facecolor=colour, edgecolor=edge, linewidth=2)
            words = "brown shape" if side else "light beige shape"
        else:
            radius = placed["radii"][names[0]]
            (cx, cy) = p[0]
            box = (cx - radius, cy - radius, cx + radius, cy + radius)
            patch = Circle((cx, cy), radius, facecolor=WATER, edgecolor=WATER_EDGE, linewidth=2)
            words = "blue circle"
        clipped = (max(box[0], 0), max(box[1], 0), min(box[2], WIDTH), min(box[3], HEIGHT))
        shapes.append({"anchor": anchor, "patch": patch, "words": words, "box": clipped})
    draw_order = {"region": 0, "span": 1, "round": 2, "upright": 3, "point": 4}
    return sorted(shapes, key=lambda s: draw_order[s["anchor"]["kind"]])

def draw_shapes(ax, spec, placed): #draws the plain background (sky and ground, or ground seen from above) and every anchor's flat shape
    if spec["view"] == "side":
        ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, color=SKY))
        ax.add_patch(Rectangle((0, 0), WIDTH, GROUND_Y, color=GROUND))
    else:
        ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, color=GROUND))
    shapes = anchor_shapes(spec, placed)
    for shape in shapes:
        ax.add_patch(shape["patch"])
    return shapes

def new_canvas(): #a blank figure whose drawing grid runs 0 to 100 across and 0 to 75 up
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    return fig, ax

def draw_layout(spec, placed, path): #draws the label-free sketch the editing model restyles, and lists anything that must not be in it
    fig, ax = new_canvas()
    try:
        shapes = draw_shapes(ax, spec, placed)
        problems = []
        if ax.texts or ax.lines:
            problems.append("it contains text or lines")
        fig.savefig(path, dpi=128)
    finally:
        plt.close(fig)
    return shapes, problems


def is_blank(path): #whether an image is almost one colour, which is what a safety-blocked image looks like
    return float(np.array(Image.open(path).convert("L")).std()) < BLANK_LEVEL

def sketch_labels(sketch_path, size): #which flat colour of the sketch each pixel belongs to, at a small size
    palette = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in PALETTE])
    pixels = np.array(Image.open(sketch_path).convert("RGB").resize(size, Image.NEAREST)).astype(int)
    return (((pixels[:, :, None, :] - palette[None, None, :, :]) ** 2).sum(axis=3)).argmin(axis=2)

def scene_colours(scene_path, size): #the scene's colours at a small size, each pixel the average of the pixels it covers
    return np.array(Image.open(scene_path).convert("RGB").resize(size, Image.BOX)).astype(float)

def pixel_centres(size): #where the centre of each pixel of a small-size picture sits on the drawing grid, as two flat lists
    cols, rows = size
    v, u = np.mgrid[0:rows, 0:cols]
    return ((u + 0.5) / cols * WIDTH).ravel(), (HEIGHT - (v + 0.5) / rows * HEIGHT).ravel()

def warp(labels, zoom, shift, centre=CENTRE, which=None): #the sketch's labels at the chosen pixels after zooming the sketch by zoom about centre and shifting it (in drawing-grid units), the way the editing model moved the picture; -1 where nothing is behind a pixel
    rows, cols = labels.shape
    x, y = pixel_centres((cols, rows))
    if which is not None:
        x, y = x[which], y[which]
    sx = (x - centre[0] - shift[0]) / zoom + centre[0]
    sy = (y - centre[1] - shift[1]) / zoom + centre[1]
    su, sv = np.floor(sx / WIDTH * cols).astype(int), np.floor((HEIGHT - sy) / HEIGHT * rows).astype(int)
    inside = (su >= 0) & (su < cols) & (sv >= 0) & (sv < rows)
    moved = np.full(x.shape, -1)
    moved[inside] = labels[sv[inside], su[inside]]
    return moved

def box_mask(box, size, margin=0): #which pixels of a small-size picture fall inside a box on the drawing grid, widened by margin, as a flat list of True and False
    x, y = pixel_centres(size)
    return (x >= box[0] - margin) & (x <= box[2] + margin) & (y >= box[1] - margin) & (y <= box[3] + margin)

def match(labels, colours): #how well the scene's colours separate the sketch's regions: each pixel goes to the region whose average colour is nearest, and this is the average share of each region's pixels that landed in it; None if fewer than two regions can be compared
    usable = labels >= 0
    regions = [r for r in np.unique(labels[usable]) if (labels == r).sum() >= 4]
    if len(regions) < 2:
        return None
    means = np.array([colours[labels == r].mean(axis=0) for r in regions])
    nearest = np.array(regions)[((colours[:, None, :] - means[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)]
    return float(np.mean([(nearest[labels == r] == r).mean() for r in regions]))

def figure_fits(points, zoom, shift): #whether the figure still fits in the picture after being zoomed and shifted the same way as the scene
    for x, y in points:
        nx, ny = CENTRE[0] + shift[0] + zoom * (x - CENTRE[0]), CENTRE[1] + shift[1] + zoom * (y - CENTRE[1])
        if not (1 <= nx <= WIDTH - 1 and 1 <= ny <= HEIGHT - 1):
            return False
    return True

def fits(labels, colours, zooms, shifts, points=None, centre=CENTRE, which=None): #scores every zoom and shift: how well the moved sketch matches the scene at the chosen pixels, as (match, zoom, shift) entries
    colours = colours.reshape(-1, 3) if which is None else colours.reshape(-1, 3)[which]
    results = []
    for zoom in zooms:
        for dx in shifts[0]:
            for dy in shifts[1]:
                if points is not None and not figure_fits(points, zoom, (dx, dy)):
                    continue
                score = match(warp(labels, zoom, (dx, dy), centre, which), colours)
                if score is not None:
                    results.append((score, float(zoom), (float(dx), float(dy))))
    return results

def smallest_move(results, size): #of the zooms and shifts that match nearly as well as the best (within TIE), the one that moves things least, so noise never counts as movement
    if not results:
        return None
    best = max(r[0] for r in results)
    moved = lambda r: max(abs(r[2][0]), abs(r[2][1])) + abs(r[1] - 1) * size / 2
    return min((r for r in results if r[0] >= best - TIE), key=moved)

def align(sketch_path, scene_path, points): #finds how much the editing model zoomed and shifted the whole picture: a rough search on a small copy, then a finer one around the result
    coarse = smallest_move(fits(sketch_labels(sketch_path, COARSE_SIZE), scene_colours(scene_path, COARSE_SIZE),
                                np.arange(ZOOMS[0], ZOOMS[1] + 1e-9, 0.04), [np.arange(-MAX_SHIFT, MAX_SHIFT + 1e-9, 2)] * 2, points), WIDTH)
    labels, colours = sketch_labels(sketch_path, ALIGN_SIZE), scene_colours(scene_path, ALIGN_SIZE)
    before = match(labels.ravel(), colours.reshape(-1, 3))
    if coarse is None:
        return {"zoom": 1.0, "shift": [0.0, 0.0], "match": before, "match_before": before}
    _, zoom, (dx, dy) = coarse
    fine = smallest_move(fits(labels, colours, np.arange(zoom - 0.03, zoom + 0.031, 0.01),
                              [np.arange(dx - 1.5, dx + 1.6, 0.5), np.arange(dy - 1.5, dy + 1.6, 0.5)], points), WIDTH)
    if fine is None or (before is not None and fine[0] <= before + TIE):
        return {"zoom": 1.0, "shift": [0.0, 0.0], "match": before, "match_before": before}
    return {"zoom": fine[1], "shift": list(fine[2]), "match": fine[0], "match_before": before}

def moved_box(box, alignment): #where a sketch box lands after the scene's zoom and shift
    zoom, (dx, dy) = alignment["zoom"], alignment["shift"]
    x = lambda value: CENTRE[0] + dx + zoom * (value - CENTRE[0])
    y = lambda value: CENTRE[1] + dy + zoom * (value - CENTRE[1])
    return (x(box[0]), y(box[1]), x(box[2]), y(box[3]))

def ground_shape(spec): #the ground line as a measurable object for side views, so a scene with a moved horizon is caught
    return [{"anchor": {"object": "ground line", "kind": "ground"}, "box": (0, GROUND_Y - 4, WIDTH, GROUND_Y + 4)}] if spec["view"] == "side" else []

def anchor_offsets(sketch_path, scene_path, shapes, alignment): #after moving the sketch like the whole scene, how far (in drawing-grid units) each object still is from its place, as (object, offset) pairs
    labels = sketch_labels(sketch_path, ALIGN_SIZE)
    labels = warp(labels, alignment["zoom"], alignment["shift"]).reshape(labels.shape)
    colours = scene_colours(scene_path, ALIGN_SIZE)
    steps = np.arange(-4, 4.01, 0.5)
    offsets = []
    for shape in shapes:
        box = moved_box(shape["box"], alignment)
        size = max(box[2] - box[0], box[3] - box[1])
        ground = shape["anchor"]["kind"] == "ground"
        results = fits(labels, colours, (1.0,) if ground else (0.94, 1.0, 1.06), [(0.0,) if ground else steps, steps],
                       centre=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), which=box_mask(box, ALIGN_SIZE, margin=6))
        chosen = smallest_move(results, size)
        offset = None if chosen is None else max(abs(chosen[2][0]), abs(chosen[2][1])) + abs(chosen[1] - 1) * size / 2
        offsets.append((shape["anchor"]["object"], offset))
    return offsets

def layout_report(sketch_path, scene_path, shapes, spec, points): #everything the layout checks need for one scene: the zoom and shift, the match after it, and each object's remaining offset
    alignment = align(sketch_path, scene_path, points)
    offsets = anchor_offsets(sketch_path, scene_path, shapes + ground_shape(spec), alignment)
    in_place = all(o is None or o <= MAX_OFFSET for _, o in offsets)
    matches = alignment["match"] is not None and alignment["match"] >= MIN_MATCH
    worst = max([o for _, o in offsets if o is not None], default=0.0)
    return dict(alignment, offsets=offsets, keeps=in_place and matches, worst=worst)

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

def where(box): #a few words on where a box sits in the picture, so the prompt can tell similar shapes apart
    x = (box[0] + box[2]) / 2
    return "on the left" if x < 38 else "on the right" if x > 62 else "in the middle"

def banned_things(spec, people_allowed): #what the scene must not contain: the things the code's lines stand for, and people unless an anchor is one
    things = list(spec.get("line_objects") or [])
    if not people_allowed:
        things.append("people or animals")
    return ", ".join(things + ["lines, arrows or measurements"])

def has_people(spec): #whether any anchor is a person or animal
    return any(word in a["object"].lower() for a in spec["anchors"] for word in PEOPLE_WORDS)

def edit_prompt(spec, shapes): #the instruction for the editing model: what each flat shape is, which parts must not move, and what to leave out
    parts = [f"the {s['words']} {where(s['box'])} is the {s['anchor']['object']}" for s in shapes]
    objects = " and ".join(dict.fromkeys(s["anchor"]["object"] for s in shapes))
    banned = banned_things(spec, has_people(spec))
    if spec["view"] == "side":
        return ("Turn this flat, simple sketch into a detailed, colourful children's book illustration of this scene: "
                f"{spec['scene']} In the sketch, {'; '.join(parts)}. "
                "Do not zoom, crop or move the view. Keep the ground line exactly where it is, and keep each of these objects in exactly the same place: "
                "its base, its top and the side facing the open ground stay where they are in the sketch. "
                f"Give each one the shape and details that make it clearly look like a real {objects}, such as bricks, "
                "stones, wood, a roof, branches or a platform, while staying in its place. "
                f"Fill the sky and ground with simple natural detail. Add no {banned}. {NO_TEXT}")
    return ("Turn this flat, simple sketch into a detailed, colourful children's book illustration, seen from straight above like a map: "
            f"{spec['scene']} In the sketch, {'; '.join(parts)}. "
            "Do not zoom, crop or move the view. Each shape keeps its exact outline, size and position, with straight edges staying straight. "
            "Everything that belongs to an object goes inside its shape; outside the shapes is plain grass. "
            f"Add no {banned}. {NO_TEXT}")

def primary_shape(shapes): #the anchor the text-to-image scene is built around and located by: the biggest one that is not a small point
    larger = [s for s in shapes if s["anchor"]["kind"] != "point"] or shapes
    return max(larger, key=lambda s: (s["box"][2] - s["box"][0]) * (s["box"][3] - s["box"][1]))

def generated_prompt(spec, main): #the prompt for the text-to-image model, saying where the main object should be
    obj, kind = main["anchor"]["object"], main["anchor"]["kind"]
    if spec["view"] == "top":
        layout = f"Seen straight from above like a map, the {obj} fills the middle of the picture, with straight edges."
    elif kind == "point":
        layout = f"A {obj} high in the sky, {where(main['box'])}, above flat open ground."
    else:
        layout = (f"A single {obj} stands upright on flat ground {where(main['box'])}, seen from the side, "
                  "with plenty of open ground beside it and nothing leaning on it.")
    return (f"{spec['scene']} {layout} Flat, colourful children's book illustration. "
            f"No {banned_things(spec, has_people(spec))}. {NO_TEXT}")


def read_reply(text): #reads the JSON object from a judge's reply, or None
    try:
        return json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return None

def locate(scene_path, main): #asks the judge where the main object is in a text-to-image scene, and returns its box on the drawing grid, or None if the reply is not sensible
    result = call_llm(LOCATE_PROMPT, f"The object is the {main['anchor']['object']}.", max_tokens=1000, image_path=scene_path)
    found = read_reply(result["text"]) or {}
    try:
        left, right, bottom, top = (float(found[k]) for k in ("left", "right", "bottom", "top"))
    except (KeyError, TypeError, ValueError):
        return None, result["cost"]
    if not (0 <= left < right <= 1 and 0 <= bottom < top <= 1):
        return None, result["cost"]
    return (left * WIDTH, bottom * HEIGHT, right * WIDTH, top * HEIGHT), result["cost"]

def fit_to_scene(spec, placed, main, found): #moves and scales the figure so the main object's sketch box lands on where the object really is in the scene
    old = main["box"]
    anchor = main["anchor"]
    if anchor["kind"] == "upright":
        direction = upright_side(spec, placed, anchor)
        edge = lambda b: (b[0] + b[2]) / 2 if direction == 0 else (b[0] if direction > 0 else b[2])
        k = 1.0 if anchor.get("extends_above") else (found[3] - found[1]) / max(old[3] - old[1], 1e-6)
        moved = move(placed, k, (edge(old), old[1]), (edge(found), found[1]))
    elif anchor["kind"] == "point":
        centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        moved = move(placed, 1.0, centre(old), centre(found))
    else:
        k = min((found[2] - found[0]) / max(old[2] - old[0], 1e-6), (found[3] - found[1]) / max(old[3] - old[1], 1e-6))
        centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        moved = move(placed, k, centre(old), centre(found))
    inside = all(2 <= x <= WIDTH - 2 and 2 <= y <= HEIGHT - 2 for x, y in moved["points"].values())
    return moved if inside and 0.3 <= moved["scale"] / placed["scale"] <= 3 else placed


def next_scene_path(base): #a new numbered file for this attempt's scene, so earlier attempts' scenes are kept
    number = 1
    while Path(f"{base}-scene-{number}.png").exists():
        number += 1
    return Path(f"{base}-scene-{number}.png")

def illustrated(sketch_path, scene_path): #whether the scene added enough texture over the flat sketch to look like an illustration, and how much
    added = detail(sketch_path, scene_path)
    return bool(added >= MIN_DETAIL), added

def scene_from_sketch(ax, spec, placed, base): #draws the sketch, has the editing model restyle it, and keeps the candidate that best kept the layout and looks illustrated
    sketch_path, scene_path = Path(f"{base}-sketch.png"), next_scene_path(base)
    shapes, problems = draw_layout(spec, placed, sketch_path)
    if problems:
        raise ValueError(f"layout_clean: the layout cannot be used because {'; '.join(problems)}")
    try:
        result = edit_image(edit_prompt(spec, shapes), sketch_path)
    except Exception as error:
        raise ValueError(f"the editing model failed: {error}") from error

    points = list(placed["points"].values())
    ranked, scores = [], []
    with tempfile.TemporaryDirectory() as folder:
        for number, (image, flagged) in enumerate(zip(result["images"], result["flags"]), start=1):
            path = Path(folder) / f"candidate-{number}.png"
            image.save(path)
            if flagged or is_blank(path):
                scores.append(f"candidate {number}: flagged or blank")
                continue
            report = layout_report(sketch_path, path, shapes, spec, points)
            looks_drawn, added = illustrated(sketch_path, path)
            report.update(illustrated=looks_drawn, detail=added)
            scores.append(f"candidate {number}: zoom {report['zoom']:.2f}, shift ({report['shift'][0]:+.1f}, {report['shift'][1]:+.1f}), "
                          f"furthest object {report['worst']:.1f} units off, {'illustrated' if looks_drawn else 'too close to the sketch'} "
                          f"(detail {added:.2f})")
            ranked.append(((report["keeps"] and looks_drawn, report["keeps"], -report["worst"]), image, flagged, report))
    if ranked:
        _, chosen, flagged, report = max(ranked, key=lambda entry: entry[0])
    else:
        chosen, flagged, report = result["images"][0], result["flags"][0], None
    chosen.save(scene_path)
    ax.imshow(Image.open(scene_path), extent=[0, WIDTH, 0, HEIGHT], aspect="auto")
    if report:
        zoom, shift = report["zoom"], report["shift"]
        placed = move(placed, zoom, CENTRE, (CENTRE[0] + shift[0], CENTRE[1] + shift[1]))
        shapes = [dict(shape, box=moved_box(shape["box"], report)) for shape in shapes]
    return {"cost": result["cost"], "placed": placed, "flagged": flagged, "candidates": scores, "shapes": shapes,
            "layout": report, "sketch": str(sketch_path), "scene": str(scene_path)}

def generated_scene(ax, spec, placed, base): #draws a text-to-image scene, finds the main object in it, and moves the figure onto that object
    shapes = anchor_shapes(spec, placed)
    main = primary_shape(shapes)
    scene_path = next_scene_path(base)
    try:
        result = generate_image(generated_prompt(spec, main), scene_path)
    except Exception as error:
        raise ValueError(f"image generation failed: {error}") from error
    ax.imshow(Image.open(scene_path), extent=[0, WIDTH, 0, HEIGHT], aspect="auto")
    found, cost = locate(scene_path, main)
    moved = fit_to_scene(spec, placed, main, found) if found else placed
    return {"cost": result["cost"] + cost, "placed": moved, "flagged": result["safety_flagged"],
            "shapes": anchor_shapes(spec, moved), "scene": str(scene_path)}

def draw_scene(ax, spec, placed, base): #draws the background: plain shapes by code, the editing model's restyled sketch, or a text-to-image scene
    if spec["background"] == "drawn":
        return {"cost": 0.0, "placed": placed, "shapes": draw_shapes(ax, spec, placed)}
    if spec["background"] == "edit":
        return scene_from_sketch(ax, spec, placed, base)
    return generated_scene(ax, spec, placed, base)


def label(ax, x, y, text): #writes a label at the centre of a white box
    ax.text(x, y, text, ha="center", va="center", fontsize=14, bbox=LABEL_BOX)

def figure_centre(points): #the middle of all the figure's points, used to put labels on the outside
    return np.mean(np.array(list(points.values())), axis=0)

def segment_label_spot(a, b, centre, gap=4.5): #a spot beside the middle of a segment, on the side away from the figure's centre
    a, b = np.array(a), np.array(b)
    middle, along = (a + b) / 2, b - a
    normal = np.array([-along[1], along[0]]) / max(np.hypot(*along), 1e-9)
    if normal @ (middle - centre) < 0:
        normal = -normal
    return middle + gap * normal

def length_text(spec, names): #the label for a segment: its value if shown, '?' if it is (part of) the unknown, or None
    for part in unknown_parts(spec["unknown"]):
        if part.get("type") == "length" and set(part.get("points") or []) == set(names):
            return "?"
    for fact in spec["facts"]:
        if fact.get("show") and fact["type"] == "length" and set(fact["points"]) == set(names):
            return f"{fact['value']:g} {spec['units']}"
    return None

def draw_angle(ax, p, v, q, text, ring=0): #draws an angle's arc at v between the lines to p and q, with its label along the middle of the angle; ring moves the arc and label outwards when one corner has several angles
    start = math.degrees(math.atan2(p[1] - v[1], p[0] - v[0]))
    end = math.degrees(math.atan2(q[1] - v[1], q[0] - v[0]))
    if (end - start) % 360 > 180:
        start, end = end, start
    size = 14 + 8 * ring
    ax.add_patch(Arc(v, size, size, theta1=start, theta2=end, color=RED, linewidth=2))
    middle = math.radians(start + ((end - start) % 360) / 2)
    distance = 12 + 7 * ring
    label(ax, v[0] + distance * math.cos(middle), v[1] + distance * math.sin(middle), text)

def draw_right_angle(ax, p, v, q, size=3): #draws the small square that marks a right angle at v
    a = np.array(p) - np.array(v)
    b = np.array(q) - np.array(v)
    a, b = a / np.hypot(*a) * size, b / np.hypot(*b) * size
    corner = [np.array(v) + a, np.array(v) + a + b, np.array(v) + b]
    ax.plot([c[0] for c in corner], [c[1] for c in corner], color=RED, linewidth=1.5)

def draw_grid(ax, spec, placed): #draws grid squares over the figure, starting at its lowest left corner, with the square size written underneath
    size = spec["grid"]["square_size"] * placed["scale"]
    xs = [c[0] for c in placed["points"].values()]
    ys = [c[1] for c in placed["points"].values()]
    columns, rows = round((max(xs) - min(xs)) / size), round((max(ys) - min(ys)) / size)
    for i in range(columns + 1):
        ax.plot([min(xs) + i * size] * 2, [min(ys), min(ys) + rows * size], color="#333333", linewidth=1.2)
    for j in range(rows + 1):
        ax.plot([min(xs), min(xs) + columns * size], [min(ys) + j * size] * 2, color="#333333", linewidth=1.2)
    square = f"{spec['grid']['square_size']:g} {spec['units']}"
    label(ax, WIDTH / 2, max(min(ys) - 5, 4), f"Each square is {square} × {square}")

def draw_figure(ax, spec, placed): #draws the exact figure on top of the scene: grid, circles, segments, angle marks and labels
    pts, centre = placed["points"], figure_centre(placed["points"])
    if spec.get("grid"):
        draw_grid(ax, spec, placed)
    for circle in spec.get("circles") or []:
        if circle.get("show", True):
            ax.add_patch(Circle(pts[circle["centre"]], placed["radii"][circle["centre"]], fill=False, edgecolor=RED, linewidth=2.5))
    styles = {"measure": {"color": RED, "linewidth": 3}, "sight": {"color": RED, "linewidth": 2.5, "linestyle": "--"},
              "object": {"color": BROWN, "linewidth": 5}}
    for segment in spec["segments"]:
        a, b = (pts[n] for n in segment["points"])
        ax.plot([a[0], b[0]], [a[1], b[1]], **styles[segment.get("style", "measure")])
    angles = [(fact["points"], f"{fact['value']:g}°") for fact in spec["facts"] if fact.get("show") and fact["type"] == "angle"]
    angles += [(part["points"], "?") for part in unknown_parts(spec["unknown"]) if part.get("type") == "angle"]
    rings = {}
    for names, text in sorted(angles, key=lambda entry: angle_at(*(np.array(pts[n]) for n in entry[0]))):
        corner = names[1]
        draw_angle(ax, *(pts[n] for n in names), text, rings.get(corner, 0))
        rings[corner] = rings.get(corner, 0) + 1
    for fact in spec["facts"]:
        if fact.get("show") and fact["type"] == "right_angle":
            draw_right_angle(ax, *(pts[n] for n in fact["points"]))
    for segment in spec["segments"]:
        text = length_text(spec, segment["points"])
        if text:
            x, y = segment_label_spot(*(pts[n] for n in segment["points"]), centre)
            label(ax, x, y, text)
    if spec.get("show_point_names"):
        for name, (x, y) in pts.items():
            spot = np.array([x, y]) + 3.5 * (np.array([x, y]) - centre) / max(np.hypot(*(np.array([x, y]) - centre)), 1e-9)
            ax.text(spot[0], spot[1], name, ha="center", va="center", fontsize=13, fontweight="bold")


def render(spec, png_path, svg_path): #solves the figure, draws the scene and the figure as one PNG; the sketch and each attempt's raw scene go in an intermediate folder
    folder = Path(png_path).parent / "intermediate"
    folder.mkdir(exist_ok=True)
    base = folder / Path(png_path).stem
    solved = solve(spec)
    placed = place(spec, solved)

    fig, ax = new_canvas()
    try:
        scene = draw_scene(ax, spec, placed, base)
        draw_figure(ax, spec, scene["placed"])
        fig.savefig(png_path, dpi=128)
    finally:
        plt.close(fig)
    return {"cost": scene["cost"], "scene": scene.get("scene"), "sketch": scene.get("sketch"),
            "scene_flagged": scene.get("flagged", False), "candidates": scene.get("candidates", []), "layout": scene.get("layout"),
            "placed": {"points": {p: list(c) for p, c in scene["placed"]["points"].items()},
                       "radii": scene["placed"]["radii"], "scale": scene["placed"]["scale"]},
            "solved_value": solved["value"],
            "boxes": [{"object": s["anchor"]["object"], "kind": s["anchor"]["kind"], "points": s["anchor"]["points"],
                       "extends_above": bool(s["anchor"].get("extends_above")), "box": list(s["box"])} for s in scene["shapes"]]}


def scene_check(name, ok, pass_detail, fail_detail): #a check on the scene itself, fixed by drawing a new scene with the same plan
    result = check(name, ok, pass_detail, fail_detail)
    result["fix"] = "redraw"
    return result

def drawn_checks(spec, files): #measures the drawn figure: every shown length and angle, every right angle, and the unknown must match the spec
    placed = files["placed"]
    pts = {p: np.array(c) for p, c in placed["points"].items()}
    real = {p: c / placed["scale"] for p, c in pts.items()}
    wrong = []
    for fact in spec["facts"]:
        p = [pts[n] for n in fact["points"]]
        if fact.get("show") and fact["type"] == "length":
            drawn = float(np.hypot(*(p[0] - p[1]))) / placed["scale"]
            if abs(drawn - fact["value"]) > 1e-6 * max(1.0, fact["value"]):
                wrong.append(f"{''.join(fact['points'])} is drawn as {drawn:.2f}, not {fact['value']:g}")
        elif fact.get("show") and fact["type"] in ("angle", "right_angle"):
            needed = fact.get("value", 90)
            drawn = angle_at(*p)
            if abs(drawn - needed) > 0.5:
                wrong.append(f"the angle at {fact['points'][1]} is drawn as {drawn:.1f}°, not {needed:g}°")
    circles = {c["centre"]: c["through"] for c in spec.get("circles") or []}
    if spec["unknown"]:
        value = measure(spec["unknown"], real, circles)
        if abs(value - files["solved_value"]) > 1e-6 * max(1.0, abs(value)):
            wrong.append(f"the unknown measures {value:.2f} in the drawing, not {files['solved_value']:.2f}")
    inside = all(0 <= x <= WIDTH and 0 <= y <= HEIGHT for x, y in pts.values())
    if not inside:
        wrong.append("part of the figure is outside the picture")
    return [check("drawn_matches_spec", not wrong, "every shown length and angle, and the unknown, measure correctly in the drawing",
                  "; ".join(wrong))]

def basic_scene_checks(files): #free checks on the raw scene: the safety checker, and that the scene is not blank
    scene = files.get("scene")
    return [
        scene_check("safety", not files.get("scene_flagged"), "the safety checker did not flag the scene",
                    "the safety checker flagged the scene"),
        scene_check("scene_not_blank", bool(scene) and not is_blank(scene), "the scene is a real picture",
                    "the scene is blank or almost one colour"),
    ]

def layout_scene_checks(files): #free checks comparing the raw scene with the sketch it was made from, after allowing for the editing model's zoom and shift
    checks = [make_check("layout_clean", "pass", "the sketch had no text or lines")]
    if files.get("candidates"):
        checks.append(make_check("best_candidate", "pass", "; ".join(files["candidates"])))
    report = files.get("layout")
    if not report:
        return checks + [scene_check("scene_matches_sketch", False, "", "no candidate could be measured against the sketch")]
    moved = f"zoomed {report['zoom']:.2f} times and shifted by ({report['shift'][0]:+.1f}, {report['shift'][1]:+.1f}) units"
    checks.append(make_check("scene_aligned", "pass", f"the editing model {moved}, so the figure was moved the same way"))
    score = report["match"]
    checks.append(scene_check("scene_matches_sketch", score is not None and score >= MIN_MATCH,
                              f"after that, the scene matches the sketch's layout ({score:.0%})" if score is not None else "",
                              "the scene does not follow the sketch's layout"
                              + (f" ({score:.0%} matched, {MIN_MATCH:.0%} needed)" if score is not None else "")))
    checks.append(scene_check("scene_illustrated", report["illustrated"], f"the scene added detail over the sketch ({report['detail']:.2f})",
                              f"the scene is too close to the flat sketch to look illustrated ({report['detail']:.2f}); the model barely changed the sketch"))
    places = ", ".join(f"{obj} {o:.1f}" for obj, o in report["offsets"] if o is not None)
    off = [f"{obj} ({o:.1f} units)" for obj, o in report["offsets"] if o is not None and o > MAX_OFFSET]
    checks.append(scene_check("anchors_in_place", not off, f"every object is where the figure needs it (units off: {places})",
                              f"these objects are not where the figure needs them: {', '.join(off)}; at most {MAX_OFFSET:g} allowed"))
    return checks

def ask_about_crop(image_path, box, question): #crops a small area around a box and asks the judge one yes-or-no question about it
    image = Image.open(image_path).convert("RGB")
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half_w = max(CROP_SIZE[0], box[2] - box[0] + 8) / 2
    half_h = max(CROP_SIZE[1], box[3] - box[1] + 8) / 2
    left, right = max(cx - half_w, 0), min(cx + half_w, WIDTH)
    bottom, top = max(cy - half_h, 0), min(cy + half_h, HEIGHT)
    px = lambda x: int(round(x / WIDTH * image.width))
    py = lambda y: int(round((1 - y / HEIGHT) * image.height))
    crop = image.crop((px(left), py(top), px(right), py(bottom)))
    with tempfile.TemporaryDirectory() as folder:
        crop_path = Path(folder) / "crop.png"
        crop.save(crop_path)
        result = call_llm(CROP_PROMPT, question, max_tokens=800, image_path=crop_path)
    reply = read_reply(result["text"]) or {}
    return reply.get("answer"), reply.get("reason", "no usable reply"), result["cost"]

def crop_check(name, image_path, box, question, yes, no): #one crop question as a scene check, with its cost
    answer, reason, cost = ask_about_crop(image_path, box, question)
    result = scene_check(name, answer is True, f"{yes}: {reason}", f"{no}: {reason}")
    result["cost"] = cost
    return result

def scene_judge_checks(spec, files): #asks the judge about the raw scene: every object is shown, and there are no extra objects, text or defects
    objects = "; ".join(dict.fromkeys(b["object"] for b in files["boxes"]))
    banned = banned_things(spec, has_people(spec))
    result = call_llm(SCENE_PROMPT, f"Objects the picture must show: {objects}. Things that must not appear: {banned}.",
                      max_tokens=1500, image_path=files["scene"])
    report = read_reply(result["text"])
    described = scene_check("judge_description", report is not None, (report or {}).get("description", ""),
                            f"the judge's reply was not valid JSON: {result['text'][:200]!r}")
    described["cost"] = result["cost"]
    if report is None:
        return [described]
    return [
        described,
        scene_check("object_correct", not report.get("missing"), f"the scene shows {objects}",
                    f"the scene does not clearly show: {report.get('missing')}"),
        scene_check("no_extra_objects", not report.get("extra_objects"), "the scene has none of the things the code draws itself",
                    f"the scene has things it must not: {report.get('extra_objects')}"),
        scene_check("no_text_in_scene", not (report.get("other_text") or "").strip(), "the judge sees no text in the scene",
                    f"the judge sees text in the scene: '{report.get('other_text')}'"),
        scene_check("no_visible_defects", not report.get("defects"), "the judge sees no drawing errors",
                    f"the judge sees drawing errors: {report.get('defects')}"),
    ]

def point_checks(files): #for each small point object (a kite, window or boat), asks the judge whether that spot of the raw scene really shows it
    return [crop_check("anchor_correct", files["scene"], b["box"], f"Does this picture show a {b['object']}?",
                       f"the judge sees the {b['object']} where it should be", f"the judge does not see the {b['object']} where it should be")
            for b in files["boxes"] if b["kind"] == "point"]

def ends_at_objects(spec, files): #pairs of (point, words) where the end of a ladder-like or sight line must touch an object in the scene
    targets = {}
    for b in files["boxes"]:
        if b["kind"] == "upright":
            words = f"the {b['object']}" if b.get("extends_above") else f"the top of the {b['object']}"
            targets.setdefault(b["points"][0], words)
    for b in files["boxes"]:
        if b["kind"] == "point":
            targets[b["points"][0]] = f"the {b['object']}"
    ends = {}
    for segment in spec["segments"]:
        if segment.get("style") in ("object", "sight"):
            line = "thick brown line" if segment["style"] == "object" else "dashed red line"
            for p in segment["points"]:
                if p in targets:
                    ends.setdefault(p, (line, targets[p]))
    return ends

def reaches_checks(spec, files): #asks the judge, at each spot where a line must touch an object, whether it really does in the final picture
    checks = []
    for p, (line, target) in ends_at_objects(spec, files).items():
        x, y = files["placed"]["points"][p]
        checks.append(crop_check("reaches_target", files["png"], (x, y, x, y), f"Does the end of the {line} touch {target}?",
                                 f"the {line} ends at {target}", f"the {line} does not end at {target}"))
    return checks

def judge_checks(spec, files): #asks the judge whether the figure lines up with the text-to-image scene, and whether the scene has any defects or text
    objects = " and ".join(dict.fromkeys(b["object"] for b in files["boxes"]))
    result = call_llm(JUDGE_PROMPT, f"Set aligned to whether the drawn lines line up with the {objects} and the ground.",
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

def check_render(plan, files, question=None): #measures the drawn figure, then checks the scene: free checks first, the judge only if they pass
    spec = plan["spec"]
    checks = drawn_checks(spec, files)
    if spec["background"] == "drawn":
        return checks

    failed = lambda: any(c["result"] == "fail" for c in checks)
    checks.extend(basic_scene_checks(files))
    if spec["background"] == "edit" and not failed():
        checks.extend(layout_scene_checks(files))
    if failed():
        return checks

    if spec["background"] == "edit":
        checks.extend(scene_judge_checks(spec, files))
        if not failed():
            checks.extend(point_checks(files))
    else:
        checks.extend(judge_checks(spec, files))
    if not failed():
        checks.extend(reaches_checks(spec, files))
    return checks