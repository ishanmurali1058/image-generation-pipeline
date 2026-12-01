import math

import numpy as np
from scipy.optimize import least_squares

FACT_POINTS = {"length": 2, "angle": 3, "right_angle": 3, "horizontal": 2, "vertical": 2, "parallel": 4,
               "perpendicular": 4, "equal": 4, "on_line": 3, "midpoint": 3, "on_circle": 1}
SHOWABLE = ("length", "angle", "right_angle")
UNKNOWN_TYPES = ("length", "angle", "area", "perimeter", "circle_area", "circumference", "sum", "difference")
STARTS = 40
ENOUGH = 10
CLOSE = 1e-4
SOLVED = 1e-9
SAME_VALUE = 1e-4


class FigureError(ValueError):
    pass


def read_figure(spec): #checks the figure part of a spec and returns it in a tidy form, raising FigureError with a clear message if anything is wrong
    view = spec.get("view")
    if view not in ("side", "top"):
        raise FigureError("view must be \"side\" (seen from the side, with ground and sky) or \"top\" (seen from above, like a map)")
    points = spec.get("points")
    if not isinstance(points, list) or len(points) < 2 or not all(isinstance(p, str) for p in points) or len(set(points)) != len(points):
        raise FigureError("points must be a list of at least two different point names, such as [\"A\", \"B\", \"C\"]")

    circles = {}
    for circle in spec.get("circles") or []:
        if not isinstance(circle, dict) or circle.get("centre") not in points or circle.get("through") not in points:
            raise FigureError("each circle needs a \"centre\" and a \"through\" point, both from the points list")
        circles[circle["centre"]] = circle["through"]

    facts = []
    for fact in spec.get("facts") or []:
        kind = fact.get("type") if isinstance(fact, dict) else None
        names = fact.get("points") if isinstance(fact, dict) else None
        if kind != "order" and kind not in FACT_POINTS:
            raise FigureError(f"unknown fact type {kind!r}; use one of {list(FACT_POINTS) + ['order']}")
        if not isinstance(names, list) or any(p not in points for p in names):
            raise FigureError(f"the {kind} fact {names} names points that are not in the points list")
        needed = FACT_POINTS.get(kind)
        if (needed and len(names) != needed) or (kind == "order" and len(names) < 3):
            raise FigureError(f"a {kind} fact needs {needed or 'at least 3'} points, but got {names}")
        if kind in ("length", "angle"):
            value = fact.get("value")
            if not isinstance(value, (int, float)) or value <= 0 or (kind == "angle" and value >= 180):
                raise FigureError(f"the {kind} fact {names} needs a positive value" + (" below 180" if kind == "angle" else ""))
        if kind == "on_circle" and fact.get("centre") not in circles:
            raise FigureError(f"the on_circle fact for {names} needs \"centre\" to be the centre of a circle in circles")
        facts.append(dict(fact, show=bool(fact.get("show")) and kind in SHOWABLE))

    ground = spec.get("ground") or []
    if view == "side" and (not isinstance(ground, list) or not ground or any(p not in points for p in ground)):
        raise FigureError("a side view needs \"ground\": the list of points that lie on the ground, such as [\"B\", \"C\"]")
    if view == "top" and ground:
        raise FigureError("a top view has no ground; use \"ground\": []")
    if not any(f["type"] == "length" for f in facts):
        raise FigureError("the facts need at least one length, so the figure has a size (a hidden one with show false is fine)")
    return {"view": view, "points": points, "facts": facts, "circles": circles, "ground": ground}


def unit(vector): #a vector scaled to length 1 (or left as it is if it has no length)
    size = math.hypot(*vector)
    return vector / size if size > 1e-12 else vector

def cross(a, b): #the 2D cross product: zero when two directions are parallel
    return a[0] * b[1] - a[1] * b[0]

def angle_at(p, v, q): #the angle in degrees at v between the lines to p and to q, from 0 to 180
    a, b = p - v, q - v
    return math.degrees(math.atan2(abs(cross(a, b)), float(a @ b)))

def distance(p, q): #the straight-line distance between two points
    return float(math.hypot(*(p - q)))


def residuals(figure, xy, size, gauge): #how far the coordinates are from meeting every fact: all zeros means every fact holds
    names = {p: i for i, p in enumerate(figure["points"])}
    at = lambda p: xy[names[p]]
    out = []
    for fact in figure["facts"]:
        kind, p = fact["type"], [at(n) for n in fact["points"]]
        if kind == "length":
            out.append((distance(p[0], p[1]) - fact["value"]) / size)
        elif kind == "angle":
            out.append((angle_at(*p) - fact["value"]) / 60)
        elif kind == "right_angle":
            out.append(float(unit(p[0] - p[1]) @ unit(p[2] - p[1])))
        elif kind == "horizontal":
            out.append((p[0][1] - p[1][1]) / size)
        elif kind == "vertical":
            out.append((p[0][0] - p[1][0]) / size)
        elif kind == "parallel":
            out.append(cross(unit(p[1] - p[0]), unit(p[3] - p[2])))
        elif kind == "perpendicular":
            out.append(float(unit(p[1] - p[0]) @ unit(p[3] - p[2])))
        elif kind == "equal":
            out.append((distance(p[0], p[1]) - distance(p[2], p[3])) / size)
        elif kind == "on_line":
            out.append(cross(p[0] - p[1], unit(p[2] - p[1])) / size)
        elif kind == "midpoint":
            out.extend((p[0] - (p[1] + p[2]) / 2) / size)
        elif kind == "on_circle":
            centre = fact["centre"]
            out.append((distance(p[0], at(centre)) - distance(at(figure["circles"][centre]), at(centre))) / size)
        elif kind == "order":
            direction = unit(p[-1] - p[0])
            for middle in p[1:-1]:
                out.append(cross(middle - p[0], direction) / size)
            steps = [float((b - a) @ direction) for a, b in zip(p, p[1:])]
            out.extend(min(step, 0.0) / size for step in steps)
    for p in figure["ground"]:
        out.append(at(p)[1] / size)
    first = at(gauge["origin"])
    out.extend([first[0] / size, first[1] / size])
    if gauge.get("level"):
        a, b = gauge["level"]
        out.append((at(a)[1] - at(b)[1]) / size)
    return np.array(out)


def gauge_for(figure): #pins the figure down so it cannot slide or spin: one point at (0, 0), and the first two points level if nothing else fixes the direction
    origin = figure["ground"][0] if figure["ground"] else figure["points"][0]
    fixed = len(figure["ground"]) >= 2 or any(f["type"] in ("horizontal", "vertical") for f in figure["facts"])
    return {"origin": origin, "level": None if fixed else figure["points"][:2]}


def measure(unknown, coords, circles): #works out the value of the unknown (a length, angle, area, perimeter, circle area or circumference, or a sum or difference of these) from coordinates
    if not isinstance(unknown, dict):
        raise FigureError(f"the unknown must be an object such as {{\"type\": \"length\", \"points\": [\"A\", \"B\"]}}, or null, but got {unknown!r}")
    kind = unknown.get("type")
    if kind in ("sum", "difference"):
        parts = [measure(part, coords, circles) for part in unknown.get("parts") or []]
        if len(parts) < 2:
            raise FigureError(f"a {kind} unknown needs at least two parts")
        return sum(parts) if kind == "sum" else parts[0] - sum(parts[1:])
    if kind in ("circle_area", "circumference"):
        centre = unknown.get("centre")
        if centre not in circles:
            raise FigureError(f"the {kind} unknown needs \"centre\" to be the centre of a circle")
        radius = distance(coords[centre], coords[circles[centre]])
        return math.pi * radius ** 2 if kind == "circle_area" else 2 * math.pi * radius
    names = unknown.get("points") or []
    if any(p not in coords for p in names):
        raise FigureError(f"the unknown names points that are not in the points list: {names}")
    p = [coords[n] for n in names]
    if kind == "length" and len(p) == 2:
        return distance(*p)
    if kind == "angle" and len(p) == 3:
        return angle_at(*p)
    if kind in ("area", "perimeter") and len(p) >= 3:
        if kind == "perimeter":
            return sum(distance(a, b) for a, b in zip(p, p[1:] + p[:1]))
        x, y = np.array([q[0] for q in p]), np.array([q[1] for q in p])
        return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2
    raise FigureError(f"the unknown {unknown} is not one of {list(UNKNOWN_TYPES)} with the right number of points")


def loose_points(figure, xy, size, gauge): #lists the points the facts do not pin down, by finding the directions the figure can still move in without breaking any fact
    step, base = 1e-6, residuals(figure, xy, size, gauge)
    columns = []
    for i in range(xy.size):
        moved = xy.copy().ravel()
        moved[i] += step * size
        columns.append((residuals(figure, moved.reshape(xy.shape), size, gauge) - base) / step)
    singular, vectors = np.linalg.svd(np.array(columns).T)[1:]
    free = vectors[np.sum(singular > 1e-5 * max(singular.max(), 1e-12)):]
    loose = set()
    for vector in free:
        for i, name in enumerate(figure["points"]):
            if math.hypot(vector[2 * i], vector[2 * i + 1]) > 0.1:
                loose.add(name)
    return [p for p in figure["points"] if p in loose]


def solve(spec): #finds coordinates (in the question's units) that meet every fact, and reports if the facts leave the figure loose or allow different answers
    figure = read_figure(spec)
    size = max(f["value"] for f in figure["facts"] if f["type"] == "length")
    gauge = gauge_for(figure)
    count = len(figure["points"])
    random = np.random.default_rng(0)

    found = []
    for _ in range(STARTS):
        start = random.uniform(-size, size, (count, 2))
        if figure["view"] == "side":
            start[:, 1] = np.abs(start[:, 1])
        misfit = lambda flat: residuals(figure, flat.reshape(count, 2), size, gauge)
        fit = least_squares(misfit, start.ravel(), max_nfev=400)
        if np.max(np.abs(fit.fun)) > CLOSE:
            continue
        fit = least_squares(misfit, fit.x, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=100)
        xy = fit.x.reshape(count, 2)
        if np.max(np.abs(fit.fun)) > SOLVED:
            continue
        if figure["view"] == "side" and xy[:, 1].min() < -1e-6 * size and xy[:, 1].max() <= 1e-6 * size:
            xy[:, 1] *= -1
        gaps = [distance(xy[i], xy[j]) for i in range(count) for j in range(i + 1, count)]
        if min(gaps) < 1e-3 * size:
            continue
        below = int(np.sum(xy[:, 1] < -1e-6 * size)) if figure["view"] == "side" else 0
        found.append((below, xy))
        if len(found) >= ENOUGH:
            break

    if not found:
        raise FigureError("no figure can meet all the facts together; one of them is wrong or they contradict each other")
    found.sort(key=lambda entry: entry[0])
    best = found[0][1]
    loose = loose_points(figure, best, size, gauge)
    if loose:
        raise FigureError(f"the facts do not fix the position of point(s) {loose}; add a fact (a hidden one with show false is fine) "
                          "such as a length, an angle, or that the point lies on a line")

    coords = {p: best[i] for i, p in enumerate(figure["points"])}
    result = {"figure": figure, "coords": coords, "size": size, "value": None}
    unknown = spec.get("unknown")
    if unknown:
        value = measure(unknown, coords, figure["circles"])
        others = [measure(unknown, {p: xy[i] for i, p in enumerate(figure["points"])}, figure["circles"])
                  for below, xy in found if below == found[0][0]]
        if max(abs(v - value) for v in others) > SAME_VALUE * max(1.0, abs(value)):
            choices = sorted({round(v, 3) for v in others})
            raise FigureError(f"the facts allow more than one figure, giving different answers {choices}; add an order fact "
                              "(points along a line in order) or another fact that picks the right one")
        result["value"] = value
    return result