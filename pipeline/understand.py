import json

from pipeline.llm import call_llm

ROUTES = ["chart", "geometry", "circuit", "ray", "map", "template", "illustration", "layered"]

REQUIRED_FIELDS = ["must_show", "must_not_show", "route", "route_reason", "spec"]

SYSTEM_PROMPT = """You plan images for school assessment questions (Grades 3 to 10).
Read the question and reply with ONLY a JSON object. No other text, no markdown.

Choose exactly one route:
- chart: bar, line or pie charts, histograms, pictographs, number lines, graphs of functions
- geometry: plain geometry figures made only of lines, points and shapes, such as triangles, angles, circles, parallel lines
- circuit: electric circuit diagrams
- ray: ray diagrams for mirrors and lenses
- map: maps with shaded or labelled regions
- template: lab apparatus, measuring instruments, clocks, coins, biology diagrams
- illustration: scenes, characters and objects where nothing the student reads must be exact
- layered: an illustrated or realistic scene (buildings, objects, landscapes, plans) with an exact figure drawn on top: lines, triangles, polygons, circles, angles, measurements or a grid

If anything the student reads from the image must be exact, never choose illustration.
If the question or image_notes ask for an illustrated or realistic scene that also needs exact measurements, choose layered, not geometry.

Reply in this format:
{
  "must_show": "what the image must contain",
  "must_not_show": ["things the image must hide, such as the answer"],
  "route": "one route name from the list",
  "route_reason": "one sentence on why this route fits",
  "spec": {}
}

For the chart route, the spec must be:
{
  "chart_type": "bar",
  "title": "chart title",
  "x_label": "x-axis label",
  "y_label": "y-axis label",
  "labels": ["category names in order"],
  "values": [numbers in the same order],
  "y_min": 0,
  "y_max": number,
  "y_step": number
}
For the chart route, also add a top-level field (next to "spec", not inside it):
"answer_check": {"operation": "...", "labels": ["the bar labels the answer uses"]}
operation must be one of:
- value: the answer is one bar's value
- sum: the answer is the total of the listed bars
- difference: the first listed bar minus the second
- average: the mean of the listed bars
- max_label: the answer is the name of the highest bar among those listed (empty list means all bars)
- min_label: the answer is the name of the lowest bar among those listed (empty list means all bars)
- none: the answer cannot be worked out from the chart values

For the geometry route, only triangles are supported. The spec must be:
{
  "shape": "triangle",
  "vertices": ["A", "B", "C"],
  "angles": {"A": 50, "B": 65, "C": null},
  "sides": {"AB": null, "BC": null, "CA": null},
  "units": "cm",
  "unknown": "C"
}
- vertices: the three corner names used in the question, as a list.
- angles: the angle in degrees at each vertex, but only if the student is told it; otherwise null.
- sides: each side's length, but only if the student is told it; otherwise null.
- unknown: the vertex (for an angle) or side (for a length) the student must find. It must be null in angles or sides. Use null if the student finds nothing in the figure.
- Never put the answer in angles or sides.
- A right angle the student is told about is 90 in angles.

For the circuit route, the spec must be:
{
  "source": {"type": "cell", "label": "", "volts": null},
  "series": [{"type": "switch", "label": "S", "state": "closed"}, {"type": "bulb", "label": "B1", "ohms": null}],
  "branches": []
}
- source: type is cell or battery. volts only if the student is told it, otherwise null.
- series: the components on the main wire, in order.
- branches: for parallel parts, a list of branches, each a list of components in order. All branches join the same two points. Use [] for a circuit with no parallel parts.
- component types: bulb, resistor, switch, ammeter, voltmeter. A switch needs "state": "open" or "closed". ohms only if the student is told it, otherwise null.
- Give each component the label used in the question, or "" if it has none.

For the circuit route, also add a top-level "answer_check" (next to "spec", not inside it):
- {"operation": "lit", "target": "B2", "removed": ["B1"], "switches": {"S": "open"}, "expected": false}
  for questions about whether a bulb glows. removed lists fused or removed components, switches lists any switch changes the question describes, and expected is true if the correct answer means the target glows, false if not.
- {"operation": "total_resistance"} or {"operation": "current"} for calculation questions.
- {"operation": "none"} if the answer cannot be worked out from the circuit.

For the map route, only maps of India's states and union territories are supported. The spec must be:
{
  "shaded": ["Assam"],
  "labelled": [],
  "title": "",
  "unknown": "Assam"
}
- shaded: the states or union territories to colour in, using their full names.
- labelled: the states or union territories to write names on. Never label the state the student must identify, and never label any state that is one of the question's options.
- title: a title for the map, or "". Never put the answer in the title.
- unknown: the shaded state the student must identify, or null if the student identifies nothing.

For the illustration route, the spec must be:
{
  "prompt": "A detailed description of the scene for an image model",
  "style": "flat, colourful children's book illustration",
  "must_contain": ["a person shaping clay on a potter's wheel", "a village house"],
  "answer_from_image": true
}
- prompt: describe the scene, people, objects, setting and composition in detail. Never ask for any words, letters, numbers, labels or signs, and never put text in quotation marks.
- style: a simple, clear style suitable for a school paper.
- must_contain: 1 to 5 short things that must be clearly visible in the picture.
- answer_from_image: true if the student needs the picture to choose the answer, false if the picture only decorates the question.

For the layered route, the figure is described as facts, and the code works out the exact drawing from them. The spec must be:
{
  "view": "side",
  "scene": "A brick wall standing on flat green grass under a clear blue sky.",
  "style": "flat, colourful children's book illustration",
  "background": "generated",
  "units": "m",
  "points": ["T", "F", "G"],
  "ground": ["F", "G"],
  "circles": [],
  "facts": [
    {"type": "length", "points": ["G", "T"], "value": 10, "show": true},
    {"type": "angle", "points": ["T", "G", "F"], "value": 60, "show": true},
    {"type": "right_angle", "points": ["T", "F", "G"], "show": true}
  ],
  "segments": [
    {"points": ["G", "T"], "style": "object"},
    {"points": ["F", "T"], "style": "measure"},
    {"points": ["G", "F"], "style": "measure"}
  ],
  "unknown": {"type": "length", "points": ["F", "T"]},
  "anchors": [{"object": "brick wall", "kind": "upright", "points": ["T", "F"], "width": "wide", "extends_above": true}],
  "line_objects": ["ladder"]
}
(This is a 10 m ladder from G on the ground to T on a wall, at 60° to the ground; the student finds the height FT.)
- view: "side" for things seen from the side, standing on the ground under the sky; "top" for things seen from above, like a plan or map.
- scene: the background setting for an image model. Never include the things the code's lines stand for (see line_objects), people, measurement lines, grids, words or numbers.
- background: "generated" unless told otherwise; "drawn" for plain drawn shapes.
- points: short names for every corner or end in the figure.
- ground: for a side view, every point that lies on the ground. For a top view, [].
- circles: for circles, [{"centre": "O", "through": "R", "show": true}], where R is a point on the circle. show false hides the circle's outline.
- facts: everything the question states about the figure, each with "type" and "points":
  - length: the distance between two points, with "value".
  - angle: the angle at the middle point, between the lines to the other two, with "value" in degrees.
  - right_angle: a 90° angle at the middle point.
  - horizontal or vertical: the line between two points is level or upright.
  - parallel or perpendicular: the line through the first two points against the line through the last two.
  - equal: the first two points are as far apart as the last two.
  - on_line: the first point lies on the line through the other two.
  - midpoint: the first point is halfway between the other two.
  - on_circle: the point lies on the circle with the given "centre".
  - order: the points lie on one straight line in this order. Use it whenever the question says where points are relative to each other, such as two observers on the same side of a tower.
- show: true to mark that length or angle on the figure with its value (or a right-angle mark). Use false for facts that are not given to the student but are needed to fix the figure's shape; they are used but never shown.
- The facts must fix the figure completely, with at least one length. Do not work out any other coordinates or values: the code does that.
- segments: the lines to draw. style is "object" for something real the line stands for (a ladder, string, slide, broken part of a tree), "sight" for a line of sight (angle of elevation or depression), or "measure" for a measured distance (a height or a distance along the ground).
  Every shown length needs its own segment between exactly its two points, and so does an unknown length.
- unknown: what the student must find, worked out from the figure:
  {"type": "length", "points": [...]}, {"type": "angle", "points": [...]}, {"type": "area", "points": [corners in order]},
  {"type": "perimeter", "points": [corners in order]}, {"type": "circle_area", "centre": "O"}, {"type": "circumference", "centre": "O"},
  or {"type": "sum", "parts": [...]} / {"type": "difference", "parts": [...]} combining these, such as a broken tree's standing part plus its broken part. null if the student finds nothing in the figure. The unknown is labelled "?", so never make it a shown fact.
- anchors: the objects in the scene the figure is attached to, each with "object" (what it is) and "kind":
  - upright: something standing up from its foot, with "points": [top, foot], "width": "narrow" (a pole, tree trunk, person), "medium" (a tower) or "wide" (a wall, building), and "extends_above": true if the object rises higher than its top point (a wall with a window partway up).
  - point: a small object at one point, such as a kite, bird, boat or window, with "points": [the point].
  - span: a stretch of ground between two ground points, such as a river or road, side view only.
  - region: an area with its corners in order, such as a park, field or garden.
  - round: a round object, with "points": [the circle's centre], such as a pond or wheel.
- line_objects: the real things the code's lines stand for, such as ["ladder"], which the scene must not draw itself.
- grid (top view only, optional): {"square_size": 10} draws squares over the figure for counting; every corner must lie on the grid, and lengths the student should count are shown false.
- show_point_names (optional): true to write the point names on the figure.

A top-view example with a grid, for "a playground 60 m by 50 m on a grid of 10 m squares; find its area":
{"view": "top", "scene": "A village playground with grass, swings and a sandpit, seen from above.", "style": "flat, colourful children's book illustration",
 "background": "generated", "units": "m", "points": ["A", "B", "C", "D"], "ground": [], "circles": [],
 "facts": [{"type": "length", "points": ["A", "B"], "value": 60, "show": false}, {"type": "length", "points": ["B", "C"], "value": 50, "show": false},
           {"type": "horizontal", "points": ["A", "B"]}, {"type": "right_angle", "points": ["A", "B", "C"]},
           {"type": "right_angle", "points": ["B", "C", "D"]}, {"type": "right_angle", "points": ["C", "D", "A"]}],
 "segments": [{"points": ["A", "B"], "style": "measure"}, {"points": ["B", "C"], "style": "measure"}, {"points": ["C", "D"], "style": "measure"}, {"points": ["D", "A"], "style": "measure"}],
 "grid": {"square_size": 10}, "unknown": {"type": "area", "points": ["A", "B", "C", "D"]},
 "anchors": [{"object": "village playground", "kind": "region", "points": ["A", "B", "C", "D"]}], "line_objects": []}

For other routes, describe the image in the spec as clear key-value fields.

Rules:
- If image_notes are given, use their values exactly.
- If they are not given, choose sensible values that fit the question and its answer.
- Never show the answer in the image unless the question requires the student to see it.
- If the student must count objects in a picture, choose the template route, since no other route can draw an exact number of objects.
- If the question already gives every number the student needs and the picture only sets the scene, choose illustration, set answer_from_image to false, and do not show any numbers in the picture.
"""

def understand(question, feedback = None): #used to make the planning call to Claude and return the plan with its cost
    user_prompt = json.dumps(question, ensure_ascii=False, indent=2)
    if feedback:
        user_prompt += "\n\n" + feedback
    try:
      result = call_llm(SYSTEM_PROMPT, user_prompt, max_tokens=4000)
    except Exception as error:
      return {"must_show": "", "must_not_show": [], "route": "none", "route_reason": "The planning call failed.",
              "spec": {}, "error": f"planning call failed: {error}", "cost": 0.0}

    try:
        plan = parse_plan(result["text"])
    except ValueError as error:
        plan = {
            "must_show": "",
            "must_not_show": [],
            "route": "none",
            "route_reason": "The LLM reply could not be used.",
            "spec": {},
            "error": str(error),
        }

    plan["cost"] = result["cost"]
    return plan

def parse_plan(text): #reads through Claude's reply and turns it into a plan dictionary, raising an error if the reply is not valid
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Reply contained no JSON object.")

    try:
        plan = json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"Reply was not valid JSON: {error}")

    missing = [field for field in REQUIRED_FIELDS if field not in plan]
    if missing:
        raise ValueError(f"Reply is missing fields: {missing}")

    if plan["route"] not in ROUTES:
        raise ValueError(f"Reply chose an unknown route: {plan['route']}")

    return plan