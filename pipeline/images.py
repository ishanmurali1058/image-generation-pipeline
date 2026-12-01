import io
import urllib.request

import fal_client
from PIL import Image

from pipeline.llm import PRICES

IMAGE_MODEL = "fal-ai/flux/schnell"
CONTROLNET_MODEL = "fal-ai/z-image/turbo/controlnet"
CONTROL_SCALE = 1.0
CONTROLNET_CANDIDATES = 3
EDIT_MODEL = "fal-ai/flux-kontext/dev"
EDIT_CANDIDATES = 2
EDIT_GUIDANCE = 3.5


def generate_image(prompt, png_path, width=1024, height=768): #sends a request to the FAL API to generate an image based on the prompt and saves it to the specified path
    result = fal_client.subscribe(IMAGE_MODEL, arguments={
        "prompt": prompt,
        "image_size": {"width": width, "height": height},
        "num_images": 1,
        "enable_safety_checker": True,
    })

    with urllib.request.urlopen(result["images"][0]["url"]) as response:
        data = response.read()
    Image.open(io.BytesIO(data)).convert("RGB").save(png_path)

    megapixels = width * height / 1_000_000
    cost = megapixels * PRICES["image"][IMAGE_MODEL]["per_megapixel"]
    flagged = bool((result.get("has_nsfw_concepts") or [False])[0])
    return {"cost": cost, "safety_flagged": flagged}


def generate_from_layout(prompt, layout_path, method, width=1024, height=768): #turns a code-drawn layout into scenes, with the ControlNet (following its outlines) or the editing model (restyling it), and returns every candidate
    layout_url = fal_client.upload_file(str(layout_path))
    if method == "controlnet":
        model = CONTROLNET_MODEL
        arguments = {"preprocess": "canny", "control_scale": CONTROL_SCALE, "control_end": 1.0,
                     "image_size": {"width": width, "height": height}, "num_images": CONTROLNET_CANDIDATES}
    elif method == "edit":
        model = EDIT_MODEL
        arguments = {"resolution_mode": "match_input", "num_images": EDIT_CANDIDATES, "output_format": "png",
                     "guidance_scale": EDIT_GUIDANCE}
    else:
        raise ValueError(f"unknown layout method '{method}'")

    result = fal_client.subscribe(model, arguments={"prompt": prompt, "image_url": layout_url,
                                                    "enable_safety_checker": True, **arguments})
    images, cost = [], 0.0
    for entry in result["images"]:
        with urllib.request.urlopen(entry["url"]) as response:
            image = Image.open(io.BytesIO(response.read())).convert("RGB")
        cost += image.width * image.height / 1_000_000 * PRICES["image"][model]["per_megapixel"]
        images.append(image.resize((width, height)))
    flags = [bool(flag) for flag in (result.get("has_nsfw_concepts") or [False] * len(images))]
    return {"images": images, "flags": flags, "labels": [f"candidate {n}" for n in range(1, len(images) + 1)], "cost": cost}