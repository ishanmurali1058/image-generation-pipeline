import io
import urllib.request

import fal_client
from PIL import Image

from pipeline.llm import PRICES

IMAGE_MODEL = "fal-ai/flux/schnell"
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


def edit_image(prompt, sketch_path, width=1024, height=768): #has the editing model restyle a code-drawn sketch, and returns every candidate with its safety flag and the total cost
    sketch_url = fal_client.upload_file(str(sketch_path))
    result = fal_client.subscribe(EDIT_MODEL, arguments={
        "prompt": prompt,
        "image_url": sketch_url,
        "num_images": EDIT_CANDIDATES,
        "guidance_scale": EDIT_GUIDANCE,
        "resolution_mode": "match_input",
        "output_format": "png",
        "enable_safety_checker": True,
    })

    images, cost = [], 0.0
    for entry in result["images"]:
        with urllib.request.urlopen(entry["url"]) as response:
            image = Image.open(io.BytesIO(response.read())).convert("RGB")
        cost += image.width * image.height / 1_000_000 * PRICES["image"][EDIT_MODEL]["per_megapixel"]
        images.append(image.resize((width, height)))
    flags = [bool(flag) for flag in (result.get("has_nsfw_concepts") or [False] * len(images))]
    return {"images": images, "flags": flags, "cost": cost}