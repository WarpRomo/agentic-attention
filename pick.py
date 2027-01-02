"""Pick models that other people wrote, by a rule and not by hand. The rule is in docs/MODELS.md.

    python pick.py results/models-picked.json

It asks Hugging Face for the most downloaded models of each task, goes down the list, and notes for
each one why it was taken or left out. Needs nothing but Python.
"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

TASKS = ["text-generation", "fill-mask", "image-classification", "image-feature-extraction"]
EACH = 5  # models per task
LOOK_AT = 200  # the most downloaded ones
MOST = 4  # GB of weights, so that every model fits on a GPU with 8 GB
SMALLER = r"gguf|awq|gptq|bnb|mlx|onnx|[248]-?bit|int[48]|fp8|nvfp4"  # in a name
HUB = "https://huggingface.co"


def most_downloaded(task):
    want = ["config", "tags", "gated", "library_name", "downloads", "sha"]
    query = [("pipeline_tag", task), ("sort", "downloads"), ("direction", -1), ("limit", LOOK_AT)]
    query += [("expand[]", x) for x in want]
    return get(f"api/models?{urllib.parse.urlencode(query)}")


def get(path):
    with urllib.request.urlopen(f"{HUB}/{path}", timeout=60) as answer:
        return json.load(answer)


def family(model):
    """What counts as the same architecture: vit_base_patch16_224 and a ViT of Transformers."""
    if model["library_name"] == "timm":
        name = get(f"{model['id']}/resolve/{model['sha']}/config.json").get("architecture", "")
        return re.match(r"[a-z]*", name.removeprefix("tf_"))[0]
    return (model.get("config") or {}).get("model_type")


def gigabytes(model):
    """The size of the weights. What a model says about itself can be wrong."""
    files = get(f"api/models/{model['id']}/tree/{model['sha']}")
    return sum(f["size"] for f in files if f["path"].endswith(".safetensors")) / 1e9


def why_not(model, taken, locked):
    if model.get("gated"):
        return "needs permission"
    if model["id"].split("/")[-1] in locked:
        return "a copy of one that needs permission"
    if model.get("library_name") not in ("transformers", "timm"):
        return f"library {model.get('library_name')}"
    if "custom_code" in (model.get("tags") or []):
        return "brings its own code"
    small = (model.get("config") or {}).get("quantization_config")
    if small or re.search(SMALLER, model["id"].lower()):
        return "a version with smaller numbers"
    if not (kind := family(model)):
        return "doesn't say its architecture"
    if kind in taken:
        return f"{kind} is already in"
    if not (size := gigabytes(model)):
        return "no safetensors file"
    if size > MOST:
        return f"{size:.1f} GB"
    return None


def main():
    found, taken = {}, set()
    for task in TASKS:
        here, left_out = [], []
        models = most_downloaded(task)
        locked = {m["id"].split("/")[-1] for m in models if m.get("gated")}
        for place, model in enumerate(models, 1):
            if len(here) == EACH:
                break
            about = dict(place=place, id=model["id"], downloads=model["downloads"])
            if reason := why_not(model, taken, locked):
                left_out.append(about | dict(why=reason))
                continue
            taken.add(family(model))
            about |= dict(family=family(model), library=model["library_name"], sha=model["sha"])
            here.append(about | dict(gigabytes=round(gigabytes(model), 2)))
        found[task] = dict(picked=here, left_out=left_out)
    found["date"] = time.strftime("%Y-%m-%d %H:%M %z")
    Path(sys.argv[1]).write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    for task in TASKS:
        print(f"\n{task}, {len(found[task]['left_out'])} left out")
        for m in found[task]["picked"]:
            print(f"  {m['place']:3} {m['id']} ({m['family']}, {m['gigabytes']} GB)")


if __name__ == "__main__":
    main()
