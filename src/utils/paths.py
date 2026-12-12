from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]


def config(key):
    # JSON syntax is a strict subset of YAML. No loader dependency needed.
    return json.loads((ROOT / "configs" / (key + ".yaml")).read_text(encoding="utf8"))


def result(name):
    folder = ROOT / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


DATASET = config("dataset")
HEALTHY = ROOT / "datasets" / DATASET["healthy"]
SPLIT = ROOT / "datasets" / DATASET["split"]
PROCESSED = ROOT / "datasets" / "processed"
HTML = ROOT / "reports" / "html"
HTML.mkdir(exist_ok=True, parents=True)
TERMS = ROOT / "src" / "visualization" / "terms.txt"
