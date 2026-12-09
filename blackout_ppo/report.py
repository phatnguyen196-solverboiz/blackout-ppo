import json
from pathlib import Path


def write_report(result, output):
    template = Path(__file__).with_name("lab.html").read_text(encoding="utf-8")
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__BLACKOUT_DATA__", data), encoding="utf-8")
