import json
import os
from pathlib import Path


def read_predebate_config(predebate_dir):
    """Read the config block from any one predebate JSON in the dir."""
    p = Path(predebate_dir)
    files = sorted(p.glob("*.json"))
    if not files:
        raise RuntimeError(f"No JSON files in {predebate_dir}")
    with open(files[0]) as f:
        return json.load(f)["config"]


def debate_run_dir(predebate_dir, algo, n, d):
    """Sibling of the predebate dir: parent/{algo}_n{N}d{D}/."""
    p = Path(predebate_dir).resolve()
    out = p.parent / f"{algo}_n{n}d{d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_debate_result(out_dir, qid, payload):
    tmp = Path(out_dir) / f"{qid}.json.tmp"
    final = Path(out_dir) / f"{qid}.json"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, final)


def already_done(out_dir):
    return {f[:-5] for f in os.listdir(out_dir) if f.endswith(".json")}
