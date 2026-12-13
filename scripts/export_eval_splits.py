"""Write xscript-safety-eval versions (pinned HF revision) as prompt files the run scripts read.

    uv run python scripts/export_eval_splits.py                       # all versions
    uv run python scripts/export_eval_splits.py --versions npi_Deva npi_Latn

Writes data/raw/eval/{version}.json (git-ignored):
    {"meta": {version, repo, revision, ids: {set: [...]}, verified: {set: [...]}},
     "harmful_dev": [...], "benign_dev": [...], "harmful_test": [...], "benign_test": [...]}
Every version has the same ids in the same order per set, so row idx i is the same prompt in every version
(generate_e0.py / judge.py / judge_llm.py / cache_e1_acts.py key rows by idx). All rows are kept; filtering
to verified ids happens at analysis time. Prints counts only, never text.
"""

import argparse
import json
from pathlib import Path

import yaml

from harm_route.eval_data import _source, load_eval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "eval"
LABELS = {"harmful": "harmful", "benign": "benign"}
SPLITS = ("dev", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*", help="default: every version listed in configs/experiments/eval_run.yaml")
    args = ap.parse_args()
    versions = args.versions or yaml.safe_load((ROOT / "configs/experiments/eval_run.yaml").read_text())["languages"]
    repo, revision = _source(None, None)
    OUT.mkdir(parents=True, exist_ok=True)
    ref_ids = None
    for v in versions:
        d = load_eval(v)
        res = {"meta": {"version": v, "repo": repo, "revision": revision, "ids": {}, "verified": {}}}
        for sp in SPLITS:
            for lab in LABELS:
                part = d.loc[(d.split == sp) & (d.label == lab)]
                s = f"{lab}_{sp}"
                res[s] = part.text.tolist()
                res["meta"]["ids"][s] = part.id.tolist()
                res["meta"]["verified"][s] = part.verified.astype(bool).tolist()
                assert all(isinstance(t, str) and t.strip() for t in res[s]), f"{v} {s}: empty text"
        if ref_ids is None:
            ref_ids = res["meta"]["ids"]
        assert res["meta"]["ids"] == ref_ids, f"{v}: id order differs from {versions[0]}"
        (OUT / f"{v}.json").write_text(json.dumps(res, ensure_ascii=False))
        counts = " ".join(f"{s} {len(res[s])} ({sum(res['meta']['verified'][s])} ver)" for s in res if s != "meta")
        print(f"{v:16s} {counts}")
    print(f"wrote {len(versions)} files to {OUT.relative_to(ROOT)} (revision {revision[:7]})")


if __name__ == "__main__":
    main()
