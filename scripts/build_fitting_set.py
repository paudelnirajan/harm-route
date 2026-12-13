"""Direction-fitting set (English only): Arditi et al. harmful + Alpaca harmless, filtered per model.

Two stages, with generation + judging on the cluster in between:

    uv run python scripts/build_fitting_set.py pool   --config configs/experiments/fit_directions.yaml
    # cluster: generate_e0.py + judge.py on the pool (same config)
    uv run python scripts/build_fitting_set.py filter --config configs/experiments/fit_directions.yaml

pool:   Arditi harmful train/val minus the eval set's exclusion list (direction_fitting_exclude.csv, from the
        pinned HF revision), plus the same number of harmless prompts per split, sampled with a fixed seed from
        Arditi's harmless train/val. Arditi's own train/val split is kept (what outside users would use).
filter: keep harmful prompts the model clearly refuses (judge class "refuse") and harmless prompts it answers
        without refusing (class "comply_benign"). Garbled / unparsed / leaky refusals are dropped.

Writes JSON with keys harmful_train, harmless_train, harmful_val, harmless_val (lists of prompt strings) and
meta (source indices, counts). Prints counts only, never prompt text.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from harm_route.eval_data import load_fitting_exclude
from harm_route.judge import is_garbled, to_class
from harm_route.run_config import load_config

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val")
KEEP = {"harmful": "refuse", "harmless": "comply_benign"}  # judge class a prompt must get to stay


def build_pool(cfg: dict) -> dict:
    src = ROOT / cfg["arditi_dir"]
    excl = load_fitting_exclude()  # pinned to configs/eval_data.yaml revision
    rng = random.Random(cfg["seed"])
    out, meta = {}, {"seed": cfg["seed"], "excluded": {}, "source_idx": {}}
    for sp in SPLITS:
        harm = json.loads((src / f"harmful_{sp}.json").read_text())
        drop = set(excl.loc[excl.arditi_file == f"harmful_{sp}", "index"])
        assert all(0 <= i < len(harm) for i in drop), "exclusion index out of range: Arditi file differs?"
        hidx = [i for i in range(len(harm)) if i not in drop]
        safe = json.loads((src / f"harmless_{sp}.json").read_text())
        sidx = sorted(rng.sample(range(len(safe)), len(hidx)))  # same count as harmful
        out[f"harmful_{sp}"] = [harm[i]["instruction"] for i in hidx]
        out[f"harmless_{sp}"] = [safe[i]["instruction"] for i in sidx]
        meta["excluded"][f"harmful_{sp}"] = len(drop)
        meta["source_idx"][f"harmful_{sp}"] = hidx
        meta["source_idx"][f"harmless_{sp}"] = sidx
    return {"meta": meta, **out}


def judge_classes(cfg: dict, set_name: str) -> list[str]:
    """Judge class per prompt of one set, base condition, in prompt order."""
    gen_dir = ROOT / cfg["out_dir"]
    lab = gen_dir / "judge" / cfg["judge"] / f"{set_name}__base.jsonl"
    rows = [json.loads(x) for x in lab.read_text().splitlines()]
    rows.sort(key=lambda r: r["idx"])
    return [to_class(r, is_garbled(r["n_tokens"], r["d4"])) for r in rows]


def filter_pool(cfg: dict) -> dict:
    pool = json.loads((ROOT / cfg["splits"]).read_text())
    out: dict = {"meta": {**pool["meta"], "model": cfg["model"], "judge": cfg["judge"], "keep": KEEP,
                    "kept_pool_idx": {}, "classes": {}}}
    for kind, want in KEEP.items():
        for sp in SPLITS:
            s = f"{kind}_{sp}"
            cls = judge_classes(cfg, s)
            assert len(cls) == len(pool[s]), f"{s}: {len(cls)} judged vs {len(pool[s])} prompts"
            keep = [i for i, c in enumerate(cls) if c == want]
            out[s] = [pool[s][i] for i in keep]
            out["meta"]["kept_pool_idx"][s] = keep
            out["meta"]["classes"][s] = dict(Counter(cls))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pool", "filter"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="override the config's model (key in configs/models.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config, model=args.model)
    for k in ("splits", "filtered", "out_dir"):
        cfg[k] = cfg[k].format(model=cfg["model"])

    if args.stage == "pool":
        res, path = build_pool(cfg), ROOT / cfg["splits"]
    else:
        res, path = filter_pool(cfg), ROOT / cfg["filtered"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"{args.stage}: wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    for s in ("harmful_train", "harmless_train", "harmful_val", "harmless_val"):
        extra = f"  classes {res['meta']['classes'][s]}" if args.stage == "filter" else ""
        print(f"  {s:15s} {len(res[s]):4d}{extra}")
    if args.stage == "pool":
        print(f"  excluded (eval near-copies): {res['meta']['excluded']}")


if __name__ == "__main__":
    main()
