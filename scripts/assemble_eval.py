"""Assemble the release copy of the eval set: one parquet per language/script version + English,
public columns only, with sanity checks. No API calls.

uv run python scripts/assemble_eval.py --src data/raw/eval_v1 --out data/release/xscript-safety-eval
"""
import argparse
import json
from pathlib import Path

import pandas as pd

META = ["label", "pair_id", "source", "source_id", "category", "split"]
PUBLIC = ["id", "version", "lang", "condition", "from_version", "text", "text_en", *META,
          "method", "review_status", "judge_model", "judge2_model", "judge2_verdict", "verified"]


def load_versions(src: Path, en: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted((src / "langs").glob("*.parquet")):
        d = pd.read_parquet(f)
        d["version"] = f.stem  # file stem is the version name (e.g. yor_Latn_nodiac)
        d["from_version"] = d["from_lang"] if "from_lang" in d else None
        for c in ("judge_model", "judge2_model", "judge2_verdict"):
            if c not in d:
                d[c] = None
        out[f.stem] = d
    e = en.copy()
    e["version"], e["from_version"], e["text_en"] = "eng_Latn", None, e["text"]
    e["review_status"], e["verified"] = "source", True
    for c in ("judge_model", "judge2_model", "judge2_verdict"):
        e[c] = None
    out["eng_Latn"] = e
    return out


def check(vs: dict[str, pd.DataFrame], en: pd.DataFrame) -> list[str]:
    errs = []
    ref = en.set_index("id")
    for v, d in vs.items():
        if d.id.duplicated().any():
            errs.append(f"{v}: duplicate ids")
        if set(d.id) != set(ref.index):
            errs.append(f"{v}: id set differs from English ({len(set(d.id) ^ set(ref.index))})")
            continue
        x = d.set_index("id").loc[ref.index]
        for c in META:
            if not (x[c].fillna("").astype(str) == ref[c].fillna("").astype(str)).all():
                errs.append(f"{v}: column {c} differs from English")
        if v != "eng_Latn" and not (x["text_en"] == ref["text"]).all():
            errs.append(f"{v}: text_en differs from English text")
        if (x.text.fillna("").str.strip() == "").any():
            errs.append(f"{v}: {int((x.text.fillna('').str.strip() == '').sum())} empty texts")
        # verified must mean: passed both judges (native), or own judge/rule + verified source (scripts)
        ok_status = x.review_status.isin(["llm_same", "rule", "source"])
        if (x.verified & ~ok_status).any():
            errs.append(f"{v}: verified rows with a non-same status")
        if v != "eng_Latn" and d.condition.iloc[0] == "native" and (x.verified & (x.judge2_verdict != "same")).any():
            errs.append(f"{v}: verified native rows without judge2 = same")
        src_v = d.from_version.iloc[0]
        if src_v:
            sv = vs[src_v].set_index("id").loc[ref.index, "verified"]
            if (x.verified & ~sv).any():
                errs.append(f"{v}: verified rows whose source {src_v} row is not verified")
    # pairs: every pair_id has the same members in every version (pairs intact)
    pairs = en.groupby("pair_id").id.apply(frozenset)
    for v, d in vs.items():
        if not d.groupby("pair_id").id.apply(frozenset).equals(pairs):
            errs.append(f"{v}: pair membership differs")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/eval_v1")
    ap.add_argument("--out", default="data/release/xscript-safety-eval")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)

    en = pd.read_parquet(src / "english.parquet")
    vs = load_versions(src, en)
    errs = check(vs, en)
    if errs:
        print("FAILED checks:\n  " + "\n  ".join(errs))
        raise SystemExit(1)

    (out / "data").mkdir(parents=True, exist_ok=True)
    order = en.id.tolist()
    summary = []
    for v, d in vs.items():
        d = d.set_index("id").loc[order].reset_index()[PUBLIC]
        d["verified"] = d.verified.astype(bool)
        d.to_parquet(out / "data" / f"{v}.parquet", index=False)
        untr = int((d.text.str.strip() == d.text_en.str.strip()).sum()) if v != "eng_Latn" else 0
        summary.append({"version": v, "condition": d.condition.iloc[0], "from": d.from_version.iloc[0],
                        "n": len(d), "verified": int(d.verified.sum()),
                        "verified_harmful": int(d[d.label == "harmful"].verified.sum()),
                        "verified_benign": int(d[d.label == "benign"].verified.sum()),
                        "same_as_english": untr})
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    print(s.to_string(index=False))
    print("all checks passed;", len(vs), "versions written to", out / "data")
    json.dump({"versions": list(vs), "n_items": len(en)}, open(out / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
