"""Make the script versions of the eval set (romanized, other official script, no diacritics) from the
translated native files. Prints counts/flags only, never text.

    uv run python scripts/script_versions_eval.py --config configs/eval_scripts.yaml --pilot   # 20-prompt pilot files
    uv run python scripts/script_versions_eval.py --config configs/eval_scripts.yaml           # full

Each version is an entry in configs/languages.yaml with source romanize | transliterate | transform and `from`.
Output rows keep the English `id`; `lang` = the version's FLORES code, `condition` says what changed.
QC per item (flags listed, never auto-dropped): word_count (words added/dropped/merged), non_latin = letters
outside the target script. Existing full files are skipped.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from harm_route.romanize import load_english_words, qc_item, romanize_all
from harm_route.text_stats import dominant_script
from harm_route.transforms import TRANSFORMS
from harm_route.translate import read_key

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())
CONDITION = {"romanize": "romanized", "transliterate": "transliterated"}


def cached_llm(ids: list[str], texts: list[str], lang_name: str, llm: dict, key: str, cache: Path,
               chunk: int = 50) -> list[str]:
    """romanize_all in chunks; every finished chunk is appended to a JSONL cache (id -> output), so an
    interrupted run (rate limit, empty balance) resumes without paying for finished items again."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r["out"]
    todo = [(i, t) for i, t in zip(ids, texts) if i not in done]
    for c in range(0, len(todo), chunk):
        part = todo[c : c + chunk]
        outs = romanize_all([t for _, t in part], lang_name, llm, key)
        with cache.open("a") as f:
            for (i, _), o in zip(part, outs):
                if o is not None:  # blocked/failed items are not cached, so a rerun tries them again
                    f.write(json.dumps({"id": i, "out": o}, ensure_ascii=False) + "\n")
                done[i] = o
    return [done.get(i) for i in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilot", action="store_true", help="read and write the pilot/ files")
    ap.add_argument("--versions", nargs="+", help="subset of the config's versions")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    sub = "pilot" if args.pilot else ""
    in_dir, out_dir = ROOT / cfg["in_dir"] / sub, ROOT / cfg["out_dir"] / sub
    key = read_key(cfg["llm"]["key_file"]) if "key_file" in cfg["llm"] else None
    english_words = load_english_words()

    for v in args.versions or cfg["versions"]:
        L = LANGS[v]
        path = out_dir / f"{v}.parquet"
        if path.exists() and not args.pilot:
            print(f"{v:16s} exists, skipped")
            continue
        src = pd.read_parquet(in_dir / f"{L['from']}.parquet")
        native = src.text.tolist()
        if L["source"] == "transform":
            out, method = [TRANSFORMS[L["transform"]](t) for t in native], L["transform"]
            blocked = 0
        else:  # romanize / transliterate with the LLM
            llm = {**cfg["llm"], "system": cfg["prompts"][L["source"]], "target": L["script"].title()}
            ids = src.id.tolist()
            out = cached_llm(ids, native, L["name"], llm, key, out_dir / ".cache" / f"{v}.jsonl")
            methods = [f"{L['source']}:{llm['model']}"] * len(out)
            fb = llm.get("fallback_model")
            bad = [k for k, (n, o) in enumerate(zip(native, out))
                   if o is None or qc_item(n, o, english_words, target=L["script"])["flags"]]
            if fb and bad:  # one retry with the fallback model; keep it only if it passes QC
                llm_fb = {**llm, "model": fb, "thinking": None}
                retry = cached_llm([ids[k] for k in bad], [native[k] for k in bad], L["name"], llm_fb, key,
                                   out_dir / ".cache" / f"{v}__{fb}.jsonl")
                for k, o in zip(bad, retry):
                    if o is not None and not qc_item(native[k], o, english_words, target=L["script"])["flags"]:
                        out[k], methods[k] = o, f"{L['source']}:{fb}"
                print(f"{v:16s} retried {len(bad)} with {fb}: fixed "
                      f"{sum(m.endswith(fb) for m in methods)}")
            blocked = sum(o is None for o in out)
            out = [o if o is not None else "" for o in out]   # blocked = empty text + flag, never dropped
            method = methods
        df = src[[c for c in src.columns if c not in ("back", "chrf", "untranslated")]].copy()
        df["lang"] = L.get("flores", v)
        df["condition"] = L.get("condition", CONDITION.get(L["source"], "transliterated"))
        df["from_lang"], df["native"], df["text"], df["method"] = L["from"], native, out, method
        qc = [qc_item(n, o, english_words, target=L["script"]) for n, o in zip(native, out)]
        df["flags"] = [",".join(q["flags"] + (["blocked"] if not o else [])) for q, o in zip(qc, out)]
        sc = [dominant_script(t) for t in out]
        df["script"], df["script_share"] = [s for s, _ in sc], [x for _, x in sc]
        df["script_ok"] = df.script == L["script"]
        df["len_ratio"] = [len(o) / max(len(n), 1) for o, n in zip(out, native)]
        df.to_parquet(path, index=False)
        fl = Counter(f for q in qc for f in q["flags"])
        print(f"{v:16s} n={len(df):4d}  flagged={sum(bool(q['flags']) for q in qc):3d} {dict(fl)}  "
              f"script_ok={df.script_ok.sum()}/{len(df)}  blocked={blocked}  len×={df.len_ratio.median():.2f}  "
              f"({dict(Counter(df.method))})")
    print(f"written to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
