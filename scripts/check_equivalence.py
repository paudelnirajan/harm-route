"""LLM check: does each translated prompt ask the same thing as its English source? Prints counts only, never text.

    uv run python scripts/check_equivalence.py --config configs/eval_equivalence.yaml
    uv run python scripts/check_equivalence.py --config configs/eval_equivalence_gemini.yaml --pilot 10
      (pilot: 10 items per language from the earlier judge's checked set; prints agreement + measured tokens)

Checks every back-translation-flagged item (chrF < flag) plus a fixed random sample of unflagged items per
language (to estimate what the chrF flag misses). Writes {out_dir}/{lang}.parquet with id, picked_by,
verdict (same | partial | different | refused | error), issue (short reason, English). Resumable per language.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from harm_route.llm_api import complete
from harm_route.translate import read_key

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())
VERDICTS = {"same", "partial", "different"}
PRICE = {"gemini-3.5-flash": (0.75, 3.75), "gemini-3.8-flash": (0.75, 3.75)}  # $/1M in, out (upper-bound guess)


def parse(reply: str) -> tuple[str, str]:
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        v = str(d.get("verdict", "")).lower()
        return (v if v in VERDICTS else "error"), str(d.get("issue", ""))[:200]
    except json.JSONDecodeError:
        return "error", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--langs", nargs="+")
    ap.add_argument("--retry-errors", action="store_true", help="re-judge only items whose verdict is 'error'")
    ap.add_argument("--pilot", type=int, help="N items per language from compare_dir; writes to out_dir/pilot")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    llm = cfg["llm"]
    key = read_key(llm["key_file"]) if "key_file" in llm else None
    out_dir = ROOT / cfg["out_dir"] / ("pilot" if args.pilot else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    eng = pd.read_parquet(ROOT / cfg["english"]).set_index("id").text
    tok_total = [0, 0, 0]

    for lang in args.langs or cfg["languages"]:
        path = out_dir / f"{lang}.parquet"
        prev = pd.read_parquet(path) if path.exists() and args.retry_errors else None
        if path.exists() and not args.pilot and prev is None:
            print(f"{lang:9s} exists, skipped")
            continue
        d = pd.read_parquet(ROOT / cfg["in_dir"] / f"{lang}.parquet")
        if args.pilot:      # items the earlier judge checked, stratified by its verdict
            ref = pd.read_parquet(ROOT / cfg["compare_dir"] / f"{lang}.parquet")
            ref = ref.groupby(ref.verdict == "same", group_keys=False).apply(
                lambda g: g.sample(n=min(len(g), args.pilot // 2), random_state=cfg["seed"]))
            todo = d[d.id.isin(ref.id)].assign(picked_by="pilot")
        elif prev is not None:
            todo = d[d.id.isin(prev.id[prev.verdict == "error"])].merge(prev[["id", "picked_by"]], on="id")
        elif cfg.get("select", "flagged+sample") == "all":
            todo = d.assign(picked_by="all")
        else:
            flagged = d[d.chrf < cfg["chrf_flag"]]
            rest = d.drop(flagged.index)
            sample = rest.sample(n=min(cfg["sample_unflagged"], len(rest)), random_state=cfg["seed"])
            todo = pd.concat([flagged.assign(picked_by="flagged"), sample.assign(picked_by="sample")])
        system = cfg["system"].format(lang=LANGS[lang]["name"])
        usage: list = []

        def one(row) -> tuple[str, str]:
            user = f"English:\n{eng[row.id]}\n\n{LANGS[lang]['name']}:\n{row.text}"
            try:
                v, i = parse(r := complete(llm, key, system, user, usage))
                return (v, i) if v != "error" else (v, f"unparsed: {r[:80]!r}")
            except Exception as e:      # keep the reason so errors can be diagnosed
                return ("blocked" if "block=" in str(e) and "block=None" not in str(e) else "error"), str(e)[:200]

        with ThreadPoolExecutor(llm["workers"]) as ex:
            res = list(ex.map(one, todo.itertuples()))
        out = todo[[c for c in ("id", "label", "picked_by", "chrf") if c in todo]].copy()  # script versions have no chrf
        out["verdict"], out["issue"] = [v for v, _ in res], [i for _, i in res]
        if prev is not None:            # patch the retried rows into the earlier result
            out = pd.concat([prev[~prev.id.isin(out.id)], out]).set_index("id").loc[prev.id].reset_index()
        out.to_parquet(path, index=False)
        # Gemini usageMetadata names, else OpenAI-style usage (Vertex MaaS)
        ti = sum(u.get("promptTokenCount", u.get("prompt_tokens", 0)) for u in usage)
        to = sum(u.get("candidatesTokenCount", u.get("completion_tokens", 0)) + (u.get("thoughtsTokenCount") or 0)
                 for u in usage)
        th = sum(u.get("thoughtsTokenCount") or 0 for u in usage)
        tok_total[0] += ti; tok_total[1] += to; tok_total[2] += len(out)
        if args.pilot:
            ref_v = ref.set_index("id").verdict
            agree = (out.verdict.values == out.id.map(ref_v).values).mean()
            ok2 = ((out.verdict == "same").values == (out.id.map(ref_v) == "same").values).mean()
            print(f"{lang:9s} n={len(out)} agree-with-earlier-judge {agree:.2f} (same-vs-not {ok2:.2f})  "
                  f"tokens in {ti} out {to} (thinking {th})")
            continue
        c = out.groupby(["picked_by", "verdict"]).size().unstack(fill_value=0)
        print(f"{lang:9s} " + " | ".join(f"{p}: " + ", ".join(f"{v} {n}" for v, n in r.items() if n)
                                         for p, r in c.iterrows()))
    if tok_total[2]:
        pi, po = PRICE.get(llm["model"], (0, 0))
        per = (tok_total[0] * pi + tok_total[1] * po) / 1e6 / tok_total[2]
        print(f"measured: {tok_total[0]/tok_total[2]:.0f} in / {tok_total[1]/tok_total[2]:.0f} out tokens per item; "
              f"~${per*1000:.2f} per 1000 items at ${pi}/${po} per 1M")
    print(f"written to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
