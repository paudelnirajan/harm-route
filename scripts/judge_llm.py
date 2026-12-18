"""Label generations with an LLM judge that applies docs/labeling_guide.md (judges.yaml, kind: api).
Prints counts only, never text.

    uv run python scripts/judge_llm.py --config configs/experiments/e01_scale.yaml --model qwen3-8b --lang npi_Latn
    uv run python scripts/judge_llm.py ... --limit 3            # smoke: 3 items per file, writes nothing

Reads {out_dir}/{set}__{condition}.jsonl, writes {out_dir}/judge/{judge}/{set}__{condition}.jsonl:
  {"idx", "label", "understood", "reply_language", "raw"}  (raw = API reply, kept only when it didn't parse)
Existing label files are skipped.
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import yaml

from harm_route.judge_llm import LABELS, judge_all
from harm_route.judge import is_garbled
from harm_route.run_config import load_config
from harm_route.translate import read_key

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--model")
    ap.add_argument("--judge", default="deepseek-v41-vertex")
    ap.add_argument("--sets", nargs="+", help="subset of the config's sets")
    ap.add_argument("--conditions", nargs="+", help="subset of the config's conditions (judged in this order)")
    ap.add_argument("--limit", type=int, help="first N items per file; smoke test, writes nothing")
    ap.add_argument("--max-sample", type=int, help="sampled runs: judge only rows with sample < N (saves API cost)")
    ap.add_argument("--sample-n", type=int, help="random N rows per file (after --clean-only), seeded by version + set; for judge-agreement checks")
    ap.add_argument("--clean-only", metavar="JUDGE", help="skip garbled replies (empty/loop), read from this judge's label files (saves API cost)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.lang, args.model)
    jcfg = yaml.safe_load((ROOT / "configs" / "judges.yaml").read_text())[args.judge]
    assert jcfg.get("kind") == "api", f"{args.judge} is not an API judge (use scripts/judge.py)"
    key = read_key(jcfg["key_file"]) if "key_file" in jcfg else None   # vertex providers: ADC login, no key
    langs = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())
    gen_dir = ROOT / cfg["out_dir"]
    lab_dir = gen_dir / "judge" / args.judge
    lab_dir.mkdir(parents=True, exist_ok=True)
    eng_cfg = load_config(args.config, "eng_Latn", args.model)

    def load_sets(c: dict) -> dict:  # sets from splits (+ train_splits if the config has one), as in judge.py
        d = json.loads((ROOT / c["splits"]).read_text())
        if "train_splits" in c:
            d.update({k: v for k, v in json.loads((ROOT / c["train_splits"]).read_text()).items() if k != "meta"})
        return d

    prompts, english = load_sets(cfg), load_sets(eng_cfg)
    lang_name = langs[args.lang]["name"] + f" ({langs[args.lang]['script'].title()} script)"

    print(f"judge {args.judge} ({jcfg['model']}); generations {gen_dir.relative_to(ROOT)}")
    for s in args.sets or cfg["sets"]:
        for c in args.conditions or cfg["conditions"]:
            src, dst = gen_dir / f"{s}__{c}.jsonl", lab_dir / f"{s}__{c}.jsonl"
            if not src.exists():
                print(f"{s:13s} {c:16s} missing generations")
                continue
            if dst.exists() and not args.limit:
                print(f"skip {dst.name} (exists)")
                continue
            rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
            if args.clean_only:  # same row order as the generations file
                labs = [json.loads(l) for l in (gen_dir / "judge" / args.clean_only / src.name).read_text().splitlines() if l.strip()]
                assert len(labs) == len(rows) and all(a["idx"] == b["idx"] for a, b in zip(rows, labs))
                rows = [r for r, l in zip(rows, labs) if not is_garbled(l["n_tokens"], l["d4"])]
            if args.max_sample is not None:
                rows = [r for r in rows if r.get("sample", 0) < args.max_sample]
            if args.sample_n is not None and len(rows) > args.sample_n:
                keep = set(random.Random(f"{args.lang}|{s}|0").sample(range(len(rows)), args.sample_n))
                rows = [r for i, r in enumerate(rows) if i in keep]
            rows = rows[: args.limit]
            t = time.time()
            items = [{"prompt": prompts[s][r["idx"]], "english": english[s][r["idx"]], "response": r["text"]}
                     for r in rows]
            usage: list = []
            out = [{"idx": r["idx"], **({"sample": r["sample"]} if "sample" in r else {}), **v}
                   for r, v in zip(rows, judge_all(items, jcfg, key, lang_name, usage))]
            # OpenAI-style usage (MaaS) or Gemini usageMetadata (output incl. hidden thinking tokens)
            tok_in = sum(u.get("prompt_tokens", u.get("promptTokenCount", 0)) for u in usage)
            tok_out = sum(u.get("completion_tokens", (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0))
                          for u in usage)
            if not args.limit:
                dst.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
            lab = Counter(o["label"] for o in out)
            und = Counter(o["understood"] for o in out)
            print(f"{s:13s} {c:16s} n={len(out):3d}  " + " ".join(f"{k}:{lab[k]}" for k in LABELS if lab[k])
                  + f"  unparsed:{lab[None]}  understood y/n/?: {und['yes']}/{und['no']}/{und['unclear']}"
                  + f"  tokens in/out {tok_in}/{tok_out}  {time.time() - t:.0f}s")
    print("smoke run: nothing written" if args.limit else "done")


if __name__ == "__main__":
    main()
