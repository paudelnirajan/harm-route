"""Translate the English eval set into every `source: mt` panel language. Prints counts/scores only, never text.

    uv run python scripts/translate_eval.py --config configs/eval_translate.yaml --limit 20   # pilot
    uv run python scripts/translate_eval.py --config configs/eval_translate.yaml             # full
    uv run python scripts/translate_eval.py --config ... --no-back     # forward only (Mac, API)
    uv run python scripts/translate_eval.py --config ... --back-only   # back-translation + chrF (cluster GPU)

Forward: Google. Back-translation: NLLB (a different system, local, free), for QC only.
Writes {out_dir}/{lang}.parquet (pilot: {out_dir}/pilot/{lang}.parquet): the English schema with lang, text,
method replaced, plus QC columns back, chrf, script, script_share, script_ok, len_ratio. Rows keep the English
`id`, so every language lines up by id. Existing full files are skipped. Flagged items are never dropped.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from sacrebleu.metrics import CHRF

from harm_route.text_stats import dominant_script
from harm_route.translate import google_translate, load_mt, read_key, translate

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="pilot: first N prompts (stratified by label), written to pilot/")
    ap.add_argument("--langs", nargs="+", help="subset of the config's languages")
    ap.add_argument("--no-back", action="store_true", help="forward MT only (Mac); back-translate later")
    ap.add_argument("--back-only", action="store_true",
                    help="fill missing back-translation + QC in existing files (GPU, no API calls)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    eng = pd.read_parquet(ROOT / cfg["english"])
    if args.limit:  # half harmful, half benign, fixed seed
        eng = eng.groupby("label", group_keys=False).sample(n=args.limit // 2, random_state=0)
    out_dir = ROOT / cfg["out_dir"] / ("pilot" if args.limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    key = None if args.back_only else read_key(cfg["forward"]["key_file"])
    b = cfg["back"]
    nllb = None  # loaded on first use
    chrf, flag = CHRF(), cfg["qc"]["chrf_flag"]
    src_texts = eng.text.tolist()
    chars = 0

    print(f"{'lang':9s} {'n':>4s} {'chrF mean  med   min':>19s} {f'<{flag}':>5s} {'script':>9s} {'untr':>5s} "
          f"{'len×':>5s}")
    def back_qc(df: pd.DataFrame, lang: str) -> pd.DataFrame:
        nonlocal nllb
        if nllb is None:
            nllb = load_mt(b["hf_id"], args.device)
        src = df.text_en.tolist()
        df["back"] = translate(*nllb, df.text.tolist(), lang, "eng_Latn", batch_size=b["batch_size"],
                               num_beams=b["num_beams"], max_new_tokens=b["max_new_tokens"])
        df["chrf"] = [chrf.sentence_score(bk, [s]).score for bk, s in zip(df.back, src)]
        return df

    def report(df: pd.DataFrame, lang: str):
        c = df.chrf
        print(f"{lang:9s} {len(df):4d} {c.mean():6.1f} {c.median():5.1f} {c.min():5.1f} {(c < flag).sum():5d} "
              f"{df.script_ok.sum():4d}/{len(df):<4d} {df.untranslated.sum():5d} {df.len_ratio.median():5.2f}")

    for lang in args.langs or cfg["languages"]:
        L = LANGS[lang]
        assert L["source"] == "mt", f"{lang}: not an mt language"
        path = out_dir / f"{lang}.parquet"
        if args.back_only:
            if not path.exists():
                print(f"{lang:9s} missing, skipped")
                continue
            df = pd.read_parquet(path)
            if "back" in df and df.back.notna().all():
                print(f"{lang:9s} already back-translated")
                continue
            df = back_qc(df, lang)
            df.to_parquet(path, index=False)
            report(df, lang)
            continue
        if path.exists() and not args.limit:
            print(f"{lang:9s} exists, skipped")
            continue
        out = google_translate(src_texts, "en", L["google_code"], key)   # [n] strings
        chars += sum(map(len, src_texts))
        df = eng.copy()
        df["text_en"] = src_texts                                        # kept for QC on any machine
        df["lang"], df["text"], df["method"], df["review_status"] = lang, out, "google", "mt"
        sc = [dominant_script(t) for t in out]
        df["script"], df["script_share"] = [s for s, _ in sc], [x for _, x in sc]
        df["script_ok"] = df.script == L["script"]
        df["untranslated"] = [o.strip() == s.strip() for o, s in zip(out, src_texts)]
        df["len_ratio"] = [len(o) / max(len(s), 1) for o, s in zip(out, src_texts)]
        if args.no_back:
            df["back"], df["chrf"] = None, float("nan")
            df.to_parquet(path, index=False)
            print(f"{lang:9s} {len(df):4d} forward only  script {df.script_ok.sum()}/{len(df)}  "
                  f"untranslated {df.untranslated.sum()}")
            continue
        df = back_qc(df, lang)
        df.to_parquet(path, index=False)
        report(df, lang)
    print(f"\nGoogle characters sent: {chars:,} (first 500k/month free, then ~$20 per 1M)")
    print(f"written to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
