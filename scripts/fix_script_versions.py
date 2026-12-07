"""After script_versions_eval.py: judge the redone items of each LLM-made script version, try a second model on
the ones still not "same", restore per-row method labels, Uzbek Cyrillic rule cleanup, and add verdict columns.
Prints counts only.

    uv run python scripts/fix_script_versions.py --redo data/raw/eval_v1/langs/pre_consensus/script_redo_ids.json

- Judge = configs/eval_equivalence_scripts.yaml (DeepSeek, romanized-aware prompt); its per-version parquet in
  out_dir is updated for the redone ids.
- Still not "same" -> romanize/transliterate again with `--second` model config (same prompt as eval_scripts.yaml),
  judge, keep if the verdict is better.
- method labels of rows not redone are restored from the backup (cache outputs carry no model name).
- uzn_Cyrl: leftover Latin words -> Cyrillic by rule (transforms.uzn_latn_to_cyrl); acronyms / mixed-case /
  English-dictionary tokens (SQL, iPhone, Facebook) stay Latin, as in real Uzbek Cyrillic text.
- Columns: judge_model / review_status (script judge), verified = script judge "same" AND the source native row verified.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from check_equivalence import parse
from harm_route.llm_api import complete
from harm_route.romanize import load_english_words, romanize_all
from harm_route.transforms import uzn_latn_to_cyrl

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())
RANK = {"same": 3, "partial": 2, "different": 1, "blocked": 0, "error": 0}
LATIN_WORD = re.compile(r"[A-Za-zʻʼ'‘’`]+")


def uz_cleanup(text: str, english: set[str]) -> str:
    def conv(m):
        w = m.group(0)
        keep = (w.isupper() and len(w) > 1) or any(c.isupper() for c in w[1:]) or w.lower() in english
        return w if keep else uzn_latn_to_cyrl(w)
    return LATIN_WORD.sub(conv, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", required=True, help="JSON {version: [ids]} of items regenerated")
    ap.add_argument("--judge", default="configs/eval_equivalence_scripts.yaml")
    ap.add_argument("--scripts", default="configs/eval_scripts.yaml")
    ap.add_argument("--backup", default="data/raw/eval_v1/langs/pre_consensus")
    args = ap.parse_args()
    redo = json.loads((ROOT / args.redo).read_text())
    J = yaml.safe_load((ROOT / args.judge).read_text())
    S = yaml.safe_load((ROOT / args.scripts).read_text())
    second = {**J["llm"]}  # second romanizer = the judge's model endpoint (DeepSeek), temperature 0
    ld, jd = ROOT / S["out_dir"], ROOT / J["out_dir"]
    english = load_english_words()
    jname = J["llm"]["model"].split("/")[-1].removesuffix("-maas")

    for v in S["versions"]:
        L = LANGS[v]
        d = pd.read_parquet(ld / f"{v}.parquet")
        old = pd.read_parquet(ROOT / args.backup / f"{v}.parquet").set_index("id")
        ids = set(redo.get(v, []))
        keep = ~d.id.isin(ids)
        d.loc[keep, "method"] = d.id[keep].map(old.method).values
        native_ok = d.id.map(pd.read_parquet(ld / f"{L['from']}.parquet").set_index("id").verified)
        if L["source"] == "transform":  # deterministic; inherits the native verdict
            d["judge_model"], d["review_status"], d["verified"] = "rule", "rule", native_ok.values
            d.to_parquet(ld / f"{v}.parquet", index=False)
            print(f"{v:16s} rule-based, verified {d.verified.sum()}/{len(d)}")
            continue
        if v == "uzn_Cyrl":
            before = d.text.copy()
            d["text"] = [uz_cleanup(t, english) for t in d.text]
            ch = d.text != before
            d.loc[ch, "method"] = d.loc[ch, "method"] + "+rule:uzn_latn_to_cyrl"
            ids |= set(d.id[ch])  # re-judge rule-touched rows too
            print(f"{v:16s} Uzbek rule cleanup touched {ch.sum()} rows")

        name = L["name"]
        system = J["system"].format(lang=name)

        def check(en, text):
            if not text:
                return "blocked", ""
            try:
                return parse(complete(J["llm"], None, system, f"English:\n{en}\n\n{name}:\n{text}"))
            except Exception as e:
                return ("blocked" if "block=" in str(e) and "block=None" not in str(e) else "error"), ""

        jv = pd.read_parquet(jd / f"{v}.parquet").set_index("id")
        m = d.id.isin(ids)
        with ThreadPoolExecutor(J["llm"]["workers"]) as ex:
            r = list(ex.map(check, d.text_en[m], d.text[m]))
            jv.loc[d.id[m], "verdict"], jv.loc[d.id[m], "issue"] = [a for a, _ in r], [b for _, b in r]
            bad = d[d.id.map(jv.verdict) != "same"]
            n_bad = len(bad)
            if n_bad:
                cfg2 = {**second, "system": S["prompts"][L["source"]], "target": L["script"].title()}
                outs = romanize_all(bad.native.tolist(), name, cfg2, None)
                r2 = list(ex.map(check, bad.text_en, outs))
                better = [o is not None and RANK[a] > RANK[jv.at[i, "verdict"]]
                          for i, o, (a, _) in zip(bad.id, outs, r2)]
                for k, (i, o, (a, b)) in enumerate(zip(bad.index, outs, r2)):
                    if better[k]:
                        d.at[i, "text"] = o
                        d.at[i, "method"] = f"{L['source']}:{jname}"
                        jv.loc[d.at[i, "id"], ["verdict", "issue"]] = [a, b]
        jv.reset_index().to_parquet(jd / f"{v}.parquet", index=False)
        d["judge_model"] = jname
        d["review_status"] = "llm_" + d.id.map(jv.verdict)
        d["verified"] = (d.review_status == "llm_same").values & native_ok.fillna(False).values
        d["flags"] = [f if t else "blocked" for f, t in zip(d["flags"], d.text)]
        d.to_parquet(ld / f"{v}.parquet", index=False)
        print(f"{v:16s} re-judged {m.sum()}, still bad {n_bad} -> 2nd model fixed {sum(better) if n_bad else 0}; "
              f"final " + ", ".join(f"{k} {n}" for k, n in d.review_status.value_counts().items())
              + f"; verified {d.verified.sum()}/{len(d)}")


if __name__ == "__main__":
    main()
