"""LLM post-edit of eval-set translations that the meaning check did not judge "same" (partial, different,
blocked), then re-check with the same judge. Identical procedure for every language. Prints counts only.

    uv run python scripts/fix_translations.py --config configs/eval_fix.yaml --langs npi_Deva
    uv run python scripts/fix_translations.py --config configs/eval_fix.yaml --fallback   # leftovers, 2nd model

Main pass: for each item to fix the editor gets English + draft + the judge's issue -> new translation -> judge
re-checks, up to `rounds` rounds. The edit replaces the draft only if its verdict is better (same > partial >
different > blocked/error). Every item's final LLM verdict goes into `review_status` (llm_same, llm_partial, ...)
and the model that gave it into `judge_model`. The original MT file is backed up once to {in_dir}/mt_google/.
--fallback: items still not llm_same are first judged by the fallback model (Gemini gave no verdict for blocked
ones), then the same edit/re-check loop runs with the fallback model as editor and judge.
A language whose fix log exists is skipped.
"""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from check_equivalence import parse  # same JSON verdict parser as the main check
from harm_route.llm_api import complete

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())
RANK = {"same": 3, "partial": 2, "different": 1, "blocked": 0, "error": 0}


def short(model: str) -> str:
    return model.split("/")[-1].removesuffix("-maas")


def fix_rounds(d: pd.DataFrame, lang: str, editor: dict, judge: dict, sys_edit: str, sys_judge: str,
               rounds: int, judge_first: bool) -> pd.DataFrame:
    """Edit -> re-check loop on rows of d whose `verdict` is not "same"; updates d in place, returns the log."""
    name = LANGS[lang]["name"]

    def check(en: str, text: str | None) -> tuple[str, str]:
        if text is None:
            return "blocked", ""
        try:
            return parse(complete(judge, None, sys_judge, f"English:\n{en}\n\n{name}:\n{text}"))
        except Exception as e:
            return ("blocked" if "block=" in str(e) and "block=None" not in str(e) else "error"), ""

    def edit(r) -> str | None:
        note = r.issue or ("the reviewer could not check it" if r.verdict in ("blocked", "error") else "meaning differs")
        user = f"English:\n{r.text_en}\n\nDraft {name}:\n{r.text}\n\nReviewer's note:\n{note}"
        try:
            return complete(editor, None, sys_edit, user).strip() or None
        except Exception:
            return None

    todo = d[d.verdict != "same"]
    log = []
    with ThreadPoolExecutor(editor["workers"]) as ex:
        if judge_first and len(todo):  # judge the current text with this judge first
            c = list(ex.map(check, todo.text_en, todo.text))
            d.loc[todo.index, "verdict"], d.loc[todo.index, "issue"] = [v for v, _ in c], [i for _, i in c]
            d.loc[todo.index, "judge_model"] = short(judge["model"])
            log.append(todo[["id"]].assign(round=0, verdict=[v for v, _ in c], edit=None,
                                           new_verdict=[v for v, _ in c], new_issue=[i for _, i in c]))
            print(f"{lang:9s} first check: " + ", ".join(f"{k} {n}" for k, n in d.loc[todo.index].verdict.value_counts().items()))
            todo = d.loc[todo.index][d.loc[todo.index].verdict != "same"]
        for rnd in range(1, rounds + 1):
            if todo.empty:
                break
            edits = list(ex.map(edit, todo.itertuples()))
            checks = list(ex.map(check, todo.text_en, edits))
            new = todo[["id", "verdict"]].assign(round=rnd, edit=edits, new_verdict=[c[0] for c in checks],
                                                 new_issue=[c[1] for c in checks])
            log.append(new)
            better = [e is not None and RANK[nv] > RANK[ov] for e, nv, ov in zip(edits, new.new_verdict, todo.verdict)]
            idx = todo.index[better]
            d.loc[idx, "text"] = [e for e, b in zip(edits, better) if b]
            d.loc[idx, "verdict"] = new.new_verdict[better].values
            d.loc[idx, "issue"] = new.new_issue[better].values
            d.loc[idx, "judge_model"] = short(judge["model"])
            d.loc[idx, "method"] = f"google+postedit:{short(editor['model'])}"
            d.loc[idx, "back"], d.loc[idx, "chrf"] = None, float("nan")  # back-translation was of the old text
            todo = d.loc[todo.index][d.loc[todo.index].verdict != "same"]
            print(f"{lang:9s} round {rnd}: edited {len(new)}, improved {sum(better)}, still not same {len(todo)}")
    return pd.concat(log) if log else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--langs", nargs="+")
    ap.add_argument("--fallback", action="store_true", help="second model on items still not llm_same")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    jcfg = yaml.safe_load((ROOT / cfg["judge_config"]).read_text())
    in_dir = ROOT / cfg["in_dir"]
    out_dir = ROOT / cfg["out_dir"] / ("fallback" if args.fallback else "")
    (in_dir / "mt_google").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for lang in args.langs or cfg["languages"]:
        log_path = out_dir / f"{lang}.parquet"
        if log_path.exists():
            print(f"{lang:9s} fix log exists, skipped")
            continue
        name = LANGS[lang]["name"]
        sys_edit, sys_judge = cfg["system"].format(lang=name), jcfg["system"].format(lang=name)
        if args.fallback:  # continue from the main pass's output
            d = pd.read_parquet(in_dir / f"{lang}.parquet")
            assert d.review_status.str.startswith("llm_").all(), f"{lang}: run the main pass first"
            d["verdict"], d["issue"] = d.review_status.str.removeprefix("llm_"), ""
            if "judge_model" not in d:
                d["judge_model"] = short(jcfg["llm"]["model"])
            log = fix_rounds(d, lang, cfg["fallback"], cfg["fallback"], sys_edit, sys_judge, cfg["rounds"], True)
        else:
            backup = in_dir / "mt_google" / f"{lang}.parquet"
            if not backup.exists():
                shutil.copy(in_dir / f"{lang}.parquet", backup)
            d = pd.read_parquet(backup)  # always start from the untouched MT file
            v = pd.read_parquet(ROOT / cfg["verdict_dir"] / f"{lang}.parquet").set_index("id")
            d["verdict"], d["issue"] = d.id.map(v.verdict), d.id.map(v.issue).fillna("")
            d["judge_model"] = short(jcfg["llm"]["model"])
            log = fix_rounds(d, lang, cfg["editor"], jcfg["llm"], sys_edit, sys_judge, cfg["rounds"], False)
        d["review_status"] = "llm_" + d.verdict
        d.drop(columns=["verdict", "issue"]).to_parquet(in_dir / f"{lang}.parquet", index=False)
        log.to_parquet(log_path, index=False)
        print(f"{lang:9s} final: " + ", ".join(f"{k} {n}" for k, n in d.review_status.value_counts().items()))


if __name__ == "__main__":
    main()
