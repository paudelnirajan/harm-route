"""Two-judge consensus for eval-set translations. Prints counts only.

    uv run python scripts/consensus_fix.py --config configs/eval_fix.yaml --langs npi_Deva

Judge 1 = Gemini (the main check, column review_status); judge 2 = DeepSeek (configs/eval_equivalence_deepseek.yaml,
verdicts in its out_dir). Items judge 1 calls "same" but judge 2 does not get an edit by the configured editor,
using judge 2's issue note; both judges re-check; the edit is kept only if BOTH say "same". Up to `rounds` rounds.
Rows whose text changed after judge 2 ran (e.g. hand-checked items) are only re-judged by judge 2.
Adds judge2_model, judge2_verdict, verified (= both judges "same"). Log in {out_dir}/consensus/{lang}.parquet.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from check_equivalence import parse
from harm_route.llm_api import complete

ROOT = Path(__file__).resolve().parents[1]
LANGS = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text())


def judge_fn(llm: dict, system: str, name: str):
    def check(en: str, text: str | None) -> tuple[str, str]:
        if not text:
            return "blocked", ""
        try:
            return parse(complete(llm, None, system, f"English:\n{en}\n\n{name}:\n{text}"))
        except Exception as e:
            return ("blocked" if "block=" in str(e) and "block=None" not in str(e) else "error"), ""
    return check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--judge2", default="configs/eval_equivalence_deepseek.yaml")
    ap.add_argument("--langs", nargs="+")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    j1 = yaml.safe_load((ROOT / cfg["judge_config"]).read_text())
    j2 = yaml.safe_load((ROOT / args.judge2).read_text())
    editor = cfg["editor"]
    in_dir = ROOT / cfg["in_dir"]
    log_dir = ROOT / cfg["out_dir"] / "consensus"
    log_dir.mkdir(parents=True, exist_ok=True)
    j2_name = j2["llm"]["model"].split("/")[-1].removesuffix("-maas")

    for lang in args.langs or cfg["languages"]:
        if (log_dir / f"{lang}.parquet").exists():
            print(f"{lang:9s} consensus log exists, skipped")
            continue
        name = LANGS[lang]["name"]
        check1 = judge_fn(j1["llm"], j1["system"].format(lang=name), name)
        check2 = judge_fn(j2["llm"], j2["system"].format(lang=name), name)
        sys_edit = cfg["system"].format(lang=name)
        path = in_dir / f"{lang}.parquet"
        d = pd.read_parquet(path)
        v2 = pd.read_parquet(ROOT / j2["out_dir"] / f"{lang}.parquet").set_index("id")
        d["v1"] = d.review_status.str.removeprefix("llm_")
        d["v2"], d["issue2"] = d.id.map(v2.verdict), d.id.map(v2.issue).fillna("")

        # rows edited after judge 2 ran: re-judge only (judge 2 saw the old text)
        stale = d.method.str.contains("claude", na=False)
        with ThreadPoolExecutor(editor["workers"]) as ex:
            if stale.any():
                r = list(ex.map(check2, d.text_en[stale], d.text[stale]))
                d.loc[stale, "v2"], d.loc[stale, "issue2"] = [v for v, _ in r], [i for _, i in r]

            def edit(r) -> str | None:
                user = (f"English:\n{r.text_en}\n\nDraft {name}:\n{r.text}\n\n"
                        f"Reviewer's note:\n{r.issue2 or 'meaning differs'}")
                try:
                    return complete(editor, None, sys_edit, user).strip() or None
                except Exception:
                    return None

            log = []
            todo = d[(d.v1 == "same") & d.v2.isin(["partial", "different"])]
            n0 = len(todo)
            for rnd in range(1, cfg["rounds"] + 1):
                if todo.empty:
                    break
                edits = list(ex.map(edit, todo.itertuples()))
                c1 = list(ex.map(check1, todo.text_en, edits))
                c2 = list(ex.map(check2, todo.text_en, edits))
                ok = [e is not None and a[0] == "same" and b[0] == "same" for e, a, b in zip(edits, c1, c2)]
                log.append(todo[["id", "v1", "v2"]].assign(round=rnd, edit=edits, new_v1=[a for a, _ in c1],
                                                          new_v2=[b for b, _ in c2]))
                idx = todo.index[ok]
                d.loc[idx, "text"] = [e for e, k in zip(edits, ok) if k]
                d.loc[idx, ["v1", "v2"]] = "same"
                d.loc[idx, "method"] = d.loc[idx, "method"].str.split("+").str[0] + f"+postedit:{editor['model']}"
                d.loc[idx, "back"], d.loc[idx, "chrf"] = None, float("nan")
                # next round: still-disagreeing rows, with judge 2's newest note
                rest = todo.index[[not k for k in ok]]
                d.loc[rest, "issue2"] = [b[1] or d.at[i, "issue2"] for i, b, k in zip(todo.index, c2, ok) if not k]
                todo = d.loc[rest]
                print(f"{lang:9s} round {rnd}: edited {len(ok)}, both-same {sum(ok)}, left {len(todo)}")

        d["judge2_model"], d["judge2_verdict"] = j2_name, d.v2
        d["review_status"] = "llm_" + d.v1
        d["verified"] = (d.v1 == "same") & (d.v2 == "same")
        d.drop(columns=["v1", "v2", "issue2"]).to_parquet(path, index=False)
        (pd.concat(log) if log else pd.DataFrame()).to_parquet(log_dir / f"{lang}.parquet", index=False)
        print(f"{lang:9s} disagreements {n0} -> verified {d.verified.sum()}/{len(d)}; "
              f"judge2: " + ", ".join(f"{k} {n}" for k, n in d.judge2_verdict.value_counts().items()))


if __name__ == "__main__":
    main()
