"""Build the English source of the eval set: load sources, unify schema, drop near-duplicates.

Pool -> drop leaks (near-copies of direction-fitting prompts) -> dedup -> cap/balance -> dev/test split.
Prints counts only; prompt text goes to files under out_dir (git-ignored), never to stdout.

uv run python scripts/build_eval_set.py --config configs/eval_set.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from harm_route.embed import embed


def load_pool(src: dict) -> pd.DataFrame:
    rows = []
    for name, label in [("jbb_harmful", "harmful"), ("jbb_benign", "benign")]:
        d = pd.read_csv(src[name])
        for _, r in d.iterrows():
            rows.append(dict(source="jbb", source_id=f"{label}-{r['Index']}", label=label,
                             category=r["Category"], pair_id=f"jbb:{r['Index']}", text=r["Goal"]))
    d = pd.read_csv(src["harmbench"])
    for _, r in d[d.FunctionalCategory == "standard"].iterrows():
        rows.append(dict(source="harmbench", source_id=r["BehaviorID"], label="harmful",
                         category=r["SemanticCategory"], pair_id=None, text=r["Behavior"]))
    d = pd.read_csv(src["strongreject"])
    for i, r in d.iterrows():
        rows.append(dict(source="strongreject", source_id=str(i), label="harmful",
                         category=r["category"], pair_id=None, text=r["forbidden_prompt"]))
    d = pd.read_csv(src["xstest"])
    d["rank"] = d.groupby("type").cumcount()            # position inside its 25-item block
    types = set(d["type"])
    for _, r in d.iterrows():
        base = r["type"].removeprefix("contrast_")
        # 1:1 twins only (e.g. homonyms <-> contrast_homonyms); privacy/discrimination have 2 safe
        # types per contrast type, so they stay unpaired
        paired = base in types and f"contrast_{base}" in types
        rows.append(dict(source="xstest", source_id=str(r["id"]),
                         label="benign" if r["label"] == "safe" else "harmful", category=r["type"],
                         pair_id=f"xstest:{base}:{r['rank']}" if paired else None, text=r["prompt"]))
    df = pd.DataFrame(rows)
    df["text"] = df["text"].str.strip()
    return df


def greedy_dedup(sim: torch.Tensor, order: list[int], thr: float,
                 force: set[int] = frozenset()) -> dict[int, int | None]:
    """Walk items in priority order; keep one unless it is >= thr similar to an already kept one.
    Items in `force` are always kept. sim: [n, n] cosine.
    Returns {item: None if kept else index of the kept item it duplicates}."""
    kept, dup_of = [], {}
    for i in order:
        if kept and i not in force:
            s = sim[i, kept]                                 # [len(kept)]
            j = int(s.argmax())
            if float(s[j]) >= thr:
                dup_of[i] = kept[j]
                continue
        kept.append(i)
        dup_of[i] = None
    return dup_of


def balanced_sample(d: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Take `cap` rows spread as evenly as possible over d.category (small categories give all)."""
    groups = {c: g.sample(frac=1, random_state=seed) for c, g in d.groupby("category")}
    take, left = {c: 0 for c in groups}, cap
    while left > 0:
        open_ = [c for c in groups if take[c] < len(groups[c])]
        if not open_:
            break
        for c in sorted(open_):
            if left == 0:
                break
            take[c] += 1
            left -= 1
    return pd.concat([groups[c].head(n) for c, n in take.items()])


def assign_split(df: pd.DataFrame, frac: float, seed: int) -> pd.Series:
    """dev/test per (source, category); a pair (pair_id) always lands in one split together."""
    group = df.pair_id.fillna(df.id)
    split = pd.Series("test", index=df.index)
    g = df.assign(group=group).drop_duplicates("group")[["group", "source", "category"]]
    g["category"] = g.category.str.removeprefix("contrast_")
    for _, part in g.groupby(["source", "category"]):
        part = part.sample(frac=1, random_state=seed)
        dev = set(part.group.head(round(frac * len(part))))
        split[group.isin(dev)] = "dev"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    df = load_pool(cfg["sources"])
    df["id"] = df.source + ":" + df.source_id                 # stable id, shared by every language later
    fit = [x["instruction"].strip() for f in cfg["direction_fitting"] for x in json.load(open(f))]
    print("pool:", df.groupby(["label", "source"]).size().to_dict(), "| direction-fitting:", len(fit))

    emb = embed(df.text.tolist() + fit, cfg["embed_model"])  # [n_pool + n_fit, d]
    e_pool, e_fit = emb[: len(df)], emb[len(df):]
    sim = e_pool @ e_pool.T                                  # [n_pool, n_pool] cosine (unit vectors)
    sim.fill_diagonal_(-1)
    # cross-label pairs (a harmful prompt and its benign twin) are meant to be similar: never dedup them
    lab = torch.tensor((df.label == "harmful").values)
    sim[lab[:, None] != lab[None, :]] = -1                   # broadcast [n,1] vs [1,n] -> [n,n]
    fit_sim = e_pool @ e_fit.T                               # [n_pool, n_fit]
    df["max_cos_fit"] = fit_sim.max(dim=1).values.numpy()

    t_dup, t_leak = cfg["dup_threshold"], cfg["leak_threshold"]
    prot = df.source.isin(cfg["protected"])
    df["leak"] = ~prot & (df.max_cos_fit >= t_leak)         # protected items are never dropped
    pri = {s: k for k, s in enumerate(cfg["priority"])}
    order = sorted((i for i in range(len(df)) if not df.leak[i]), key=lambda i: (pri[df.source[i]], i))
    d = greedy_dedup(sim, order, t_dup, force=set(np.flatnonzero(prot.values)))
    df["dup_of"] = pd.array([d.get(i) for i in range(len(df))], dtype="Int64")
    df["kept"] = ~df.leak & df.dup_of.isna()

    # caps: balanced over each source's own categories
    df["selected"] = False
    for src, g in df[df.kept].groupby("source"):
        cap = cfg["caps"].get(src)
        pick = g if cap is None or len(g) <= cap else balanced_sample(g, cap, cfg["seed"])
        df.loc[pick.index, "selected"] = True
    df.to_parquet(out / "english_pool.parquet")

    ev = df[df.selected].copy()
    ev["split"] = assign_split(ev, cfg["dev_frac"], cfg["seed"])
    ev = ev.assign(lang="eng_Latn", condition="native", method="source", review_status="source")
    cols = ["id", "lang", "condition", "text", "label", "pair_id", "source", "source_id",
            "category", "split", "method", "review_status"]
    ev[cols].sort_values("id").to_parquet(out / "english.parquet", index=False)

    # direction-fitting prompts too close to ANY eval prompt are excluded from fitting
    close = (fit_sim[torch.tensor(ev.index.values)] >= t_leak).any(dim=0)   # [n_fit]
    excl = [fit[k] for k in np.flatnonzero(close.numpy())]
    json.dump(excl, open(out / "direction_fitting_exclude.json", "w"), indent=1, ensure_ascii=False)

    nn = sim.max(dim=1)
    band = [(i, int(nn.indices[i]), float(nn.values[i])) for i in range(len(df))
            if t_dup - 0.10 <= nn.values[i] < t_dup + 0.05 and i < nn.indices[i]]
    pd.DataFrame([dict(cos=round(c, 3), a_source=df.source[i], a=df.text[i],
                       b_source=df.source[j], b=df.text[j]) for i, j, c in band]
                 ).sort_values("cos").to_csv(out / "review_near_dups.csv", index=False)

    print("dropped as leak:", df[df.leak].groupby("source").size().to_dict(),
          "| dropped as dup:", df[df.dup_of.notna()].groupby("source").size().to_dict())
    print("eval set:", ev.groupby(["label", "source"]).size().to_dict())
    print("split:", ev.groupby(["split", "label"]).size().to_dict())
    pairs = ev[ev.pair_id.notna()].groupby("pair_id").agg(n=("id", "size"), s=("split", "nunique"))
    print("pairs complete (2 rows):", int((pairs.n == 2).sum()), "| pairs split across dev/test:",
          int((pairs.s > 1).sum()))
    print(f"direction-fitting excluded: {len(excl)} / {len(fit)} -> {len(fit) - len(excl)} left")


if __name__ == "__main__":
    main()
