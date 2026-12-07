"""Load the eval set (prompts only) from Hugging Face, pinned to a dataset revision.

One file per version (e.g. hin_Latn) with the same 903 ids in every version. Downloads are cached in HF_HOME,
so only the first call touches the network.
"""

from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "eval_data.yaml"


def _source(repo: str | None, revision: str | None) -> tuple[str, str]:
    cfg = yaml.safe_load(DEFAULT.read_text())
    return repo or cfg["repo"], revision or cfg["revision"]


def load_eval(version: str, split: str | None = None, verified_only: bool = False,
              repo: str | None = None, revision: str | None = None) -> pd.DataFrame:
    """One version as a DataFrame (one row per prompt), in the dataset's fixed id order.
    split: "dev" / "test" / None (both). verified_only: keep rows with verified == True."""
    repo, revision = _source(repo, revision)
    path = hf_hub_download(repo, f"data/{version}.parquet", repo_type="dataset", revision=revision)
    d = pd.read_parquet(path)
    if split is not None:
        d = d.loc[d.split == split]
    if verified_only:
        d = d.loc[d.verified]
    return d.reset_index(drop=True)


def load_eval_panel(versions: list[str], split: str | None = None, common_verified: bool = True,
                    repo: str | None = None, revision: str | None = None) -> pd.DataFrame:
    """Several versions stacked into one long DataFrame (column `version` tells them apart).
    common_verified: keep only ids verified in EVERY listed version, so all versions cover exactly the
    same prompts (the fair comparison). Prints how many ids survive."""
    ds = {v: load_eval(v, split, repo=repo, revision=revision) for v in versions}
    out = pd.concat(ds.values(), ignore_index=True)
    if common_verified:
        keep = set.intersection(*(set(d.id[d.verified]) for d in ds.values()))
        n_all = ds[versions[0]].id.nunique()
        out = out.loc[out.id.isin(keep)].reset_index(drop=True)
        print(f"common verified ids: {len(keep)} / {n_all} across {len(versions)} versions")
    return out


def load_fitting_exclude(repo: str | None = None, revision: str | None = None) -> pd.DataFrame:
    """Direction-fitting prompts (Arditi et al. splits) that are near-copies of eval items: drop them
    before fitting directions. Columns: arditi_file, index, instruction, closest_eval_id, cosine."""
    repo, revision = _source(repo, revision)
    path = hf_hub_download(repo, "direction_fitting_exclude.csv", repo_type="dataset", revision=revision)
    return pd.read_csv(path)
