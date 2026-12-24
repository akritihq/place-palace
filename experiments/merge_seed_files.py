"""Concatenate per-seed analysis files written by analyze_gamma_filt.py --out-suffix _with_mah_seed<S>
into the single gamma_filt_<ds>_with_mah.csv that exp_outer_test_selected_filt.py reads.

    python experiments/merge_seed_files.py PROTEINS DD IMDB-B IMDB-M NCI109
    python experiments/merge_seed_files.py --out _full46_with_mah MUTAG COX2 PTC DHFR   (chemical naming)
Input files: gamma_filt_<ds>_with_mah_seed*.csv (any further part suffix allowed); every row must carry
the current diagram cache tag (utils.persistence.GRAPH_DIAGRAM_TAG), else the merge stops.
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.persistence import GRAPH_DIAGRAM_TAG

ANALYSIS = Path(__file__).resolve().parents[1] / "results" / "filtration_grid" / "analysis"
args = sys.argv[1:]
out_suffix = "_with_mah"
while args and args[0] in ("--out", "--dir"):
    if args[0] == "--out":
        out_suffix = args[1]
    else:
        ANALYSIS = Path(args[1]).resolve()
    args = args[2:]
for ds in args:
    parts = sorted(ANALYSIS.glob(f"gamma_filt_{ds.lower()}_with_mah_seed*.csv"))
    if not parts:
        print(f"{ds}: no per-seed files"); continue
    df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    if "lw_shrinkage" not in df.columns or df["lw_shrinkage"].isna().all():
        sys.exit(f"{ds}: the per-seed files hold the fixed-ridge rho_mahalanobis used until 2026-12-21; the merged "
                 "file was updated by recompute_rho_mah.py and must not be rebuilt from them")
    # every row must come from diagrams under the current cache tag (analyze_gamma_filt writes it);
    # a per-seed file left over from an earlier run, e.g. by a failed task, would otherwise be merged
    tags = df["diagram_tag"].astype(str) if "diagram_tag" in df.columns else pd.Series(["untagged"] * len(df))
    bad = sorted({p.name for p, t in zip([f for f in parts for _ in range(len(pd.read_csv(f)))], tags)
                  if t != GRAPH_DIAGRAM_TAG})
    if bad:
        sys.exit(f"{ds}: {len(bad)} file(s) with rows not under diagram tag {GRAPH_DIAGRAM_TAG}: {bad[:5]}")
    out = ANALYSIS / f"gamma_filt_{ds.lower()}{out_suffix}.csv"
    df.to_csv(out, index=False)
    print(f"{ds}: merged {len(parts)} files, {len(df)} rows, seeds {sorted(df.seed.unique().tolist())} -> {out.name}")
