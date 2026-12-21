"""
experiments/exp_certificate_bound_audit.py
------------------------------------------

Audit the *conclusion* of the non-uniform distortion certificate of Paper II
(thm:nu_rho) on cross-class pairs of chemical-graph diagrams, *regardless* of
whether the hypotheses are met.

For a fixed dataset, we:
  1. Build the PALACE configuration with init_nonuniform_from_data (class-aware
     d_B FPS, radii alpha x NN distance clipped to [tau_c/2, 4 tau_c] with tau_c the
     median half-persistence, clearance cap, equal weights w_k = K^{-1/2}).
  2. Set the separation scale tau at a low percentile of the exact cross-class d_B.
  3. For each cross-class pair (A, B) with d_B(A, B) >= tau, compute on the paper's scale
        ||Phi(A) - Phi(B)||_2, with Phi_k = w_k phi_k from hard_coords,
        rho_nu = (tau/4) min{w_k : r_k >= tau/4},
        ratio = ||Phi(A) - Phi(B)||_2 / rho_nu.
  4. Report the fraction with ratio >= 1 and the percentiles of the ratio, with the number
     of active landmarks (r_k >= tau/4) and the support left outside every ball.

Until rc3 this script had its own FPS (via-diagonal cost summed), its own coordinate
function (d_inf in place of d_B), and radii with neither the clip nor the cap.

Output: results/paper_II/certificate_bound_audit.csv
"""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import pickle

import numpy as np

from embedding.nonuniform import hard_coords, init_nonuniform_from_data
from utils.datasets import load_tu_dataset

from exp_noninterference_audit import (
    DATASETS, N_PAIRS, N_MAX, SEED,
    DATA_DIR, OUT_DIR,
    load_combined_diagrams, filter_topN,
    bottleneck_distance_with_matching,
    _d_inf,
)

# --- New configuration --------------------------------------------------
K_LANDMARKS = 64           # configuration size
ALPHA_RADIUS = 0.75        # radii = α × nearest-neighbour landmark distance, then clip and cap
TAU_PERCENTILE = 25        # τ from this percentile of d_b values

# ----------------------------------------------------------------------
# Per-dataset audit
# ----------------------------------------------------------------------
def audit_dataset(name: str, filtrations: list[str], n_pairs: int,
                  rng: np.random.Generator) -> dict | None:
    print(f"\n=== {name} ({'+'.join(filtrations)}) ===")
    diagrams = load_combined_diagrams(name, filtrations)
    diagrams = filter_topN(diagrams, N_MAX)

    label_name = "PTC_MR" if name == "PTC" else name
    _, labels = load_tu_dataset(label_name)
    n_g = min(len(diagrams), len(labels))
    diagrams = diagrams[:n_g]
    labels = np.asarray(labels[:n_g])

    L = 1.1 * max(float(d[:, 1].max()) for d in diagrams if len(d) > 0)
    by_class = [[diagrams[i] for i in range(n_g) if labels[i] == c] for c in np.unique(labels)]
    emb = init_nonuniform_from_data(by_class, K=K_LANDMARKS, L=L, seed=SEED, alpha=ALPHA_RADIUS)
    positions, radii, weights, K = emb.positions, emb.radii, emb.weights, emb.K
    uncovered = emb.uncovered_support(diagrams)
    print(f"  Configuration: K={K} landmarks, "
          f"radii ∈ [{radii.min():.4f}, {radii.max():.4f}], "
          f"median {np.median(radii):.4f}; outside every ball: {100*uncovered['points']:.1f}% of points, "
          f"{100*uncovered['persistence']:.2f}% of persistence")

    # Sample cross-class pairs
    pairs = []
    seen = set()
    while len(pairs) < n_pairs:
        i = int(rng.integers(n_g))
        j = int(rng.integers(n_g))
        if i == j or labels[i] == labels[j]:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((i, j))
        if len(seen) > n_pairs * 5:
            break
    print(f"  Sampled {len(pairs)} cross-class pairs")

    # First pass: compute d_b and Phi-distance for each pair
    deltas = []
    phi_norms = []
    for k, (i, j) in enumerate(pairs):
        if k % 250 == 0 and k > 0:
            print(f"    ...{k}/{len(pairs)}")
        if len(diagrams[i]) < 2 or len(diagrams[j]) < 2:
            continue
        delta, _ = bottleneck_distance_with_matching(diagrams[i], diagrams[j])
        if delta <= 0:
            continue
        phi_A = hard_coords(positions, radii, emb._clip(diagrams[i]))
        phi_B = hard_coords(positions, radii, emb._clip(diagrams[j]))
        phi_norm = float(np.linalg.norm(weights * (phi_A - phi_B)))    # paper scale, no 2^{-n-1/2}
        deltas.append(delta)
        phi_norms.append(phi_norm)

    if not deltas:
        return None

    deltas = np.array(deltas)
    phi_norms = np.array(phi_norms)

    # τ from a low percentile so most pairs qualify as τ-separated
    tau = float(np.percentile(deltas, TAU_PERCENTILE))
    active = radii >= tau / 4.0
    if not active.any():
        print(f"  no landmark has r_k >= tau/4 = {tau/4:.4f}: rho_nu undefined; skipping")
        return None
    rho_nu = float(tau / 4.0 * weights[active].min())

    qualifying = deltas >= tau
    n_qual = int(qualifying.sum())
    if n_qual == 0:
        return None

    ratios = phi_norms[qualifying] / rho_nu
    summary = {
        "dataset":      name,
        "filtration":   "+".join(filtrations),
        "K":            K,
        "n_pairs":      len(deltas),
        "n_qualifying": n_qual,
        "tau":          tau,
        "rho_nu":       rho_nu,
        "bound_holds_pct": 100.0 * float(np.mean(ratios >= 1.0)),
        "ratio_p25":    float(np.percentile(ratios, 25)),
        "ratio_p50":    float(np.percentile(ratios, 50)),
        "ratio_p75":    float(np.percentile(ratios, 75)),
        "ratio_min":    float(ratios.min()),
        "ratio_mean":   float(ratios.mean()),
        "n_active":     int(active.sum()),
        "uncovered_points_pct": 100.0 * uncovered["points"],
        "uncovered_persistence_pct": 100.0 * uncovered["persistence"],
    }
    print(f"  τ (p{TAU_PERCENTILE}):     {tau:.4f}")
    print(f"  ρ_ν:           {rho_nu:.4f}   ({int(active.sum())}/{K} landmarks active)")
    print(f"  qualifying:    {n_qual}/{len(deltas)}")
    print(f"  bound holds:   {summary['bound_holds_pct']:.1f}%")
    print(f"  ratio p25/p50/p75: "
          f"{summary['ratio_p25']:.2f} / {summary['ratio_p50']:.2f} / "
          f"{summary['ratio_p75']:.2f}   (min {summary['ratio_min']:.2f}, "
          f"mean {summary['ratio_mean']:.2f})")
    return summary


def main():
    rng = np.random.default_rng(SEED)

    summaries = []
    for name, filts in DATASETS:
        try:
            s = audit_dataset(name, filts, N_PAIRS, rng)
            if s is not None:
                summaries.append(s)
        except Exception as e:
            print(f"  ERROR on {name}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    if not summaries:
        print("No summaries; abort.")
        return

    print("\n=== Summary ===")
    print(f"{'Dataset':10s}  {'Filt':28s}  {'K':>3s}  {'τ':>7s}  "
          f"{'ρ_ν':>7s}  {'qual':>5s}  {'bound %':>7s}  "
          f"{'p25':>5s}  {'p50':>5s}  {'p75':>5s}  {'min':>5s}")
    for s in summaries:
        print(
            f"{s['dataset']:10s}  {s['filtration']:28s}  {s['K']:3d}  "
            f"{s['tau']:7.4f}  {s['rho_nu']:7.4f}  {s['n_qualifying']:5d}  "
            f"{s['bound_holds_pct']:7.1f}  "
            f"{s['ratio_p25']:5.2f}  {s['ratio_p50']:5.2f}  "
            f"{s['ratio_p75']:5.2f}  {s['ratio_min']:5.2f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "certificate_bound_audit.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0].keys())
        w.writeheader()
        w.writerows(summaries)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
