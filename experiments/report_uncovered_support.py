"""Admissibility and uncovered support (points outside every landmark ball) of the K = 200
configurations of the nu-coherence audit, on its four chemical data sets.  Orbit5k and MUTAG at
alpha = 0.75 are reported by test T7 of test_paper2_definitions.py.

    python experiments/report_uncovered_support.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from audit_nu_coherence_pii import (ALPHA_RADIUS, DATASETS, K_LANDMARKS, N_MAX, SEED, auto_detect_L,
                                    filter_topN, init_nonuniform_from_data, load_combined_diagrams,
                                    load_tu_dataset)


def main():
    for name, filts in DATASETS:
        D = filter_topN(load_combined_diagrams(name, filts), N_MAX)
        _, y = load_tu_dataset('PTC_MR' if name == 'PTC' else name)
        n = min(len(D), len(y)); D = D[:n]; y = np.asarray(y[:n])
        emb = init_nonuniform_from_data([[D[i] for i in range(n) if y[i] == c] for c in np.unique(y)],
                                        K=K_LANDMARKS, L=auto_detect_L(D), n_diagram=1, seed=SEED,
                                        alpha=ALPHA_RADIUS)
        a = emb.admissibility(emb.tau); u = a["uncovered"]
        print(f"{name:6s} K={emb.K} tau={emb.tau:.4f} lambda_0={a['lambda_0']:.4f}  (i) {a['i']}  "
              f"(ii) holds for {100*a['ii_frac']:.1f}% of landmarks  outside every ball: "
              f"{100*u['points']:.2f}% of points, {100*u['persistence']:.3f}% of total persistence")


if __name__ == '__main__':
    main()
