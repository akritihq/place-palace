"""Numeric tests of the pleb code against the definitions and theorems of the PALACE paper.

Written 2026-11-08 after the same exercise on COMPLEX found
three definition/code mismatches that months of accuracy sweeps could not see (accuracy is
invariant to all of them).  A FAIL below is a place where the implemented object is not the
one the paper defines; the message gives the measured size of the gap.

    python experiments/test_paper2_definitions.py          (~2-4 min; local caches only)

T1  embed == 2^{-3/2} w phi and rho_nu == 2^{-3/2} tau w_min/4  (code internally consistent;
    the paper's eq:sum_embed / eq:nu_rho_formula carry no 2^{-3/2}: documentation gap)
T2  d_B1_batch == eq:db_single (brute force)
T3  Lemma lip_coord: |phi(x)-phi(y)| <= d_B(x,y)
T4  eq:config_def radius cap r_k <= d_B(p_k, Delta) on the paper's run configurations
T5  eq:upper_distortion ||Phi(A)-Phi(B)|| <= N_max d_B(A,B): holds under the cap, and a
    constructive violation without it
T6  FPS runs in d_B (eq:fps_rule): code's sum-via-diagonal vs the max of eq:db_single
T7  lebesgue_number == eq:lebesgue (brute force), on a cover with lambda_0 > 0 as well as on one
    that misses support points; uncovered_support vs brute force; def:sep_radius admissibility
    and uncovered support of the run configs; is_admissible vs def:sep_radius
T8  Thm nu_rho on real cross-class pairs (exact d_B via Hera, exact Def nu_coherence_pII)
    and the audit script's approximations against it
T9  certificate radii in grid_common / recompute_cert_firing_quarter == the paper's formulas
T10 one implementation of the radius rule, used by all seven scripts that rebuild radii; the cap holds
T11 kernel_mahalanobis == def:kernel_mah with sklearn's Ledoit-Wolf covariance
T12 class-aware FPS places distinct landmarks (default fps_dedupe); the old behaviour repeats them
"""
from __future__ import annotations

import math, sys, pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))

import gudhi
from embedding.nonuniform import (NonUniformEmbedding, hard_coords, farthest_point_sampling,
                                  init_nonuniform_from_data)
from utils.bottleneck import d_B1_batch, bottleneck_exact

FAIL = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def db_pts(p, q):
    """eq:db_single, scalar."""
    direct = max(abs(p[0] - q[0]), abs(p[1] - q[1]))
    via = max((p[1] - p[0]) / 2, (q[1] - q[0]) / 2)
    return min(direct, via)


def auto_L(diags):
    return 1.1 * max(float(d[:, 1].max()) for d in diags if len(d))


def load_mutag():
    from exp_noninterference_audit import load_combined_diagrams, filter_topN, N_MAX
    from utils.datasets import load_tu_dataset
    D = filter_topN(load_combined_diagrams("MUTAG", ["degree", "hks_t10"]), N_MAX)
    _, y = load_tu_dataset("MUTAG"); y = np.asarray(y)[:len(D)]
    return D, y


def load_orbit():
    for name in ("orbit5k_alpha_H1_top50.pkl", "orbit5k_diagrams_dim1_top50.pkl"):   # local / cluster cache names
        f = ROOT / "data/cache" / name
        if f.exists():
            D = pickle.load(open(f, "rb")); break
    else:
        raise SystemExit("no Orbit5k top-50 cache in data/cache")
    y = np.repeat(np.arange(5), len(D) // 5)
    return [np.asarray(d, float) for d in D], y


def fit(D, y, K, alpha, seed, enforce_cap=True):
    byc = [[D[i] for i in range(len(D)) if y[i] == c] for c in np.unique(y)]
    return init_nonuniform_from_data(byc, K=K, L=auto_L(D), seed=seed, alpha=alpha, enforce_cap=enforce_cap)


def test_T1_T2_T3(emb, D, rng):
    worst = 0.0
    for i in rng.choice(len(D), min(200, len(D)), replace=False):
        ref = 2 ** -1.5 * emb.weights * hard_coords(emb.positions, emb.radii, emb._clip(D[i]))
        worst = max(worst, float(np.abs(emb.embed(D[i]) - ref).max()))
    tau = 0.1
    r = emb.rho_nu(tau); mask = emb.radii >= tau / 4
    ref = 2 ** -1.5 * tau * emb.weights[mask].min() / 4
    check("T1 embed == 2^{-3/2} w phi ; rho_nu == 2^{-3/2} tau w_min/4 (code consistent; paper has no 2^{-3/2})",
          worst < 1e-12 and abs(r - ref) < 1e-15, f"max diff {worst:.1e}; rho_nu {r:.3e} vs {ref:.3e}")
    P = rng.uniform(0, 1, (60, 2)); P[:, 1] = P[:, 0] + rng.uniform(0, 1, 60)
    X = rng.uniform(0, 1, (80, 2)); X[:, 1] = X[:, 0] + rng.exponential(0.2, 80)
    B = d_B1_batch(P, X)
    ref = np.array([[db_pts(p, x) for x in X] for p in P])
    check("T2 d_B1_batch == eq:db_single", np.abs(B - ref).max() < 1e-12, f"max diff {np.abs(B - ref).max():.1e}")
    worst = 0.0
    for _ in range(3000):
        p = P[rng.integers(60)]; r_ = rng.uniform(0.01, 2.0)
        x = X[rng.integers(80)]; yv = X[rng.integers(80)]
        if rng.random() < 0.3:                       # near-diagonal y
            yv = np.array([x[0], x[0] + 1e-6])
        d = abs(max(r_ - db_pts(p, x), 0) - max(r_ - db_pts(p, yv), 0))
        worst = max(worst, d - db_pts(x, yv))
    check("T3 Lemma lip_coord |phi(x)-phi(y)| <= d_B(x,y)", worst <= 1e-12, f"max excess {worst:.1e}")


def cap_violation(emb):
    pers = (emb.positions[:, 1] - emb.positions[:, 0]) / 2
    return float((emb.radii > pers + 1e-12).mean()), pers


def test_T4_T5(configs, rng, legacy):
    for name, emb, D in configs:
        frac, pers = cap_violation(emb)
        check(f"T4 eq:config_def cap r_k <= d_B(p_k,Delta) [{name}]", frac == 0.0,
              f"{100*frac:.1f}% of {emb.K} landmarks violate; max r/pers {float((emb.radii/np.maximum(pers,1e-12)).max()):.1f}x"
              f"  (legacy enforce_cap=False: {100*cap_violation(legacy[name])[0]:.1f}% violate)")
    # T5a: with the cap enforced the Lipschitz bound holds (code scale: 2^{-3/2} N_max d_B)
    name, emb, D = configs[0]
    capped = NonUniformEmbedding(emb.positions, np.minimum(emb.radii, np.maximum((emb.positions[:, 1] - emb.positions[:, 0]) / 2, 0)),
                                 emb.weights, emb.L)
    N = max(len(d) for d in D)
    worst = 0.0
    for _ in range(300):
        i, j = rng.integers(len(D), size=2)
        A, B = capped._clip(D[i]), capped._clip(D[j])
        if len(A) == 0 or len(B) == 0:
            continue
        d = bottleneck_exact(A, B)
        if d <= 0:
            continue
        worst = max(worst, np.linalg.norm(capped.embed(A) - capped.embed(B)) / (2 ** -1.5 * N * d))
    check(f"T5a eq:upper_distortion under the cap [{name}]", worst <= 1 + 1e-9, f"max ||dPhi||/(N_max d_B) = {worst:.3f}")
    # T5b: the LEGACY uncapped configuration: one point eps from the diagonal under a violating
    # landmark breaks the bound; kept as the record of why enforce_cap defaults to True
    for name, emb, D in [(nm, legacy[nm], D_) for nm, _, D_ in configs]:
        pers = (emb.positions[:, 1] - emb.positions[:, 0]) / 2
        viol = np.where(emb.radii > pers + 1e-12)[0]
        if len(viol) == 0:
            print(f"       (T5b skipped for {name}: no violating landmark)"); continue
        k = viol[np.argmax(emb.radii[viol] - pers[viol])]
        A = emb._clip(D[int(rng.integers(len(D)))])
        eps = 1e-4
        b = emb.positions[k, 0]
        A2 = np.vstack([A, [[b, b + 2 * eps]]])          # d_B(A, A2) = eps (match the new point to Delta)
        d = bottleneck_exact(A, A2)
        ratio = np.linalg.norm(emb.embed(A) - emb.embed(A2)) / (2 ** -1.5 * N * max(d, 1e-300))
        check(f"T5b(info) eq:upper_distortion FAILS without the cap, as expected [{name}]", ratio > 1,
              f"adding one point {eps:g} from the diagonal: ||dPhi|| / (N_max d_B) = {ratio:.1f}x  (landmark r={emb.radii[k]:.3f}, pers={pers[k]:.3f})")


def fps_dB(pts, K, seed):
    """eq:fps_rule in the metric of eq:db_single, same seed/start as the code."""
    rng = np.random.default_rng(seed)
    M = len(pts)
    if M <= K:
        return pts.copy()
    sel = [rng.integers(M)]; mind = np.full(M, np.inf)
    for _ in range(K - 1):
        mind = np.minimum(mind, d_B1_batch(pts[sel[-1]][None], pts)[0])
        sel.append(int(np.argmax(mind)))
    return pts[sel]


def test_T6(D, y, K_per_class=100, seed=0):
    pts = np.vstack([d for d, c in zip(D, y) if c == y[0] and len(d)])
    a = farthest_point_sampling(pts, K_per_class, seed=seed)
    b = fps_dB(pts, K_per_class, seed)
    same = sum(1 for p in a if (np.abs(b - p).max(1) < 1e-12).any())
    cov = lambda P: float(d_B1_batch(P, pts).min(0).max())
    check("T6 farthest_point_sampling uses the metric of eq:db_single (eq:fps_rule)", same == len(a),
          f"{len(a)-same}/{len(a)} selections differ from d_B-FPS; d_B covering radius code {cov(a):.4f} vs d_B-FPS {cov(b):.4f}")


def test_T7(configs, rng):
    name, emb, D = configs[0]
    sub = NonUniformEmbedding(emb.positions[:12], emb.radii[:12], emb.weights[:12] / np.linalg.norm(emb.weights[:12]), emb.L)
    pts_list = [emb._clip(D[i]) for i in rng.choice(len(D), 30, replace=False)]
    lam = sub.lebesgue_number(pts_list)
    allp = np.vstack([p for p in pts_list if len(p)])
    ref = min(max(max(r - db_pts(p, x), 0) for p, r in zip(sub.positions, sub.radii)) for x in allp)
    ref = ref if ref > 0 else 0.0
    check("T7a lebesgue_number == eq:lebesgue (brute force)", abs(lam - ref) < 1e-12, f"{lam:.5f} vs {ref:.5f}")
    # the case above misses support points, so it compares 0 with 0; repeat on the points inside
    # some ball, where lambda_0 > 0
    depth = np.array([max(r - db_pts(p, x) for p, r in zip(sub.positions, sub.radii)) for x in allp])
    cov = allp[depth > 0]
    lam_c, ref_c = sub.lebesgue_number([cov]), float(depth[depth > 0].min())
    check("T7a' the same on a covered support (lambda_0 > 0)", ref_c > 0 and abs(lam_c - ref_c) < 1e-12,
          f"{lam_c:.3e} vs {ref_c:.3e} on {len(cov)} points")
    unc = sub.uncovered_support(pts_list)["points"]
    check("T7c uncovered_support == brute force", abs(unc - (depth <= 0).mean()) < 1e-12,
          f"{100*unc:.1f}% vs {100*(depth <= 0).mean():.1f}% of points outside every ball")
    mism = []
    for name, emb, D in configs:
        pts_list = [emb._clip(d) for d in D]
        lam = emb.lebesgue_number(pts_list)
        pers_all = np.concatenate([(p[:, 1] - p[:, 0]) / 2 for p in pts_list if len(p)])
        u = emb.uncovered_support(pts_list)
        print(f"       {name} | outside every ball: {100*u['points']:.1f}% of support points, "
              f"{100*u['persistence']:.2f}% of total persistence, half-persistence up to "
              f"{u['max_pers']/float(np.median(pers_all)):.2f} tau")
        for tname, tau in (("tau=median half-persistence (code clip, protocol table)", float(np.median(pers_all))),
                           ("tau=median radius (Algorithm box, audit)", float(np.median(emb.radii)))):
            i_ok = lam >= tau / 4
            ii = float((emb.radii <= (tau + lam) / 2).mean())
            code_adm = emb.is_admissible(tau)
            print(f"       {name} | {tname}: tau={tau:.4f} lambda_0={lam:.4f}  (i) lambda_0>=tau/4: {i_ok}  "
                  f"(ii) r_k<=(tau+lambda_0)/2 holds for {100*ii:.0f}% of landmarks  | code is_admissible={code_adm}")
            mism.append(code_adm != (i_ok and ii == 1.0))
    check("T7b is_admissible implements def:sep_radius", not any(mism),
          f"disagrees with (i)+(ii) in {sum(mism)}/{len(mism)} (config, tau) cases")


def test_T8(emb, D, y, tau, n_pairs=600, seed=0):
    from audit_nu_coherence_pii import db_pair, check_nu_coherence
    rng = np.random.default_rng(seed)
    cls = np.unique(y)
    stats = dict(q_exact=0, q_audit=0, q_audit_not_exact=0, coh_exact=0, coh_audit=0, floor_viol=0, min_ratio=np.inf)
    rho = emb.rho_nu(tau)
    tried = 0
    while stats["q_exact"] < n_pairs and tried < 20 * n_pairs:
        tried += 1
        ca, cb = rng.choice(len(cls), 2, replace=False)
        i = rng.choice(np.where(y == cls[ca])[0]); j = rng.choice(np.where(y == cls[cb])[0])
        A, B = emb._clip(D[i]), emb._clip(D[j])
        if len(A) == 0 or len(B) == 0:
            continue
        d_exact = bottleneck_exact(A, B); d_audit = db_pair(A, B)
        if d_audit >= tau:
            stats["q_audit"] += 1
            if d_exact < tau: stats["q_audit_not_exact"] += 1
            stats["coh_audit"] += check_nu_coherence(A, B, emb, tau)
        if d_exact < tau:
            continue
        stats["q_exact"] += 1
        act = emb.radii >= tau / 4
        dphi = np.abs(hard_coords(emb.positions, emb.radii, A) - hard_coords(emb.positions, emb.radii, B))
        coh = act.any() and dphi[act].max() >= tau / 4            # Def nu_coherence_pII, weight cancelled
        if coh:
            stats["coh_exact"] += 1
            ratio = np.linalg.norm(emb.embed(A) - emb.embed(B)) / rho
            stats["min_ratio"] = min(stats["min_ratio"], ratio)
            stats["floor_viol"] += ratio < 1 - 1e-9
    s = stats
    check("T8a Thm nu_rho: ||dPhi|| >= rho_nu on every exactly-coherent pair", s["floor_viol"] == 0 and s["coh_exact"] > 0,
          f"{s['coh_exact']}/{s['q_exact']} coherent (exact Def 2.4, Hera d_B); violations {s['floor_viol']}; min ratio {s['min_ratio']:.2f}")
    check("T8b audit script's db_pair qualifies only pairs with true d_B >= tau", s["q_audit_not_exact"] == 0,
          f"{s['q_audit_not_exact']}/{s['q_audit']} audit-qualified pairs have exact d_B < tau")
    print(f"       coherence rate: exact {100*s['coh_exact']/max(s['q_exact'],1):.1f}%  vs audit-script method "
          f"(approx d_B, paper-scale floor vs code-scale embed) {100*s['coh_audit']/max(s['q_audit'],1):.1f}%")


def test_T9():
    from grid_common import compute_r_m, compute_r_m_gauss, NC_ALPHA
    import recompute_cert_firing_quarter as q
    from scipy.stats import chi2
    y = np.array([0] * 30 + [1] * 50); k, m, R, sig, ell = 2, 30, 3.0, 0.7, 120
    L = math.log(2 * k / NC_ALPHA)
    check("T9a compute_r_m == 2 R sqrt(2 log(2k/delta)/m_min)   (paper radius (i), L3217; R_max in place of R-bar)",
          abs(compute_r_m(R, y, k) - 2 * R * math.sqrt(2 * L / m)) < 1e-12)
    check("T9a' quarter script r_pinelis == paper radius (i)",
          abs(q.r_pinelis(R, m, k) - 2 * R * math.sqrt(2 * L / m)) < 1e-12)
    check("T9b compute_r_m_gauss == sqrt(sigma_op chi2_{ell,1-delta/k}/m)   (radius (ii), plug-in sigma_op)",
          abs(compute_r_m_gauss(sig, m, k, ell) - math.sqrt(sig * chi2.ppf(1 - NC_ALPHA / k, ell) / m)) < 1e-12)
    check("T9c quarter script r_vP == sqrt(2 sigma L/m) + 4 R L/(3m)   (paper (iii) line 3236 with tr -> sigma_op proxy)",
          abs(q.r_var_pinelis(sig, R, m, k) - (math.sqrt(2 * sig * L / m) + 4 * R * L / (3 * m))) < 1e-12)


def test_T10(Do, yo):
    """Every place that builds or rebuilds radii goes through nonuniform.clip_and_cap, which applies the
    clearance cap.  Until 2026-12-11 the Orbit5k scripts rebuilt radii without the cap, so their tables
    ran uncapped; until 2026-12-22 seven scripts each carried their own copy of the rule."""
    import inspect, re
    import exp_orbit5k_push92 as p92, exp_reproduce_orbit5k_90 as r90
    from embedding.nonuniform import init_nonuniform_class_weighted
    root = Path(__file__).resolve().parents[1]
    rule = re.compile(r"np\.clip\([^\n]*tau")
    # exploration scripts of the private research repository, behind no table of the paper and kept as
    # they ran (most predate the cap); they are not in the public artifact
    legacy = {"exp_orbit5k_final_sweep.py", "exp_orbit5k_margin_fps.py", "exp_palace_gamma_paper_settings.py",
              "exp_palace_gamma_placement.py", "exp_palace_nfold_degen.py", "exp_palace_nfold_kernels.py",
              "exp_palace_true_nfold.py", "overnight_orbit5k_grid.py"}
    copies = [f"{f.relative_to(root)}:{n}" for d in ("experiments", "embedding", "utils")
              for f in sorted((root / d).glob("*.py"))
              for n, line in enumerate(f.read_text().splitlines(), 1)
              if f.name != Path(__file__).name and f.name not in legacy and rule.search(line)
              and "def clip_and_cap" not in line
              and not (f.name == "nonuniform.py" and "np.asarray(radii" in line)]
    check("T10 the radius rule has one implementation (nonuniform.clip_and_cap)", not copies,
          f"other copies: {copies}" if copies else "no other np.clip(... tau ...) in experiments/, embedding/, utils/")
    builders = [("exp_orbit5k_push92", "build_emb"), ("exp_reproduce_orbit5k_90", "build_emb_with_shrink"),
                ("exp_domain_inflation", "build_embedding"), ("exp_palace_kernel_comparison", "build_emb"),
                ("exp_orbit5k_filt_sweep", "build_emb"), ("exp_palace_gamma_consolidate", "build_emb"),
                ("exp_palace_gamma_sigma", "build_emb")]
    missing = []
    for mod, fn in builders:
        src = inspect.getsource(getattr(__import__(mod), fn))
        if "nn_radii(" not in src:
            missing.append(f"{mod}.{fn}")
    check(f"T10 all {len(builders)} scripts that rebuild radii call nn_radii", not missing, f"missing: {missing}")
    byc = [[Do[i] for i in range(len(Do)) if yo[i] == c] for c in np.unique(yo)]
    L = auto_L(Do)
    for name, emb in (("exp_orbit5k_push92.build_emb", p92.build_emb(byc, 200, L, 4.0, Do)),
                      ("exp_reproduce_orbit5k_90.build_emb_with_shrink", r90.build_emb_with_shrink(byc, 200, L, 4.0, Do)),
                      ("init_nonuniform_class_weighted", init_nonuniform_class_weighted(byc, K=200, L=L, seed=42))):
        cap = np.maximum((emb.positions[:, 1] - emb.positions[:, 0]) / 2, 0)
        viol = float((emb.radii > cap + 1e-12).mean())
        check(f"T10 {name} respects the clearance cap (Orbit5k, K=200)", viol == 0.0,
              f"{100 * viol:.1f}% of landmarks exceed d_B(p_k, Delta)")
    emb = init_nonuniform_class_weighted(byc, K=200, L=L, seed=42)
    a = emb.admissibility(emb.tau)
    check("T10 init_nonuniform_class_weighted stores tau and the support (admissibility runs without arguments)",
          np.isfinite(a["lambda_0"]), f"lambda_0 = {a['lambda_0']:.4f}")


def test_T12():
    """Every landmark distinct: until 2026-12-24 class-aware FPS stacked per-class picks without removing
    repeats, and a class with few distinct points repeated its own (MUTAG degree at K = 200: 5 distinct of
    200; akritihq/place-palace PR #2). With fps_dedupe (default) the landmarks are min(K, distinct support)."""
    from utils.datasets import load_dataset
    from utils.persistence import graphs_to_persistence_cached
    from embedding.nonuniform import init_nonuniform_from_data
    G, y = load_dataset("MUTAG"); y = np.asarray(y)
    raw = graphs_to_persistence_cached(G, dataset_name="MUTAG", filtration="degree", dims=[0, 1], union_h0=True)
    D = [np.vstack([d[k] for k in (0, 1) if len(d[k])]) if any(len(d[k]) for k in (0, 1)) else np.zeros((0, 2))
         for d in raw]
    L = 1.1 * max(d[:, 1].max() for d in D if len(d))
    byc = [[D[i] for i in range(len(D)) if y[i] == c] for c in np.unique(y)]
    support = np.unique(np.vstack([d for d in D if len(d)]), axis=0)
    new = init_nonuniform_from_data(byc, K=200, L=L, seed=42, alpha=0.75)
    old = init_nonuniform_from_data(byc, K=200, L=L, seed=42, alpha=0.75, fps_dedupe=False)
    n_new = len(np.unique(new.positions, axis=0)); n_old = len(np.unique(old.positions, axis=0))
    check("T12 class-aware FPS gives distinct landmarks (MUTAG degree, K=200)",
          n_new == len(new.positions) and len(new.positions) == min(200, len(support)),
          f"{len(new.positions)} landmarks, {n_new} distinct, support {len(support)} points")
    check("T12(info) the old behaviour repeats landmarks", n_old < len(old.positions),
          f"fps_dedupe=False: {n_old} distinct of {len(old.positions)}")


def test_T11():
    """On a linear kernel V_m is the feature space (n > p), so the gram version must equal the
    explicit one; with p > n the images span n dimensions and LW runs in a basis of V_m."""
    from sklearn.covariance import LedoitWolf
    from analyze_gamma_filt import kernel_mahalanobis
    r = np.random.default_rng(1)
    for n, p, k in ((90, 12, 2), (91, 25, 3), (60, 90, 2)):
        y = np.arange(n) % k
        X = r.normal(size=(n, p)) * np.geomspace(4, 0.1, p) + 0.5 * np.outer(y, r.normal(size=p))
        G = X @ X.T
        Z = X @ np.linalg.svd(X, full_matrices=False)[2].T          # coordinates in V_m
        mu = np.array([Z[y == c].mean(0) for c in range(k)])
        lw = LedoitWolf(assume_centered=True).fit(Z - mu[y])
        ref = min(math.sqrt((mu[a] - mu[b]) @ np.linalg.solve(lw.covariance_, mu[a] - mu[b]))
                  for a in range(k) for b in range(a + 1, k))
        got, a = kernel_mahalanobis(G, y, k)
        check(f"T11 kernel_mahalanobis == def:kernel_mah with sklearn LedoitWolf [n={n}, p={p}, k={k}]",
              abs(got / ref - 1) < 1e-8 and abs(a - lw.shrinkage_) < 1e-8,
              f"margin {got:.6f} vs {ref:.6f}; shrinkage {a:.6f} vs {lw.shrinkage_:.6f}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Dm, ym = load_mutag(); Do, yo = load_orbit()
    cfgs = [("MUTAG deg+hks10 K=200 a=1.75 (audit cfg)", fit(Dm, ym, 200, 1.75, 42), Dm),
            ("MUTAG deg+hks10 K=200 a=0.75 (Mah table cfg)", fit(Dm, ym, 200, 0.75, 42), Dm),
            ("Orbit5k alpha_H1 K=200 a=4.0 (headline cfg)", fit(Do, yo, 200, 4.0, 42), Do)]
    legacy = {"MUTAG deg+hks10 K=200 a=1.75 (audit cfg)": fit(Dm, ym, 200, 1.75, 42, enforce_cap=False),
              "MUTAG deg+hks10 K=200 a=0.75 (Mah table cfg)": fit(Dm, ym, 200, 0.75, 42, enforce_cap=False),
              "Orbit5k alpha_H1 K=200 a=4.0 (headline cfg)": fit(Do, yo, 200, 4.0, 42, enforce_cap=False)}
    print(f"landmarks built: {[c[1].K for c in cfgs]}  (K=200 requested; code builds (K//n_classes)*n_classes)")
    test_T1_T2_T3(cfgs[0][1], Dm, rng)
    test_T4_T5(cfgs, rng, legacy)
    test_T6(Dm, ym)
    test_T7(cfgs, rng)
    emb = cfgs[0][1]
    test_T8(emb, Dm, ym, tau=float(emb.tau))
    test_T9()
    test_T10(Do, yo)
    test_T11()
    test_T12()
    print(f"\n{'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILED: ' + '; '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)
