"""
experiments.py
--------------
Simulation study validating the algorithms and theorems of the MBDT paper.

Experiment groups
    A  closed-form graph families        -> model correctness
    B  one-shot vs binary-search         -> Algorithm 1 == Algorithm 3
    C  strong duality (primal == dual)   -> min-max theorem
    D  half-integrality of vertices      -> half-integrality theorem + corollaries
    E  lambda* vs delta gap              -> degree bound is not sufficient
    F  augmentation monotonicity         -> monotonicity proposition
    G  scalability / runtime             -> complexity claim
    H  real ISP topologies (Topo Zoo)    -> validation on real-world data

Outputs
    results/*.csv      machine-readable tables
    figures/*.pdf      plots used in the paper
    console summary     pass/fail for every checked property
"""

from __future__ import annotations

import os
import time
import csv
import math
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mbdt
import topozoo

RESULTS = os.path.join(os.path.dirname(__file__), "results")
FIGURES = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

SEED = 12345
TOL = 1e-6

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 130,
})


def _write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- #
# Experiment A : closed-form families
# --------------------------------------------------------------------------- #
def experiment_A():
    print("\n=== Experiment A: closed-form graph families ===")
    cases = []

    # (name, graph, analytic lambda*)
    cases.append(("Cycle C_6", nx.cycle_graph(6), 2.0))
    cases.append(("Cycle C_7", nx.cycle_graph(7), 2.0))
    cases.append(("Complete K_5", nx.complete_graph(5), 4.0))
    cases.append(("Complete K_8", nx.complete_graph(8), 7.0))
    cases.append(("Star K_{1,5}", nx.star_graph(5), 0.0))
    cases.append(("Complete bipartite K_{3,3}", nx.complete_bipartite_graph(3, 3), 3.0))
    # Unbalanced complete bipartite: summing loads over each side gives
    # m*lambda = n*lambda, so lambda*=0 whenever m != n even though delta>=2.
    cases.append(("Complete bipartite K_{2,5}", nx.complete_bipartite_graph(2, 5), 0.0))
    cases.append(("Complete bipartite K_{4,4}", nx.complete_bipartite_graph(4, 4), 4.0))
    cases.append(("Petersen", nx.petersen_graph(), 3.0))
    cases.append(("Hypercube Q_3", nx.hypercube_graph(3), 3.0))
    cases.append(("Hypercube Q_4", nx.hypercube_graph(4), 4.0))
    # r-regular graph -> lambda* = r
    rr = nx.random_regular_graph(4, 20, seed=SEED)
    cases.append(("Random 4-regular (n=20)", rr, 4.0))

    rows, all_ok = [], True
    for name, G, lam_true in cases:
        out = mbdt.solve_oneshot(G)
        lam = out["lambda_star"]
        ok = abs(lam - lam_true) < 1e-5
        all_ok &= ok
        rows.append([name, G.number_of_nodes(), G.number_of_edges(),
                     f"{lam:.4f}", f"{lam_true:.4f}", out["k_max"],
                     min(dict(G.degree()).values()), "PASS" if ok else "FAIL"])
        print(f"  {name:32s} lambda*={lam:6.3f} (expected {lam_true:5.2f})"
              f"  delta={min(dict(G.degree()).values())}  {'OK' if ok else 'MISMATCH'}")

    _write_csv("A_closed_form.csv",
               ["graph", "n", "m", "lambda_star", "lambda_expected",
                "k_max", "delta", "status"], rows)
    print(f"  --> {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return all_ok


# --------------------------------------------------------------------------- #
# Experiment B : one-shot vs binary-search agreement
# --------------------------------------------------------------------------- #
def experiment_B(trials=200):
    print("\n=== Experiment B: Algorithm 1 (one-shot) vs Algorithm 3 (search) ===")
    rng = np.random.default_rng(SEED)
    rows, mismatches = [], 0
    for t in range(trials):
        n = int(rng.integers(6, 40))
        p = float(rng.uniform(0.15, 0.6))
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        one = mbdt.solve_oneshot(G)
        srch = mbdt.solve_binary_search(G)
        ok = (one["k_max"] == srch["k_max"])
        mismatches += (0 if ok else 1)
        rows.append([t, n, G.number_of_edges(), f"{one['lambda_star']:.4f}",
                     one["k_max"], srch["k_max"], srch["oracle_calls"],
                     "PASS" if ok else "FAIL"])
    _write_csv("B_method_agreement.csv",
               ["trial", "n", "m", "lambda_star", "k_oneshot",
                "k_search", "oracle_calls", "status"], rows)
    print(f"  trials={trials}  mismatches={mismatches}  "
          f"--> {'ALL AGREE' if mismatches == 0 else 'DISAGREEMENT'}")
    return mismatches == 0


# --------------------------------------------------------------------------- #
# Experiment C : strong duality
# --------------------------------------------------------------------------- #
def experiment_C(trials=150):
    print("\n=== Experiment C: strong duality (primal lambda* == dual) ===")
    rng = np.random.default_rng(SEED + 1)
    rows, worst = [], 0.0
    for t in range(trials):
        kind = rng.integers(0, 3)
        n = int(rng.integers(6, 35))
        if kind == 0:
            G = nx.gnp_random_graph(n, float(rng.uniform(0.2, 0.6)),
                                    seed=int(rng.integers(1 << 30)))
        elif kind == 1:
            G = nx.barabasi_albert_graph(n, int(rng.integers(1, 4)),
                                         seed=int(rng.integers(1 << 30)))
        else:
            G = nx.watts_strogatz_graph(n, 4, 0.3,
                                        seed=int(rng.integers(1 << 30)))
        primal = mbdt.solve_oneshot(G)["lambda_star"]
        dual = mbdt.solve_dual(G)["dual_value"]
        gap = abs(primal - dual)
        worst = max(worst, gap)
        rows.append([t, n, G.number_of_edges(), f"{primal:.6f}",
                     f"{dual:.6f}", f"{gap:.2e}"])
    _write_csv("C_duality.csv",
               ["trial", "n", "m", "primal", "dual", "gap"], rows)
    print(f"  trials={trials}  max |primal-dual| = {worst:.2e}  "
          f"--> {'STRONG DUALITY HOLDS' if worst < 1e-5 else 'GAP DETECTED'}")
    return worst < 1e-5


# --------------------------------------------------------------------------- #
# Experiment D : half-integrality
# --------------------------------------------------------------------------- #
def experiment_D(trials=200):
    print("\n=== Experiment D: half-integrality of vertex schedules ===")
    rng = np.random.default_rng(SEED + 2)
    rows = []
    n_hi, n_oddcyc, checked = 0, 0, 0
    for t in range(trials):
        n = int(rng.integers(5, 30))
        p = float(rng.uniform(0.2, 0.6))
        G = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        k = mbdt.solve_oneshot(G)["k_max"]
        if k < 1:
            continue
        x, edges = mbdt.half_integral_vertex(G, k)
        if x is None:
            continue
        checked += 1
        is_hi, frac = mbdt.classify_half_integral(x, tol=TOL)
        odd = mbdt.half_support_is_odd_cycles(G, x, edges, tol=TOL)
        n_hi += int(is_hi)
        n_oddcyc += int(odd)
        rows.append([t, n, G.number_of_edges(), k, frac["zero"], frac["half"],
                     frac["one"], frac["other"],
                     "HALF-INT" if is_hi else "NOT",
                     "ODD-CYCLES" if odd else "NOT"])
    _write_csv("D_half_integrality.csv",
               ["trial", "n", "m", "k", "n_zero", "n_half", "n_one",
                "n_other", "half_integral", "half_support"], rows)
    print(f"  vertex schedules checked={checked}")
    print(f"  half-integral (x in {{0,1/2,1}}): {n_hi}/{checked}")
    print(f"  half-support = disjoint odd cycles: {n_oddcyc}/{checked}")
    ok = (checked > 0 and n_hi == checked and n_oddcyc == checked)
    print(f"  --> {'HALF-INTEGRALITY CONFIRMED' if ok else 'CHECK FAILED'}")
    return ok


# --------------------------------------------------------------------------- #
# Experiment E : lambda* vs delta gap
# --------------------------------------------------------------------------- #
def experiment_E(trials=400):
    print("\n=== Experiment E: gap between lambda* and delta ===")
    rng = np.random.default_rng(SEED + 3)
    rows = []
    gaps = {"ER": [], "BA": [], "WS": []}
    for t in range(trials):
        kind = ["ER", "BA", "WS"][t % 3]
        n = int(rng.integers(10, 60))
        if kind == "ER":
            G = nx.gnp_random_graph(n, float(rng.uniform(0.1, 0.5)),
                                    seed=int(rng.integers(1 << 30)))
        elif kind == "BA":
            G = nx.barabasi_albert_graph(n, int(rng.integers(1, 5)),
                                         seed=int(rng.integers(1 << 30)))
        else:
            G = nx.watts_strogatz_graph(n, int(rng.integers(2, 6)) * 2,
                                        float(rng.uniform(0.1, 0.6)),
                                        seed=int(rng.integers(1 << 30)))
        if G.number_of_nodes() == 0:
            continue
        delta = min(dict(G.degree()).values())
        lam = mbdt.solve_oneshot(G)["lambda_star"]
        gap = delta - lam
        gaps[kind].append(gap)
        rows.append([t, kind, n, G.number_of_edges(), delta, f"{lam:.4f}",
                     f"{gap:.4f}"])
    _write_csv("E_gap.csv",
               ["trial", "family", "n", "m", "delta", "lambda_star", "gap"], rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    data = [gaps["ER"], gaps["BA"], gaps["WS"]]
    ax.boxplot(data, tick_labels=["Erdos-Renyi", "Barabasi-Albert", "Watts-Strogatz"])
    ax.set_ylabel(r"$\delta(G) - \lambda^*(G)$")
    ax.set_title("Gap between minimum-degree bound and capability index")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "E_gap_boxplot.pdf"))
    plt.close(fig)

    for kind in gaps:
        arr = np.array(gaps[kind]) if gaps[kind] else np.array([0.0])
        print(f"  {kind}: mean gap={arr.mean():.3f}  max gap={arr.max():.3f}  "
              f"frac(gap>0)={np.mean(arr > 1e-6):.2f}")
    print("  --> see figures/E_gap_boxplot.pdf")
    return True


# --------------------------------------------------------------------------- #
# Experiment F : augmentation monotonicity
# --------------------------------------------------------------------------- #
def experiment_F(trials=120):
    print("\n=== Experiment F: augmentation monotonicity ===")
    rng = np.random.default_rng(SEED + 4)
    rows, violations = [], 0
    for t in range(trials):
        n = int(rng.integers(8, 30))
        G = nx.gnp_random_graph(n, 0.2, seed=int(rng.integers(1 << 30)))
        non_edges = list(nx.non_edges(G))
        rng.shuffle(non_edges)
        add = non_edges[: max(1, len(non_edges) // 5)]

        lam_prev = mbdt.solve_oneshot(G)["lambda_star"]
        seq = [lam_prev]
        mono = True
        for e in add:
            G.add_edge(*e)
            lam = mbdt.solve_oneshot(G)["lambda_star"]
            if lam < lam_prev - 1e-7:
                mono = False
            seq.append(lam)
            lam_prev = lam
        violations += (0 if mono else 1)
        rows.append([t, n, len(add), f"{seq[0]:.4f}", f"{seq[-1]:.4f}",
                     "MONO" if mono else "VIOLATION"])
    _write_csv("F_monotonicity.csv",
               ["trial", "n", "edges_added", "lambda_start", "lambda_end",
                "status"], rows)
    print(f"  trials={trials}  violations={violations}  "
          f"--> {'MONOTONE' if violations == 0 else 'VIOLATION FOUND'}")
    return violations == 0


# --------------------------------------------------------------------------- #
# Experiment G : scalability
# --------------------------------------------------------------------------- #
def experiment_G():
    print("\n=== Experiment G: scalability / runtime ===")
    rng = np.random.default_rng(SEED + 5)
    sizes = [50, 100, 200, 400, 800, 1600, 3200]
    deg = 6
    rows = []
    for n in sizes:
        # Random d-regular graph: lambda* = d, so the binary search performs
        # ceil(log2(d+1)) genuine oracle calls (a meaningful runtime comparison).
        G = nx.random_regular_graph(deg, n, seed=int(rng.integers(1 << 30)))
        t0 = time.perf_counter()
        one = mbdt.solve_oneshot(G)
        t1 = time.perf_counter()
        srch = mbdt.solve_binary_search(G)
        t2 = time.perf_counter()
        rows.append([n, G.number_of_edges(), f"{one['lambda_star']:.3f}",
                     one["k_max"], f"{(t1 - t0):.4f}", f"{(t2 - t1):.4f}",
                     srch["oracle_calls"]])
        print(f"  n={n:5d} m={G.number_of_edges():6d}  "
              f"one-shot={t1 - t0:7.4f}s  search={t2 - t1:7.4f}s "
              f"(calls={srch['oracle_calls']})")
    _write_csv("G_scalability.csv",
               ["n", "m", "lambda_star", "k_max", "t_oneshot_s",
                "t_search_s", "oracle_calls"], rows)

    ns = [r[0] for r in rows]
    t_one = [float(r[4]) for r in rows]
    t_srch = [float(r[5]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(ns, t_one, "o-", label="Algorithm 1 (one-shot LP)")
    ax.loglog(ns, t_srch, "s--", label="Algorithm 3 (oracle + search)")
    ax.set_xlabel("number of stations $n$")
    ax.set_ylabel("runtime [s]")
    ax.set_title(r"Runtime scaling (average degree $\approx 6$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "G_runtime.pdf"))
    plt.close(fig)
    print("  --> see figures/G_runtime.pdf")
    return True


# --------------------------------------------------------------------------- #
# Experiment H : real ISP topologies from the Internet Topology Zoo
# --------------------------------------------------------------------------- #
def experiment_H():
    print("\n=== Experiment H: real ISP topologies (Internet Topology Zoo) ===")
    try:
        data = topozoo.load_all(verbose=False)
    except Exception as e:                        # noqa: BLE001
        print(f"  could not obtain Topology Zoo data ({e}); skipping.")
        return None
    if not data:
        print("  no topologies available (no network access?); skipping.")
        return None

    rows = []
    dual_gap_worst = 0.0
    hi_ok = 0
    hi_checked = 0
    method_ok = True
    n_pos_full = 0
    n_pos_core = 0
    for name, G in data:
        n, m = G.number_of_nodes(), G.number_of_edges()
        delta = min(dict(G.degree()).values()) if n else 0

        one = mbdt.solve_oneshot(G)
        srch = mbdt.solve_binary_search(G)
        dual = mbdt.solve_dual(G)["dual_value"]

        method_ok &= (one["k_max"] == srch["k_max"])
        gap = abs(one["lambda_star"] - dual)
        dual_gap_worst = max(dual_gap_worst, gap)
        n_pos_full += int(one["k_max"] >= 1)

        # 2-core: iteratively remove degree-<2 vertices (the robust core of the
        # backbone).  This is a standard, clearly-labelled graph operation.
        core = nx.k_core(G, k=2)
        if core.number_of_nodes() > 0:
            core = nx.convert_node_labels_to_integers(core)
            one_c = mbdt.solve_oneshot(core)
            lam_c, k_c = one_c["lambda_star"], one_c["k_max"]
            nc, mc = core.number_of_nodes(), core.number_of_edges()
        else:
            lam_c, k_c, nc, mc = 0.0, 0, 0, 0
        n_pos_core += int(k_c >= 1)

        # half-integrality check on whichever instance has a positive order.
        hi_flag = "n/a"
        target_G, target_k = (None, 0)
        if one["k_max"] >= 1:
            target_G, target_k = G, one["k_max"]
        elif k_c >= 1:
            target_G, target_k = core, k_c
        if target_G is not None:
            x, edges = mbdt.half_integral_vertex(target_G, target_k)
            if x is not None:
                hi_checked += 1
                is_hi, _ = mbdt.classify_half_integral(x, tol=TOL)
                odd = mbdt.half_support_is_odd_cycles(target_G, x, edges, tol=TOL)
                hi_ok += int(is_hi and odd)
                hi_flag = "yes" if (is_hi and odd) else "NO"

        rows.append([name, n, m, delta, f"{one['lambda_star']:.4f}",
                     one["k_max"], srch["k_max"], srch["oracle_calls"],
                     f"{gap:.2e}", nc, mc, f"{lam_c:.4f}", k_c, hi_flag])
        print(f"  {name:16s} n={n:4d} m={m:4d} delta={delta} "
              f"k_max={one['k_max']}  2-core: n={nc:4d} m={mc:4d} "
              f"lambda*={lam_c:.3f} k_max={k_c}  half-int={hi_flag}")

    _write_csv("H_topzoo.csv",
               ["network", "n", "m", "delta", "lambda_star", "k_oneshot",
                "k_search", "oracle_calls", "dual_gap",
                "core_n", "core_m", "core_lambda_star", "core_k_max",
                "half_integral"], rows)

    print(f"  networks tested={len(rows)}")
    print(f"  one-shot vs search agreement: {'ALL AGREE' if method_ok else 'MISMATCH'}")
    print(f"  max primal-dual gap: {dual_gap_worst:.2e}")
    print(f"  positive k_max on full topology: {n_pos_full}/{len(rows)}")
    print(f"  positive k_max on 2-core:        {n_pos_core}/{len(rows)}")
    print(f"  half-integral (of those checked): {hi_ok}/{hi_checked}")
    ok = method_ok and dual_gap_worst < 1e-5 and (hi_checked == 0 or hi_ok == hi_checked)
    print(f"  --> {'REAL-DATA VALIDATION PASSED' if ok else 'CHECK FAILED'}")
    return ok


# --------------------------------------------------------------------------- #
def main():
    print("#" * 70)
    print("# MBDT simulation study")
    print("#" * 70)
    results = {
        "A closed-form": experiment_A(),
        "B method agreement": experiment_B(),
        "C strong duality": experiment_C(),
        "D half-integrality": experiment_D(),
        "E gap (report)": experiment_E(),
        "F monotonicity": experiment_F(),
        "G scalability (report)": experiment_G(),
        "H real topologies": experiment_H(),
    }
    print("\n" + "#" * 70)
    print("# SUMMARY")
    print("#" * 70)
    for k, v in results.items():
        print(f"  {k:28s} : {'PASS' if v else 'FAIL'}")
    print("\nCSV tables in results/, figures in figures/.")


if __name__ == "__main__":
    main()
