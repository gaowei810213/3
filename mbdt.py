"""
mbdt.py
-------
Reference implementation of the algorithms in

    "Maximum Balanced Data Transmission in Capacity-Constrained Networks
     via Fractional k-Factor Optimization"

Core objects
============
* build_incidence(G)          : sparse vertex-edge incidence matrix B.
* solve_oneshot(G)            : Algorithm 1  (one-shot LP -> lambda*, k_max, schedule).
* oracle(G, k)                : Algorithm 2  (fractional-factor feasibility oracle).
* solve_binary_search(G)      : Algorithm 3  (monotone binary search over integer order).
* solve_dual(G)               : dual min-max program  (bottleneck certificate).
* half_integral_vertex(G, k)  : a vertex (basic) schedule of P_k; used to test
                                 the half-integrality theorem.

All linear programs are solved with SciPy/HiGHS.  The equality system is
    B x = lambda * 1 ,   0 <= x <= 1 .

The module is intentionally dependency-light: numpy, scipy, networkx.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.optimize import linprog

# Numerical tolerance used throughout for feasibility / integrality tests.
TOL = 1e-7


# --------------------------------------------------------------------------- #
# Incidence structure
# --------------------------------------------------------------------------- #
def build_incidence(G: nx.Graph):
    """Return (B, edges) where B is the |V| x |E| sparse 0/1 incidence matrix."""
    nodes = list(G.nodes())
    node_idx = {v: i for i, v in enumerate(nodes)}
    edges = list(G.edges())
    n, m = len(nodes), len(edges)

    rows, cols, data = [], [], []
    for j, (u, v) in enumerate(edges):
        rows += [node_idx[u], node_idx[v]]
        cols += [j, j]
        data += [1.0, 1.0]
    B = sp.csr_matrix((data, (rows, cols)), shape=(n, m))
    return B, edges, nodes


# --------------------------------------------------------------------------- #
# Algorithm 1 : one-shot LP
# --------------------------------------------------------------------------- #
def solve_oneshot(G: nx.Graph):
    """
    Algorithm 1.  Maximise lambda s.t. B x = lambda*1, 0<=x<=1.

    Returns a dict with keys:
        lambda_star : float          continuous capability index
        k_max       : int            floor(lambda_star)
        x           : np.ndarray     order-k_max balanced schedule (scaled)
        x_cont      : np.ndarray     optimal continuous schedule
        edges       : list
    """
    B, edges, nodes = build_incidence(G)
    n, m = B.shape

    if n == 0:
        return dict(lambda_star=0.0, k_max=0, x=np.zeros(0), x_cont=np.zeros(0),
                    edges=edges)

    # Variables z = [x_0..x_{m-1}, lambda].  Minimise -lambda.
    c = np.zeros(m + 1)
    c[-1] = -1.0

    # Equality:  B x - lambda * 1 = 0   ->   [B | -1] z = 0.
    A_eq = sp.hstack([B, -np.ones((n, 1))]).tocsr()
    b_eq = np.zeros(n)

    bounds = [(0.0, 1.0)] * m + [(0.0, None)]

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"one-shot LP failed: {res.message}")

    x_cont = np.asarray(res.x[:m])
    lam = float(res.x[-1])
    k_max = int(np.floor(lam + TOL))

    if k_max > 0 and lam > TOL:
        x = (k_max / lam) * x_cont
    else:
        x = np.zeros(m)

    return dict(lambda_star=lam, k_max=k_max, x=x, x_cont=x_cont, edges=edges)


# --------------------------------------------------------------------------- #
# Algorithm 2 : fractional-factor feasibility oracle
# --------------------------------------------------------------------------- #
def oracle(G: nx.Graph, k: int):
    """
    Algorithm 2.  Decide whether B x = k*1, 0<=x<=1 is feasible.

    Returns (feasible: bool, x: np.ndarray | None).
    """
    B, edges, nodes = build_incidence(G)
    n, m = B.shape
    if n == 0:
        return (k == 0), (np.zeros(0) if k == 0 else None)

    c = np.zeros(m)                     # pure feasibility
    A_eq = B
    b_eq = np.full(n, float(k))
    bounds = [(0.0, 1.0)] * m

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success:
        return True, np.asarray(res.x)
    return False, None


# --------------------------------------------------------------------------- #
# Algorithm 3 : monotone binary search
# --------------------------------------------------------------------------- #
def solve_binary_search(G: nx.Graph):
    """
    Algorithm 3.  Binary search for the largest feasible integer order.

    Returns a dict with keys: k_max, x, oracle_calls.
    """
    B, edges, nodes = build_incidence(G)
    n, m = B.shape

    # Step 1: empty graph or isolated vertex -> 0.
    if n == 0 or (n > 0 and min(dict(G.degree()).values()) == 0):
        return dict(k_max=0, x=np.zeros(m), oracle_calls=0)

    delta = min(dict(G.degree()).values())
    L, U = 0, delta
    k_star, x_star = 0, np.zeros(m)     # incumbent initialised to order 0
    calls = 0

    while L <= U:
        q = (L + U) // 2
        feasible, xq = oracle(G, q)
        calls += 1
        if feasible:
            L = q + 1
            k_star = q
            x_star = xq
        else:
            U = q - 1

    return dict(k_max=k_star, x=x_star, oracle_calls=calls)


# --------------------------------------------------------------------------- #
# Dual : min-max bottleneck certificate
# --------------------------------------------------------------------------- #
def solve_dual(G: nx.Graph):
    """
    Dual program:
        min  sum_e z_e
        s.t. z_e >= p_u + p_v      (e = uv)
             sum_v p_v >= 1
             z_e >= 0
    Returns dict: dual_value, p (prices), z.
    """
    B, edges, nodes = build_incidence(G)
    n, m = B.shape
    if n == 0:
        return dict(dual_value=0.0, p=np.zeros(0), z=np.zeros(0), nodes=nodes)

    node_idx = {v: i for i, v in enumerate(nodes)}

    # variables: p (n, free), z (m, >=0).  Order: [p_0..p_{n-1}, z_0..z_{m-1}].
    c = np.concatenate([np.zeros(n), np.ones(m)])

    rows, cols, data, rhs = [], [], [], []
    # z_e - p_u - p_v >= 0  ->  -z_e + p_u + p_v <= 0
    for j, (u, v) in enumerate(edges):
        r = j
        rows += [r, r, r]
        cols += [node_idx[u], node_idx[v], n + j]
        data += [1.0, 1.0, -1.0]
        rhs.append(0.0)
    # -sum_v p_v <= -1
    r = m
    for i in range(n):
        rows.append(r); cols.append(i); data.append(-1.0)
    rhs.append(-1.0)

    A_ub = sp.csr_matrix((data, (rows, cols)), shape=(m + 1, n + m))
    b_ub = np.asarray(rhs)

    bounds = [(None, None)] * n + [(0.0, None)] * m
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"dual LP failed: {res.message}")

    p = np.asarray(res.x[:n])
    z = np.asarray(res.x[n:])
    return dict(dual_value=float(res.fun), p=p, z=z, nodes=nodes)


# --------------------------------------------------------------------------- #
# Half-integrality : vertex schedule of P_k
# --------------------------------------------------------------------------- #
def half_integral_vertex(G: nx.Graph, k: int):
    """
    Return a *vertex* (basic feasible) solution of
        P_k = { x in [0,1]^E : B x = k*1 } ,
    obtained via the dual simplex, so that the half-integrality theorem
    can be tested empirically.  Returns (x, edges) or (None, edges) if
    P_k is empty.
    """
    B, edges, nodes = build_incidence(G)
    n, m = B.shape
    if n == 0:
        return (np.zeros(0) if k == 0 else None), edges

    # A tiny random linear objective pushes HiGHS simplex to a vertex.
    rng = np.random.default_rng(0)
    c = rng.standard_normal(m) * 1e-3
    A_eq = B
    b_eq = np.full(n, float(k))
    bounds = [(0.0, 1.0)] * m

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success:
        return None, edges
    return np.asarray(res.x), edges


def classify_half_integral(x: np.ndarray, tol: float = 1e-6):
    """Return (is_half_integral, fractions) where fractions counts 0 / 0.5 / 1
    and 'other' entries."""
    n0 = int(np.sum(np.abs(x) < tol))
    n1 = int(np.sum(np.abs(x - 1.0) < tol))
    nh = int(np.sum(np.abs(x - 0.5) < tol))
    other = len(x) - n0 - n1 - nh
    return (other == 0), dict(zero=n0, half=nh, one=n1, other=other)


def half_support_is_odd_cycles(G: nx.Graph, x: np.ndarray, edges, tol: float = 1e-6):
    """Check that the set of half-valued edges induces a vertex-disjoint union
    of odd cycles (every vertex degree 2, every component an odd cycle)."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    for val, (u, v) in zip(x, edges):
        if abs(val - 0.5) < tol:
            H.add_edge(u, v)
    H.remove_nodes_from([v for v in list(H.nodes()) if H.degree(v) == 0])
    if H.number_of_nodes() == 0:
        return True  # no half edges: vacuously a union of (zero) odd cycles
    if any(d != 2 for _, d in H.degree()):
        return False
    for comp in nx.connected_components(H):
        if len(comp) % 2 == 0:      # cycle length = #vertices; must be odd
            return False
    return True
