"""
crosscheck_highs.py
===================
Development cross-check of the solver against SciPy's HiGHS (open source).
This is NOT the commercial-solver verification required by the project; it
was used while developing the code and needs scipy.

  Part 1  the four required examples (and the supplementary network):
          status and optimal value from HiGHS versus two_phase_simplex.py.
  Part 2  N random standard-form LPs (default 20000) with integer data:
          feasible/bounded, unbounded, infeasible, and rank-deficient systems
          with consistent or inconsistent dependent rows.  For every LP the
          status must agree; for optimal LPs the optimal values must agree and
          the solver's own optimality checks must pass; unbounded and
          infeasible answers must come with a valid ray / Farkas vector; the
          number of rows removed must equal m - rank(A).

Usage:   python crosscheck_highs.py [N]
"""
import os
import sys

import numpy as np
from scipy.optimize import linprog

from lp_io import load_model, to_standard_form
from two_phase_simplex import solve_standard_form

HERE = os.path.dirname(os.path.abspath(__file__))


def highs(A, b, c):
    ref = linprog(c, A_eq=A, b_eq=b, bounds=[(0, None)] * A.shape[1], method="highs")
    status = {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(ref.status)
    if status is None:      # HiGHS answered "infeasible or unbounded": decide with a zero objective
        ref0 = linprog(np.zeros_like(c), A_eq=A, b_eq=b, bounds=[(0, None)] * A.shape[1], method="highs")
        status = "infeasible" if ref0.status == 2 else "unbounded"
    return status, ref.fun


def part1():
    print("Part 1: required examples")
    print("  %-28s %-12s %-12s %-14s %-14s" % ("example", "this solver", "HiGHS", "objective", "HiGHS objective"))
    for fn in ("ex1_finite_optimal", "ex2_unbounded", "ex3_infeasible", "ex4_dependent_equalities",
               "extra_transshipment"):
        sf = to_standard_form(load_model(os.path.join(HERE, "data", fn + ".json")))
        res = solve_standard_form(sf["A"], sf["b"], sf["c"])
        st, fun = highs(sf["A"], sf["b"], sf["c"])
        mine = "%.6f" % res["objective"] if res["status"] == "optimal" else "-"
        theirs = "%.6f" % fun if st == "optimal" else "-"
        print("  %-28s %-12s %-12s %-14s %-14s" % (fn, res["status"], st, mine, theirs))
        assert res["status"] == st
        if st == "optimal":
            assert abs(res["objective"] - fun) <= 1e-7 * max(1.0, abs(fun))
    print()

def random_lp(rng):
    m = int(rng.integers(1, 7))
    n = int(rng.integers(m, m + 8))
    A = rng.integers(-4, 5, size=(m, n)).astype(float)
    kind = rng.integers(0, 6)
    if kind == 0:                       # feasible by construction, bounded by construction
        x0 = rng.integers(0, 4, size=n).astype(float)
        b = A @ x0
        y = rng.integers(-3, 4, size=m).astype(float)
        c = A.T @ y + rng.integers(0, 4, size=n)
    elif kind == 1:                     # feasible, arbitrary c (often unbounded)
        x0 = rng.integers(0, 4, size=n).astype(float)
        b = A @ x0
        c = rng.integers(-5, 6, size=n).astype(float)
    elif kind == 2:                     # arbitrary b (often infeasible)
        b = rng.integers(-6, 7, size=m).astype(float)
        c = rng.integers(-5, 6, size=n).astype(float)
    else:                               # dependent rows, consistent or inconsistent
        x0 = rng.integers(0, 4, size=n).astype(float)
        b = A @ x0
        extra = int(rng.integers(1, 3))
        for _ in range(extra):
            lam = rng.integers(-2, 3, size=A.shape[0]).astype(float)
            A = np.vstack([A, lam @ A])
            b = np.append(b, lam @ b + (1.0 if kind == 5 and rng.random() < 0.5 else 0.0))
        perm = rng.permutation(A.shape[0])
        A, b = A[perm], b[perm]
        if rng.random() < 0.6:
            y = rng.integers(-3, 4, size=A.shape[0]).astype(float)
            c = A.T @ y + rng.integers(0, 4, size=n)
        else:
            c = rng.integers(-5, 6, size=n).astype(float)
    return A, b, c


def main(N=20000, seed=535):
    rng = np.random.default_rng(seed)
    counts = {}
    bad = 0
    max_gap = 0.0
    n_removed = 0
    n_driveout = 0
    for t in range(N):
        A, b, c = random_lp(rng)
        res = solve_standard_form(A, b, c)
        ref_status, ref_fun = highs(A, b, c)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        n_removed += len(res["removed_rows"])
        n_driveout += len(res["driveout"])
        ok = res["status"] == ref_status
        if ok and res["status"] == "optimal":
            gap = abs(res["objective"] - ref_fun) / max(1.0, abs(ref_fun))
            max_gap = max(max_gap, gap)
            ok = gap < 1e-7 and res["checks"]["primal_feasible"] and res["checks"]["dual_feasible"] \
                and res["checks"]["duality_gap"] < 1e-6 * max(1.0, abs(ref_fun))
        if ok and res["status"] == "unbounded":
            ok = res["checks"]["ray_ok"]
        if ok and res["status"] == "infeasible":
            ok = res["checks"].get("farkas_ok", False)
        if ok and res["removed_rows"]:
            ok = all(r["residual_A"] < 1e-7 and abs(r["residual_b"]) < 1e-7 for r in res["removed_rows"])
            ok = ok and (A.shape[0] - len(res["removed_rows"]) == np.linalg.matrix_rank(A))
        if ok and res["status"] in ("optimal", "unbounded") and not res["removed_rows"]:
            ok = np.linalg.matrix_rank(A) == A.shape[0]
        if not ok:
            bad += 1
            if bad <= 5:
                print("MISMATCH", t, res["status"], ref_status, res.get("objective"), ref_fun, res["message"])
                print(repr(A), repr(b), repr(c))
    print("Part 2: random LPs")
    print("  LPs tested:", N)
    print("  status counts:", counts)
    print("  redundant rows removed (total):", n_removed, "| drive-out pivots (total):", n_driveout)
    print("  max relative objective gap vs HiGHS: %.3e" % max_gap)
    print("  mismatches:", bad)
    return bad


if __name__ == "__main__":
    part1()
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000) else 0)
