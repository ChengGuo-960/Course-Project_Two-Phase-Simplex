"""
extra_tests.py
==============
Supplementary tests for the two-phase simplex solver.  They are NOT among the
four required examples; they exercise branches of the code that the required
examples do not reach.

  Test A  transshipment network (data/extra_transshipment.json)
          Phase I ends with TWO zero-valued artificial variables in the basis:
          one is pivoted out (pivot element -1), the other reveals a redundant
          row, which is removed.
  Test B  inconsistent dependent equalities
          Example 4 with the right-hand side of "total_output" changed from
          120 to 125.  The rows are still linearly dependent but the
          right-hand sides are not: the solver must answer "infeasible"
          instead of silently deleting the row.
  Test C  Beale's cycling example (degeneracy)
          With the largest-coefficient entering rule the simplex method
          returns to its starting basis after 6 pivots (it cycles); with
          Bland's rule, as implemented in the solver, it terminates.

Usage:   python extra_tests.py
"""

import copy
import os

import numpy as np

from lp_io import load_model, to_standard_form
from run_all import DATA_DIR, OUT_DIR, build_log, fnum, fvec, run_example
from two_phase_simplex import Tolerances, _simplex, solve_standard_form


def test_a():
    print("#" * 100)
    print("TEST A  drive-out pivot + redundant row (transshipment network)")
    print("#" * 100)
    model, sf, res = run_example("extra_transshipment.json", quiet=False)
    assert res["status"] == "optimal"
    assert len(res["driveout"]) == 1 and len(res["removed_rows"]) == 1
    assert abs(res["objective"] - 840.0) < 1e-9
    return res


def test_b():
    print("#" * 100)
    print("TEST B  inconsistent dependent equalities (Example 4 with total_output = 125)")
    print("#" * 100)
    model = copy.deepcopy(load_model(os.path.join(DATA_DIR, "ex4_dependent_equalities.json")))
    model["name"] = "extra_inconsistent_equalities"
    model["title"] = "Supplementary test - Example 4 with total_output = 125 (inconsistent equalities)"
    model["story"] = ("Same rows as Example 4, so row1 + row2 - row3 - row4 - row5 + row6 = 0 still holds on the "
                      "left-hand side, but the right-hand sides now give 0 + 0 - 40 - 50 - 30 + 125 = 5, not 0.")
    model["expected_outcome"] = "infeasible (the dependent row must NOT be deleted)"
    for con in model["constraints"]:
        if con["name"] == "total_output":
            con["rhs"] = 125
    sf = to_standard_form(model)
    res = solve_standard_form(sf["A"], sf["b"], sf["c"])
    log = build_log(model, sf, res)
    with open(os.path.join(OUT_DIR, model["name"] + "_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(log)
    print(log[log.index("-" * 100):])           # conclusion only; full log is in ./outputs
    assert res["status"] == "infeasible" and not res["removed_rows"]
    return res


def beale():
    """Beale's example in standard form (x1, x2, x3 are the slack variables)."""
    A = np.array([[1, 0, 0, 0.25, -8.0, -1.0, 9.0],
                  [0, 1, 0, 0.50, -12.0, -0.5, 3.0],
                  [0, 0, 1, 0.00, 0.0, 1.0, 0.0]])
    b = np.array([0.0, 0.0, 1.0])
    c = np.array([0, 0, 0, -0.75, 20.0, -0.5, 6.0])
    return A, b, c


def simplex_largest_coefficient(A, b, c, basis, max_pivots=30):
    """Textbook rule that can cycle: entering = most negative reduced cost,
    leaving = smallest variable index among the ties.  Used only to show that
    Beale's example really is a cycling example."""
    basis = list(basis)
    history = [tuple(basis)]
    for k in range(max_pivots):
        Binv = np.linalg.inv(A[:, basis])
        x_B = Binv @ b
        rc = c - A.T @ (c[basis] @ Binv)
        rc[basis] = 0.0
        if rc.min() >= -1e-9:
            return "optimal", k, history
        j = int(np.argmin(rc))
        u = Binv @ A[:, j]
        rows = [i for i in range(len(basis)) if u[i] > 1e-9]
        if not rows:
            return "unbounded", k, history
        theta = min(x_B[i] / u[i] for i in rows)
        tied = [i for i in rows if x_B[i] / u[i] <= theta + 1e-9]
        ell = min(tied, key=lambda i: basis[i])
        basis[ell] = j
        history.append(tuple(basis))
        if tuple(basis) == history[0]:
            return "cycle", k + 1, history
    return "pivot_limit", max_pivots, history


def test_c():
    print("#" * 100)
    print("TEST C  degeneracy and cycling (Beale's example)")
    print("#" * 100)
    A, b, c = beale()
    start = [0, 1, 2]                                    # slack basis x1, x2, x3

    status, k, hist = simplex_largest_coefficient(A, b, c, start)
    print("largest-coefficient rule from basis (x1,x2,x3): %s after %d pivots" % (status, k))
    print("  sequence of bases: " + " -> ".join("(" + ",".join("x%d" % (j + 1) for j in h) + ")" for h in hist))
    assert status == "cycle"

    tol = Tolerances()
    recs = []
    status, out = _simplex(A, b, c, start, tol, "II", recs, tol.feas)
    pivots = [r for r in recs if r["leaving"] is not None]
    print("Bland's rule (solver core) from the same basis: %s after %d pivots, objective %s"
          % (status, len(pivots), fnum(out["objective"])))
    for r in recs:
        print("  iter %d  basis %s  objective %-8s enter %-3s leave %-3s theta %s"
              % (r["iter"], "(" + ",".join("x%d" % j for j in r["basis"]) + ")", fnum(r["objective"]),
                 ("x%d" % r["entering"]) if r["entering"] else "-",
                 ("x%d" % r["leaving"]) if r["leaving"] else "-", fnum(r["step_length"])))
    assert status == "optimal" and abs(out["objective"] + 1.25) < 1e-12

    res = solve_standard_form(A, b, c)
    print("Full two-phase solver: %s, objective %s, x = %s, Phase I pivots %d, Phase II pivots %d"
          % (res["status"], fnum(res["objective"]), fvec(res["x"]), res["phase1"]["pivots"], res["phase2"]["pivots"]))
    assert res["status"] == "optimal" and abs(res["objective"] + 1.25) < 1e-12
    return res


if __name__ == "__main__":
    test_a()
    test_b()
    test_c()
    print("\nAll supplementary tests passed.")
