"""
verify_certificates.py
======================
Independent verification of the solver's answers in EXACT rational arithmetic
(Python fractions), using only the data files and the numbers the solver
reported in outputs/<name>_result.json.  No simplex code is involved, so the
checks do not depend on how the answers were found.

For min c^T x, A x = b, x >= 0 the following certificates are checked.

  optimal     x and y with   A x = b, x >= 0              (primal feasible)
                             c - A^T y >= 0                (dual feasible)
                             c^T x = b^T y                 (equal objectives)
              => x is optimal by weak duality.
  unbounded   x0 and d with  A x0 = b, x0 >= 0, A d = 0, d >= 0, c^T d < 0.
  infeasible  y with         A^T y <= 0 and b^T y > 0      (Farkas' lemma).
  redundancy  lambda with    lambda^T A = 0 and lambda^T b = 0, lambda_k = 1
              for every equality k removed by the solver.

Run  python run_all.py  first.     Usage:  python verify_certificates.py
"""

import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
NAMES = ["ex1_finite_optimal", "ex2_unbounded", "ex3_infeasible", "ex4_dependent_equalities"]


def frac(v):
    return Fraction(v).limit_denominator(10 ** 6)


def fvec(v):
    return [frac(t) for t in v]


def matvec(A, x):
    return [sum(a * t for a, t in zip(row, x)) for row in A]


def tmatvec(A, y):
    return [sum(A[i][j] * y[i] for i in range(len(A))) for j in range(len(A[0]))]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def check(name):
    with open(os.path.join(OUT_DIR, name + "_result.json"), encoding="utf-8") as fh:
        dump = json.load(fh)
    sf, res = dump["standard_form"], dump["result"]
    A = [fvec(row) for row in sf["A"]]
    b, c = fvec(sf["b"]), fvec(sf["c"])
    status = res["status"]
    ok = []

    def test(label, cond):
        ok.append(bool(cond))
        print("    %-58s %s" % (label, "OK" if cond else "FAILED"))

    print("%s : %s" % (name, status))
    if status == "optimal":
        x, y = fvec(res["x"]), fvec(res["dual_y"])
        rc = [cj - t for cj, t in zip(c, tmatvec(A, y))]
        test("A x = b exactly (all %d original rows)" % len(A), matvec(A, x) == b)
        test("x >= 0", min(x) >= 0)
        test("c - A^T y >= 0  (min = %s)" % min(rc), min(rc) >= 0)
        test("c^T x = b^T y  (= %s)" % dot(c, x), dot(c, x) == dot(b, y))
        test("complementary slackness x_j * cbar_j = 0", all(xj * r == 0 for xj, r in zip(x, rc)))
    elif status == "unbounded":
        x0, d = fvec(res["x0"]), fvec(res["d"])
        test("A x0 = b exactly", matvec(A, x0) == b)
        test("x0 >= 0", min(x0) >= 0)
        test("A d = 0 exactly", all(t == 0 for t in matvec(A, d)))
        test("d >= 0", min(d) >= 0)
        test("c^T d < 0  (= %s)" % dot(c, d), dot(c, d) < 0)
    elif status == "infeasible":
        y = fvec(res["farkas_y"])
        ATy = tmatvec(A, y)
        test("A^T y <= 0  (max = %s)" % max(ATy), max(ATy) <= 0)
        test("b^T y > 0  (= %s)" % dot(b, y), dot(b, y) > 0)
        test("b^T y equals the Phase I optimum", dot(b, y) == frac(res["phase1"]["objective"]))
    else:
        test("solver reached a conclusion", False)
    for rr in res["removed_rows"]:
        lam = fvec(rr["multipliers"])
        test("row %d: lambda^T A = 0 and lambda^T b = 0, lambda_%d = 1" % (rr["row"], rr["row"]),
             all(t == 0 for t in tmatvec(A, lam)) and dot(lam, b) == 0 and lam[rr["row"] - 1] == 1)
    return all(ok)


if __name__ == "__main__":
    names = sys.argv[1:] or NAMES
    results = [check(n) for n in names]
    print("\nAll certificates verified exactly." if all(results) else "\nSOME CHECKS FAILED.")
    sys.exit(0 if all(results) else 1)
