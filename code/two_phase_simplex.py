"""
two_phase_simplex.py
====================
Naive two-phase simplex method with Bland's rule for linear programs in
standard form

        minimize    c^T x
        subject to  A x = b,   x >= 0,          (A is m-by-n)

IE 535 Linear Optimization -- Programming Project, Option 1 (Track A).

"Naive" implementation
----------------------
At EVERY iteration the basis matrix B is assembled from the ordered list of
basic columns and its inverse is recomputed from scratch with
numpy.linalg.inv.  Nothing is carried over between iterations except the
ordered list of basic variable indices.

Index conventions
-----------------
* Internally all indices are 0-based.  In every record that is printed or
  saved, variable and row indices are 1-based.
* x_1 .. x_n are the standard-form variables.  The Phase I artificial
  variable attached to row i is variable number n+i (name "a<i>").
* The basis is an ORDERED list: basis[p] is the index of the variable that is
  basic in row position p.  A pivot overwrites exactly one entry of this
  list, so original variable indices are retained after every pivot.

Pivoting rule (Bland)
---------------------
* Entering variable: the eligible nonbasic variable (reduced cost < -tol.opt)
  with the SMALLEST variable index.
* Leaving variable: among all rows tied in the minimum-ratio test, the basic
  variable with the SMALLEST variable index (not the smallest row position).

Outcomes that are distinguished
-------------------------------
  "optimal"            finite optimum found (Phase II)
  "unbounded"          feasible, objective unbounded below (ray returned)
  "infeasible"         Phase I optimum is positive (Farkas vector returned)
  "iteration_limit"    pivot limit reached -- proves nothing about the LP
  "numerical_failure"  singular / ill-conditioned basis etc. -- proves nothing

Only numpy is required.
"""

from dataclasses import dataclass, asdict

import numpy as np

__all__ = ["Tolerances", "solve_standard_form"]


# --------------------------------------------------------------------------
# Tolerances
# --------------------------------------------------------------------------
@dataclass
class Tolerances:
    """All numerical tolerances used by the solver (stated in the report)."""

    feas: float = 1e-8
    """Feasibility.  With scale = max(1, ||b||_inf):
       - Phase I optimum  w* >  feas*scale  => LP declared infeasible;
       - a basic value    x_B(i) < -feas*scale => numerical failure;
       - final checks use |Ax-b|_inf <= feas*scale and x >= -feas*scale."""

    opt: float = 1e-9
    """Reduced costs.  Variable j may enter only if  cbar_j < -opt.
       The basis is declared optimal when every cbar_j >= -opt."""

    pivot: float = 1e-9
    """Pivot eligibility.  Row i takes part in the ratio test only if
       u_i = (B^{-1} A_j)_i > pivot."""

    tie: float = 1e-9
    """Ties in the ratio test.  Row i is tied with the minimum ratio theta* if
       ratio_i <= theta* + tie*max(1, |theta*|)."""

    rank: float = 1e-9
    """Rank decisions.  When an artificial variable is still basic (at zero)
       after Phase I, an entry of its row of B^{-1}A is treated as nonzero
       only if its absolute value exceeds rank; if no entry does, the
       corresponding equality is declared redundant."""

    cond_max: float = 1e12
    """A basis matrix with 2-norm condition number above cond_max (or one
       that numpy cannot invert) is reported as a numerical failure."""

    max_iter: int = 5000
    """Maximum number of pivots allowed in each phase."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
_DISPLAY_ZERO = 1e-12


def _clean(v):
    """Round-off cleanup for saved/printed numbers only (|v| < 1e-12 -> 0)."""
    a = np.array(v, dtype=float)
    a[np.abs(a) < _DISPLAY_ZERO] = 0.0
    return a


def _lst(v):
    return [float(t) for t in _clean(np.atleast_1d(v))]


def _basis_inverse(A, basis, tol):
    """Form B from the ordered basic columns and invert it FROM SCRATCH.

    Returns (ok, Binv, message)."""
    B = A[:, basis]
    if B.shape[0] == 0:                 # no rows left (every equality was redundant)
        return True, np.zeros((0, 0)), ""
    try:
        cond = np.linalg.cond(B)
        if not np.isfinite(cond) or cond > tol.cond_max:
            return False, None, "basis matrix is singular or ill-conditioned (cond = %.3e)" % cond
        Binv = np.linalg.inv(B)
    except np.linalg.LinAlgError as err:  # pragma: no cover - defensive
        return False, None, "numpy could not invert the basis matrix (%s)" % err
    if not np.all(np.isfinite(Binv)):
        return False, None, "non-finite entries in the basis inverse"
    return True, Binv, ""


# --------------------------------------------------------------------------
# Core simplex loop (used unchanged by Phase I and by Phase II)
# --------------------------------------------------------------------------
def _simplex(A, b, c, basis, tol, phase, records, feas_scale):
    """Primal simplex method with Bland's rule, started from a given basis.

    Parameters
    ----------
    A, b, c : data of  min c^T x, Ax = b, x >= 0  (b >= 0 is NOT required here,
              only that the starting basis is primal feasible).
    basis   : ordered list of m basic column indices (0-based); modified copy
              is returned.
    phase   : label stored in the iteration records ("I" or "II").
    records : list to which one dict per iteration is appended.

    Returns
    -------
    status : "optimal" | "unbounded" | "iteration_limit" | "numerical_failure"
    out    : dict with the final basis, x, objective, reduced costs, the
             simplex multipliers y, and (if unbounded) the direction d.
    """
    m, n = A.shape
    basis = list(basis)
    it = 0
    while True:
        # ---- 1. basis matrix and its inverse, recomputed from scratch -----
        ok, Binv, msg = _basis_inverse(A, basis, tol)
        if not ok:
            records.append({"phase": phase, "iter": it, "basis": [j + 1 for j in basis],
                            "termination": "numerical_failure: " + msg})
            return "numerical_failure", {"basis": basis, "message": msg}

        # ---- 2. basic solution, multipliers, reduced costs, objective -----
        x_B = Binv @ b                      # values of the basic variables
        x = np.zeros(n)
        x[basis] = x_B
        c_B = c[basis]
        y = c_B @ Binv                      # y^T = c_B^T B^{-1}
        rc = c - A.T @ y                    # cbar_j = c_j - c_B^T B^{-1} A_j
        rc[basis] = 0.0                     # exact zeros for basic variables
        obj = float(c_B @ x_B)

        rec = {
            "phase": phase,
            "iter": it,
            "basis": [j + 1 for j in basis],          # ordered, 1-based
            "x_B": _lst(x_B),
            "x": _lst(x),
            "objective": float(_clean(obj)),
            "reduced_costs": _lst(rc),
            "entering": None,
            "entering_reduced_cost": None,
            "u": None,
            "leaving": None,
            "leaving_position": None,
            "tied_candidates": None,
            "step_length": None,
            "termination": None,
        }
        out = {"basis": basis, "x": x, "objective": obj, "reduced_costs": rc, "y": y}

        if m and x_B.min() < -feas_scale:
            msg = "basic solution lost primal feasibility (min x_B = %.3e)" % x_B.min()
            rec["termination"] = "numerical_failure: " + msg
            records.append(rec)
            out["message"] = msg
            return "numerical_failure", out

        # ---- 3. optimality test / entering variable (Bland) ---------------
        in_basis = set(basis)
        eligible = [j for j in range(n) if j not in in_basis and rc[j] < -tol.opt]
        if not eligible:
            rec["termination"] = "optimal: all reduced costs >= -%g" % tol.opt
            records.append(rec)
            return "optimal", out
        if it >= tol.max_iter:
            rec["termination"] = "iteration_limit: %d pivots performed" % it
            records.append(rec)
            return "iteration_limit", out

        j = eligible[0]                     # smallest index (list is increasing)
        u = Binv @ A[:, j]                  # u = B^{-1} A_j
        rec["entering"] = j + 1
        rec["entering_reduced_cost"] = float(rc[j])
        rec["u"] = _lst(u)

        # ---- 4. unboundedness test ----------------------------------------
        rows = [i for i in range(m) if u[i] > tol.pivot]
        if not rows:
            d = np.zeros(n)                 # j-th basic direction
            d[j] = 1.0
            d[basis] = -u
            rec["step_length"] = float("inf")
            rec["termination"] = ("unbounded: no component of u = B^{-1}A_j exceeds %g, "
                                  "step length is +infinity" % tol.pivot)
            records.append(rec)
            out["d"] = d
            out["entering"] = j
            return "unbounded", out

        # ---- 5. minimum-ratio test, ties broken by smallest variable index -
        ratio = {i: max(x_B[i], 0.0) / u[i] for i in rows}
        theta = min(ratio.values())
        tied = [i for i in rows if ratio[i] <= theta + tol.tie * max(1.0, abs(theta))]
        ell = min(tied, key=lambda i: basis[i])       # Bland: smallest VARIABLE index
        rec["leaving"] = basis[ell] + 1
        rec["leaving_position"] = ell + 1
        rec["tied_candidates"] = sorted(basis[i] + 1 for i in tied)
        rec["step_length"] = float(_clean(theta))
        records.append(rec)

        # ---- 6. change of basis: overwrite position ell, keep the order ----
        basis[ell] = j
        it += 1


# --------------------------------------------------------------------------
# Two-phase driver
# --------------------------------------------------------------------------
def solve_standard_form(A, b, c, tol=None):
    """Solve  min c^T x  s.t.  A x = b, x >= 0  by the two-phase simplex method.

    Returns a JSON-serialisable dict; the most important keys are

      status            "optimal" | "unbounded" | "infeasible" |
                        "iteration_limit" | "numerical_failure"
      x, objective      optimal solution / value            (status optimal)
      basis             final ordered basis, 1-based
      reduced_costs     final reduced costs
      dual_y            multipliers for the ORIGINAL rows   (status optimal)
      x0, d             feasible point and improving ray    (status unbounded)
      farkas_y          infeasibility certificate           (status infeasible)
      row_sign          +1/-1 per row: Phase I row normalisation
      removed_rows      redundant equalities removed after Phase I
      records           one dict per Phase I / drive-out / Phase II iteration
      checks            numerical verification of the returned certificate
    """
    tol = tol or Tolerances()
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).ravel()
    c = np.array(c, dtype=float).ravel()
    m, n = A.shape
    if b.size != m or c.size != n:
        raise ValueError("dimension mismatch between A, b and c")
    feas_scale = tol.feas * max(1.0, float(np.abs(b).max()) if m else 1.0)

    res = {
        "status": None, "message": "",
        "m": m, "n": n,
        "tolerances": asdict(tol), "feasibility_threshold": feas_scale,
        "row_sign": None,
        "phase1": None, "driveout": [], "removed_rows": [], "kept_rows": None,
        "phase2": None,
        "x": None, "objective": None, "basis": None, "reduced_costs": None, "dual_y": None,
        "x0": None, "d": None, "farkas_y": None,
        "records": [], "checks": {},
    }
    records = res["records"]

    # ======================================================================
    # Phase I
    # ======================================================================
    # (a) Row normalisation: multiply every row with b_i < 0 by -1 so b >= 0.
    sign = np.where(b < 0, -1.0, 1.0)
    An = A * sign[:, None]
    bn = b * sign
    res["row_sign"] = [int(s) for s in sign]

    # (b) One artificial variable per row:  An x + I a = bn,  x, a >= 0.
    #     Auxiliary problem: minimise the sum of the artificial variables.
    #     Starting basis = all artificials, B = I, x_B = bn >= 0.
    A1 = np.hstack([An, np.eye(m)])
    c1 = np.concatenate([np.zeros(n), np.ones(m)])
    basis = list(range(n, n + m))

    status1, out1 = _simplex(A1, bn, c1, basis, tol, "I", records, feas_scale)
    n_it1 = sum(1 for r in records if r["phase"] == "I" and r.get("entering") is not None)
    if status1 != "optimal":
        # The auxiliary LP is feasible and bounded below by 0, so anything
        # other than "optimal" is a failure of the computation, NOT evidence
        # of infeasibility.
        res["status"] = status1 if status1 != "unbounded" else "numerical_failure"
        res["message"] = "Phase I did not reach optimality (%s): %s" % (
            status1, out1.get("message", records[-1].get("termination", "")))
        res["phase1"] = {"status": status1, "pivots": n_it1}
        return res

    basis = out1["basis"]
    x1 = out1["x"]
    w = out1["objective"]
    res["phase1"] = {
        "status": "optimal", "pivots": n_it1,
        "objective": float(_clean(w)),
        "basis": [j + 1 for j in basis],
        "x": _lst(x1[:n]),
        "artificials": _lst(x1[n:]),
        "reduced_costs": _lst(out1["reduced_costs"]),
    }

    # (c) Infeasibility test.
    if w > feas_scale:
        y_orig = sign * out1["y"]           # multipliers for the ORIGINAL rows
        res["status"] = "infeasible"
        res["message"] = ("Phase I optimum w* = %.10g exceeds the feasibility threshold %.3g: "
                          "the LP has no feasible solution." % (w, feas_scale))
        res["farkas_y"] = _lst(y_orig)
        res["basis"] = [j + 1 for j in basis]
        ATy = A.T @ y_orig
        res["checks"] = {
            "phase1_objective": float(w),
            "sum_of_artificials": float(x1[n:].sum()),
            "max_(A^T y)_j": float(ATy.max()),          # must be <= 0
            "b^T y": float(b @ y_orig),                 # must be  > 0 (= w*)
            "farkas_ok": bool(ATy.max() <= tol.opt and b @ y_orig > feas_scale),
        }
        return res

    # ======================================================================
    # Transition: remove the artificial variables
    # ======================================================================
    # Artificial variables that are still basic have value 0 (since w* = 0).
    # For such a variable, basic in row position p and created for row k:
    #   g^T = p-th row of B^{-1}.
    #   * If some original nonbasic column j has (g^T A_j) != 0, pivot x_j in
    #     and the artificial out.  The step length is 0, so x does not change.
    #   * Otherwise g^T [A | b] = [0 | 0] with g_k = 1: row k of the system is
    #     a linear combination of the other rows, right-hand side included.
    #     The row is redundant and is removed together with its artificial.
    #   A right-hand side combination g^T b that is NOT zero would mean the
    #   equalities are inconsistent; that case is reported as infeasible and
    #   the row is never deleted silently.
    rows = list(range(m))                   # original row indices still kept
    k_drive = 0
    while True:
        art = [(var, p) for p, var in enumerate(basis) if var >= n]
        if not art:
            break
        var, p = min(art)                   # smallest artificial index first
        k = var - n                         # row for which it was created
        Acur = An[rows, :]
        bcur = bn[rows]
        # basis matrix of the current augmented system [Acur | I]
        Aaug = np.hstack([Acur, np.eye(len(rows))])
        cols = [j if j < n else n + rows.index(j - n) for j in basis]
        ok, Binv, msg = _basis_inverse(Aaug, cols, tol)
        if not ok:
            res["status"] = "numerical_failure"
            res["message"] = "while removing artificial variables: " + msg
            return res
        g = Binv[p, :]
        row_p = g @ Acur                    # p-th row of B^{-1} A (original columns)
        x_B = Binv @ bcur
        in_basis = set(basis)
        cand = [j for j in range(n) if j not in in_basis and abs(row_p[j]) > tol.rank]
        k_drive += 1
        if cand:
            j = cand[0]                     # smallest index, consistent with Bland
            x_full = np.zeros(n + m)
            x_full[basis] = x_B
            records.append({
                "phase": "I->II", "iter": k_drive, "action": "drive_out",
                "basis": [t + 1 for t in basis], "x_B": _lst(x_B), "x": _lst(x_full),
                "objective": 0.0, "reduced_costs": None,
                "entering": j + 1, "entering_reduced_cost": None,
                "u": _lst(Binv @ Acur[:, j]), "pivot_element": float(row_p[j]),
                "leaving": var + 1, "leaving_position": p + 1,
                "tied_candidates": None, "step_length": 0.0, "termination": None,
            })
            res["driveout"].append({"artificial": var + 1, "row": k + 1, "entering": j + 1,
                                    "pivot_element": float(row_p[j])})
            basis[p] = j
        else:
            # express the dependency in terms of the ORIGINAL (un-normalised) rows
            lam = np.zeros(m)
            lam[rows] = g * sign[rows]
            lam = lam / lam[k]              # scale so that the coefficient of row k is 1
            resid_A = float(np.abs(lam @ A).max()) if n else 0.0
            resid_b = float(lam @ b)
            if abs(resid_b) > feas_scale:   # defensive: inconsistent equalities
                res["status"] = "infeasible"
                res["message"] = ("row %d is a combination of other rows on the left-hand side "
                                  "but not on the right-hand side (residual %.3e): the "
                                  "equalities are inconsistent." % (k + 1, resid_b))
                return res
            x_full = np.zeros(n + m)
            x_full[basis] = x_B
            records.append({
                "phase": "I->II", "iter": k_drive, "action": "remove_row",
                "basis": [t + 1 for t in basis], "x_B": _lst(x_B), "x": _lst(x_full),
                "objective": 0.0, "reduced_costs": None,
                "entering": None, "entering_reduced_cost": None, "u": None,
                "leaving": var + 1, "leaving_position": p + 1,
                "tied_candidates": None, "step_length": 0.0,
                "removed_row": k + 1, "termination": None,
            })
            res["removed_rows"].append({
                "row": k + 1, "artificial": var + 1,
                "multipliers": _lst(lam),            # sum_i lam_i * (row i of [A|b]) = 0
                "residual_A": resid_A, "residual_b": resid_b,
            })
            rows.remove(k)
            del basis[p]
    res["kept_rows"] = [r + 1 for r in rows]

    # ======================================================================
    # Phase II  (reduced system: kept rows only, artificial columns dropped)
    # ======================================================================
    A2 = An[rows, :]
    b2 = bn[rows]
    status2, out2 = _simplex(A2, b2, c, basis, tol, "II", records, feas_scale)
    n_it2 = sum(1 for r in records if r["phase"] == "II" and r.get("entering") is not None
                and r.get("leaving") is not None)
    res["phase2"] = {"status": status2, "pivots": n_it2}
    res["status"] = status2
    res["basis"] = [j + 1 for j in out2["basis"]]

    if status2 in ("iteration_limit", "numerical_failure"):
        res["message"] = "Phase II stopped without a conclusion: " + str(
            out2.get("message", records[-1].get("termination", "")))
        return res

    x = out2["x"]
    if status2 == "optimal":
        y = np.zeros(m)
        y[rows] = out2["y"] * sign[rows]    # multipliers for the ORIGINAL rows
        rc_full = c - A.T @ y               # reduced costs from the original data
        res["x"] = _lst(x)
        res["objective"] = float(_clean(out2["objective"]))
        res["reduced_costs"] = _lst(out2["reduced_costs"])
        res["dual_y"] = _lst(y)
        res["message"] = "Optimal basic feasible solution found."
        r_p = float(np.abs(A @ x - b).max()) if m else 0.0
        res["checks"] = {
            "primal_residual_inf": r_p,                       # |Ax - b|_inf, ALL original rows
            "min_x": float(x.min()),
            "min_reduced_cost": float(rc_full.min()),
            "primal_objective": float(c @ x),
            "dual_objective": float(b @ y),
            "duality_gap": float(abs(c @ x - b @ y)),
            "primal_feasible": bool(r_p <= feas_scale and x.min() >= -feas_scale),
            # the reduced costs are recomputed here from the original data, so the
            # test allows 10x the pivoting tolerance for round-off
            "reduced_cost_threshold": -10 * tol.opt,
            "dual_feasible": bool(rc_full.min() >= -10 * tol.opt),
        }
    else:  # unbounded
        d = out2["d"]
        res["x0"] = _lst(x)
        res["d"] = _lst(d)
        res["objective"] = float("-inf")
        res["message"] = ("Feasible but unbounded below: x0 + t*d is feasible for all t >= 0 "
                          "and c^T d < 0.")
        res["checks"] = {
            "primal_residual_inf_x0": float(np.abs(A @ x - b).max()),   # A x0 = b
            "min_x0": float(x.min()),                                   # x0 >= 0
            "Ad_inf": float(np.abs(A @ d).max()),                       # A d = 0
            "min_d": float(d.min()),                                    # d >= 0
            "c^T d": float(c @ d),                                      # c^T d < 0
            "c^T x0": float(c @ x),
            "ray_ok": bool(np.abs(A @ x - b).max() <= feas_scale and x.min() >= -feas_scale
                           and np.abs(A @ d).max() <= feas_scale and d.min() >= -tol.pivot
                           and c @ d < -tol.opt),
        }
    return res
