"""
run_all.py
==========
Driver for IE 535 Programming Project, Option 1 (naive two-phase simplex).

Runs the four required examples

    data/ex1_finite_optimal.json        finite optimal solution
    data/ex2_unbounded.json             unbounded objective
    data/ex3_infeasible.json            infeasible LP
    data/ex4_dependent_equalities.json  dependent equality constraints

with the single reusable solver in two_phase_simplex.py, prints the complete
iteration log, and writes for every example

    outputs/<name>_log.txt          the same log as printed
    outputs/<name>_iterations.csv   one line per iteration
    outputs/<name>_result.json      everything, machine readable

plus outputs/summary.txt.

Usage:   python run_all.py            (full log on screen)
         python run_all.py --quiet    (summary on screen, logs in ./outputs)
"""

import csv
import json
import os
import sys

import numpy as np

from lp_io import load_model, to_standard_form
from two_phase_simplex import Tolerances, solve_standard_form

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs")

EXAMPLES = [
    "ex1_finite_optimal.json",
    "ex2_unbounded.json",
    "ex3_infeasible.json",
    "ex4_dependent_equalities.json",
]


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def fnum(v, digits=6):
    """Compact number: integers without decimals, otherwise `digits` significant digits."""
    if v is None:
        return "-"
    if isinstance(v, float) and np.isinf(v):
        return "+inf" if v > 0 else "-inf"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return "%.*g" % (digits, v)


def fvec(v, digits=6):
    return "[" + ", ".join(fnum(t, digits) for t in v) + "]"


def flin(coefs, names):
    """Linear expression such as '2 x1 + x2 - 4 x3' (zero terms are skipped)."""
    parts = []
    for cf, nm in zip(coefs, names):
        if abs(cf) < 1e-12:
            continue
        sgn = "-" if cf < 0 else "+"
        mag = "" if abs(abs(cf) - 1) < 1e-12 else fnum(abs(cf)) + " "
        parts.append((sgn, mag + nm))
    if not parts:
        return "0"
    s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sgn, term in parts[1:]:
        s += " %s %s" % (sgn, term)
    return s


def vname(idx, names):
    """'x3(3)': name and 1-based index of a variable."""
    return "%s(%d)" % (names[idx - 1], idx)


# --------------------------------------------------------------------------
# text report for one example
# --------------------------------------------------------------------------
def build_log(model, sf, res):
    L = []
    out = L.append
    m, n, n0 = sf["m"], sf["n"], sf["n_original"]
    A, b, c = sf["A"], sf["b"], sf["c"]
    names = sf["var_names"]
    art_names = ["a%d" % (i + 1) for i in range(m)]
    all_names = names + art_names
    rown = sf["row_names"]
    tol = res["tolerances"]

    out("=" * 100)
    out(model["title"])
    out("=" * 100)
    out(model.get("story", ""))
    out("Expected outcome: " + model.get("expected_outcome", ""))
    out("")
    out("ORIGINAL MODEL")
    for v in model["variables"]:
        out("  %-3s = %s" % (v["name"], v["desc"]))
    out("  %s  %s" % ("maximise" if model["sense"] == "max" else "minimise",
                      flin(model["objective"], names[:n0])))
    for i, con in enumerate(model["constraints"]):
        out("  (%d) %-15s %s %s %s" % (i + 1, con["name"], flin(con["coef"], names[:n0]),
                                       con["type"], fnum(con["rhs"])))
    out("  all variables >= 0")
    out("")
    out("STANDARD FORM   min c^T x,  A x = b,  x >= 0     (m = %d rows, n = %d columns)" % (m, n))
    out("  correspondence between standard-form and original variables:")
    for j in range(n):
        if sf["var_kinds"][j] == "original":
            what = "original variable %s" % names[j]
        else:
            what = "%s variable of constraint (%d) %s" % (sf["var_kinds"][j], sf["var_origin_row"][j],
                                                         rown[sf["var_origin_row"][j] - 1])
        out("    index %2d : %-3s  %s" % (j + 1, names[j], what))
    if sf["objective_factor"] < 0:
        out("  objective: maximise p^T x  ->  minimise c^T x with c = -p ;  original value = -(c^T x)")
    out("  c = " + fvec(c))
    for i in range(m):
        out("  row %d  %-15s %s = %s" % (i + 1, rown[i], flin(A[i], names), fnum(b[i])))
    out("  rank(A) = %d" % np.linalg.matrix_rank(A))
    out("")
    out("TOLERANCES  feasibility %(feas)g (scaled by max(1,|b|_inf)), reduced cost %(opt)g, "
        "pivot %(pivot)g, ratio ties %(tie)g, rank %(rank)g, max pivots per phase %(max_iter)d" % tol)
    out("")
    out("PHASE I CONSTRUCTION")
    flipped = [i + 1 for i, s in enumerate(res["row_sign"]) if s < 0]
    out("  rows multiplied by -1 because b_i < 0: " + (str(flipped) if flipped else "none"))
    out("  artificial variables: a_i = variable n+i = %d..%d, one per row; "
        "auxiliary objective = a1 + ... + a%d" % (n + 1, n + m, m))
    out("  starting basis: " + "  ".join(vname(n + i + 1, all_names) for i in range(m)))
    out("")

    # ---------------- iterations ----------------
    for r in res["records"]:
        ph = r["phase"]
        cur = all_names if ph in ("I", "I->II") else names
        if ph == "I->II":
            out("[Phase I -> II, step %d]  %s" % (r["iter"], {
                "drive_out": "artificial variable still basic at level 0: pivot it out",
                "remove_row": "artificial variable still basic at level 0: its row is redundant"}[r["action"]]))
        else:
            out("[Phase %s, iteration %d]" % (ph, r["iter"]))
        out("  basis (ordered)   : " + "  ".join(vname(j, cur) for j in r["basis"]))
        if "x_B" not in r:                      # numerical failure before a solution existed
            out("  TERMINATION       : " + str(r["termination"]))
            out("")
            continue
        out("  basic values x_B  : " + fvec(r["x_B"]))
        nx = len(r["x"])
        if nx > n:
            out("  primal vector     : x = " + fvec(r["x"][:n]) + "   a = " + fvec(r["x"][n:]))
        else:
            out("  primal vector     : x = " + fvec(r["x"]))
        out("  objective         : " + fnum(r["objective"], 10)
            + ("   (sum of artificial variables)" if ph != "II" else "   (c^T x)"))
        if r.get("reduced_costs") is not None:
            rc = r["reduced_costs"]
            if len(rc) > n:
                out("  reduced costs     : x: " + fvec(rc[:n]) + "   a: " + fvec(rc[n:]))
            else:
                out("  reduced costs     : " + fvec(rc))
        if r.get("action") == "remove_row":
            out("  row %d of B^-1 A is zero on every original column -> equality %d (%s) is redundant; "
                "it is removed together with %s"
                % (r["leaving_position"], r["removed_row"], rown[r["removed_row"] - 1],
                   vname(r["leaving"], cur)))
        elif r.get("entering") is not None:
            if r.get("entering_reduced_cost") is not None:
                out("  entering variable : %s   reduced cost %s   (smallest index with reduced cost < -%g)"
                    % (vname(r["entering"], cur), fnum(r["entering_reduced_cost"]), tol["opt"]))
            else:
                out("  entering variable : %s   pivot element %s   (smallest index with a nonzero entry)"
                    % (vname(r["entering"], cur), fnum(r["pivot_element"])))
            out("  u = B^-1 A_j      : " + fvec(r["u"]))
            if r.get("leaving") is not None:
                if r.get("tied_candidates") and len(r["tied_candidates"]) > 1:
                    out("  ratio-test tie    : " + "  ".join(vname(j, cur) for j in r["tied_candidates"])
                        + "   -> Bland: smallest variable index leaves")
                out("  leaving variable  : %s   (row position %d)" % (vname(r["leaving"], cur),
                                                                     r["leaving_position"]))
            out("  step length theta : " + fnum(r["step_length"]))
        if r.get("termination"):
            out("  TERMINATION       : " + r["termination"])
        out("")

    # ---------------- conclusion ----------------
    out("-" * 100)
    out("RESULT: %s" % res["status"].upper())
    out(res["message"])
    ch = res["checks"]
    if res["phase1"] and res["phase1"].get("status") == "optimal":
        out("Phase I : %d pivot(s), optimal value w* = %s, artificial values = %s"
            % (res["phase1"]["pivots"], fnum(res["phase1"]["objective"], 10), fvec(res["phase1"]["artificials"])))
    if res["driveout"]:
        for d in res["driveout"]:
            out("Drive-out pivot: artificial %s left, %s entered (pivot element %s, step length 0)"
                % (vname(d["artificial"], all_names), vname(d["entering"], all_names), fnum(d["pivot_element"])))
    for rr in res["removed_rows"]:
        lam = rr["multipliers"]
        out("Redundant equality removed: row %d (%s)" % (rr["row"], rown[rr["row"] - 1]))
        out("  dependence among the rows of [A | b]:  " + flin(lam, ["row%d" % (i + 1) for i in range(m)]) + " = 0")
        out("  check on the left-hand side :  max_j |sum_i lambda_i A_ij| = %.3e" % rr["residual_A"])
        out("  check on the right-hand side:  sum_i lambda_i b_i = " + " ".join(
            "%s(%s)" % (("+" if l > 0 else "-"), fnum(abs(l) * b[i]) if abs(abs(l) - 1) < 1e-12
                        else "%s*%s" % (fnum(abs(l)), fnum(b[i])))
            for i, l in enumerate(lam) if abs(l) > 1e-12) + " = %.3e" % rr["residual_b"])
    if res["removed_rows"]:
        kept = [k - 1 for k in res["kept_rows"]]
        out("Reduced system used in Phase II (%d rows, rank %d; rows already multiplied by their Phase I sign):"
            % (len(kept), np.linalg.matrix_rank(A[kept])))
        for i in kept:
            s = res["row_sign"][i]
            out("  row %d  %-15s %s = %s" % (i + 1, rown[i], flin(s * A[i], names), fnum(s * b[i])))

    if res["status"] == "optimal":
        x = res["x"]
        out("Phase II: %d pivot(s)" % res["phase2"]["pivots"])
        out("Optimal solution (original variables): " + ", ".join(
            "%s = %s" % (names[j], fnum(x[j])) for j in range(n0)))
        if n > n0:
            out("Slack / surplus variables            : " + ", ".join(
                "%s = %s" % (names[j], fnum(x[j])) for j in range(n0, n)))
        out("Standard-form objective c^T x = %s ;  original objective (%s) = %s"
            % (fnum(res["objective"], 10), model["sense"], fnum(sf["objective_factor"] * res["objective"], 10)))
        out("Final basis (ordered): " + "  ".join(vname(j, names) for j in res["basis"]))
        out("Final reduced costs  : " + fvec(res["reduced_costs"]))
        out("Dual vector y (one entry per original row; 0 for removed rows): " + fvec(res["dual_y"]))
        out("CHECKS")
        out("  primal feasibility  |Ax - b|_inf = %.3e  (threshold %.3e)   min_j x_j = %s   -> %s"
            % (ch["primal_residual_inf"], res["feasibility_threshold"], fnum(ch["min_x"]),
               "OK" if ch["primal_feasible"] else "FAILED"))
        out("  reduced costs       min_j (c_j - y^T A_j) = %s  (must be >= %g)   -> %s"
            % (fnum(ch["min_reduced_cost"]), ch["reduced_cost_threshold"], "OK" if ch["dual_feasible"] else "FAILED"))
        out("  strong duality      c^T x = %s,  b^T y = %s,  gap = %.3e"
            % (fnum(ch["primal_objective"], 10), fnum(ch["dual_objective"], 10), ch["duality_gap"]))
    elif res["status"] == "unbounded":
        x0, d = np.array(res["x0"]), np.array(res["d"])
        dn = ["d%d" % (j + 1) for j in range(n)]
        out("Phase II: %d pivot(s) before unboundedness was detected" % res["phase2"]["pivots"])
        out("Feasible point  x0 = " + fvec(x0))
        out("Ray direction   d  = " + fvec(d))
        out("  nonzero components: x0: " + ", ".join("%s = %s" % (names[j], fnum(x0[j])) for j in range(n) if x0[j])
            + " ;  d: " + ", ".join("%s = %s" % (dn[j], fnum(d[j])) for j in range(n) if d[j]))
        out("Recession cone of P = {x : A x = b, x >= 0}:   rec(P) = {d : A d = 0, d >= 0}, with the actual data:")
        for i in range(m):
            out("  row %d  %-15s %s = 0" % (i + 1, rown[i], flin(A[i], dn)))
        out("  d_j >= 0 for j = 1..%d" % n)
        out("CHECKS (row by row)")
        out("  A x0 - b = " + fvec(A @ x0 - b) + "   -> |.|_inf = %.3e" % ch["primal_residual_inf_x0"])
        out("  min_j x0_j = %s  (x0 >= 0)" % fnum(ch["min_x0"]))
        out("  A d      = " + fvec(A @ d) + "   -> |.|_inf = %.3e" % ch["Ad_inf"])
        out("  min_j d_j  = %s  (d >= 0)" % fnum(ch["min_d"]))
        out("  c^T d = %s < 0 ;  c^T x0 = %s ;  c^T (x0 + t d) = %s %s t  -> -infinity as t -> +infinity"
            % (fnum(ch["c^T d"]), fnum(ch["c^T x0"], 10), fnum(ch["c^T x0"], 10),
               ("- " + fnum(-ch["c^T d"])) if ch["c^T d"] < 0 else ("+ " + fnum(ch["c^T d"]))))
        out("  certificate valid: %s" % ch["ray_ok"])
    elif res["status"] == "infeasible" and res["farkas_y"] is not None:
        y = np.array(res["farkas_y"])
        out("Phase I optimal objective value w* = %s  >  threshold %.3e"
            % (fnum(ch["phase1_objective"], 10), res["feasibility_threshold"]))
        out("Artificial variables at the Phase I optimum: " + ", ".join(
            "%s = %s" % (art_names[i], fnum(v)) for i, v in enumerate(res["phase1"]["artificials"])))
        out("Phase I optimal x (standard-form variables): " + fvec(res["phase1"]["x"]))
        out("Infeasibility certificate (Farkas): y = " + fvec(y) + "  (one multiplier per original row)")
        out("  y^T A = " + fvec(A.T @ y) + "   -> max_j = %s  (must be <= 0)" % fnum(ch["max_(A^T y)_j"]))
        out("  y^T b = %s  (must be > 0; equals w*)" % fnum(ch["b^T y"], 10))
        out("  Any x >= 0 with A x = b would give  0 >= (y^T A) x = y^T b > 0, a contradiction.")
        out("  certificate valid: %s" % ch["farkas_ok"])
    out("")
    return "\n".join(L)


def write_csv(path, sf, res):
    names = sf["var_names"] + ["a%d" % (i + 1) for i in range(sf["m"])]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "iteration", "basis_indices", "basis_names", "x_B", "primal_vector",
                    "objective", "reduced_costs", "entering_index", "entering_name", "leaving_index",
                    "leaving_name", "leaving_row_position", "step_length", "note"])
        for r in res["records"]:
            def nm(i):
                return names[i - 1] if i else ""
            w.writerow([
                r["phase"], r["iter"],
                " ".join(str(j) for j in r["basis"]), " ".join(nm(j) for j in r["basis"]),
                " ".join(fnum(v, 10) for v in r.get("x_B", [])),
                " ".join(fnum(v, 10) for v in r.get("x", [])),
                fnum(r.get("objective"), 12) if r.get("objective") is not None else "",
                " ".join(fnum(v, 10) for v in (r.get("reduced_costs") or [])),
                r.get("entering") or "", nm(r.get("entering")),
                r.get("leaving") or "", nm(r.get("leaving")),
                r.get("leaving_position") or "",
                fnum(r["step_length"], 10) if r.get("step_length") is not None else "",
                r.get("termination") or r.get("action") or "",
            ])


def run_example(filename, tol=None, quiet=False):
    model = load_model(os.path.join(DATA_DIR, filename))
    sf = to_standard_form(model)
    res = solve_standard_form(sf["A"], sf["b"], sf["c"], tol)
    log = build_log(model, sf, res)
    name = model["name"]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name + "_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(log)
    write_csv(os.path.join(OUT_DIR, name + "_iterations.csv"), sf, res)
    dump = {
        "model": model,
        "standard_form": {"A": sf["A"].tolist(), "b": sf["b"].tolist(), "c": sf["c"].tolist(),
                          "var_names": sf["var_names"], "var_kinds": sf["var_kinds"],
                          "var_origin_row": sf["var_origin_row"], "row_names": sf["row_names"],
                          "objective_factor": sf["objective_factor"], "n_original": sf["n_original"]},
        "result": res,
    }
    with open(os.path.join(OUT_DIR, name + "_result.json"), "w", encoding="utf-8") as fh:
        json.dump(dump, fh, indent=1)
    if not quiet:
        print(log)
    return model, sf, res


def main(argv):
    quiet = "--quiet" in argv
    tol = Tolerances()
    lines = ["%-28s %-11s %-8s %-9s %-8s %s" % ("example", "status", "PhaseI", "PhaseII", "removed", "objective (original sense)")]
    for fn in EXAMPLES:
        model, sf, res = run_example(fn, tol, quiet)
        if res["status"] == "optimal":
            obj = fnum(sf["objective_factor"] * res["objective"], 10)
        elif res["status"] == "unbounded":
            obj = "+inf" if model["sense"] == "max" else "-inf"
        elif res["status"] == "infeasible":
            obj = "none (Phase I optimum w* = %s)" % fnum(res["phase1"]["objective"], 10)
        else:
            obj = "no conclusion"
        p1 = res["phase1"]["pivots"] if res["phase1"] else "-"
        p2 = res["phase2"]["pivots"] if res["phase2"] else "-"
        lines.append("%-28s %-11s %-8s %-9s %-8s %s" % (model["name"], res["status"], p1, p2,
                                                       [r["row"] for r in res["removed_rows"]] or "-", obj))
    summary = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
    print("SUMMARY  (columns PhaseI / PhaseII = number of pivots)")
    print(summary)
    print("\nLogs written to", OUT_DIR)


if __name__ == "__main__":
    main(sys.argv[1:])
