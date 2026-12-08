"""
gurobi_verify.py
================
Commercial-solver verification for IE 535 Programming Project, Option 1.

Every LP of the project is given to Gurobi in its ORIGINAL form (original
variables, original <= / >= / = constraints, original max/min sense), not in
the standard form used by two_phase_simplex.py.  In particular Example 4 is
sent with its redundant equality still in the model.  This script does not
import the simplex code: it reads the same data files and, for the comparison
only, the result files written by run_all.py and extra_tests.py.

  required examples   data/ex1_finite_optimal.json, ex2_unbounded.json,
                      ex3_infeasible.json, ex4_dependent_equalities.json
  supplementary LPs   data/extra_transshipment.json          (test A)
                      Example 4 with total_output = 125      (test B)
                      Beale's cycling example                (test C)

For every LP the script reports Gurobi's status and, depending on the status,
the optimal solution with its dual values, the unbounded ray, or the Farkas
infeasibility certificate.  Each of these is checked directly against the
model data and then compared with the result of the two-phase simplex solver.

Gurobi parameters (everything else is left at its default value):
    Method         = 0   primal simplex
    Presolve       = 0   the simplex code receives the model exactly as written
    InfUnbdInfo    = 1   compute the unbounded ray / the Farkas certificate
    DualReductions = 0   answer INFEASIBLE or UNBOUNDED, never INF_OR_UNBD

Usage:   python run_all.py --quiet     (first; writes outputs/*_result.json)
         python extra_tests.py         (optional; result file of test A)
         python gurobi_verify.py

Files written to ./outputs:
    gurobi_verify_log.txt    everything this script prints
    gurobi_summary.txt       solver version, settings and the comparison table
    gurobi_results.json      the same information, machine readable
    gurobi_solver_log.txt    Gurobi's own log (licence, version, iterations)
    gurobi_<name>.lp         each model exactly as it was given to Gurobi
"""

import copy
import json
import os
import platform
import sys

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    sys.exit("gurobipy is not installed for this Python interpreter.  Install it with\n"
             "    %s -m pip install gurobipy" % sys.executable)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs")

PARAMS = {"Method": 0, "Presolve": 0, "InfUnbdInfo": 1, "DualReductions": 0}
TOL = 1e-6          # tolerance of the checks and comparisons made by this script

REQUIRED = ["ex1_finite_optimal", "ex2_unbounded", "ex3_infeasible", "ex4_dependent_equalities"]

STATUS_NAME = {1: "LOADED", 2: "OPTIMAL", 3: "INFEASIBLE", 4: "INF_OR_UNBD", 5: "UNBOUNDED", 6: "CUTOFF",
               7: "ITERATION_LIMIT", 8: "NODE_LIMIT", 9: "TIME_LIMIT", 10: "SOLUTION_LIMIT", 11: "INTERRUPTED",
               12: "NUMERIC", 13: "SUBOPTIMAL", 14: "INPROGRESS", 15: "USER_OBJ_LIMIT", 16: "WORK_LIMIT",
               17: "MEM_LIMIT"}
PLAIN_STATUS = {2: "optimal", 3: "infeasible", 5: "unbounded"}

LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def fnum(v):
    if v is None:
        return "-"
    if abs(v) < 5e-10:
        v = 0.0
    return "%.8g" % v


def fvec(vs):
    return "[" + ", ".join(fnum(v) for v in vs) + "]"


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


# --------------------------------------------------------------------------
# the LPs and the reference results of the two-phase simplex solver
# --------------------------------------------------------------------------
def load_model(name):
    with open(os.path.join(DATA_DIR, name + ".json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def inconsistent_model():
    """Supplementary test B: Example 4 with total_output = 125 (see extra_tests.py)."""
    model = copy.deepcopy(load_model("ex4_dependent_equalities"))
    model["name"] = "extra_inconsistent_equalities"
    model["title"] = "Supplementary test B - Example 4 with total_output = 125 (inconsistent equalities)"
    for con in model["constraints"]:
        if con["name"] == "total_output":
            con["rhs"] = 125
    return model


def beale_model():
    """Supplementary test C: Beale's example, already in standard form (see extra_tests.py)."""
    rows = [([1, 0, 0, 0.25, -8.0, -1.0, 9.0], 0.0),
            ([0, 1, 0, 0.50, -12.0, -0.5, 3.0], 0.0),
            ([0, 0, 1, 0.00, 0.0, 1.0, 0.0], 1.0)]
    return {"name": "extra_beale", "title": "Supplementary test C - Beale's cycling example", "sense": "min",
            "variables": [{"name": "x%d" % (j + 1)} for j in range(7)],
            "objective": [0, 0, 0, -0.75, 20.0, -0.5, 6.0],
            "constraints": [{"name": "row%d" % (i + 1), "coef": coef, "type": "=", "rhs": rhs}
                            for i, (coef, rhs) in enumerate(rows)]}


def reference_from_result_file(name):
    """Result of two_phase_simplex.py, translated to the ORIGINAL model:
    objective in the original sense, original variables only, and dual values
    in Gurobi's sign convention (derivative of the original objective)."""
    path = os.path.join(OUT_DIR, name + "_result.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    sf, res = data["standard_form"], data["result"]
    factor, n0 = sf["objective_factor"], sf["n_original"]
    ref = {"source": "outputs/%s_result.json" % name, "status": res["status"]}
    if res["status"] == "optimal":
        ref["objective"] = factor * res["objective"]
        ref["x"] = res["x"][:n0]
        ref["pi"] = [factor * y for y in res["dual_y"]]
        ref["row_dependences"] = [row["multipliers"] for row in res["removed_rows"]]
    elif res["status"] == "unbounded":
        ref["ray"] = res["d"][:n0]
    elif res["status"] == "infeasible":
        ref["farkas_y"] = res["farkas_y"]
    return ref


def all_lps():
    """List of (model, group, reference)."""
    items = [(load_model(name), "required", reference_from_result_file(name)) for name in REQUIRED]
    items.append((load_model("extra_transshipment"), "supplementary",
                  reference_from_result_file("extra_transshipment")))
    # tests B and C have no result file; their results are asserted in extra_tests.py
    items.append((inconsistent_model(), "supplementary",
                  {"source": "extra_tests.py, test B", "status": "infeasible"}))
    items.append((beale_model(), "supplementary",
                  {"source": "extra_tests.py, test C", "status": "optimal", "objective": -1.25,
                   "x": [0.75, 0, 0, 1, 0, 1, 0]}))
    return items


# --------------------------------------------------------------------------
# Gurobi
# --------------------------------------------------------------------------
def build(model, env, zero_objective=False):
    gm = gp.Model(model["name"] + ("_feasibility" if zero_objective else ""), env=env)
    for key, value in PARAMS.items():
        gm.setParam(key, value)
    xs = [gm.addVar(lb=0.0, ub=GRB.INFINITY, obj=0.0 if zero_objective else float(p),
                    vtype=GRB.CONTINUOUS, name=var["name"])
          for var, p in zip(model["variables"], model["objective"])]
    gm.ModelSense = GRB.MAXIMIZE if model["sense"] == "max" else GRB.MINIMIZE
    sense = {"<=": GRB.LESS_EQUAL, ">=": GRB.GREATER_EQUAL, "=": GRB.EQUAL}
    cs = []
    for con in model["constraints"]:
        terms = [(float(a), x) for a, x in zip(con["coef"], xs) if a != 0]
        lhs = gp.LinExpr([a for a, _ in terms], [x for _, x in terms]) if terms else gp.LinExpr()
        cs.append(gm.addLConstr(lhs, sense[con["type"]], float(con["rhs"]), con["name"]))
    gm.update()
    return gm, xs, cs


def solve(model, env):
    gm, xs, cs = build(model, env)
    lp_file = "gurobi_%s.lp" % model["name"]
    gm.write(lp_file)                       # the current directory is ./outputs
    gm.optimize()
    code = gm.Status
    g = {"status_code": code, "status_name": STATUS_NAME.get(code, "UNKNOWN"),
         "status": PLAIN_STATUS.get(code, "other"), "iterations": int(round(gm.IterCount)),
         "runtime_s": gm.Runtime, "lp_file": lp_file}
    if code == GRB.OPTIMAL:
        g["objective"] = gm.ObjVal
        g["x"] = [v.X for v in xs]
        g["rc"] = [v.RC for v in xs]
        g["pi"] = [c.Pi for c in cs]
    elif code == GRB.UNBOUNDED:
        try:
            g["ray"] = [v.UnbdRay for v in xs]
        except (gp.GurobiError, AttributeError) as err:
            g["ray"], g["note"] = None, str(err)
        # an unbounded ray alone does not show that the LP is feasible: solve again with a zero objective
        fm, fxs, _ = build(model, env, zero_objective=True)
        fm.optimize()
        g["feasibility_status_code"] = fm.Status
        g["feasible_point"] = [v.X for v in fxs] if fm.Status == GRB.OPTIMAL else None
        fm.dispose()
    elif code == GRB.INFEASIBLE:
        try:
            g["farkas_dual"] = [c.FarkasDual for c in cs]
            g["farkas_proof"] = gm.FarkasProof
        except (gp.GurobiError, AttributeError) as err:
            g["farkas_dual"], g["note"] = None, str(err)
    gm.dispose()
    return g


# --------------------------------------------------------------------------
# checks against the model data
# --------------------------------------------------------------------------
def violation(kind, lhs, rhs):
    if kind == "<=":
        return max(0.0, lhs - rhs)
    if kind == ">=":
        return max(0.0, rhs - lhs)
    return abs(lhs - rhs)


def max_violation(model, x, homogeneous=False):
    return max(violation(con["type"], dot(con["coef"], x), 0.0 if homogeneous else con["rhs"])
               for con in model["constraints"])


def check_farkas(model, lam):
    """A vector mu proves infeasibility of {constraints, x >= 0} if
         mu_i >= 0 on '<=' rows, mu_i <= 0 on '>=' rows   (so  sum_i mu_i * row_i  reads  g^T x <= beta),
         g >= 0  and  beta < 0                            (impossible for x >= 0).
    Gurobi's FarkasDual is such a vector up to its sign convention, so both signs are tried."""
    cons = model["constraints"]
    n0 = len(model["variables"])
    scale = max(1.0, max(abs(v) for v in lam))
    for orientation in (1.0, -1.0):
        mu = [orientation * v for v in lam]
        signs_ok = all((con["type"] != "<=" or m >= -TOL * scale) and (con["type"] != ">=" or m <= TOL * scale)
                       for con, m in zip(cons, mu))
        g = [sum(m * con["coef"][j] for con, m in zip(cons, mu)) for j in range(n0)]
        beta = sum(m * con["rhs"] for con, m in zip(cons, mu))
        if signs_ok and min(g) >= -TOL * scale and beta < -TOL * scale:
            return {"valid": True, "orientation": orientation, "mu": mu, "g": g, "beta": beta}
    return {"valid": False}


def multiple_of(u, v):
    """t with u = t * v within the tolerance, or None."""
    vv = dot(v, v)
    if vv == 0:
        return None
    t = dot(u, v) / vv
    err = max(abs(a - t * b) for a, b in zip(u, v))
    return t if err <= TOL * max(1.0, max(abs(a) for a in u)) else None


# --------------------------------------------------------------------------
# report for one LP
# --------------------------------------------------------------------------
def analyse(model, group, ref, g):
    cons = model["constraints"]
    obj = model["objective"]
    rhs = [con["rhs"] for con in cons]
    kinds = [con["type"] for con in cons]
    is_max = model["sense"] == "max"
    bscale = max(1.0, max(abs(b) for b in rhs))

    say("=" * 100)
    say("%s   [%s]" % (model["name"], group))
    say(model["title"])
    say("=" * 100)
    say("Model given to Gurobi : %s, %d continuous variables x >= 0, %d constraints (%d '<=', %d '>=', %d '=')"
        % ("maximise" if is_max else "minimise", len(obj), len(cons),
           kinds.count("<="), kinds.count(">="), kinds.count("=")))
    say("                        written to outputs/%s" % g["lp_file"])
    say("Gurobi status         : %d (%s), %d simplex iteration(s)"
        % (g["status_code"], g["status_name"], g["iterations"]))

    checks = {}
    farkas_mu = None
    certificate = None           # True / False / None (= nothing to check)
    gurobi_text = "%s (%d)" % (g["status_name"], g["status_code"])

    if g["status"] == "optimal":
        x = g["x"]
        viol = max_violation(model, x)
        recomputed = dot(obj, x)
        dual_obj = dot(rhs, g["pi"])
        certificate = (viol <= TOL * bscale and min(x) >= -TOL * bscale
                       and abs(recomputed - g["objective"]) <= TOL * max(1.0, abs(g["objective"])))
        checks = {"max_constraint_violation": viol, "min_x": min(x), "objective_recomputed": recomputed,
                  "bT_Pi": dual_obj}
        say("Objective value       : %s" % fnum(g["objective"]))
        say("x                     : %s" % fvec(x))
        say("Constraint duals Pi   : %s" % fvec(g["pi"]))
        say("Reduced costs RC      : %s" % fvec(g["rc"]))
        say("Check against the data: largest constraint violation = %s, min x_j = %s, objective recomputed"
            " from x = %s  ->  %s" % (fnum(viol), fnum(min(x)), fnum(recomputed),
                                     "feasible, objective confirmed" if certificate else "NOT VERIFIED"))
        say("                        dual objective b^T Pi = %s" % fnum(dual_obj))
        gurobi_text += "  " + fnum(g["objective"])

    elif g["status"] == "unbounded":
        d = g.get("ray")
        if d is None:
            say("Unbounded ray d       : not returned by Gurobi (%s)" % g.get("note", ""))
        else:
            dscale = max(1.0, max(abs(t) for t in d))
            viol = max_violation(model, d, homogeneous=True)
            gain = dot(obj, d)
            improving = gain > TOL * dscale if is_max else gain < -TOL * dscale
            certificate = viol <= TOL * dscale and min(d) >= -TOL * dscale and improving
            checks = {"ray_min_d": min(d), "ray_max_violation_homogeneous": viol, "ray_objective_change": gain}
            say("Unbounded ray d       : %s" % fvec(d))
            say("Check against the data: min d_j = %s (need >= 0); largest violation of the constraints with"
                " right-hand side 0 = %s (need 0);" % (fnum(min(d)), fnum(viol)))
            say("                        objective change per unit step = %s (need %s 0)  ->  %s"
                % (fnum(gain), ">" if is_max else "<", "valid improving ray" if certificate else "NOT VERIFIED"))
        x0 = g.get("feasible_point")
        code0 = g.get("feasibility_status_code")
        if x0 is None:
            say("Feasibility           : zero-objective solve returned %s (%s): NO feasible point"
                % (code0, STATUS_NAME.get(code0, "UNKNOWN")))
            certificate = False
        else:
            viol0 = max_violation(model, x0)
            checks["x0_max_constraint_violation"] = viol0
            checks["x0_min"] = min(x0)
            feasible = viol0 <= TOL * bscale and min(x0) >= -TOL * bscale
            certificate = feasible if certificate is None else (certificate and feasible)
            say("Feasibility           : zero-objective solve returned %d (%s); feasible point x0 = %s"
                % (code0, STATUS_NAME.get(code0, "UNKNOWN"), fvec(x0)))
            say("                        largest constraint violation at x0 = %s, min x0_j = %s"
                % (fnum(viol0), fnum(min(x0))))
        gurobi_text += "  ray " + ("verified" if certificate else "not verified")

    elif g["status"] == "infeasible":
        lam = g.get("farkas_dual")
        if lam is None:
            say("Farkas certificate    : not returned by Gurobi (%s)" % g.get("note", ""))
        else:
            fk = check_farkas(model, lam)
            certificate = fk["valid"]
            say("FarkasDual            : %s     FarkasProof = %s" % (fvec(lam), fnum(g.get("farkas_proof"))))
            if fk["valid"]:
                farkas_mu = fk["mu"]
                checks = {"farkas_orientation": fk["orientation"], "farkas_g": fk["g"], "farkas_beta": fk["beta"]}
                say("Check against the data: with mu = %sFarkasDual (mu_i >= 0 on '<=' rows, <= 0 on '>=' rows) the"
                    " combination sum_i mu_i * (constraint i) is" % ("" if fk["orientation"] > 0 else "-"))
                say("                        %s x <= %s" % (fvec(fk["g"]), fnum(fk["beta"])))
                say("                        all coefficients >= 0 and right-hand side < 0: impossible for"
                    " x >= 0  ->  valid certificate")
                say("                        in the convention of the report (A^T y <= 0, b^T y > 0): y = -mu = %s"
                    % fvec([-m for m in fk["mu"]]))
            else:
                say("Check against the data: the vector is NOT a valid Farkas certificate in either sign"
                    " convention  ->  NOT VERIFIED")
        gurobi_text += "  Farkas " + ("verified" if certificate else "not verified")

    # ---- comparison with the two-phase simplex solver ----------------------
    agree = None
    ours_text = "(no result file)"
    if ref is None:
        say("Comparison            : outputs/%s_result.json not found - run run_all.py (and extra_tests.py) first"
            % model["name"])
    else:
        say("Comparison with the two-phase simplex solver (%s):" % ref["source"])
        agree = ref["status"] == g["status"]
        say("  status    : %s / %s  ->  %s" % (ref["status"], g["status"], "agree" if agree else "DISAGREE"))
        ours_text = ref["status"]
        if ref["status"] == "optimal":
            ours_text += "  " + fnum(ref["objective"])
        if agree and g["status"] == "optimal":
            diff = abs(ref["objective"] - g["objective"])
            same = diff <= TOL * max(1.0, abs(g["objective"]))
            agree = same
            say("  objective : %s / %s, difference %s  ->  %s"
                % (fnum(ref["objective"]), fnum(g["objective"]), fnum(diff), "agree" if same else "DISAGREE"))
            xdiff = max(abs(a - b) for a, b in zip(ref["x"], g["x"]))
            say("  x         : %s (largest difference %s)"
                % ("identical" if xdiff <= TOL * bscale else "a different optimal solution", fnum(xdiff)))
            if "pi" in ref:
                delta = [a - b for a, b in zip(g["pi"], ref["pi"])]
                deps = ref.get("row_dependences", [])
                if max(abs(t) for t in delta) <= TOL * max(1.0, max(abs(t) for t in g["pi"])):
                    say("  duals     : identical")
                elif len(deps) == 1 and multiple_of(delta, deps[0]) is not None:
                    say("  duals     : Gurobi Pi = simplex duals + (%s) * lambda, where lambda = %s is the dependence"
                        % (fnum(multiple_of(delta, deps[0])), fvec(deps[0])))
                    say("              among the rows (lambda^T A = 0, lambda^T b = 0); both are optimal dual solutions")
                else:
                    say("  duals     : a different optimal dual solution (difference %s)" % fvec(delta))
        elif agree and g["status"] == "unbounded" and g.get("ray") is not None and "ray" in ref:
            t = multiple_of(g["ray"], ref["ray"])
            if t is not None and t > 0:
                say("  ray       : same direction as the simplex ray %s (Gurobi ray = %s * simplex ray)"
                    % (fvec(ref["ray"]), fnum(t)))
            else:
                say("  ray       : a different ray of the recession cone than the simplex ray %s (each verified"
                    " separately)" % fvec(ref["ray"]))
        elif agree and g["status"] == "infeasible" and certificate and "farkas_y" in ref:
            y_g = [-m for m in farkas_mu]
            scale = dot(rhs, ref["farkas_y"]) / dot(rhs, y_g)
            y_s = [scale * v for v in y_g]
            ydiff = max(abs(a - b) for a, b in zip(y_s, ref["farkas_y"]))
            if ydiff <= TOL * max(1.0, max(abs(v) for v in ref["farkas_y"])):
                say("  Farkas    : after scaling to b^T y = %s, identical to the simplex certificate y = %s"
                    % (fnum(dot(rhs, ref["farkas_y"])), fvec(ref["farkas_y"])))
            else:
                say("  Farkas    : a different certificate than the simplex one, y = %s (each verified separately)"
                    % fvec(ref["farkas_y"]))
    say()
    return {"name": model["name"], "group": group, "gurobi": g, "reference": ref, "checks": checks,
            "gurobi_certificate_verified": certificate, "agree": agree,
            "ours_text": ours_text, "gurobi_text": gurobi_text}


# --------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.chdir(OUT_DIR)                         # Gurobi then only sees plain file names
    solver_log = "gurobi_solver_log.txt"
    open(solver_log, "w").close()
    try:
        env = gp.Env(empty=True)
        env.setParam("LogToConsole", 0)
        env.setParam("LogFile", solver_log)
        env.start()
    except gp.GurobiError as err:
        sys.exit("Gurobi could not be started (is there a valid licence?): %s" % err)

    header = [
        "IE 535 Programming Project, Option 1 - commercial-solver verification",
        "Solver     : Gurobi Optimizer %d.%d.%d (Python interface gurobipy)" % tuple(gp.gurobi.version()),
        "Python     : %s on %s" % (platform.python_version(), platform.platform()),
        "Invocation : python gurobi_verify.py",
        "Parameters : %s   (all other parameters at their default values)"
        % ", ".join("%s=%s" % kv for kv in PARAMS.items()),
        "Tolerance of the checks and comparisons in this script: %g" % TOL,
    ]
    for line in header:
        say(line)
    say()

    verdicts = [analyse(model, group, ref, solve(model, env)) for model, group, ref in all_lps()]
    env.dispose()

    table = ["%-30s %-14s %-22s %-34s %s" % ("LP", "group", "two-phase simplex", "Gurobi", "agree")]
    for v in verdicts:
        table.append("%-30s %-14s %-22s %-34s %s"
                     % (v["name"], v["group"], v["ours_text"], v["gurobi_text"],
                        {True: "yes", False: "NO", None: "n/a"}[v["agree"]]))
    bad = [v["name"] for v in verdicts if v["agree"] is False or v["gurobi_certificate_verified"] is False]
    missing = [v["name"] for v in verdicts if v["agree"] is None]
    if bad:
        closing = "PROBLEM: disagreement or failed check for " + ", ".join(bad)
    elif missing:
        closing = "No disagreement, but no simplex result was available for " + ", ".join(missing)
    else:
        closing = "All %d LPs: Gurobi and the two-phase simplex solver agree." % len(verdicts)

    say("=" * 100)
    say("SUMMARY  (objective values in the original sense of each model)")
    say("=" * 100)
    for line in table:
        say(line)
    say()
    say(closing)

    with open("gurobi_verify_log.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    with open("gurobi_summary.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(header + [""] + table + ["", closing]) + "\n")
    with open("gurobi_results.json", "w", encoding="utf-8") as fh:
        json.dump({"solver": "Gurobi Optimizer", "version": "%d.%d.%d" % tuple(gp.gurobi.version()),
                   "python": platform.python_version(), "platform": platform.platform(),
                   "parameters": PARAMS, "tolerance": TOL,
                   "lps": [{k: v[k] for k in ("name", "group", "gurobi", "reference", "checks",
                                               "gurobi_certificate_verified", "agree")} for v in verdicts]},
                  fh, indent=1)
    print("\nFiles written to %s" % OUT_DIR)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
