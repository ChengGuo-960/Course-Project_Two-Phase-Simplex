"""Generate the LaTeX table fragments of the report from the result files, so
that every number in the tables is copied from the solver output.

Reads   ../results/*_result.json, ../results/gurobi_results.json, ../code/data/*.json
Writes  ./tables/*.tex

Usage:  python build_tables.py        (then: pdflatex two-phase-simplex.tex, twice)
"""
import json
import os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "code", "data")
OUT = os.path.join(HERE, "tables")
os.makedirs(OUT, exist_ok=True)


def write(name, lines):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def num(v, dec=False):
    """LaTeX math for a number: integer, small fraction p/q, or 2-decimal value."""
    if v is None:
        return "--"
    if v == float("inf"):
        return r"+\infty"
    f = Fraction(v).limit_denominator(1000)
    if abs(float(f) - v) > 1e-7:
        return "%.4f" % v
    if f.denominator == 1:
        return str(f.numerator)
    if dec:
        return "%.2f" % v
    return "%d/%d" % (f.numerator, f.denominator)


def vn(name):
    return "%s_{%s}" % (name[0], name[1:])


def load(name):
    with open(os.path.join(RESULTS, name + "_result.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    res, sf = d["result"], d["standard_form"]
    names = sf["var_names"] + ["a%d" % (i + 1) for i in range(res["m"])]
    return d["model"], sf, res, names


def iter_table(name, phase, fname):
    model, sf, res, names = load(name)
    recs = [r for r in res["records"] if r["phase"] == phase]
    L = [r"\begin{tabular}{@{}c l l r l l c l@{}}", r"\toprule",
         r"$k$ & Ordered basis $B(1),\dots,B(m)$ & Basic values $x_B$ & Objective & Entering ($\bar c_j$)"
         r" & Leaving (pos.) & $\theta^*$ & Note\\",
         r"\midrule"]
    for r in recs:
        basis = ",".join(vn(names[j - 1]) for j in r["basis"])
        xb = r",\,".join(num(v) for v in r["x_B"])
        ent = lv = th = "--"
        note = []
        if r.get("entering"):
            ent = "$%s\\ (%s)$" % (vn(names[r["entering"] - 1]), num(r["entering_reduced_cost"]))
        if r.get("leaving"):
            lv = "$%s\\ (%d)$" % (vn(names[r["leaving"] - 1]), r["leaving_position"])
        if r.get("step_length") is not None:
            th = "$%s$" % num(r["step_length"], dec=True)
        tied = r.get("tied_candidates")
        if tied and len(tied) > 1:
            note.append("tie: $" + ",".join(vn(names[j - 1]) for j in tied) + "$")
        if r.get("step_length") == 0:
            note.append("degenerate")
        term = r.get("termination") or ""
        if term.startswith("optimal"):
            note.append("phase optimal")
        if term.startswith("unbounded"):
            note.append("unbounded")
        L.append("%d & $%s$ & $(%s)$ & $%s$ & %s & %s & %s & %s\\\\" % (
            r["iter"], basis, xb, num(r["objective"], dec=True), ent, lv, th, "; ".join(note)))
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fname, L)


def rc_table(name, phase, fname):
    model, sf, res, names = load(name)
    recs = [r for r in res["records"] if r["phase"] == phase]
    ncol = len(recs[0]["reduced_costs"])
    cols = names[:ncol]
    L = [r"\begin{tabular}{@{}c|" + "r" * ncol + "@{}}", r"\toprule",
         "$k$ & " + " & ".join("$%s$" % vn(c) for c in cols) + r"\\", r"\midrule"]
    for r in recs:
        cells = []
        for j, v in enumerate(r["reduced_costs"], start=1):
            if j in r["basis"]:
                cells.append(r"$\cdot$")
            elif r.get("entering") == j:
                cells.append(r"$\mathbf{%s}$" % num(v))
            else:
                cells.append("$%s$" % num(v))
        L.append("%d & " % r["iter"] + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(fname, L)


def rccheck_table(name, fname):
    """c_j, y^T A_j, reduced cost and x_j at the optimum, recomputed from the ORIGINAL data."""
    model, sf, res, names = load(name)
    A, c = sf["A"], sf["c"]
    y, x = res["dual_y"], res["x"]
    n = res["n"]
    yA = [sum(y[i] * A[i][j] for i in range(len(A))) for j in range(n)]
    L = [r"\begin{tabular}{@{}l" + "r" * n + "@{}}", r"\toprule",
         " & " + " & ".join("$%s$" % vn(names[j]) for j in range(n)) + r"\\", r"\midrule",
         "$c_j$ & " + " & ".join("$%s$" % num(c[j]) for j in range(n)) + r"\\",
         "$y^{\\top}A_j$ & " + " & ".join("$%s$" % num(yA[j]) for j in range(n)) + r"\\",
         "$\\bar c_j=c_j-y^{\\top}A_j$ & " + " & ".join("$%s$" % num(c[j] - yA[j]) for j in range(n)) + r"\\",
         "$x^*_j$ & " + " & ".join("$%s$" % num(x[j]) for j in range(n)) + r"\\",
         r"\bottomrule", r"\end{tabular}"]
    write(fname, L)


# --------------------------------------------------------------------------
# tables of the commercial-solver verification, from results/gurobi_results.json
# --------------------------------------------------------------------------
LABEL = {"ex1_finite_optimal": "Example 1", "ex2_unbounded": "Example 2", "ex3_infeasible": "Example 3",
         "ex4_dependent_equalities": "Example 4", "extra_transshipment": "Test A",
         "extra_inconsistent_equalities": "Test B", "extra_beale": "Test C"}


def gnum(v):
    """LaTeX math for a value returned by Gurobi: integer, terminating decimal, or fraction."""
    f = Fraction(v).limit_denominator(1000)
    if abs(float(f) - v) > 1e-7:
        return "%.6g" % v
    if f.denominator == 1:
        return str(f.numerator)
    q = f.denominator
    while q % 2 == 0:
        q //= 2
    while q % 5 == 0:
        q //= 5
    if q == 1:                                    # 28.5, -1.25, 0.75
        return ("%f" % float(f)).rstrip("0")
    return r"%s\tfrac{%d}{%d}" % ("-" if f < 0 else "", abs(f.numerator), f.denominator)


def gvec(vs):
    return "$(" + r",\,".join(gnum(v) for v in vs) + ")$"


def gurobi_tables():
    with open(os.path.join(RESULTS, "gurobi_results.json"), encoding="utf-8") as fh:
        lps = json.load(fh)["lps"]

    # (1) status / objective comparison, one line per LP
    L = [r"\begin{tabular}{@{}lllllcc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Two-phase simplex} & \multicolumn{3}{c}{Gurobi} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
         r"LP & Status & Objective & Status (code) & Objective / certificate & Iterations & Agree\\", r"\midrule"]
    for lp in lps:
        g, ref, name = lp["gurobi"], lp["reference"] or {}, lp["name"]
        verified = lp["gurobi_certificate_verified"]
        ours = "--"
        if ref.get("status") == "optimal":
            ours = "$%s$" % gnum(ref["objective"])
        elif ref.get("status") == "unbounded":
            with open(os.path.join(DATA, name + ".json"), encoding="utf-8") as fh:
                sense = json.load(fh)["sense"]
            ours = r"$+\infty$" if sense == "max" else r"$-\infty$"
        if g["status"] == "optimal":
            theirs = "$%s$" % gnum(g["objective"])
        elif g["status"] == "unbounded":
            theirs = "-- (ray %s)" % ("verified" if verified else "NOT verified")
        elif g["status"] == "infeasible":
            theirs = "-- (Farkas certificate %s)" % ("verified" if verified else "NOT verified")
        else:
            theirs = "--"
        agree = {True: "yes", False: r"\textbf{no}", None: "n/a"}[lp["agree"]]
        L.append(r"%s & \code{%s} & %s & \code{%s} (%d) & %s & %d & %s\\" % (
            LABEL.get(name, name), ref.get("status", "--"), ours,
            g["status_name"].replace("_", r"\_"), g["status_code"], theirs, g["iterations"], agree))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("gurobi_compare.tex", L)

    # (2) what Gurobi returned for the LPs with an optimal solution
    L = [r"\begin{tabular}{@{}lll@{}}", r"\toprule", r"LP & Attribute & Value returned by Gurobi\\", r"\midrule"]
    first = True
    for lp in lps:
        g = lp["gurobi"]
        if g["status"] != "optimal":
            continue
        if not first:
            L.append(r"\addlinespace")
        first = False
        rows = [(r"\code{ObjVal} (objective)", "$%s$" % gnum(g["objective"])),
                (r"\code{X} (solution)", gvec(g["x"])),
                (r"\code{Pi} (constraint duals)", gvec(g["pi"])),
                (r"\code{RC} (reduced costs)", gvec(g["rc"]))]
        for k, (what, value) in enumerate(rows):
            L.append("%s & %s & %s\\\\" % (LABEL.get(lp["name"], lp["name"]) if k == 0 else "", what, value))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("gurobi_optimal.tex", L)


if __name__ == "__main__":
    gurobi_tables()
    for nm, tag in (("ex1_finite_optimal", "ex1"), ("ex2_unbounded", "ex2"), ("ex3_infeasible", "ex3"),
                    ("ex4_dependent_equalities", "ex4")):
        model, sf, res, names = load(nm)
        for ph in sorted(set(r["phase"] for r in res["records"]) - {"I->II"}):
            iter_table(nm, ph, "%s_iter_%s.tex" % (tag, ph))
            rc_table(nm, ph, "%s_rc_%s.tex" % (tag, ph))
        if res["status"] == "optimal":
            rccheck_table(nm, "%s_rccheck.tex" % tag)
    print("tables written to", OUT)
