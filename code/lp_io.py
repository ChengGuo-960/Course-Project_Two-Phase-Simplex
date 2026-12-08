"""
lp_io.py
========
Reading an LP model from a JSON data file and converting it to the standard
form used by the solver:

        minimize  c^T x   subject to  A x = b,  x >= 0.

Model file format (see the files in ./data):

    {
      "name": "...", "title": "...",
      "sense": "max" | "min",
      "variables":   [{"name": "x1", "desc": "..."}, ...],      # all >= 0
      "objective":   [c_1, ..., c_n],
      "constraints": [{"name": "...", "coef": [...], "type": "<=" | ">=" | "=",
                       "rhs": number, "desc": "..."}, ...]
    }

Conversion rules
----------------
* sense "max":  maximise p^T x  ->  minimise (-p)^T x.  The original objective
  value is recovered as  -(standard-form objective).
* constraint i of type "<=":  add a slack   variable  s_i >= 0 with coefficient +1.
* constraint i of type ">=":  add a surplus variable  s_i >= 0 with coefficient -1.
* constraint i of type "=" :  no extra variable.
* Right-hand sides are copied unchanged.  Negative right-hand sides are
  normalised later, inside Phase I of the solver.
* Original variables keep their positions 1..n0; the slack/surplus variables
  follow in the order of the constraints.
"""

import json

import numpy as np


def load_model(path):
    with open(path, "r", encoding="utf-8") as fh:
        model = json.load(fh)
    n0 = len(model["variables"])
    if len(model["objective"]) != n0:
        raise ValueError("%s: objective length does not match the number of variables" % path)
    for con in model["constraints"]:
        if len(con["coef"]) != n0:
            raise ValueError("%s: constraint %s has the wrong length" % (path, con["name"]))
        if con["type"] not in ("<=", ">=", "="):
            raise ValueError("%s: unknown constraint type %r" % (path, con["type"]))
    if model["sense"] not in ("max", "min"):
        raise ValueError("%s: sense must be 'max' or 'min'" % path)
    return model


def to_standard_form(model):
    """Return a dict describing the standard-form LP of `model`."""
    n0 = len(model["variables"])
    cons = model["constraints"]
    m = len(cons)
    extra = [i for i, con in enumerate(cons) if con["type"] != "="]
    n = n0 + len(extra)

    A = np.zeros((m, n))
    b = np.zeros(m)
    names = [v["name"] for v in model["variables"]]
    kinds = ["original"] * n0
    origin_row = [None] * n0
    for i, con in enumerate(cons):
        A[i, :n0] = con["coef"]
        b[i] = con["rhs"]
    for col, i in enumerate(extra, start=n0):
        if cons[i]["type"] == "<=":
            A[i, col] = 1.0
            kinds.append("slack")
        else:
            A[i, col] = -1.0
            kinds.append("surplus")
        names.append("s%d" % (i + 1))
        origin_row.append(i + 1)

    factor = -1.0 if model["sense"] == "max" else 1.0
    c = np.zeros(n)
    c[:n0] = factor * np.array(model["objective"], dtype=float)

    return {
        "A": A, "b": b, "c": c,
        "n_original": n0, "n": n, "m": m,
        "var_names": names, "var_kinds": kinds, "var_origin_row": origin_row,
        "row_names": [con["name"] for con in cons],
        "objective_factor": factor,      # original objective = factor * (standard objective)
    }
