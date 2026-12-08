# IE 535 Programming Project, Option 1: naive two-phase simplex method

This folder is the complete code package of the project: the solver, the driver for the four
required examples, the commercial-solver script, and every input data file.

## Contents

| File | Purpose |
|---|---|
| `two_phase_simplex.py` | The algorithm. `solve_standard_form(A, b, c)` is the single entry point; `_simplex` is the routine shared by Phase I and Phase II; `Tolerances` holds all tolerances. |
| `lp_io.py` | Reads a model file from `data/` and converts it to the standard form `min c^T x, A x = b, x >= 0`. |
| `run_all.py` | Driver. Solves the four required examples, prints the full iteration log and writes the output files. |
| `extra_tests.py` | Three additional tests: A (an artificial variable must be pivoted out), B (inconsistent dependent equalities), C (Beale's cycling example). |
| `verify_certificates.py` | Checks the certificates of the four examples in exact rational arithmetic. Uses no simplex code. |
| `gurobi_verify.py` | Commercial-solver verification. Gives all seven LPs to Gurobi in their original form and compares with the two scripts above. |
| `crosscheck_highs.py` | Optional. Compares the solver with HiGHS (through SciPy) on 20000 random LPs. |
| `data/*.json` | Input data: `ex1_finite_optimal`, `ex2_unbounded`, `ex3_infeasible`, `ex4_dependent_equalities`, and `extra_transshipment` (test A). |
| `requirements.txt` | Python dependencies. |

## Requirements

- Python 3.12 or newer (required by the pinned package versions below).
- `numpy` for the solver, and `gurobipy` for `gurobi_verify.py` only.
- A Gurobi license. The `gurobipy` package from PyPI includes a size-limited license, which is
  enough for these models (at most 8 variables and 8 constraints). Any other valid Gurobi license works as well.

`requirements.txt` pins the versions that produced the submitted result files:
Python 3.14.7, NumPy 2.5.5, gurobipy 14.0.0 (macOS, Apple silicon).
The solver, the additional tests and the exact check were also run with Python 3.10 and NumPy 2.2.6
on Linux; if the pinned versions cannot be installed, replace the pins by the versions you have.

## Setup

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Running

Run the scripts from this folder, in this order:

```bash
python run_all.py --quiet        # 1. the four required examples
python extra_tests.py            # 2. additional tests A, B, C
python verify_certificates.py    # 3. exact rational check (needs step 1)
python gurobi_verify.py          # 4. Gurobi verification (needs steps 1 and 2)
```

- `python run_all.py` without `--quiet` prints the complete iteration log of every example on the screen.
- Steps 1 to 3 need only NumPy. Step 4 needs `gurobipy` and a license.
- Optional: `python -m pip install scipy`, then `python crosscheck_highs.py` (about one minute).
  `python crosscheck_highs.py 2000` runs a smaller test.

What you should see:

- Step 1 prints this table:

  ```
  example                      status      PhaseI   PhaseII   removed  objective (original sense)
  ex1_finite_optimal           optimal     9        4         -        14550
  ex2_unbounded                unbounded   7        1         -        +inf
  ex3_infeasible               infeasible  7        -         -        none (Phase I optimum w* = 10)
  ex4_dependent_equalities     optimal     8        3         [6]      3220
  ```

- Step 2 ends with `All supplementary tests passed.`
- Step 3 ends with `All certificates verified exactly.`
- Step 4 ends with `All 7 LPs: Gurobi and the two-phase simplex solver agree.`

## Output files

All scripts write into `outputs/` inside this folder (it is created if necessary).

| Written by | Files |
|---|---|
| `run_all.py` | For each of the four examples: `<name>_log.txt` (full log), `<name>_iterations.csv` (one line per iteration: phase, iteration number, ordered basis, basic values, full primal vector, objective, reduced costs, entering and leaving variable, step length), `<name>_result.json` (model, standard form and all results). Also `summary.txt`. |
| `extra_tests.py` | `extra_transshipment_log.txt`, `extra_transshipment_iterations.csv`, `extra_transshipment_result.json`, `extra_inconsistent_equalities_log.txt`. |
| `gurobi_verify.py` | `gurobi_verify_log.txt` (everything the script prints), `gurobi_summary.txt` (solver version, settings, comparison table), `gurobi_results.json`, `gurobi_solver_log.txt` (Gurobi's own log), and `gurobi_<name>.lp` for each of the seven LPs (the model exactly as it was given to Gurobi). |

`verify_certificates.py` and `crosscheck_highs.py` print their results and write no files.

## Reproducing the submitted results

The 28 files obtained with the versions listed above are in `../results/`. After steps 1 to 4, compare:

```bash
diff -rq outputs ../results
```

On the same machine and with the same package versions, every file is identical except for two
things that change from run to run:

- `gurobi_solver_log.txt`: the time stamp in its first line (and possibly a timing figure);
- `gurobi_results.json`: the `runtime_s` values.

On a different platform, or with other NumPy, Python or Gurobi versions, expect in addition only these differences:

- the `Python` line of `gurobi_verify_log.txt` and `gurobi_summary.txt`, the `python` and `platform`
  entries of `gurobi_results.json`, and the machine description in `gurobi_solver_log.txt`;
- the last digits of some floating-point numbers in `*_result.json`, and the rounding residual
  `|A x0 - b|_inf` printed in `ex2_unbounded_log.txt` (for example `9.095e-13` instead of `0.000e+00`);
  all other log, CSV and summary files of the simplex solver are identical;
- with another Gurobi version, possibly Gurobi's iteration counts and the items that are not unique:
  the unbounded ray of Example 2, the Farkas vector of Example 3 and the dual values of Example 4.
  The statuses, the optimal values and the optimal solutions must not change.
