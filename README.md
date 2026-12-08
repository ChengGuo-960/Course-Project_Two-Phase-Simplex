# Two-phase simplex for linear programming

This is a course project for IE 535 at school of Industrial Engineering, Purdue University.

A furniture workshop can earn a maximum weekly profit of **14,550** under its original plan. What happens if it outsources two products and drops their sales cap? Or if it accepts a contract it cannot fulfill? This IE 535 Linear Optimization project implements the two-phase simplex method in Python and NumPy. For each model, the solver returns a conclusion and a certificate that can be checked independently.

[Course report (PDF)](report/two-phase-simplex.pdf) · [Solver implementation](code/two_phase_simplex.py) · [Gurobi comparison](results/gurobi_summary.txt)

## Results

| Model | Conclusion in the original model | Phase I / II pivots |
| --- | --- | --- |
| Furniture production | Maximum weekly profit **14,550** | 9 / 4 |
| Outsourcing with the sales cap removed | **Unbounded**. A feasible direction increases profit by 110 per unit step. | 7 / 1 |
| Minimum order raised from 40 to 350 | **Infeasible**. The Phase I objective stops at 10. | 7 / — |
| Two plants supplying three warehouses | Minimum cost **3,220**. The solver removes equality 6 because the other balances imply it. | 8 / 3 |

Gurobi agreed on all seven models, including three additional cases covering transshipment, inconsistent equalities and cycling. To inspect an individual pivot, open the CSV for the furniture model. Each row records the basis, objective, reduced costs and pivot decision. [Iteration trace](results/ex1_finite_optimal_iterations.csv)

## How the solver works

1. **Convert the model.** The input files describe the original objective and constraints. The loader introduces slack or surplus variables and converts maximization to minimization, giving $\min c^\top x$ subject to $Ax=b$, $x\geq 0$. [Input models](code/data/) · [Conversion code](code/lp_io.py)
2. **Find a feasible basis in Phase I.** The solver starts with artificial variables and minimizes their sum. A positive minimum beyond tolerance yields a Farkas certificate of infeasibility. At a zero minimum, the solver pivots any remaining basic artificial variables out or identifies a redundant equality.
3. **Optimize in Phase II.** The solver restores the model's objective. Both phases recompute the basis inverse at each iteration and use Bland's pivot rule to handle ties and degeneracy. Phase II returns either a primal and dual solution certifying optimality or a feasible point and an improving ray certifying unboundedness.

## Run the project

Run these commands from the **repository root** with Python 3.12 or newer. The archived run used Python 3.14.7 and NumPy 2.5.5.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5

python code/run_all.py --quiet       # 1. Solve the four main models and print the results table
python code/extra_tests.py           # 2. Run the three supplementary cases
python code/verify_certificates.py   # 3. Check the four main certificates in exact rational arithmetic
```

Step 3 reads the JSON files written by step 1. To see every pivot in the terminal, omit `--quiet`. A fresh run writes logs, CSV traces and JSON files to `code/outputs/`. The archived run is in [results/](results/).

**Optional Gurobi comparison.** After steps 1 and 2, run the following with a working Gurobi license. The script solves all seven models from their original constraints and compares the results.

```bash
python -m pip install -r code/requirements.txt
python code/gurobi_verify.py
```

For the optional randomized HiGHS comparison and the full output-file guide, see the [code README](code/README.md). The report's iteration tables can be regenerated from the archived JSON with [the table builder](report/build_tables.py).
