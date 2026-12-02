# Housing Price Prediction — MATH 4070

Minghao Luo

This project compares Linear Regression, Ridge and Random Forest on the same 5,024 sale records using five grouped validation folds.

## Install once

Use Python 3.14. Open this folder in VS Code with Microsoft's Python extension. Run the two commands for your system in the terminal.

**Windows (PowerShell)**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r model/requirements.txt
```

**Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r model/requirements-lock.txt
```

In VS Code, choose **Python: Select Interpreter** and select the Python interpreter inside `.venv`. The data is included and the experiment runs offline after dependencies are installed.

## Run and view the results

1. Open **`run_experiments.py`** and click **Run Python File in Terminal**.
2. Wait for **`Internal checks: PASS`** and read **`Archived report comparison`**. **`MATCH`** means the tested scores agree with the archive at the verification tolerance. **`DIFFERENT`** means the rerun passed the internal checks but did not reproduce the archived numbers. `verification.json` records the differences.
3. Open **`OPEN_RESULTS.html`** in the printed output folder. The overview shows the current run's status, scores, charts and CSV links.

On Windows, `.\.venv\Scripts\python.exe run_experiments.py` explicitly uses the project environment. On Linux, run `.venv/bin/python run_experiments.py`. The default output folders are `results/`, `results_2/`, and so on. Each run keeps its own files.

The report uses [the included results](model/saved_results/OPEN_RESULTS.html), generated and matched on Linux with Python 3.14.10 and the locked dependencies. A native Windows run has produced different Random Forest scores. Setting up the project environment makes the dependency versions explicit, and exact Windows agreement remains unverified. Use the documented Linux environment when checking exact reproduction.

## Files

| Path | Contents |
|---|---|
| `model/` | Model implementations, dependencies, input data and verified results |
| `demo/` | Model and location demos, report figures and figure generation scripts |
| [REFERENCES.md](REFERENCES.md) | Code, data, software and method references |

The [figure guide](demo/report_figures/README.md) matches the demos to the report and slides. To rebuild the set, open `demo/report_figures/build_report_figures.py` and click Run.
