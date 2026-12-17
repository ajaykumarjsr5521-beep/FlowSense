# FlowSense: ML for EDA Flow Analytics

FlowSense runs real logic-synthesis jobs with **Yosys** on open-source chip designs, turns the tool
logs into structured data in **SQL (SQLite)**, and uses **machine learning** to:

1. **Predict tool runtime and peak memory** before a job is launched (scheduling, resource planning).
2. **Classify failure root causes** straight from log text (triage without reading 2,000-line logs).
3. **Detect anomalous runs** (e.g. a job slowed down by a noisy neighbour on the compute host).
4. **Explain failures in plain English**, using a local LLM (Llama 3.2 via Ollama) when one is running,
   or a template otherwise.

Designs come from [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
(`gcd`, `spi`, `uart`, `aes`, `picorv32`, `ethmac`, `jpeg`, `dynamic_node`; licences kept in each
folder). Technology mapping uses the Nangate45 standard-cell Liberty library.

## Dataset

`flowsense plan` builds a reproducible experiment (seeded) of **218 real Yosys runs**:

| Part | Runs | What varies |
|---|---|---|
| Clean runs | 128 | 8 designs × 16 sampled configs: 5 synthesis recipes, generic vs Nangate45 mapping, ABC delay target (none / 500 / 2000 ps), extra `opt -full` |
| Injected faults | 60 | common flow misconfigurations: wrong top module, missing source file, RTL syntax error, bad command option, wrong Liberty path |
| Contention runs | 30 | repeats of fast clean runs while two CPU-hungry processes compete for the host |

Natural failures also occurred and are kept: Yosys 0.72 hits an internal assertion on `picorv32`
for every `synth`-based recipe (labelled `tool_crash`), and two `ethmac` runs exceeded the 150 s limit
(`timeout`). Ground-truth labels come from the experiment plan, never from the log text.

## Results (cross-validated, from `reports/metrics.json`)

**Runtime prediction** (median absolute % error, lower is better)

| Model | Seen designs (5-fold) | Unseen design (leave-one-design-out) |
|---|---|---|
| Baseline: median per recipe | 89% | 97% |
| Ridge regression | 34% | **29%** |
| Random forest | **14%** | 58% |
| Gradient boosting | **14%** | 51% |

Peak-memory prediction: 0.7–0.9% error on seen designs, 5.6% on an unseen design (gradient boosting).
Tree models win when the design has been seen before; the linear model extrapolates better to a
brand-new design, which is the harder and more realistic case. Top runtime drivers: `for` loops,
parameters and `case` statements in the RTL.

**Failure root-cause classification** (TF-IDF + logistic regression on the log tail)

| Method | Macro-F1 | Accuracy |
|---|---|---|
| Hand-written regex rules | 1.00 | 1.00 |
| ML classifier, stratified 5-fold | 0.93 | 97.9% |
| ML classifier, unseen design | 0.68 | 91.5% |

The regex rules were written after reading these exact error messages, so they are an upper bound,
not a fair competitor. The ML classifier gets close (97.9% accuracy) with no hand-written rules. On
unseen designs it misses `tool_crash` and `timeout` because each appears in only one design, so the
model never saw an example when that design is held out: more varied data is the fix.

**Anomaly detection** (Isolation Forest fitted on a reference window of healthy runs; features:
runtime residual vs the model's prediction, CPU efficiency, warning rate)

| Method | Precision | Recall | ROC AUC |
|---|---|---|---|
| Isolation Forest | 0.76 | 0.93 | 0.91 |
| Runtime z-score > 2σ | 0.00 | 0.00 | – |

![runtime](reports/runtime_pred_vs_actual.png)
![models](reports/runtime_model_comparison.png)
![confusion](reports/failure_confusion_matrix.png)
![anomaly](reports/anomaly_detection.png)

## How it works

1. **Plan** (`config.py`): a seeded sampler picks design and recipe combinations, adds 60 runs with
   one deliberate misconfiguration each, and repeats 30 fast runs under CPU contention.
2. **Run** (`runner.py`): each run gets its own Yosys script and folder, runs in a separate worker
   process with a timeout, and records wall time, CPU time and peak memory (`getrusage`).
3. **Parse and store** (`parser.py`, `db.py`): regular expressions pull errors, warnings, pass
   counts, cell counts, area and ABC time out of each log; everything goes into three SQLite
   tables joined by a `run_table` view. Static RTL features (lines, `always` blocks, `for` loops,
   bit widths) are computed before any synthesis.
4. **Runtime and memory models** (`models.py`): targets are log-transformed because runtimes span
   two orders of magnitude. Every model is compared with a naive baseline (median per recipe).
   Two validation splits: shuffled 5-fold (design seen in training) and leave-one-design-out
   (brand-new design), because the second is what a real flow would face.
5. **Root-cause classifier**: TF-IDF turns the last 40 log lines into word and word-pair weights;
   logistic regression maps them to one of eight causes. Labels come from the experiment plan,
   not from the log, so the model is not graded against its own rules.
6. **Anomaly detection**: features are the runtime residual (actual vs out-of-fold prediction),
   CPU efficiency (CPU time / wall time) and warning rate. An Isolation Forest is fitted on a
   random half of healthy runs (a "known-good" window) and scored on the rest plus the
   contention runs, so evaluation never uses the runs it was fitted on.

## Quick start

```bash
pip install -e ".[dev]"          # installs Yosys as WebAssembly (yowasp-yosys): no system EDA install
pytest -q                         # 15 unit tests

flowsense report                  # rebuild charts, metrics.json and reports/dashboard.html from data/flowsense.db
flowsense predict ethmac --recipe synth_hier --mapping nangate45
flowsense explain r0128           # root cause + summary (uses Ollama/llama3.2 if running; --no-llm for template)

# regenerate the dataset from scratch (about 30 minutes on 2 cores)
flowsense plan && flowsense run --workers 2 && flowsense ingest && flowsense report
```

Docker: `docker build -t flowsense . && docker run --rm flowsense report`.
CI (GitHub Actions) runs the tests, three real Yosys runs and a Docker build on every push.

## Project layout

```
flowsense/
  config.py        design registry, synthesis recipes, experiment plan (faults, contention)
  runner.py        Yosys script generation, fault injection, parallel runs with timeout, runtime/RSS capture
  parser.py        regex log parser: errors, warnings, passes, cells, wires, area, ABC time
  rtl_features.py  static RTL features computed before synthesis
  db.py            SQLite schema (designs, runs, metrics, run_table view) and ingestion
  models.py        regression, classification and anomaly models with baselines and grouped CV
  explain.py       LLM (Ollama) / template failure summaries
  report.py        Matplotlib charts, SQL summary tables, HTML dashboard
  cli.py           flowsense plan | run | ingest | report | predict | explain
configs/designs.yaml   designs and top modules
data/results.jsonl     one record per run;  data/flowsense.db  parsed SQLite database
```

## Limitations and next steps

- 8 designs is a small sample; unseen-design accuracy will improve with more designs (OpenROAD has 30+).
- Only logic synthesis is covered. Next: placement and routing logs from the full OpenROAD flow, and
  timing (slack) prediction from OpenSTA reports.
- Runtimes are measured with Yosys compiled to WebAssembly, which is slower than a native build;
  relative trends hold, absolute seconds will differ.
