"""Train and evaluate all models, then write charts, metrics.json and an HTML dashboard."""
from __future__ import annotations

import base64
import html
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import models as M  # noqa: E402
from .db import load_table  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True})

SQL_SUMMARIES = {
    "Run outcomes by recipe": """
        SELECT recipe, COUNT(*) AS runs, SUM(status='ok') AS ok, SUM(status='failed') AS failed,
               SUM(status='timeout') AS timeouts, ROUND(AVG(CASE WHEN status='ok' THEN wall_s END),1) AS avg_ok_runtime_s
        FROM runs WHERE contention=0 GROUP BY recipe ORDER BY runs DESC""",
    "Design size vs cost (clean runs)": """
        SELECT d.design, d.code_lines, COUNT(*) AS runs, ROUND(AVG(r.wall_s),1) AS avg_runtime_s,
               ROUND(MAX(r.peak_rss_mb)) AS max_rss_mb, ROUND(AVG(m.cells)) AS avg_cells
        FROM runs r JOIN designs d USING(design) JOIN metrics m USING(run_id)
        WHERE r.status='ok' AND r.fault IS NULL AND r.contention=0 GROUP BY d.design ORDER BY avg_runtime_s DESC""",
}


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def run_report(db_path: str = "data/flowsense.db", out_dir: str = "reports") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(db_path)
    clean = df[(df.label == "none") & (df.status == "ok") & (df.contention == 0)].reset_index(drop=True)
    metrics: dict = {"n_runs": int(len(df)), "n_clean_runs": int(len(clean)),
                     "n_designs": int(df.design.nunique()), "label_counts": df.label.value_counts().to_dict()}
    charts = {}

    # 1. runtime and memory prediction
    rt_res, rt_oof = M.evaluate_regression(clean, "wall_s")
    mem_res, _ = M.evaluate_regression(clean, "peak_rss_mb")
    metrics["runtime_prediction"], metrics["memory_prediction"] = rt_res, mem_res
    gb = M.fit_regressor(clean, "wall_s")
    imp = M.feature_importance(gb)
    metrics["runtime_top_features"] = imp.head(8).round(3).to_dict()

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sel = rt_oof[(rt_oof.split == "seen_designs") & (rt_oof.model == "gradient_boosting")]
    ax.scatter(sel.actual, sel.predicted, s=22, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.6)
    lim = [sel[["actual", "predicted"]].min().min() * 0.8, sel[["actual", "predicted"]].max().max() * 1.25]
    ax.plot(lim, lim, color=GREY, lw=1.2, ls="--")
    ax.text(lim[1] * 0.55, lim[1] * 0.75, "perfect prediction", color=INK2, fontsize=8, rotation=38)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Actual runtime (s)", ylabel="Predicted runtime (s)",
           title="Runtime prediction, gradient boosting\n(5-fold, out-of-fold predictions)")
    charts["runtime_pred"] = _save(fig, out / "runtime_pred_vs_actual.png")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = ["baseline", "ridge", "random_forest", "gradient_boosting"]
    x = np.arange(len(names))
    for i, (split, col) in enumerate([("seen_designs", BLUE), ("unseen_design", ORANGE)]):
        vals = [rt_res[split][n]["median_ape_pct"] for n in names]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=col, label=split.replace("_", " "))
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK2, padding=2)
    ax.set_xticks(x, [n.replace("_", "\n") for n in names])
    ax.set(ylabel="Median abs. % error (lower is better)", title="Runtime prediction error by model")
    ax.legend(frameon=False)
    charts["model_compare"] = _save(fig, out / "runtime_model_comparison.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    top = imp.head(8)[::-1]
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set(xlabel="Importance", title="What drives synthesis runtime")
    charts["importance"] = _save(fig, out / "runtime_feature_importance.png")

    # 2. failure root-cause classification (all non-contention runs)
    runs_nc = df[df.contention == 0].reset_index(drop=True)
    clf_res = M.evaluate_classifier(runs_nc)
    metrics["failure_classification"] = clf_res
    clf = M.fit_classifier(runs_nc)
    metrics["classifier_top_terms"] = M.top_terms(clf)
    labels, cm = clf_res["labels"], np.array(clf_res["unseen_design"]["confusion"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted root cause", ylabel="True root cause",
           title="Failure classification on unseen designs")
    charts["confusion"] = _save(fig, out / "failure_confusion_matrix.png")

    # 3. anomaly detection: out-of-fold predictions for normal runs, full model for contention runs
    oof = sel.set_index("run_id")["predicted"]
    cont = df[(df.label == "none") & (df.status == "ok") & (df.contention == 1)]
    pool = pd.concat([clean, cont], ignore_index=True)
    pred = np.where(pool.contention == 1, M.predict_runtime(gb, pool), pool.run_id.map(oof).to_numpy())
    feats = M.anomaly_features(pool, pred)
    truth = pool.contention.to_numpy() == 1
    # reference window: a random half of the normal runs; evaluate only on runs not used for fitting
    rng = np.random.default_rng(0)
    ref = (~truth) & (rng.random(len(pool)) < 0.5)
    flagged, score = M.detect_anomalies(feats, reference=ref)
    held = ~ref
    metrics["anomaly_detection"] = M.evaluate_anomalies(truth[held], flagged[held], score[held],
                                                        feats.runtime_residual.to_numpy()[held])
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.scatter(feats.cpu_efficiency[~truth], feats.runtime_residual[~truth], s=20, color=GREY, alpha=0.7,
               label="normal run", edgecolor="white", linewidth=0.5)
    ax.scatter(feats.cpu_efficiency[truth], feats.runtime_residual[truth], s=26, color=ORANGE,
               label="run under CPU contention", edgecolor="white", linewidth=0.5)
    ax.scatter(feats.cpu_efficiency[flagged], feats.runtime_residual[flagged], s=90, facecolor="none",
               edgecolor=BLUE, linewidth=1.4, label="flagged by Isolation Forest")
    ax.set(xlabel="CPU efficiency (CPU time / wall time)", ylabel="Runtime residual, log(actual / predicted)",
           title="Run-health anomaly detection")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    charts["anomaly"] = _save(fig, out / "anomaly_detection.png")

    con = sqlite3.connect(db_path)
    tables = {k: pd.read_sql_query(q, con) for k, q in SQL_SUMMARIES.items()}
    con.close()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    _write_html(out / "dashboard.html", metrics, charts, tables, out)
    return metrics


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _write_html(path: Path, m: dict, charts: dict, tables: dict, out: Path) -> None:
    rt = m["runtime_prediction"]
    fc, an = m["failure_classification"], m["anomaly_detection"]
    tiles = [
        ("Runs analysed", f"{m['n_runs']}", f"{m['n_designs']} open-source designs"),
        ("Runtime error, seen designs", f"{rt['seen_designs']['gradient_boosting']['median_ape_pct']:.0f}%",
         f"baseline {rt['seen_designs']['baseline']['median_ape_pct']:.0f}%"),
        ("Root-cause macro-F1, unseen designs", f"{fc['unseen_design']['macro_f1']:.2f}", f"regex rules {fc['rules']['macro_f1']:.2f}"),
        ("Anomaly recall / precision", f"{an['isolation_forest']['recall']:.2f} / {an['isolation_forest']['precision']:.2f}",
         f"ROC AUC {an['isolation_forest']['roc_auc']:.2f}"),
    ]
    tile_html = "".join(f"<div class='tile'><div class='k'>{html.escape(a)}</div><div class='v'>{b}</div>"
                        f"<div class='s'>{html.escape(c)}</div></div>" for a, b, c in tiles)
    img_html = "".join(f"<figure><img src='{_img(out / f)}' alt='{k}'></figure>" for k, f in charts.items())
    tab_html = "".join(f"<h2>{html.escape(k)}</h2>{v.to_html(index=False, border=0, na_rep='')}" for k, v in tables.items())
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>FlowSense dashboard</title>
<style>body{{font-family:system-ui,sans-serif;color:#191919;max-width:1100px;margin:24px auto;padding:0 16px}}
h1{{margin-bottom:4px}}p.sub{{color:#666;margin-top:0}}.tiles{{display:flex;gap:12px;flex-wrap:wrap}}
.tile{{flex:1 1 200px;border:1px solid #e5e5e5;border-radius:8px;padding:12px}}.k{{color:#666;font-size:13px}}
.v{{font-size:28px;font-weight:600}}.s{{color:#666;font-size:12px}}.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px;margin-top:16px}}
figure{{margin:0;border:1px solid #eee;border-radius:8px;padding:8px}}img{{width:100%}}table{{border-collapse:collapse;font-size:13px}}
td,th{{padding:4px 10px;border-bottom:1px solid #eee;text-align:right}}th{{color:#666}}</style></head><body>
<h1>FlowSense: ML for EDA flow analytics</h1><p class="sub">Yosys synthesis runs on OpenROAD open-source designs, Nangate45 library</p>
<div class="tiles">{tile_html}</div><div class="charts">{img_html}</div>{tab_html}</body></html>""")
