"""Command-line interface: flowsense plan | run | ingest | report | predict | explain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _cmd_plan(a):
    from .config import build_sweep, load_designs
    runs = build_sweep(load_designs(a.designs), a.per_design, a.faults, a.contention, a.seed)
    Path(a.out).write_text("\n".join(json.dumps(r.to_dict()) for r in runs) + "\n")
    print(f"planned {len(runs)} runs -> {a.out}")


def _cmd_run(a):
    from .config import RunConfig, load_designs
    from .runner import run_sweep
    runs = [RunConfig(**json.loads(l)) for l in Path(a.plan).read_text().splitlines() if l.strip()]
    if a.limit:
        runs = runs[: a.limit]
    recs = run_sweep(runs, load_designs(a.designs), a.runs_dir, a.workers, a.results)
    print(f"finished {len(recs)} runs")


def _cmd_ingest(a):
    from .db import ingest
    print(f"ingested {ingest(a.results, a.db, a.designs)} runs into {a.db}")


def _cmd_report(a):
    from .report import run_report
    m = run_report(a.db, a.out)
    rt = m["runtime_prediction"]["seen_designs"]["gradient_boosting"]
    print(f"runtime median APE {rt['median_ape_pct']:.1f}% | root-cause macro-F1 "
          f"{m['failure_classification']['unseen_design']['macro_f1']:.2f} | dashboard: {a.out}/dashboard.html")


def _cmd_predict(a):
    """Predict runtime and peak memory for a design + recipe before running it."""
    from . import models as M
    from .config import load_designs
    from .db import load_table
    from .rtl_features import rtl_features
    df = load_table(a.db)
    clean = df[(df.label == "none") & (df.status == "ok") & (df.contention == 0)]
    d = load_designs(a.designs)[a.design]
    row = pd.DataFrame([rtl_features(d.files) | {"recipe": a.recipe, "mapping": a.mapping,
                                                  "abc_delay": a.abc_delay, "opt_full": int(a.opt_full)}])
    t = M.predict_runtime(M.fit_regressor(clean, "wall_s"), row)[0]
    mem = M.predict_runtime(M.fit_regressor(clean, "peak_rss_mb"), row)[0]
    print(f"{a.design} / {a.recipe} / {a.mapping}: predicted runtime {t:.1f}s, peak memory {mem:.0f} MB")


def _cmd_explain(a):
    """Classify a failed run's root cause and summarise it (local LLM if available)."""
    from . import models as M
    from .db import load_table
    from .explain import summarize
    df = load_table(a.db)
    train = df[(df.contention == 0) & (df.run_id != a.run_id)]
    row = df[df.run_id == a.run_id].iloc[0].to_dict()
    label = M.fit_classifier(train).predict(pd.Series(["STATUS_" + row["status"] + " " + (row["log_tail"] or "")]))[0]
    text, source = summarize(row, label, use_llm=not a.no_llm)
    print(f"[{source}] {text}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="flowsense", description="ML analytics for EDA synthesis flows")
    p.add_argument("--designs", default="configs/designs.yaml")
    p.add_argument("--db", default="data/flowsense.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan"); s.add_argument("--out", default="data/plan.jsonl")
    s.add_argument("--per-design", type=int, default=16); s.add_argument("--faults", type=int, default=60)
    s.add_argument("--contention", type=int, default=30); s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=_cmd_plan)
    s = sub.add_parser("run"); s.add_argument("--plan", default="data/plan.jsonl")
    s.add_argument("--runs-dir", default="data/runs"); s.add_argument("--results", default="data/results.jsonl")
    s.add_argument("--workers", type=int, default=2); s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=_cmd_run)
    s = sub.add_parser("ingest"); s.add_argument("--results", default="data/results.jsonl"); s.set_defaults(fn=_cmd_ingest)
    s = sub.add_parser("report"); s.add_argument("--out", default="reports"); s.set_defaults(fn=_cmd_report)
    s = sub.add_parser("predict"); s.add_argument("design"); s.add_argument("--recipe", default="synth_flat")
    s.add_argument("--mapping", default="nangate45"); s.add_argument("--abc-delay", type=float, default=0)
    s.add_argument("--opt-full", action="store_true"); s.set_defaults(fn=_cmd_predict)
    s = sub.add_parser("explain"); s.add_argument("run_id"); s.add_argument("--no-llm", action="store_true")
    s.set_defaults(fn=_cmd_explain)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
