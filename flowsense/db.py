"""SQLite storage for runs, parsed log metrics and design features."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from .config import load_designs
from .parser import log_tail, parse_log
from .rtl_features import rtl_features

SCHEMA = """
CREATE TABLE IF NOT EXISTS designs (
    design TEXT PRIMARY KEY, top TEXT, n_files INT, code_lines INT, code_kb REAL, n_modules INT,
    n_always INT, n_assign INT, n_case INT, n_reg_decl INT, n_for INT, n_mult INT, n_param INT, bit_mass INT
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, design TEXT REFERENCES designs(design), recipe TEXT, mapping TEXT,
    abc_delay INT, opt_full INT, fault TEXT, contention INT, timeout_s INT, status TEXT,
    returncode INT, wall_s REAL, cpu_s REAL, peak_rss_mb REAL, log_path TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id), n_errors INT, first_error TEXT, n_warnings INT,
    n_unique_warnings INT, n_passes INT, last_pass TEXT, cells INT, wires INT, chip_area REAL,
    seq_area_pct REAL, yosys_time_s REAL, abc_time_pct INT, log_lines INT, log_tail TEXT
);
CREATE VIEW IF NOT EXISTS run_table AS
SELECT r.*, m.n_errors, m.first_error, m.n_warnings, m.n_unique_warnings, m.n_passes, m.last_pass,
       m.cells, m.wires, m.chip_area, m.seq_area_pct, m.yosys_time_s, m.abc_time_pct, m.log_lines,
       m.log_tail, d.n_files, d.code_lines, d.code_kb, d.n_modules, d.n_always, d.n_assign, d.n_case,
       d.n_reg_decl, d.n_for, d.n_mult, d.n_param, d.bit_mass
FROM runs r JOIN metrics m USING (run_id) JOIN designs d USING (design);
"""

RUN_COLS = ["run_id", "design", "recipe", "mapping", "abc_delay", "opt_full", "fault", "contention",
            "timeout_s", "status", "returncode", "wall_s", "cpu_s", "peak_rss_mb", "log_path"]


def connect(path: str | Path = "data/flowsense.db") -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def ingest(results_file: str = "data/results.jsonl", db_path: str = "data/flowsense.db",
           designs_cfg: str = "configs/designs.yaml") -> int:
    """Load run records, parse every log and upsert everything into SQLite. Returns rows ingested."""
    con = connect(db_path)
    for name, d in load_designs(designs_cfg).items():
        f = rtl_features(d.files)
        cols = ["design", "top", *f]
        con.execute(f"INSERT OR REPLACE INTO designs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [name, d.top, *f.values()])
    n = 0
    for line in Path(results_file).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        con.execute(f"INSERT OR REPLACE INTO runs VALUES ({','.join('?' * len(RUN_COLS))})",
                    [rec[c] if not isinstance(rec[c], bool) else int(rec[c]) for c in RUN_COLS])
        text = Path(rec["log_path"]).read_text(errors="ignore") if Path(rec["log_path"]).exists() else ""
        m = parse_log(text)
        m["log_tail"] = log_tail(text)
        con.execute(f"INSERT OR REPLACE INTO metrics (run_id,{','.join(m)}) VALUES (?{',?' * len(m)})",
                    [rec["run_id"], *m.values()])
        n += 1
    con.commit()
    con.close()
    return n


def load_table(db_path: str = "data/flowsense.db") -> pd.DataFrame:
    con = connect(db_path)
    df = pd.read_sql_query("SELECT * FROM run_table", con)
    con.close()
    df["label"] = root_cause_label(df)
    return df


def root_cause_label(df: pd.DataFrame) -> pd.Series:
    """Ground-truth root cause from the experiment plan (not from the log text)."""
    lab = df["fault"].fillna("none")
    lab = lab.where(~((lab == "none") & (df["status"] == "timeout")), "timeout")
    lab = lab.where(~((lab == "none") & (df["status"] == "failed")), "tool_crash")
    lab = lab.where(~((lab != "none") & (df["status"] == "ok")), "none")  # fault had no effect
    return lab
