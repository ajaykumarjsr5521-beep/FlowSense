import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flowsense import models as M
from flowsense.config import RECIPES, RunConfig, build_sweep, clean_space, load_designs
from flowsense.db import root_cause_label
from flowsense.explain import summarize, template_summary
from flowsense.parser import parse_log
from flowsense.runner import build_script
from flowsense.rtl_features import rtl_features

ROOT = Path(__file__).resolve().parents[1]
OK_LOG = """1. Executing Verilog-2005 frontend: designs/gcd/gcd.v
2. Executing SYNTH pass.
2.1. Executing HIERARCHY pass (managing design hierarchy).
Warning: Replacing memory \\w with list of registers.
      297        - wires
      237   380.38 cells
   Chip area for module '\\gcd': 380.380000
     of which used for sequential elements: 158.270000 (41.61%)
End of script. Logfile hash: cad857ccdd, time: 0.76s, user: 0.70s, system: 0.00s
Time spent: 61% 2x abc (0 sec), 6% 20x opt_expr (0 sec), ...
"""


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_parse_ok_log():
    m = parse_log(OK_LOG)
    assert m["cells"] == 237 and m["chip_area"] == pytest.approx(380.38)
    assert m["seq_area_pct"] == pytest.approx(41.61) and m["n_warnings"] == 1
    assert m["n_passes"] == 3 and m["last_pass"] == "HIERARCHY"
    assert m["yosys_time_s"] == pytest.approx(0.76) and m["abc_time_pct"] == 61


def test_parse_error_log():
    m = parse_log("1. Executing SYNTH pass.\nERROR: Module `\\gcd_core' not found!\n")
    assert m["n_errors"] == 1 and "not found" in m["first_error"] and m["cells"] is None


def test_designs_and_features():
    designs = load_designs()
    assert "gcd" in designs and designs["gcd"].files
    f = rtl_features(designs["aes"].files)
    assert f["n_modules"] >= 5 and f["code_lines"] > 100 and f["bit_mass"] > 0


def test_sweep_is_reproducible():
    d = load_designs()
    a, b = build_sweep(d, 4, 10, 5), build_sweep(d, 4, 10, 5)
    assert [r.to_dict() for r in a] == [r.to_dict() for r in b]
    assert sum(r.fault is not None for r in a) == 10 and sum(r.contention for r in a) == 5
    assert len(clean_space()) == len(RECIPES) * 4 * 2


@pytest.mark.parametrize("fault,needle", [("wrong_top", "-top gcd_core"), ("bad_option", "-tpo"),
                                          ("bad_liberty", "typ.lib"), ("missing_source", "gcd_rtl.v")])
def test_fault_injection(tmp_path, fault, needle):
    d = load_designs()["gcd"]
    s = build_script(RunConfig("t1", "gcd", "synth_flat", "generic", fault=fault), d, tmp_path)
    assert needle in s


def test_syntax_error_injection(tmp_path):
    d = load_designs()["gcd"]
    s = build_script(RunConfig("t2", "gcd", "synth_flat", "nangate45", fault="syntax_error"), d, tmp_path)
    bad = next(tmp_path.glob("bad_*.v"))
    assert str(bad) in s and bad.read_text().count(";") == Path(d.files[0]).read_text().count(";") - 1


def test_root_cause_labels():
    df = pd.DataFrame({"fault": [None, None, None, "wrong_top", "bad_option"],
                       "status": ["ok", "timeout", "failed", "failed", "ok"]})
    assert root_cause_label(df).tolist() == ["none", "timeout", "tool_crash", "wrong_top", "none"]


def test_rule_baseline():
    assert M.rule_classify("ERROR: Command syntax error: Unknown option", "failed") == "bad_option"
    assert M.rule_classify("ERROR: Module `\\x_core' not found!", "failed") == "wrong_top"
    assert M.rule_classify("", "timeout") == "timeout"


def _toy_runs(n=80, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(1, 500, n) for c in M.RTL_COLS})
    df["design"] = rng.choice(list("abcde"), n)
    df["recipe"] = rng.choice(list(RECIPES), n)
    df["mapping"] = rng.choice(["generic", "nangate45"], n)
    df["abc_delay"], df["opt_full"] = np.nan, 0
    df["wall_s"] = 0.01 * df["code_lines"] * (1 + (df.mapping == "nangate45")) + rng.random(n)
    df["run_id"] = [f"r{i}" for i in range(n)]
    return df


def test_regression_beats_baseline():
    res, oof = M.evaluate_regression(_toy_runs(), "wall_s")
    seen = res["seen_designs"]
    assert seen["gradient_boosting"]["mae"] < seen["baseline"]["mae"]
    assert set(oof.model) == {"baseline", "ridge", "random_forest", "gradient_boosting"}


def test_classifier_learns_log_text():
    texts = {"wrong_top": "ERROR: Module `\\top_core' not found!", "bad_option": "ERROR: Command syntax error: Unknown option",
             "none": "End of script. Chip area for module"}
    rows = [{"label": k, "status": "ok" if k == "none" else "failed", "log_tail": v + f" run {i}", "design": "abcd"[i % 4]}
            for k, v in texts.items() for i in range(12)]
    res = M.evaluate_classifier(pd.DataFrame(rows))
    assert res["stratified_5fold"]["macro_f1"] > 0.95


def test_anomaly_detector_flags_outliers():
    rng = np.random.default_rng(1)
    feats = pd.DataFrame({"runtime_residual": rng.normal(0, 0.1, 100), "cpu_efficiency": rng.normal(0.98, 0.01, 100),
                          "warning_rate": rng.normal(1, 0.1, 100)})
    feats.loc[:4, ["runtime_residual", "cpu_efficiency"]] = [1.0, 0.5]
    flagged, _ = M.detect_anomalies(feats, contamination=0.05)
    assert flagged[:5].all()


def test_explain_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("FLOWSENSE_OLLAMA_URL", "http://127.0.0.1:9/none")
    import importlib, flowsense.explain as E
    importlib.reload(E)
    row = {"design": "gcd", "recipe": "synth_flat", "status": "failed", "first_error": "Module not found", "log_tail": ""}
    text, src = E.summarize(row, "wrong_top")
    assert src == "template" and "top-module" in text
    assert template_summary(row, "timeout").startswith("gcd")
