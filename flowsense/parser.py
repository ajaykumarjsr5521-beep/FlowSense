"""Extract structured metrics from Yosys logs."""
from __future__ import annotations

import re
from pathlib import Path

RE_ERROR = re.compile(r"^ERROR:\s*(.+)$", re.M)
RE_WARN = re.compile(r"^Warning:\s*(.+)$", re.M)
RE_PASS = re.compile(r"^\d+(?:\.\d+)*\.\s+Executing (\S+)", re.M)
RE_CELLS = re.compile(r"^\s+(\d+)\s+(?:[\d.E+]+\s+)?cells\s*$", re.M)
RE_CELLS_OLD = re.compile(r"Number of cells:\s+(\d+)")
RE_WIRES = re.compile(r"^\s+(\d+)\s+(?:[\d.E+]+\s+)?wires\s*$", re.M)
RE_WIRES_OLD = re.compile(r"Number of wires:\s+(\d+)")
RE_AREA = re.compile(r"Chip area for (?:top )?module '[^']+':\s+([\d.]+)")
RE_SEQ = re.compile(r"of which used for sequential elements:\s+[\d.]+\s+\(([\d.]+)%\)")
RE_TIME = re.compile(r"End of script\..*?time:\s+([\d.]+)s")
RE_ABC_SHARE = re.compile(r"Time spent:\s+(\d+)% \d+x abc")


def _last_int(patterns: list[re.Pattern], text: str) -> int | None:
    for p in patterns:
        m = p.findall(text)
        if m:
            return int(m[-1])
    return None


def parse_log(text: str) -> dict:
    """Return a flat dict of metrics. Values are None when the run did not reach that stage."""
    errors = RE_ERROR.findall(text)
    warnings = RE_WARN.findall(text)
    passes = RE_PASS.findall(text)
    area = RE_AREA.findall(text)
    seq = RE_SEQ.findall(text)
    t = RE_TIME.search(text)
    abc = RE_ABC_SHARE.search(text)
    return {
        "n_errors": len(errors),
        "first_error": errors[0].strip()[:300] if errors else None,
        "n_warnings": len(warnings),
        "n_unique_warnings": len({re.sub(r"\d+", "N", w) for w in warnings}),
        "n_passes": len(passes),
        "last_pass": passes[-1] if passes else None,
        "cells": _last_int([RE_CELLS, RE_CELLS_OLD], text),
        "wires": _last_int([RE_WIRES, RE_WIRES_OLD], text),
        "chip_area": float(area[-1]) if area else None,
        "seq_area_pct": float(seq[-1]) if seq else None,
        "yosys_time_s": float(t.group(1)) if t else None,
        "abc_time_pct": int(abc.group(1)) if abc else None,
        "log_lines": text.count("\n"),
    }


def log_tail(text: str, n_lines: int = 40) -> str:
    """Last lines of a log, the part engineers read first when a run fails."""
    return "\n".join(text.splitlines()[-n_lines:])


def parse_file(path: str | Path) -> dict:
    return parse_log(Path(path).read_text(errors="ignore"))
