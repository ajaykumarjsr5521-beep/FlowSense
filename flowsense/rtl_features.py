"""Static RTL features, computed before synthesis, used to predict tool runtime and memory."""
from __future__ import annotations

import re
from pathlib import Path

PATTERNS = {
    "n_modules": r"^\s*module\s+\w+",
    "n_always": r"\balways(?:_ff|_comb|_latch)?\b",
    "n_assign": r"\bassign\b",
    "n_case": r"\bcase[zx]?\b",
    "n_reg_decl": r"\b(?:reg|logic)\b",
    "n_for": r"\bfor\s*\(",
    "n_mult": r"[^*]\*[^*/)]",
    "n_param": r"\b(?:parameter|localparam)\b",
}

_COMMENT = re.compile(r"//.*?$|/\*.*?\*/", re.S | re.M)


def rtl_features(files: list[str]) -> dict:
    text = "\n".join(Path(f).read_text(errors="ignore") for f in files)
    code = _COMMENT.sub("", text)
    lines = [l for l in code.splitlines() if l.strip()]
    feats = {"n_files": len(files), "code_lines": len(lines), "code_kb": round(len(code) / 1024, 2)}
    for k, p in PATTERNS.items():
        feats[k] = len(re.findall(p, code, re.M))
    # declared bit-width mass: sum of [msb:lsb] widths, a rough proxy for datapath size
    widths = re.findall(r"\[\s*(\d+)\s*:\s*(\d+)\s*\]", code)
    feats["bit_mass"] = sum(abs(int(a) - int(b)) + 1 for a, b in widths)
    return feats
