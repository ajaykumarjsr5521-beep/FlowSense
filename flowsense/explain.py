"""Plain-English failure summaries: a local LLM (Ollama, Llama 3.2) when available, else a template."""
from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("FLOWSENSE_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("FLOWSENSE_LLM", "llama3.2")

FIXES = {
    "wrong_top": "Check the top-module name in the flow config against the module names in the RTL.",
    "missing_source": "A source file is missing from the file list, or a sub-module is not being read.",
    "syntax_error": "Fix the RTL syntax error at the reported file and line, then re-run lint.",
    "bad_option": "A synthesis command has an unknown option; compare the script with the tool's help.",
    "bad_liberty": "The Liberty (.lib) path is wrong or unreadable; check the PDK/platform setting.",
    "timeout": "The run hit its time limit; try a lighter recipe, hierarchy, or a bigger time budget.",
    "tool_crash": "The tool hit an internal assertion; try an alternative recipe and report a minimal case.",
    "none": "Run finished normally.",
}

PROMPT = """You are a CAD flow support engineer. Summarise this synthesis failure for a designer in
at most 3 sentences: what failed, the likely root cause, and the next step. Be specific; do not invent
file names that are not in the log.

Design: {design} | Recipe: {recipe} | Status: {status} | Classifier root cause: {label}
First error: {first_error}
Log tail:
{tail}
"""


def template_summary(row: dict, label: str) -> str:
    err = row.get("first_error") or "no ERROR line in log"
    return (f"{row['design']} ({row['recipe']}) ended with status '{row['status']}'. "
            f"Likely root cause: {label}. First error: {err}. Next step: {FIXES.get(label, 'Inspect the log.')}")


def llm_summary(row: dict, label: str, timeout: float = 60.0) -> str | None:
    payload = {"model": OLLAMA_MODEL, "stream": False,
               "prompt": PROMPT.format(label=label, tail=(row.get("log_tail") or "")[-3000:], **{
                   k: row.get(k) for k in ("design", "recipe", "status", "first_error")})}
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"].strip()
    except (OSError, KeyError, ValueError):
        return None


def summarize(row: dict, label: str, use_llm: bool = True) -> tuple[str, str]:
    """Return (summary, source) where source is 'llm' or 'template'."""
    if use_llm:
        text = llm_summary(row, label)
        if text:
            return text, "llm"
    return template_summary(row, label), "template"
