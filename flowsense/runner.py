"""Generate Yosys scripts, run them with a timeout, and record runtime and peak memory."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

from .config import LIBERTY, RECIPES, Design, RunConfig

YOSYS = os.environ.get("FLOWSENSE_YOSYS", "yowasp-yosys")


def _inject_syntax_error(src: str, dst: Path, rng: random.Random) -> None:
    """Copy an RTL file and delete one statement-ending semicolon (a typical RTL typo)."""
    lines = Path(src).read_text(errors="ignore").splitlines()
    cands = [i for i, l in enumerate(lines) if l.rstrip().endswith(";") and "assign" in l]
    cands = cands or [i for i, l in enumerate(lines) if l.rstrip().endswith(";")]
    i = rng.choice(cands)
    lines[i] = lines[i].rstrip()[:-1]
    dst.write_text("\n".join(lines) + "\n")


def build_script(cfg: RunConfig, design: Design, workdir: Path) -> str:
    rng = random.Random(cfg.run_id)
    files = list(design.files)
    top = design.top
    lib = LIBERTY
    synth_cmds = [c.format(top=top) for c in RECIPES[cfg.recipe]]
    extra_inc: list[str] = []
    mapping = cfg.mapping

    if cfg.fault == "wrong_top":
        top_bad = top + "_core"
        synth_cmds = [re.sub(rf"-top {top}\b", f"-top {top_bad}", c) for c in synth_cmds]
    elif cfg.fault == "missing_source":
        # drop a sub-module file (never the one defining the top), or point at a renamed file
        subs = [f for f in files if not re.search(rf"^\s*module\s+{top}\b", Path(f).read_text(errors="ignore"), re.M)
                and re.search(r"^\s*module\s", Path(f).read_text(errors="ignore"), re.M)]
        if subs:
            files.remove(rng.choice(subs))
        else:
            p = Path(files[0])
            files[0] = str(p.with_name(p.stem + "_rtl" + p.suffix))
    elif cfg.fault == "syntax_error":
        has_stmt = [f for f in files if any(l.rstrip().endswith(";") for l in Path(f).read_text(errors="ignore").splitlines())]
        victim = rng.choice(has_stmt)
        dst = workdir / ("bad_" + Path(victim).name)
        _inject_syntax_error(victim, dst, rng)
        files[files.index(victim)] = str(dst)
        extra_inc.append(str(Path(victim).parent))  # the copy must still resolve its `include files
    elif cfg.fault == "bad_option":
        synth_cmds[0] = synth_cmds[0].replace("-top", "-tpo", 1)
    elif cfg.fault == "bad_liberty":
        mapping = "nangate45"
        lib = LIBERTY.replace("typical", "typ")

    inc = " ".join(f"-I {d}" for d in [*design.include, *extra_inc])
    read = f"read_verilog {'-sv ' if design.sv else ''}{inc} {' '.join(files)}".replace("  ", " ")
    cmds = [read, *synth_cmds]
    if cfg.opt_full:
        cmds.append("opt -full")
    if mapping == "nangate45":
        delay = f" -D {cfg.abc_delay}" if cfg.abc_delay else ""
        cmds += [f"dfflibmap -liberty {lib}", f"abc -liberty {lib}{delay}", "opt_clean", f"stat -liberty {lib}"]
    else:
        cmds.append("stat")
    return "\n".join(cmds) + "\n"


def run_one(args: tuple[RunConfig, Design, str]) -> dict:
    """Execute a single run. Called in a fresh worker process so RUSAGE_CHILDREN is per run."""
    cfg, design, out_dir = args
    workdir = Path(out_dir) / cfg.run_id
    workdir.mkdir(parents=True, exist_ok=True)
    script = workdir / "run.ys"
    script.write_text(build_script(cfg, design, workdir))
    log = workdir / "yosys.log"

    burners = []
    if cfg.contention:
        stop = time.time() + cfg.timeout_s
        code = f"import time\nx=0\nwhile time.time()<{stop}: x=(x*1103515245+12345)%2**31"
        burners = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(2)]

    t0 = time.perf_counter()
    status = "ok"
    try:
        proc = subprocess.run([YOSYS, "-q", "-l", str(log), str(script)], capture_output=True,
                              text=True, timeout=cfg.timeout_s)
        rc = proc.returncode
        stderr = proc.stderr[-2000:]
        if rc != 0:
            status = "failed"
    except subprocess.TimeoutExpired as e:
        rc, status = -9, "timeout"
        stderr = (e.stderr or b"")[-2000:].decode(errors="ignore") if isinstance(e.stderr, bytes) else ""
    wall = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)  # before reaping burners, so only Yosys counts
    for b in burners:
        b.kill()
        b.wait()
    if not log.exists():
        log.write_text(stderr)
    elif stderr and stderr.strip() not in log.read_text(errors="ignore"):
        with log.open("a") as fh:
            fh.write("\n" + stderr)
    rec = cfg.to_dict() | {
        "status": status, "returncode": rc, "wall_s": round(wall, 3),
        "cpu_s": round(ru.ru_utime + ru.ru_stime, 3), "peak_rss_mb": round(ru.ru_maxrss / 1024, 1),
        "log_path": str(log),
    }
    (workdir / "result.json").write_text(json.dumps(rec, indent=1))
    return rec


def run_sweep(runs: list[RunConfig], designs: dict[str, Design], out_dir: str = "data/runs",
              workers: int = 2, results_file: str = "data/results.jsonl") -> list[dict]:
    """Run clean and faulty runs in parallel; contention runs one at a time (they bring their own load)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    done = set()
    rf = Path(results_file)
    if rf.exists():
        done = {json.loads(l)["run_id"] for l in rf.read_text().splitlines() if l.strip()}
    todo = [r for r in runs if r.run_id not in done]
    normal = [(r, designs[r.design], out_dir) for r in todo if not r.contention]
    heavy = [(r, designs[r.design], out_dir) for r in todo if r.contention]
    out = []
    with rf.open("a") as fh:
        with mp.Pool(workers, maxtasksperchild=1) as pool:
            for rec in pool.imap_unordered(run_one, normal):
                fh.write(json.dumps(rec) + "\n"); fh.flush(); out.append(rec)
        with mp.Pool(1, maxtasksperchild=1) as pool:
            for rec in pool.imap_unordered(run_one, heavy):
                fh.write(json.dumps(rec) + "\n"); fh.flush(); out.append(rec)
    return out
