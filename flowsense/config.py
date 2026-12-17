"""Design registry and synthesis recipe definitions."""
from __future__ import annotations

import glob
import itertools
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

LIBERTY = "designs/lib/NangateOpenCellLibrary_typical.lib"

# Synthesis recipes: each is a list of Yosys commands; {top} is substituted.
RECIPES = {
    "synth_flat": ["synth -top {top} -flatten"],
    "synth_hier": ["synth -top {top}"],
    "synth_noabc": ["synth -top {top} -flatten -noabc"],
    "synth_gateset": ["synth -top {top} -flatten -noabc", "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX"],
    "manual_flow": ["hierarchy -top {top}", "proc", "flatten", "opt", "techmap", "opt", "abc", "opt"],
}

FAULTS = ["wrong_top", "missing_source", "syntax_error", "bad_option", "bad_liberty"]


@dataclass
class Design:
    name: str
    top: str
    files: list[str]
    include: list[str] = field(default_factory=list)
    sv: bool = False


@dataclass
class RunConfig:
    run_id: str
    design: str
    recipe: str
    mapping: str  # "generic" or "nangate45"
    abc_delay: int | None = None  # abc -D target in ps (nangate45 only)
    opt_full: bool = False
    fault: str | None = None  # injected misconfiguration, None for clean runs
    contention: bool = False  # run alongside a CPU-hungry neighbour
    timeout_s: int = 150

    def to_dict(self) -> dict:
        return asdict(self)


def load_designs(path: str | Path = "configs/designs.yaml") -> dict[str, Design]:
    data = yaml.safe_load(Path(path).read_text())
    out = {}
    for name, d in data["designs"].items():
        files = sorted(f for pat in d["files"] for f in glob.glob(pat))
        if not files:
            raise FileNotFoundError(f"no sources for design {name}")
        out[name] = Design(name, d["top"], files, d.get("include", []), d.get("sv", False))
    return out


def clean_space() -> list[dict]:
    """All clean (non-faulty) configuration combinations."""
    maps = [("generic", None), ("nangate45", None), ("nangate45", 500), ("nangate45", 2000)]
    return [
        dict(recipe=r, mapping=m, abc_delay=d, opt_full=o)
        for r, (m, d), o in itertools.product(RECIPES, maps, [False, True])
    ]


def build_sweep(designs: dict[str, Design], per_design: int = 16, n_faults: int = 60,
                n_contention: int = 30, seed: int = 7,
                slow_designs: tuple[str, ...] = ("ethmac", "jpeg")) -> list[RunConfig]:
    """Sample a reproducible experiment plan: clean runs, injected faults, contention runs."""
    rng = random.Random(seed)
    space = clean_space()
    runs: list[RunConfig] = []
    for name in designs:
        for knobs in rng.sample(space, per_design):
            runs.append(RunConfig(f"r{len(runs):04d}", name, **knobs))
    names = list(designs)
    for i in range(n_faults):
        knobs = rng.choice(space)
        runs.append(RunConfig(f"r{len(runs):04d}", rng.choice(names), fault=FAULTS[i % len(FAULTS)], **knobs))
    # contention runs repeat fast clean runs so the slowdown can be compared like-for-like
    clean = [r for r in runs if r.fault is None and r.design not in slow_designs]
    for base in rng.sample(clean, n_contention):
        d = base.to_dict()
        d.update(run_id=f"r{len(runs):04d}", contention=True)
        runs.append(RunConfig(**d))
    return runs
