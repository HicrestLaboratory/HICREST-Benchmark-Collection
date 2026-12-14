"""
IO500 parser for SbatchMan.

Used directly by the interactive plot builder:

    sbatchman visualize                 # picks up ./parser.py and ./plots.json

and by parse_results.py for offline (parquet/CSV) export.

parse(job) returns three tables:

  io500         one row per run: job variables, validity, BW / MD / total score,
                extended score, and one column per phase (p_<phase>)
  io500_phases  one row per phase: value + unit, runtime, stonewall-relative value,
                whether it counts toward the score, INVALID reasons
  io500_ranks   one row per (phase, MPI rank) from IO500's per-rank CSV files:
                per-rank throughput (IOR) or op rate (mdtest), with node_index = rank // ppn
                (assumes block rank placement, which is the mpirun/srun default)

Every row of every table also has these columns, which keep plots.json free of cluster names:

  system        the SbatchMan cluster name (disi, leonardo, ...): plots.json makes one panel per system
  experiment    node_scaling, ppn_sweep, characterization or smoke, from the second word of the tag
  campaign      the SbatchMan archive that holds the job, or "active" for a job that is not archived
  job_key       the job's identity as SbatchMan sees it (cluster, config, tag and commands); when the
                same job ran more than once, plots.json keeps only the run with the latest queued_at
  queued_at     submission time of the job, YYYYMMDD_HHMMSS
  valid         1 when IO500 printed a score without [INVALID]

Inputs: the job's stdout (always) and, when present, <job dir>/io500-results/
(result.txt + per-phase CSVs), written there by setup_run.sh.
"""
import csv
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import sbatchman as sbm

# Phases whose score enters the official (standard-mode) BW or MD group.
BW_PHASES = {"ior-easy-write", "ior-easy-read", "ior-hard-write", "ior-hard-read"}
MD_PHASES = {
    "mdtest-easy-write", "mdtest-easy-stat", "mdtest-easy-delete",
    "mdtest-hard-write", "mdtest-hard-stat", "mdtest-hard-read", "mdtest-hard-delete",
    "find",
}
# Extra metadata phases that only enter the extended score ([SCOREX]).
MD_EXTENDED_PHASES = {"find-easy", "find-hard", "mdworkbench-bench"}

# "[RESULT]       ior-easy-write        0.898702 GiB/s : time 1.119 seconds [INVALID]"
# "[      ]  ior-rnd4K-easy-read        4.442926 GiB/s : time 0.227 seconds"
RESULT_RE = re.compile(
    r"^\[(?P<tag>RESULT|\s+)\]\s+(?P<phase>\S+)\s+(?P<value>[\d.]+)\s+(?P<unit>GiB/s|kIOPS)"
    r"\s*:\s*time\s+(?P<time>[\d.]+)\s+seconds(?P<invalid>\s*\[INVALID\])?",
    re.MULTILINE,
)
# "[SCORE ] Bandwidth 1.449031 GiB/s : IOPS 158.476273 kiops : TOTAL 15.153778 [INVALID]"
# (older releases printed "[SCORE INVALID] Bandwidth ... GB/s ...")
SCORE_RE = re.compile(
    r"^\[(?P<kind>SCOREX|SCORE)(?P<inv_old>\s*INVALID)?\s*\]\s+Bandwidth\s+(?P<bw>[\d.]+)\s+GI?B/s\s*:\s*IOPS\s+"
    r"(?P<md>[\d.]+)\s+kiops\s*:\s*TOTAL\s+(?P<total>[\d.]+)(?P<invalid>\s*\[INVALID\])?",
    re.MULTILINE | re.IGNORECASE,
)
VERSION_RE = re.compile(r"^IO500 version (\S+)(?: \((\w+)\))?", re.MULTILINE)
SETUP_RE = re.compile(r"^\[setup_run\] (\w+): (.*)$", re.MULTILINE)

MDTEST_RATE_COLUMN = {
    "write": "rate-File creation",
    "stat": "rate-File stat",
    "read": "rate-File read",
    "delete": "rate-File removal",
}

# Second word of the job tags in jobs*.yaml -> experiment
EXPERIMENTS = {"nodes": "node_scaling", "ppn": "ppn_sweep", "char": "characterization", "smoke": "smoke"}


def job_columns(job: sbm.Job) -> Dict[str, Any]:
    """Columns that identify a job on any cluster (see the module docstring)."""
    words = (job.tag or "").split("_")
    identity = "\n".join(str(part) for part in (job.cluster_name, job.config_name, job.tag, job.command,
                                                 job.preprocess, job.postprocess))
    return {
        "system": job.cluster_name,
        "job_id": job.job_id,
        "tag": job.tag,
        "config": job.config_name,
        "experiment": EXPERIMENTS.get(words[1] if len(words) > 1 else "", "other"),
        "campaign": job.archive_name or "active",
        "job_key": hashlib.sha1(identity.encode()).hexdigest()[:12],
        "queued_at": job.queued_timestamp,
    }


def _col(phase: str) -> str:
    """SQL-friendly column name for a phase."""
    return "p_" + phase.replace("-", "_").lower()


def _to_num(v: str) -> Any:
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except (TypeError, ValueError):
        return v


def read_result_txt(path: Path) -> Dict[str, Dict[str, Any]]:
    """Parse IO500's result.txt (INI-like, ';' comment lines carry ERROR INVALID reasons)."""
    sections: Dict[str, Dict[str, Any]] = {}
    current = None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections[current] = {"_invalid": []}
            continue
        if current is None:
            continue
        if line.startswith(";"):
            if "INVALID" in line:
                sections[current]["_invalid"].append(line.lstrip("; ").replace("ERROR INVALID ", ""))
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            sections[current][k.strip()] = v.strip()
    return sections


def _read_rank_csv(path: Path, phase: str) -> List[Dict[str, Any]]:
    """Per-rank rows from IO500's ior-*.csv / mdtest-*.csv files."""
    rows: List[Dict[str, Any]] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if phase.startswith("ior"):
            for r in reader:
                if not r.get("rank", "").isdigit():
                    continue
                bps = float(r["throughput"]) if r.get("throughput") else None
                rows.append({
                    "rank": int(r["rank"]),
                    "value": bps / 2**20 if bps is not None else None,
                    "unit": "MiB/s",
                    "runtime_s": float(r["runtime"]) if r.get("runtime") else None,
                })
        elif phase.startswith("mdtest"):
            op = phase.rsplit("-", 1)[-1]
            col = MDTEST_RATE_COLUMN.get(op)
            for r in reader:
                if not r.get("rank", "").isdigit() or not col or not r.get(col):
                    continue
                rate = float(r[col])
                rows.append({
                    "rank": int(r["rank"]),
                    "value": rate,
                    "unit": "ops/s",
                    "runtime_s": None,
                })
    return rows


def _find_result_dir(job: sbm.Job) -> Optional[Path]:
    base = Path(job.get_job_base_path()) / "io500-results"
    if (base / "result.txt").exists():
        return base
    hits = sorted(base.glob("**/result.txt")) if base.exists() else []
    return hits[-1].parent if hits else None


def parse(job: sbm.Job) -> Optional[Dict[str, Any]]:
    if job.status not in (sbm.Status.COMPLETED.value, sbm.Status.CHECK_FAIL.value):
        return None
    stdout = job.get_stdout()
    if not stdout or "IO500 version" not in stdout:
        return None

    # ---- run-level context -------------------------------------------------
    vars_ = {k: v for k, v in (job.variables or {}).items()
             if isinstance(v, (str, int, float, bool)) and k not in ("launcher",)}
    setup = dict(SETUP_RE.findall(stdout))
    keys = {**job_columns(job), **vars_}
    for k in ("nodes", "ppn", "stonewall"):
        if k in keys:
            keys[k] = _to_num(str(keys[k]))

    run: Dict[str, Any] = dict(keys)
    m = VERSION_RE.search(stdout)
    run["io500_version"] = m.group(1) if m else None
    run["io500_mode"] = (m.group(2) if m and m.group(2) else "standard")
    run["nprocs"] = _to_num(setup["nprocs"]) if "nprocs" in setup else None
    run["nodelist"] = setup.get("nodelist")
    run["job_runtime_s"] = job.get_run_time()
    run["job_status"] = job.status

    # ---- phases from stdout ------------------------------------------------
    phases: Dict[str, Dict[str, Any]] = {}
    for m in RESULT_RE.finditer(stdout):
        ph = m.group("phase")
        if ph == "timestamp":
            continue
        if ph in BW_PHASES:
            group = "BW"
        elif ph in MD_PHASES or ph in MD_EXTENDED_PHASES:
            group = "MD"
        else:
            group = "none"
        phases[ph] = {
            **keys,
            "phase": ph,
            "group": group,
            "in_score": ph in BW_PHASES or ph in MD_PHASES,       # counts in [SCORE]
            "in_score_extended": m.group("tag") == "RESULT",      # counts in [SCOREX] (extended mode)
            "value": float(m.group("value")),
            "unit": m.group("unit"),
            "time_s": float(m.group("time")),
            "phase_valid": m.group("invalid") is None,
        }

    run["valid"] = False
    for m in SCORE_RE.finditer(stdout):
        prefix = "score" if m.group("kind").upper() == "SCORE" else "scorex"
        run[f"{prefix}_bw_gib_s"] = float(m.group("bw"))
        run[f"{prefix}_md_kiops"] = float(m.group("md"))
        run[f"{prefix}_total"] = float(m.group("total"))
        if prefix == "score":
            run["valid"] = m.group("invalid") is None and m.group("inv_old") is None

    # ---- enrich from result.txt + per-rank CSVs ---------------------------
    ranks: List[Dict[str, Any]] = []
    resdir = _find_result_dir(job)
    run["invalid_reasons"] = ""
    if resdir is not None:
        sections = read_result_txt(resdir / "result.txt")
        r = sections.get("run", {})
        run["config_hash"] = r.get("config-hash")
        run["score_hash"] = sections.get("SCORE", {}).get("hash")
        if run["nprocs"] is None and r.get("procs"):
            run["nprocs"] = _to_num(r["procs"])
        reasons = list(r.get("_invalid", []))

        for ph, row in phases.items():
            s = sections.get(ph, {})
            sw = s.get("throughput-stonewall") or s.get("rate-stonewall")
            row["value_at_stonewall"] = float(sw) if sw else None
            row["files_found"] = _to_num(s["found"]) if "found" in s else None
            row["max_op_time_s"] = float(s["maxOpTime"]) if "maxOpTime" in s else None
            row["invalid_reasons"] = " | ".join(s.get("_invalid", []))
            row["command"] = s.get("exe")
            reasons += [f"{ph}: {x}" for x in s.get("_invalid", [])]

            csv_path = resdir / f"{ph}.csv"
            if csv_path.exists():
                ppn = keys.get("ppn")
                for rr in _read_rank_csv(csv_path, ph):
                    rr.update({**keys, "phase": ph})
                    rr["node_index"] = (rr["rank"] // ppn) if isinstance(ppn, int) and ppn > 0 else None
                    ranks.append(rr)
        run["invalid_reasons"] = " | ".join(dict.fromkeys(reasons))

    for ph, row in phases.items():
        run[_col(ph)] = row["value"]
        row["valid"] = run["valid"]
    for rr in ranks:
        rr["valid"] = run["valid"]

    out: Dict[str, Any] = {"io500": run, "io500_phases": list(phases.values())}
    if ranks:
        out["io500_ranks"] = ranks
    return out
