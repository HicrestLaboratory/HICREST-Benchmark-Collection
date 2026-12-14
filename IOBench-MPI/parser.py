"""
SbatchMan parser for the MPI-C track, for `sbatchman visualize`.

It reads the [MPI_IO_BENCH] {json} lines of a job's stdout and returns one table:

  mpi_io   one row per result line, with the job variables, the fields printed by mpi_io_bench
           (see README.md, section Output), and imbalance = t_io_max / t_io_median. The bandwidth
           columns are empty for read-ts and read-slice, which read too little for a rate, and for
           evict lines, which move no data

Every row also has:

  system        the SbatchMan cluster name (disi, leonardo, ...): plots.json makes one panel per system
  experiment    ppn_sweep, node_scaling, pilot, smoke, or one experiment of the optional set
                (partial_reads, chunk_size, independent, weak_scaling, compression, spanning, darshan),
                from the second word of the tag
  campaign      the SbatchMan archive that holds the job, or "active" for a job that is not archived
  job_key       the job's identity as SbatchMan sees it (cluster, config, tag and commands); when the
                same job ran more than once, plots.json keeps only the run with the latest queued_at
  queued_at     submission time of the job, YYYYMMDD_HHMMSS
  valid         1 when the job completed and no value read back was wrong

A result line that is not valid JSON is skipped with a warning; the other lines of the job are kept.
"""
import hashlib
import json
import sys
from typing import Any, Dict, Optional

import sbatchman as sbm

PREFIX = "[MPI_IO_BENCH] "
# Second word of the job tags in jobs*.yaml -> experiment
EXPERIMENTS = {"sweep": "ppn_sweep", "nodes": "node_scaling", "pilot": "pilot", "smoke": "smoke",
               # the optional set, jobs_optional.yaml
               "partial": "partial_reads", "chunks": "chunk_size", "indep": "independent", "weak": "weak_scaling",
               "zstd": "compression", "span": "spanning", "darshan": "darshan"}
# Operations that read too little for a rate, or move no data
NO_BANDWIDTH = ("read-ts", "read-slice", "evict")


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


def parse(job: sbm.Job) -> Optional[Dict[str, Any]]:
    if job.status not in ("COMPLETED", "CHECK_FAIL"):
        return None

    variables = {
        k: v for k, v in (job.variables or {}).items()
        if isinstance(v, (str, int, float, bool)) and k not in ("launcher", "env_setup")
    }
    keys = {**job_columns(job), **variables}

    rows = []
    for line in (job.get_stdout() or "").splitlines():
        if not line.startswith(PREFIX):
            continue
        try:
            result = json.loads(line[len(PREFIX):])
        except json.JSONDecodeError as error:
            print(f"parser.py: job {job.job_id}: skipped a malformed result line ({error})", file=sys.stderr)
            continue
        if result.get("op") in NO_BANDWIDTH:
            result["bandwidth_gib_s"] = result["bandwidth_e2e_gib_s"] = None
        median = result.get("t_io_median")
        result["imbalance"] = result["t_io_max"] / median if median else None
        result["valid"] = job.status == "COMPLETED" and not result.get("bad_values")
        rows.append({**keys, **result})
    return {"mpi_io": rows} if rows else None
