"""
SbatchMan parser for the IOR micro-baseline, for `sbatchman visualize`.

It reads the JSON summary that each job writes to <job directory>/ior.json and returns one table:

  ior   one row per job and operation (write, read). The bandwidth columns are the mean, minimum,
        maximum and standard deviation over the IOR repetitions of the job (-i 3).

Besides the job variables (api, layout, coll, ts, bs, fs, nodes, ppn) and the IOR fields, every row has:

  system        the SbatchMan cluster name (disi, leonardo, ...): plots.json makes one panel per system
  experiment    node_scaling, or smoke for the jobs of jobs_smoke.yaml
  campaign      the SbatchMan archive that holds the job, or "active" for a job that is not archived
  job_key       the job's identity as SbatchMan sees it (cluster, config, tag and commands); when the
                same job ran more than once, plots.json keeps only the run with the latest queued_at
  queued_at     submission time of the job, YYYYMMDD_HHMMSS
  access        "file per rank", "shared, independent" or "shared, collective" (one shared file)
  library       the API under its usual name: POSIX, MPI-IO, HDF5 or PnetCDF (IOR's NCMPI)
  transfer_mib  transfer size in MiB
  data_errors   number of "Incorrect data on read" warnings in the job's output (-R checks every value)
  valid         1 when the job completed and IOR found no data error
"""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import sbatchman as sbm

MIB = 2 ** 20
ACCESS = {("fpp", "indep"): "file per rank", ("shared", "indep"): "shared, independent",
          ("shared", "coll"): "shared, collective"}
LIBRARY = {"POSIX": "POSIX", "MPIIO": "MPI-IO", "HDF5": "HDF5", "NCMPI": "PnetCDF"}
# Second word of the job tags in jobs*.yaml -> experiment. jobs.yaml has one experiment, node scaling.
EXPERIMENTS = {"smoke": "smoke"}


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
        "experiment": EXPERIMENTS.get(words[1] if len(words) > 1 else "", "node_scaling"),
        "campaign": job.archive_name or "active",
        "job_key": hashlib.sha1(identity.encode()).hexdigest()[:12],
        "queued_at": job.queued_timestamp,
    }


def parse(job: sbm.Job) -> Optional[Dict[str, Any]]:
    if job.status not in ("COMPLETED", "CHECK_FAIL"):
        return None

    try:
        data = json.loads((Path(job.get_job_base_path()) / "ior.json").read_text())
    except (OSError, ValueError):
        return None

    variables = {
        k: v for k, v in (job.variables or {}).items()
        if isinstance(v, (str, int, float, bool)) and k not in ("launcher", "env_setup")
    }
    # IOR's exit code is its error count modulo 256, so the warnings are counted instead
    data_errors = (job.get_stdout() or "").count("Incorrect data on read")
    keys = {
        **job_columns(job),
        **variables,
        "access": ACCESS.get((variables.get("layout"), variables.get("coll")), "other"),
        "library": LIBRARY.get(variables.get("api"), variables.get("api")),
        "data_errors": data_errors,
        "valid": job.status == "COMPLETED" and data_errors == 0,
    }

    rows = [
        {
            **keys,
            "operation": s["operation"],
            "ior_version": data.get("Version"),
            "num_tasks": s["numTasks"],
            "tasks_per_node": s["tasksPerNode"],
            "transfer_bytes": s["transferSize"],
            "transfer_mib": s["transferSize"] // MIB if s["transferSize"] % MIB == 0 else s["transferSize"] / MIB,
            "block_bytes": s["blockSize"],
            "repetitions": s["completedRepetitions"],
            "bw_mean_mib_s": s["bwMeanMIB"],
            "bw_min_mib_s": s["bwMinMIB"],
            "bw_max_mib_s": s["bwMaxMIB"],
            "bw_std_mib_s": s["bwStdMIB"],
            "bw_mean_gib_s": s["bwMeanMIB"] / 1024,
            "bw_min_gib_s": s["bwMinMIB"] / 1024,
            "bw_max_gib_s": s["bwMaxMIB"] / 1024,
            "ops_mean_per_s": s["OPsMean"],
            "mean_time_s": s["MeanTime"],
        }
        for s in data.get("summary", [])
    ]
    return {"ior": rows} if rows else None
