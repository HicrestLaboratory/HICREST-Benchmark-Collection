"""
Offline export of IO500 results (alternative to `sbatchman visualize`), through this folder's parser.py.

    python parse_results.py                      # active jobs of the current cluster
    python parse_results.py --archived           # also the jobs kept by `sbatchman archive`
    python parse_results.py --cluster leonardo   # jobs of another cluster in this project

Writes, for the chosen cluster:
    results/io500_<cluster>.parquet         collection format (common/import_export.py):
                                            metadata = io500 row, dataframes = phases, ranks
    results/io500_<cluster>_<table>.csv     one CSV per table (io500, io500_phases, io500_ranks)

Every row keeps the parser's columns, including valid and campaign, so invalid runs and archived
campaigns can be filtered after the export. The number of invalid runs is printed.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import sbatchman as sbm

sys.path.append(str(Path(__file__).parent.parent / "common"))
sys.path.insert(0, str(Path(__file__).parent))
from parser import parse  # noqa: E402  (this folder's parser.py)

OUT_DIR = Path("results")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archived", action="store_true",
                    help="also parse the jobs moved into SbatchMan/archive by `sbatchman archive`")
    ap.add_argument("--cluster", metavar="NAME",
                    help="export the jobs of this cluster (default: the current one, from sbatchman set-cluster-name)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cluster = args.cluster or sbm.get_cluster_name()
    jobs = sbm.jobs_list(cluster_name=cluster, from_active=True, from_archived=args.archived)

    tables = {"io500": [], "io500_phases": [], "io500_ranks": []}
    pairs = []
    for j in jobs:
        res = parse(j)
        if not res:
            continue
        print(f"[parsed] {j.tag:35s} {j.config_name:35s} "
              f"score={res['io500'].get('score_total')} valid={res['io500'].get('valid')}")
        tables["io500"].append(res["io500"])
        tables["io500_phases"].extend(res["io500_phases"])
        tables["io500_ranks"].extend(res.get("io500_ranks", []))
        pairs.append((
            res["io500"],
            {
                "phases": pd.DataFrame(res["io500_phases"]),
                "ranks": pd.DataFrame(res.get("io500_ranks", [])),
            },
        ))

    if not pairs:
        print("No completed IO500 jobs found.")
        return

    invalid = sum(1 for row in tables["io500"] if not row.get("valid"))
    print(f"{len(tables['io500'])} runs, of which {invalid} invalid: kept in the export with valid = 0, "
          "so filter on valid before comparing scores")
    for name, rows in tables.items():
        if rows:
            out = OUT_DIR / f"io500_{cluster}_{name}.csv"
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"Written {len(rows)} rows to {out}")

    try:
        import import_export
        # parquet metadata is JSON: keep it to plain scalars
        clean_pairs = [({k: v for k, v in m.items() if v is None or isinstance(v, (str, int, float, bool))}, d)
                       for m, d in pairs]
        import_export.write_multiple_to_parquet(clean_pairs, OUT_DIR / f"io500_{cluster}.parquet")
    except ImportError as e:
        print(f"Parquet export skipped ({e}); install common/requirements_parsing.txt")


if __name__ == "__main__":
    main()
