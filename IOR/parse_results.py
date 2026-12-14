"""
Offline export of the IOR results (alternative to `sbatchman visualize`), through this folder's parser.py.
The table ior has one row per job and operation; see parser.py for its columns.

    python parse_results.py                      # active jobs of the current cluster
    python parse_results.py --archived           # also the jobs kept by `sbatchman archive`
    python parse_results.py --cluster leonardo   # jobs of another cluster in this project

Writes results/<table>_<cluster>.csv and, when pyarrow is available, the same table as parquet. Every
row keeps the parser's columns, including valid, experiment and campaign, for filtering afterwards; the
number of rows with valid = 0 is printed.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import sbatchman as sbm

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
    tables = {}
    for job in sbm.jobs_list(cluster_name=cluster, from_active=True, from_archived=args.archived):
        for name, rows in (parse(job) or {}).items():
            tables.setdefault(name, []).extend(rows)

    if not tables:
        print("No completed jobs found.")
        return
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        out = OUT_DIR / f"{name}_{cluster}.csv"
        frame.to_csv(out, index=False)
        invalid = int((~frame["valid"].astype(bool)).sum()) if "valid" in frame else 0
        print(f"Written {len(rows)} rows to {out}, of which {invalid} with valid = 0 (filter on valid before comparing)")
        try:
            frame.to_parquet(OUT_DIR / f"{name}_{cluster}.parquet")
        except ImportError as error:
            print(f"Parquet export skipped ({error})")


if __name__ == "__main__":
    main()
