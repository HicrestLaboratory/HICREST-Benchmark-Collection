#!/usr/bin/env bash
set -euo pipefail
while getopts "o:m:t:b:f:" opt; do
  case $opt in
    o) output_file="$OPTARG" ;;
    m) mem="$OPTARG" ;;
    t) total_mem="$OPTARG" ;;
    b) hpl_NBs="$OPTARG" ;;
    f) memory_fraction="$OPTARG" ;;
    *) echo "Usage: $0 [-o output_file] [-m mem_per_node | -t total_memory_gb] [-b NBs] [-f memory_fraction] <nodes> <tasks>" && exit 1 ;;
  esac
done
shift $((OPTIND - 1))

if [ $# -lt 2 ]; then
  echo "Usage: $0 [-o output_file] [-m mem_per_node | -t total_memory_gb] [-b NBs] [-f memory_fraction] <nodes> <tasks>"
  echo "  nodes = number of nodes"
  echo "  tasks = total MPI tasks (P * Q grid)"
  echo "  -o output_file = path to the output file (default: ./HPL.dat)"
  echo "  -m mem_per_node = memory per node in GB (default: 0.5)"
  echo "  -t total_memory_gb = total memory represented by all cores"
  echo "  -b NBs = comma-separated block sizes (default: 64)"
  echo "  -f memory_fraction = fraction of memory used by the matrix (default: 1.0)"
  exit 1
fi

nodes=$1
tasks=$2

output_file=${output_file:-"./HPL.dat"}
mem=${mem:-"0.5"} # GB per node
total_mem=${total_mem:-}
hpl_NBs=${hpl_NBs:-"64"}
memory_fraction=${memory_fraction:-"1.0"}

# -------------------------
# Fixed parameters
# -------------------------
hpl_threshold=16.0
hpl_PFACT=2
hpl_NBMIN=4
hpl_NDIV=2
hpl_RFACT=2
hpl_BCAST=1
hpl_DEPTH=0
hpl_SWAP=2
hpl_swapping_threshold=64
hpl_L1=0
hpl_U=0
hpl_equilibration=1
hpl_memory_alignment=8
hpl_PMAP=0

# -------------------------
# Derived parameters
# -------------------------
if [[ -z "$total_mem" ]]; then
  total_mem=$(awk "BEGIN {print $mem * $nodes}")
fi

IFS=, read -ra NB_VALUES <<< "$hpl_NBs"
for NB in "${NB_VALUES[@]}"; do
  if ! [[ "$NB" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: invalid block size '$NB' in '$hpl_NBs'." >&2
    exit 1
  fi
done

# Compute N (rounded to multiple of NB)
N=$(python3 - <<EOF
import math
totalmem = $total_mem
fraction = $memory_fraction
NBs = [int(value) for value in "$hpl_NBs".split(",")]
max_N = int(math.sqrt(totalmem * (1024**3) * fraction / 8.0))
alignment = math.lcm(*NBs)
N = max_N // alignment * alignment
if N <= 0:
    raise SystemExit("memory target is too small for the requested block sizes")
print(N)
EOF
)

# Compute a "nice" process grid (P, Q) from tasks
read P Q <<< $(python3 - <<EOF
import math
tasks = $tasks
divs = sorted([d for d in range(1, tasks+1) if tasks % d == 0])
mid = len(divs) // 2
calc_Q = divs[mid]
calc_P = tasks // calc_Q
print(f"{calc_P} {calc_Q}")
EOF
)

# -------------------------
# Generate HPL.dat
# -------------------------
cat > "$output_file" <<EOF
HPLinpack benchmark input file
Innovative Computing Laboratory, University of Tennessee
HPL.out      output file name (if any)
6            device out (6=stdout,7=stderr,file)
1            # of problems sizes (N)
$N
${#NB_VALUES[@]}            # of NBs
${NB_VALUES[*]}
$hpl_PMAP       PMAP process mapping (0=Row-,1=Column-major)
1            # of process grids (P x Q)
$P          Ps
$Q          Qs
$hpl_threshold  threshold
1            # of panel fact
$hpl_PFACT      PFACTs (0=left, 1=Crout, 2=Right)
1            # of recursive stopping criterium
$hpl_NBMIN      NBMINs (>= 1)
1            # of panels in recursion
$hpl_NDIV       NDIVs
1            # of recursive panel fact.
$hpl_RFACT      RFACTs (0=left, 1=Crout, 2=Right)
1            # of broadcast
$hpl_BCAST      BCASTs (0=1rg,1=1rM,2=2rg,3=2rM,4=Lng,5=LnM)
1            # of lookahead depth
$hpl_DEPTH      DEPTHs (>=0)
$hpl_SWAP       SWAP (0=bin-exch,1=long,2=mix)
$hpl_swapping_threshold   swapping threshold
$hpl_L1         L1 in (0=transposed,1=no-transposed) form
$hpl_U          U  in (0=transposed,1=no-transposed) form
$hpl_equilibration    Equilibration (0=no,1=yes)
$hpl_memory_alignment  memory alignment in double (> 0)
EOF

echo "Generated DAT file ($output_file) with N=$N, NBs=${hpl_NBs}, P=$P, Q=$Q"
