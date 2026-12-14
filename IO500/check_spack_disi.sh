#!/usr/bin/env bash
# Show the state of the DISI Spack build. Read-only: it builds and changes nothing.
# Run it on the login node or inside the build job. Exits 0 only when the stack is complete.
#
#   ./check_spack_disi.sh            # environment iobench
#   ./check_spack_disi.sh <env>

env_name=${1:-iobench}
# Where Spack is installed: $SPACK_ROOT when it is set, otherwise $HOME/spack (the rule of env_disi.sh)
spack_bin=${SPACK_ROOT:-$HOME/spack}/bin/spack
export SPACK_PYTHON=/usr/bin/python3    # the EasyBuild Python modules crash

if ! env_dir=$("$spack_bin" location -e "$env_name" 2>/dev/null </dev/null); then
    echo "NOT STARTED: Spack environment '$env_name' does not exist"
    exit 1
fi

# A build in progress is a "spack install" process in one of your running jobs.
# The [s] stops the pattern from matching the srun command that carries it.
building=""
for job in $(squeue --me -h -t RUNNING -o %i); do
    found=$(timeout 30 srun --jobid="$job" --overlap -N1 -n1 --cpus-per-task=1 \
        pgrep -c -u "$USER" -f 'bin/[s]pack .*install' </dev/null 2>/dev/null)
    [[ ${found:-0} -gt 0 ]] && building+=" $job"
done
pgrep -u "$USER" -f 'bin/[s]pack .*install' >/dev/null && building+=" $(hostname -s)"

# Status of each package: "[+]" built, "[e]" external, anything else not installed.
spec=$("$spack_bin" -e "$env_name" spec -Il 2>/dev/null </dev/null)
read -r built external total < <(awk '
    NF > 2 && !seen[$2]++ { total++; if ($1 == "[+]") built++; if ($1 == "[e]") external++ }
    END { print built + 0, external + 0, total + 0 }' <<<"$spec")
missing=$((total - built - external))

# The view is what env_disi.sh and the jobs use.
view=$env_dir/.spack-env/view
absent=""
for tool in mpicc mpirun h5pcc pnetcdf-config nc-config darshan-config darshan-parser; do
    [[ -x $view/bin/$tool ]] || absent+=" $tool"
done
[[ -e $view/lib/libdarshan.so ]] || absent+=" libdarshan.so"

features=""
if [[ -x $view/bin/nc-config ]]; then
    for feature in parallel4 pnetcdf nczarr; do
        features+=" $feature=$("$view/bin/nc-config" --has-$feature)"
    done
fi

echo "Environment:     $env_name ($env_dir)"
echo "Build running:  ${building:- no}"
echo "Packages:        $built built, $external external, $missing not installed ($total total)"
echo "Missing in view:${absent:- nothing}"
echo "netCDF features:${features:- unknown}"
if ((missing > 0)); then
    echo "Not installed:"
    awk 'NF > 2 && $1 != "[+]" && $1 != "[e]" && !seen[$2]++ {
        sub(/^\^/, "", $3); sub(/[~+].*/, "", $3); print "  " $3 }' <<<"$spec"
fi
echo

if [[ -n $building ]]; then
    echo "BUILDING: spack install is still running in:$building"
elif ((total == 0)); then
    echo "NOT CONCRETIZED: run 'spack env activate $env_name' and 'spack concretize'"
elif ((missing > 0)); then
    echo "STOPPED: $missing of $total packages are not installed. To resume, inside a job:"
    echo "  . ~/spack/share/spack/setup-env.sh; spack env activate $env_name; spack install"
elif [[ -n $absent || -z $features || $features == *=no* ]]; then
    echo "INCOMPLETE: all packages are installed, but the view or a netCDF feature is wrong"
else
    echo "COMPLETE: all $total packages are installed and netCDF has every required feature"
    exit 0
fi
exit 1
