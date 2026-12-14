#!/usr/bin/env bash
# Show the progress of an IO500 job of this SbatchMan project. Read-only.
#
#   ./check_run.sh                # the newest job
#   ./check_run.sh <job folder>   # SbatchMan/experiments/<cluster>/<config>/<tag>/<timestamp>/

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

job_dir=${1:-$(ls -d SbatchMan/experiments/*/*/*/*/ 2>/dev/null | awk -F/ '{print $(NF-1), $0}' | sort | tail -1 | cut -d' ' -f2-)}
result=$job_dir/io500-results/result.txt
if [[ ! -f $result ]]; then
    echo "No result.txt in '$job_dir': IO500 has not started there"
    exit 1
fi

echo "Job folder: $job_dir"
squeue --me -o "%.10i %.8P %.8T %.10M %.10l %.5D %R"
quota -s 2>/dev/null | tail -1 | awk '{print "Home quota: " $1 " used, soft limit " $2 ", hard limit " $3}'
echo

# Standard mode has 13 phases; extended mode adds 5
total=13
[[ $job_dir == *_extended/* ]] && total=18

awk -v now="$(date +%s)" -v total="$total" '
    /^\[/        { section = substr($0, 2, length($0) - 2); next }
    /^t_start/   { if (section != "timestamp") { start[section] = $3 " " $4; order[++n] = section } }
    /^score/     { score[section] = $3 }
    /^t_delta/   { seconds[section] = $3 }
    /^t_end/     { finished[section] = 1 }
    /ERROR INVALID/ { sub(/^; ERROR INVALID /, ""); reasons[++r] = section ": " $0 }
    END {
        printf "%-22s %-9s %12s %-7s %9s\n", "Phase", "State", "Score", "Unit", "Seconds"
        for (i = 1; i <= n; i++) {
            s = order[i]
            unit = (s ~ /^ior/) ? "GiB/s" : "kIOPS"
            if (finished[s]) {
                done_count++
                printf "%-22s %-9s %12.3f %-7s %9.0f\n", s, "done", score[s], unit, seconds[s]
            } else {
                t = start[s]; gsub(/[-:]/, " ", t)
                printf "%-22s %-9s %12s %-7s %9.0f\n", s, "running", "", "", now - mktime(t)
            }
        }
        printf "\n%d of %d phases finished\n", done_count, total
        if (r == 0) print "Invalid reasons so far: none"
        else { print "Invalid reasons so far:"; for (i = 1; i <= r; i++) print "  " reasons[i] }
    }' "$result"

if [[ -s $job_dir/io500-results/result_summary.txt ]]; then
    grep -E '^\[SCORE' "$job_dir/io500-results/result_summary.txt"
fi
