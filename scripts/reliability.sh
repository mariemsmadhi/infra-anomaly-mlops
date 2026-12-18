#!/usr/bin/env bash
# Bounded reliability suite for explicitly allowlisted, tagged Vagrant lab VMs.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/reliability.sh --dry-run --target web01 --target db01
  scripts/reliability.sh --execute --allow-target web01 --target web01 [options]

Scenarios: normal, cpu, memory, disk, network, exporter_loss. API outage is planned
but requires a separately isolated API lab and is intentionally not executed here.
Live runs require both --execute and a matching --allow-target for every target.
EOF
}

MODE=""
DURATION=60
COOLDOWN=180
TARGETS=()
ALLOWLIST=()
while (($#)); do
    case "$1" in
        --dry-run|--execute) MODE="${1#--}" ;;
        --target) TARGETS+=("${2:?missing target}"); shift ;;
        --allow-target) ALLOWLIST+=("${2:?missing allowlisted target}"); shift ;;
        --duration) DURATION="${2:?missing duration}"; shift ;;
        --cooldown) COOLDOWN="${2:?missing cooldown}"; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[[ "$MODE" == dry-run || "$MODE" == execute ]] || { usage >&2; exit 2; }
((${#TARGETS[@]})) || { echo "At least one --target is required" >&2; exit 2; }
[[ "$DURATION" =~ ^[1-9][0-9]*$ ]] && ((DURATION <= 120)) || {
    echo "Duration must be between 1 and 120 seconds" >&2; exit 2;
}
[[ "$COOLDOWN" =~ ^[0-9]+$ ]] && ((COOLDOWN >= 180)) || {
    echo "Cooldown must be at least 180 seconds" >&2; exit 2;
}

SCENARIOS=(normal cpu memory disk network exporter_loss api_outage)
if [[ "$MODE" == dry-run ]]; then
    printf 'DRY RUN only; no Vagrant, VM, API or host command will run. duration=%ss cooldown=%ss\n' \
        "$DURATION" "$COOLDOWN"
    for target in "${TARGETS[@]}"; do
        [[ "$target" == web01 || "$target" == db01 ]] || {
            echo "Target is not in the lab allowlist: $target" >&2; exit 2;
        }
        for scenario in "${SCENARIOS[@]}"; do
            printf '%s,%s,planned\n' "$scenario" "$target"
        done
    done
    exit 0
fi

for target in "${TARGETS[@]}"; do
    [[ "$target" == web01 || "$target" == db01 ]] || {
        echo "Target is not in the lab allowlist: $target" >&2; exit 2;
    }
    [[ " ${ALLOWLIST[*]} " == *" $target "* ]] || {
        echo "Live target requires explicit --allow-target $target" >&2; exit 2;
    }
done

echo "API outage is dry-run-only until a separately isolated API lab exists."

for target in "${TARGETS[@]}"; do
    state=$(vagrant status "$target" --machine-readable | awk -F, '$3 == "state" {print $4}')
    [[ "$state" == "running" ]] || { echo "$target is not a running Vagrant VM" >&2; exit 2; }
    vagrant ssh "$target" -c 'test -f /etc/infra-anomaly-lab && command -v stress-ng >/dev/null && command -v tc >/dev/null && available=$(df --output=avail -Pk / | tail -1) && test "$available" -gt 2097152' >/dev/null || {
        echo "$target failed lab marker, tool or 2 GiB disk-reserve preflight" >&2; exit 2;
    }
done

for target in "${TARGETS[@]}"; do
    for scenario in normal cpu memory disk network exporter_loss; do
        echo "Running $scenario on $target for ${DURATION}s"
        case "$scenario" in
            normal) command="sleep $DURATION" ;;
            cpu) command="timeout --signal=TERM ${DURATION}s stress-ng --cpu 1 --cpu-load 90" ;;
            memory) command="timeout --signal=TERM ${DURATION}s stress-ng --vm 1 --vm-bytes 50% --vm-keep" ;;
            disk) command="f=/var/tmp/infra-anomaly-\$\$; free=\$(df -Pk / | awk 'NR==2 {print \$4}'); test \$free -gt 2097152; size=\$(((free - 2097152) * 1024 / 20)); trap 'sudo rm -f \$f' EXIT; sudo fallocate -l \$size \$f; sleep $DURATION" ;;
            network) command="dev=\$(ip -o route show default | awk 'NR==1 {print \$5}'); sudo tc qdisc add dev \$dev root netem delay 200ms loss 10%; trap 'sudo tc qdisc del dev \$dev root 2>/dev/null || true' EXIT; sleep $DURATION" ;;
            exporter_loss) command="sudo systemctl stop node_exporter; trap 'sudo systemctl start node_exporter' EXIT; sleep $DURATION" ;;
        esac
        vagrant ssh "$target" -c "$command"
        sleep "$COOLDOWN"
    done
done
