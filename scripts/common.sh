# Sourced by every script. Reads cluster.env and the chosen profile; defines the ssh helpers.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CLUSTER_ENV=${CLUSTER_ENV:-$ROOT/cluster.env}   # point CLUSTER_ENV at another file to drive a second cluster
[ -f "$CLUSTER_ENV" ] || { echo "missing $CLUSTER_ENV (copy cluster.env.example to cluster.env and edit it)" >&2; exit 2; }
# shellcheck disable=SC1091
source "$CLUSTER_ENV"
NNODES=${#NODES[@]}
[ "$NNODES" -eq 4 ] || { echo "this recipe is tensor-parallel over exactly 4 nodes; cluster.env lists $NNODES" >&2; exit 2; }
PROFILE=${PROFILE:-$ROOT/profiles/recommended.env}
on() { local n=$1; shift; ssh "${SSH_OPTS[@]}" "$n" "$@"; }
