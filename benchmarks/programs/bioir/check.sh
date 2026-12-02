#!/usr/bin/env bash
# CPU preparation only. Publish project source before using this entry point on a cluster.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ $# -ge 3 ]] || { echo "Usage: check.sh REPOSITORY VENV CACHE [CPU check arguments]" >&2; exit 2; }
REPO=$(cd -- "$1" && pwd -P)
VENV=$2
CACHE=$3
shift 3
source "$HERE/env.sh" "$CACHE"
case "$(hostname -s)" in
    fuse*|yes|octave|ja[1-4])
        [[ -z "$(git -C "$REPO" status --porcelain)" ]] || {
            echo "Cluster CPU checks require clean, approved published project source" >&2; exit 2;
        }
        git -C "$REPO" merge-base --is-ancestor HEAD refs/remotes/origin/main || {
            echo "Publish and pin the approved project source before cluster CPU checks" >&2; exit 2;
        }
        ;;
esac
exec "$VENV/bin/python" "$REPO/tools/bioir_reference/model.py" --cache-root "$CACHE" "$@"
