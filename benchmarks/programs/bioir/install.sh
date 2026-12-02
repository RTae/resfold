#!/usr/bin/env bash
# Install the public release and hash-pinned dependencies into one NEW environment.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ $# -eq 2 ]] || { echo "Usage: install.sh NEW_VENV CACHE" >&2; exit 2; }
VENV=$1
[[ "$VENV" = /* && ! -e "$VENV" && ! -L "$VENV" ]] || {
    echo "Use a new absolute environment outside /home. Existing environments stay unchanged" >&2; exit 2;
}
source "$HERE/env.sh" "$2"
VENV=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$VENV")
[[ "$VENV" != /home && "$VENV" != /home/* &&
   "$VENV" != "$BIOIR_SETUP_HOME_ROOT" && "$VENV" != "$BIOIR_SETUP_HOME_ROOT"/* &&
   ! -e "$VENV" && ! -L "$VENV" ]] || {
    echo "Use a new absolute environment outside /home. Existing environments stay unchanged" >&2; exit 2;
}
[[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]] || {
    echo "This lock requires Linux x86_64. Do not install it on another platform" >&2; exit 2;
}
UV=${UV:-uv}
"$UV" venv --python "${BIOIR_PYTHON:-3.12.13}" "$VENV"
"$VENV/bin/python" -c 'import platform,sys; assert sys.version_info[:2] == (3,12); lib,v=platform.libc_ver(); assert lib == "glibc" and tuple(map(int,v.split(".")[:2])) >= (2,34)'
"$UV" pip sync --python "$VENV/bin/python" --index-url https://pypi.org/simple \
    --require-hashes "$HERE/requirements-linux-x86_64.lock"
"$UV" pip check --python "$VENV/bin/python"
