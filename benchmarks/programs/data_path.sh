# The rule for a data path, as tools/datapath.py holds it for the tools: absolute and outside /home, or under the
# cluster's data root SF_DATA. On fuse, /home is full and shared, and SF_DATA is /mnt/fuse4_data/tae. On ja, SF_DATA
# is /home/tae/sf_data, a volume of its own (benchmarks/cluster/gpu_env.sh:16,26).
# The installers make these folders, so the rule reads the text of the path and resolves no link. It refuses a path
# with an empty, "." or ".." part, so the text alone cannot leave the data root. An SF_DATA that is relative, has
# such a part, or holds all of /home opens nothing.

_data_path_plain() {   # absolute, with no empty, "." or ".." part
  [[ "$1" = /?* && "$1/" != *//* && "$1/" != */./* && "$1/" != */../* ]]
}

require_data_path() {   # exits 2 on a path that breaks the rule
  local path=${1%/} root=${SF_DATA:-}
  root=${root%/}
  _data_path_plain "$root" && [[ "/home" != "$root" && "/home" != "$root"/* ]] || root=
  if _data_path_plain "$path" && { [[ "$path" != /home && "$path" != /home/* ]] ||
       [[ -n "$root" && ( "$path" == "$root" || "$path" == "$root"/* ) ]]; }; then
    return 0
  fi
  echo "Use absolute paths outside /home, or under the data root SF_DATA: $1" >&2
  exit 2
}
