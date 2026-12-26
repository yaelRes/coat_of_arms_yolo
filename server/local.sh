#!/usr/bin/env bash
# Start Compose with the already extracted collections on this Linux server.
set -euo pipefail
if (( $# > 1 )); then
  echo "Usage: bash server/local.sh [/path/to/extracted-collections]" >&2
  exit 2
fi
project=$(cd "$(dirname "$0")/.." && pwd -P)
chosen=$(realpath -e -- "${1:-$project/../../coa}")
if [[ ! -d "$chosen" || "$chosen" == / ]]; then
  echo "Pass the folder containing the extracted collections." >&2
  exit 2
fi
cd "$project"
echo "Read-only collection root: $chosen"
# Persist the same IDs for subsequent plain Compose commands. Never replace
# an existing project environment file or a symlink.
if [[ ! -e .env && ! -L .env && "$chosen" != *"'"* && "$chosen" != *$'\n'* ]]; then
  (umask 077
   set -C
   printf "COA_SOURCE='%s'\nTRAIN_UID=%s\nTRAIN_GID=%s\n" \
     "$chosen" "$(id -u)" "$(id -g)" > .env)
fi
COA_SOURCE="$chosen" TRAIN_UID="$(id -u)" TRAIN_GID="$(id -g)" \
  docker compose up -d --build
