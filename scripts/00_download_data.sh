#!/usr/bin/env bash
# Fetch the LRE relations data at the pinned commit (see configs/relations.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=1b9ec3cf2b8368e42bde7e80fcef384312a6ec07
if [ ! -d data/relations_repo ]; then
  git clone -q https://github.com/evandez/relations data/relations_repo
fi
git -C data/relations_repo fetch -q --depth 1 origin "$COMMIT" || true
git -C data/relations_repo checkout -q "$COMMIT"
echo "LRE relations at $(git -C data/relations_repo rev-parse HEAD)"
ls data/relations_repo/data/factual | wc -l
