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

# CounterFact (Meng et al., 2022), original ROME release; fallback data (DEVIATIONS.md 2026-12-01).
CF_URL=https://rome.baulab.info/data/dsets/counterfact.json
CF_SHA=d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f
mkdir -p data/counterfact
if [ ! -f data/counterfact/counterfact.json ]; then
  curl -sSfL -o data/counterfact/counterfact.json "$CF_URL"
fi
echo "$CF_SHA  data/counterfact/counterfact.json" | sha256sum -c -
