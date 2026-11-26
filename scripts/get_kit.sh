#!/usr/bin/env bash
# Downloads the official Round 1 team kit (wheel + training data) into data/ and installs the kit.
# Training-time only: the server never reads data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
gh release download v1.0.0 -R OfficialAbhinavSingh/yug-monsoon-kit -D data --clobber \
  -p 'india_climate_train.nc' -p 'stats.json' -p 'SHA256SUMS.txt' -p 'monsoon_r1_kit-1.0.0-py3-none-any.whl'
(cd data && (sha256sum -c SHA256SUMS.txt --ignore-missing 2>/dev/null || shasum -a 256 -c SHA256SUMS.txt --ignore-missing))
python -m pip install --quiet data/monsoon_r1_kit-1.0.0-py3-none-any.whl
