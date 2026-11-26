#!/usr/bin/env bash
# One-command pre-submission gate: tests, dashboard build, judge's repo scan, live server + official schema validator,
# and the local replica of the automated judge. Run from the repo root with the venv active.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "== python tests";            $PY -m pytest -q
echo "== dashboard tests + build"; (cd dashboard && npx vitest run && npm run build >/dev/null && echo "build ok")
echo "== judge repo scan (clean export of tracked files)"
TMP=$(mktemp -d); git ls-files -co --exclude-standard | while read -r f; do mkdir -p "$TMP/$(dirname "$f")"; cp "$f" "$TMP/$f"; done
$PY -c "from monsoon_r1.repo_scan import scan; import json,sys; r=scan('$TMP'); print(json.dumps({k:r[k] for k in ('points','flags','health')}, indent=1)); sys.exit(0 if r['points']==15 else 1)"
rm -rf "$TMP"
echo "== live server + official schema validator"
$PY serve.py --port 8011 >/tmp/serve-check.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -sf -X POST localhost:8011/health >/dev/null && break; sleep 1; done
curl -s -X POST localhost:8011/health; echo
$PY -m monsoon_r1.schema_validator http://localhost:8011
echo "== local judge (held-out 2020-21)"
$PY -m eval.score_local --random 60
