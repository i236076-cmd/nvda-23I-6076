#!/usr/bin/env bash
# Usage: bash scripts/dvc_snapshot.sh v1   (initial snapshot = all but last 250 sessions)
#        bash scripts/dvc_snapshot.sh v2   (changed snapshot  = full development CSV)
# Keeps the full CSV at data/full/nvda_full.csv (git-ignored) and versions data/nvda.csv with DVC.
# DVC remote = ./dvc-storage, committed to git as a packaged cache so `dvc pull` works anywhere.
set -euo pipefail
V=${1:?v1 or v2}
mkdir -p data/full evidence
[ -f data/full/nvda_full.csv ] || cp data/nvda.csv data/full/nvda_full.csv
grep -qx '/full/' data/.gitignore 2>/dev/null || echo '/full/' >> data/.gitignore
[ -d .dvc ] || dvc init -q
dvc remote list | grep -q localstore || dvc remote add -d localstore ./dvc-storage
N=$(wc -l < data/full/nvda_full.csv)
if [ "$V" = v1 ]; then head -n $((N - 250)) data/full/nvda_full.csv > data/nvda.csv
else cp data/full/nvda_full.csv data/nvda.csv; fi
dvc add data/nvda.csv
dvc push
MD5=$(grep 'md5:' data/nvda.csv.dvc | awk '{print $3}')
SHA=$(sha256sum data/nvda.csv | awk '{print $1}')
ROWS=$(($(wc -l < data/nvda.csv) - 1)); LAST=$(tail -1 data/nvda.csv | cut -d, -f1)
python3 - "$V" "$MD5" "$SHA" "$ROWS" "$LAST" <<'PY'
import json, sys, pathlib
p = pathlib.Path("evidence/data_versions.json")
d = json.loads(p.read_text()) if p.exists() else {}
v, md5, sha, rows, last = sys.argv[1:]
d[f"data-{v}"] = {"path": "data/nvda.csv", "dvc_md5": md5, "file_sha256": sha, "rows": int(rows),
                  "last_date": last, "git_tag": f"data-{v}", "retrieve": f"git checkout data-{v} && dvc pull"}
p.write_text(json.dumps(d, indent=2))
PY
git add data/nvda.csv.dvc data/.gitignore .dvc .dvcignore dvc-storage evidence/data_versions.json 2>/dev/null || true
git add -f dvc-storage
git commit -m "Data snapshot $V: rows=$ROWS last=$LAST dvc_md5=$MD5"
git tag -f "data-$V"
echo "data-$V committed: md5=$MD5 rows=$ROWS last=$LAST"
