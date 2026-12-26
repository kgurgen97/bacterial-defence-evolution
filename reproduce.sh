#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

missing=0
while IFS= read -r file; do
    if [ ! -s "inputs/$file" ]; then
        echo "Missing input: inputs/$file" >&2
        missing=1
    fi
done < inputs.txt
if [ "$missing" -ne 0 ]; then
    echo "See README.md for the required study inputs." >&2
    exit 1
fi
mkdir -p results figures

python scripts/scores.py > results/scores.txt
python scripts/tree.py
python scripts/analysis.py > results/run.txt
python scripts/regime.py
python scripts/extension.py > results/extension.txt
python scripts/branches.py > results/branches.txt
python scripts/taxonomy.py > results/taxonomy.txt
python scripts/covariance.py
python scripts/panels.py
python scripts/index_tables.py
