# Native macOS and fresh-download verification

**Untested on macOS.** Run this on the MacBook Air from a private, local copy of the final-audit source. Include the reviewed working files if changes remain uncommitted. Keep the current checkout untouched. Use native Terminal, a Python 3.12 installation for this Mac's architecture and an internet connection. Do not use a Windows virtual environment or copy a fitted model.

## Create an isolated copy

Start at the project root in zsh. The copy includes reference manifests and expected outputs, without downloaded fixtures. Run one block at a time and stop at any error.

```zsh
sw_vers
uname -m
python3.12 -c 'import platform,sys; print(platform.machine(),sys.version)'
work=$(mktemp -d)
mkdir "$work/source"
rsync -a --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='.ruff_cache' --exclude='graphify-out' \
  --exclude='data/raw' --exclude='data/processed' --exclude='models/*.joblib' \
  --exclude='*.egg-info' ./ "$work/source/"
mkdir -p "$work/expected"
cp data/raw/openfootball/manifest.json "$work/expected/ucl.json"
cp data/raw/football_json/manifest.json "$work/expected/domestic.json"
cd "$work/source"
mv reports "$work/expected/reports"
mkdir -p reports/{metrics,figures} data/{processed,raw} models
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pip check
python -c 'import platform,xgboost; print(platform.machine(),xgboost.__version__)'
```

On Apple silicon both architecture checks should say arm64. Intel Macs should report x86_64. If the import fails specifically for missing libomp, use a matching native Homebrew installation and `brew install libomp`, then retry. See [XGBoost macOS guidance](https://xgboost.readthedocs.io/en/release_3.2.0/build.html). Record unavailable wheels or version failures. Do not silently replace the lock.

## Rebuild and compare

```zsh
set -o pipefail
/usr/bin/time -l python -m ucl_predictor.pipeline 2>&1 | tee "$work/build.log"
python - <<'PY'
from pathlib import Path
import hashlib, json
import pandas as pd

expected = Path('../expected')
for folder, label, n in [('openfootball','ucl',30), ('football_json','domestic',94)]:
    base = Path('data/raw') / folder
    old = json.loads((expected / (label+'.json')).read_text())['files']
    new = json.loads((base / 'manifest.json').read_text())['files']
    assert old.keys() == new.keys() and len(old) == n, folder
    for key, meta in old.items():
        b = (base / key).read_bytes()
        assert meta['url'] == new[key]['url'], key
        assert len(b) == meta['bytes'], key
        assert hashlib.sha256(b).hexdigest() == meta['sha256'] == new[key]['sha256'], key
    print(folder, n, 'hashes matched')
for name,n in [('matches_clean',1997),('domestic',30658),('features',1997)]:
    assert len(pd.read_parquet('data/processed/'+name+'.parquet')) == n, name
for pattern,count in [('metrics/*.csv',14),('figures/fig*.*',12)]:
    files = list((expected/'reports').glob(pattern))
    assert len(files) == count
    for f in files:
        g = Path('reports') / f.relative_to(expected/'reports')
        if f.suffix == '.csv':
            pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(g),
                                          check_exact=False, atol=1e-6, rtol=0)
        elif f.read_bytes() != g.read_bytes():
            print('Review visual difference:',g)
    print(pattern, count, 'checked')
PY
ruff check .
python -m pytest -q -rs | tee "$work/tests.log"
python -m streamlit run dashboard/app.py
```

Expect 40 tests, no skips and clean lint. Inspect all five tabs, change the clubs and historical season, confirm the history cutoff, and check for broken charts. Stop Streamlit with Control-C. Review all six PNG/PDF pairs against the originals, allowing for font and rendering differences only after inspection. Do not accept unexplained numerical differences. Record the OS, processor, Python version, source revision and uncommitted changes, test count, elapsed time, peak memory, digest checks and any differences. Keep logs private. A failed download leaves the live-network gate open.
