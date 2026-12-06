#!/usr/bin/env bash
set -euo pipefail

PKG="${PKG:-quorum_arena}"
if [ "$PKG" = "quorumarena" ]; then
  PKG="quorum_arena"
fi
N="${N:-500}"
EPISODES="${EPISODES:-10000}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

QA_DIR="$REPO_ROOT/audit/qa"
mkdir -p "$QA_DIR"

PY="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "[1/7] Verifying existing test SHA-256 snapshot..."
shasum -a 256 -c audit/test_hashes.txt | tee "$QA_DIR/test_hashes_before.log"

echo "[2/7] Recording environment metadata..."
git rev-parse HEAD > "$QA_DIR/git_hash.txt"
if "$PY" -m pip --version >/dev/null 2>&1; then
  "$PY" -m pip freeze > "$QA_DIR/pip_freeze.txt"
else
  uv pip freeze --python "$PY" > "$QA_DIR/pip_freeze.txt"
fi

cat > "$QA_DIR/commands.txt" <<EOF
shasum -a 256 -c audit/test_hashes.txt
$PY -m ruff check src tests scripts audit
$PY -m mypy src
$PY -m pytest --junitxml=audit/qa/junit.xml --cov=$PKG --cov-report=xml:audit/qa/coverage.xml --cov-report=term-missing -v
$PY scripts/run_qa_task1.py --oracle-seeds $N --perf-episodes $EPISODES
EOF

echo "[3/7] Running ruff..."
"$PY" -m ruff check src tests scripts audit 2>&1 | tee "$QA_DIR/ruff.log"

echo "[4/7] Running mypy..."
"$PY" -m mypy src 2>&1 | tee "$QA_DIR/mypy.log"

echo "[5/7] Running pytest with JUnit XML & coverage XML..."
"$PY" -m pytest \
  --junitxml="$QA_DIR/junit.xml" \
  --cov="$PKG" \
  --cov-report="xml:$QA_DIR/coverage.xml" \
  --cov-report=term-missing \
  -v 2>&1 | tee "$QA_DIR/pytest.log"

echo "[6/7] Running Task 1 QA evidence collector (N=$N, EPISODES=$EPISODES)..."
PYTHONPATH="$REPO_ROOT" "$PY" scripts/run_qa_task1.py --oracle-seeds "$N" --perf-episodes "$EPISODES" 2>&1 | tee "$QA_DIR/task1_run.log"

echo "[7/7] Re-verifying existing test SHA-256 snapshot..."
shasum -a 256 -c audit/test_hashes.txt | tee "$QA_DIR/test_hashes_after.log"

echo "audit/quality.sh completed successfully."
