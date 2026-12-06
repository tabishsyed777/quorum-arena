#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "NOT RUN: Docker daemon is not running or docker CLI is unavailable."
  exit 0
fi

echo "[1/3] Building Docker image quorum-arena:audit..."
docker build -t quorum-arena:audit .

echo "[2/3] Running pytest inside Docker container..."
docker run --rm quorum-arena:audit pytest -q

echo "[3/3] Comparing Docker trajectory hashes with host subprocess..."
HOST_HASH="$(.venv/bin/python -c '
from pathlib import Path
import tempfile
from quorum_arena.envs import GridLockEnv
from quorum_arena.core import ReplayLogger
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "t.jsonl"
    e = GridLockEnv(replay_path=p)
    e.reset(seed=42, difficulty=2, num_agents=4)
    while not e.is_done:
        e.step({a: e.step_count % 2 for a in e.agent_ids})
    print(e._replay.finalize(e.get_score()))
    e.close()
')"

DOCKER_HASH="$(docker run --rm quorum-arena:audit python -c '
from pathlib import Path
import tempfile
from quorum_arena.envs import GridLockEnv
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "t.jsonl"
    e = GridLockEnv(replay_path=p)
    e.reset(seed=42, difficulty=2, num_agents=4)
    while not e.is_done:
        e.step({a: e.step_count % 2 for a in e.agent_ids})
    print(e._replay.finalize(e.get_score()))
    e.close()
')"

echo "HOST_HASH:   $HOST_HASH"
echo "DOCKER_HASH: $DOCKER_HASH"
test "$HOST_HASH" = "$DOCKER_HASH"
echo "Docker determinism check PASSED."
