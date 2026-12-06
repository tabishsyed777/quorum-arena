# Contributing to QuorumArena

Thank you for contributing to **QuorumArena**! To preserve benchmark integrity and reproducibility, all pull requests must satisfy the standards below.

## Development Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,logging]"
```

## Mandatory Quality & Verification Checks

Before opening a pull request, run:

```bash
.venv/bin/python scripts/run_phase_audit.py --phase dev
```

This verifies:
1. **Linting (`ruff`)**: Zero errors across `src/`, `tests/`, and `scripts/`.
2. **Strict Typing (`mypy --strict`)**: Zero type errors across `src/quorum_arena/`.
3. **Tests (`pytest` + `hypothesis` + `pytest-randomly`)**: All tests pass under randomized execution order.
4. **Non-Circularity**: Scorer and engine tests must derive expected metrics independently from public state or independent analytical formulas—never by comparing an engine against its own internal ground-truth fields.
5. **Determinism**: Any new environment or wrapper must pass cross-process `ReplayPlayer.verify()` under varying `PYTHONHASHSEED` values.
6. **Score Integrity**: Scores must depend strictly on engine state (`Scorer.score(state, scenario)`), never on agent outputs or `CommChannel` payloads.
