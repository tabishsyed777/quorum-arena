#!/usr/bin/env python3
"""Run linting, type-checking, and pytest for a phase and store audit artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def hash_tests_dir(tests_dir: Path) -> dict[str, str]:
    """Compute SHA-256 hashes of all files under tests/ sorted by relative path."""
    hashes: dict[str, str] = {}
    if not tests_dir.exists():
        return hashes
    for path in sorted(p for p in tests_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        rel = path.relative_to(tests_dir.parent).as_posix()
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def write_hashes(hashes: dict[str, str], out_path: Path) -> None:
    lines = [f"{digest}  {rel}" for rel, digest in sorted(hashes.items())]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def parse_junit(junit_path: Path) -> dict[str, int]:
    if not junit_path.exists():
        return {"tests": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    passed = max(0, tests - failures - errors - skipped)
    return {
        "tests": tests,
        "passed": passed,
        "failed": failures + errors,
        "errors": errors,
        "skipped": skipped,
    }


def parse_coverage(cov_path: Path) -> float:
    if not cov_path.exists():
        return 0.0
    tree = ET.parse(cov_path)
    root = tree.getroot()
    return round(float(root.attrib.get("line-rate", 0.0)) * 100.0, 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--pytest-args", nargs="*", default=[])
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    audit_dir = repo / "audit" / f"phase_{args.phase}"
    audit_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    before_hashes = hash_tests_dir(repo / "tests")
    write_hashes(before_hashes, audit_dir / "tests_sha256_before.txt")

    git_res = run_cmd(["git", "rev-parse", "HEAD"], repo)
    (audit_dir / "git_hash.txt").write_text(git_res.stdout.strip() + "\n", encoding="utf-8")

    pip_res = run_cmd([py, "-m", "pip", "freeze"], repo)
    (audit_dir / "pip_freeze.txt").write_text(pip_res.stdout, encoding="utf-8")

    commands: list[list[str]] = [
        [py, "-m", "ruff", "check", "src", "tests", "scripts"],
        [py, "-m", "mypy", "src"],
        [
            py,
            "-m",
            "pytest",
            f"--junitxml={audit_dir / 'junit.xml'}",
            "--cov=quorum_arena",
            f"--cov-report=xml:{audit_dir / 'coverage.xml'}",
            "-v",
            *args.pytest_args,
        ],
    ]
    (audit_dir / "commands.txt").write_text(
        "\n".join(" ".join(c) for c in commands) + "\n", encoding="utf-8"
    )

    ruff_res = run_cmd(commands[0], repo)
    (audit_dir / "ruff.log").write_text(ruff_res.stdout + ruff_res.stderr, encoding="utf-8")

    mypy_res = run_cmd(commands[1], repo)
    (audit_dir / "mypy.log").write_text(mypy_res.stdout + mypy_res.stderr, encoding="utf-8")

    pytest_res = run_cmd(commands[2], repo)
    (audit_dir / "pytest_raw.log").write_text(
        pytest_res.stdout + pytest_res.stderr, encoding="utf-8"
    )

    after_hashes = hash_tests_dir(repo / "tests")
    write_hashes(after_hashes, audit_dir / "tests_sha256_after.txt")

    modified = sum(
        1
        for k in set(before_hashes) | set(after_hashes)
        if before_hashes.get(k) != after_hashes.get(k)
    )
    junit_stats = parse_junit(audit_dir / "junit.xml")
    cov_pct = parse_coverage(audit_dir / "coverage.xml")

    summary = {
        "phase": args.phase,
        "git_head_before_commit": git_res.stdout.strip(),
        "ruff_exit": ruff_res.returncode,
        "mypy_exit": mypy_res.returncode,
        "pytest_exit": pytest_res.returncode,
        "junit": junit_stats,
        "line_coverage_pct": cov_pct,
        "tests_modified_after_snapshot": modified,
    }
    (audit_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if (ruff_res.returncode == 0 and mypy_res.returncode == 0 and pytest_res.returncode == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
