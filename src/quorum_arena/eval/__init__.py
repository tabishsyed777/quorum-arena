"""Evaluation metrics, ablations, and exploit auditing utilities for QuorumArena."""

from quorum_arena.eval.ablations import PairedComparison, paired_compare, run_all_ablations
from quorum_arena.eval.audit_exploits import ExploitAuditReport, audit_policy_exploits
from quorum_arena.eval.metrics import (
    PolicyBenchmarkRow,
    compute_exploitability_proxy,
    compute_pairwise_elo,
    evaluate_with_donothing_baseline,
)

__all__ = [
    "ExploitAuditReport",
    "PairedComparison",
    "PolicyBenchmarkRow",
    "audit_policy_exploits",
    "compute_exploitability_proxy",
    "compute_pairwise_elo",
    "evaluate_with_donothing_baseline",
    "paired_compare",
    "run_all_ablations",
]
