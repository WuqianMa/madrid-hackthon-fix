"""Core immutable data structures, scoring constants, and frozen configuration for joint assignment."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Chronological precondition kinds for AllocEntry
PRECOND_NONE = 0
PRECOND_REQUIRE_FULL = 1          # DUPLICATE_PAYMENT: item must already be fully cleared before txn t
PRECOND_REQUIRE_CLEARED_GE = 2    # RETURNED: item must already have consumed >= precond_val before txn t
PRECOND_REQUIRE_REMAINDER = 3     # Remainder clearing: consumed_before + amount in [total - 2, total]


@dataclass(frozen=True)
class AllocEntry:
    """Single item allocation within a settlement hypothesis."""
    item_idx: int
    amount_cents: int           # Reported positive amount in item currency (POLICIES.md §2)
    exception: str              # Official closed exception code or ""
    delta_consumed: int         # Signed change to item's consumed balance (+clear, -return, 0 duplicate)
    precond_kind: int = PRECOND_NONE
    precond_val: int = 0        # Used by PRECOND_REQUIRE_CLEARED_GE / PRECOND_REQUIRE_REMAINDER


@dataclass(frozen=True)
class Hypothesis:
    """Atomic settlement hypothesis covering 1 (single-txn) or >=2 (multi-txn) bank transactions."""
    hid: int
    txns: Tuple[int, ...]                       # Local txn indices covered by this hypothesis
    allocs: Tuple[Tuple[int, AllocEntry], ...]  # (local_txn_idx, AllocEntry) pairs
    category: str                               # Non-empty only when allocs is empty
    exc_cat: str                                # Exception for non-item row (e.g. UNIDENTIFIED)
    resources: Tuple[str, ...]                  # Unique external schedules consumed (RA, DD, PR, CHQ, CARD)
    tier: str                                   # Provenance label
    score: int                                  # Deterministic integer evidence/consistency weight
    is_multi_txn: bool = False
    is_abstain: bool = False


@dataclass
class SolverConfig:
    """Frozen hyperparameter & evidence-weight configuration (zero ML, zero golden tuning)."""
    # Operational bounds
    max_comp_txns: int = 80
    cp_sat_time_limit_s: float = 2.0
    subproblem_time_limit_s: float = 0.25
    uniqueness_check_time_limit_s: float = 0.08
    # Hypothesis enumeration caps
    max_same_amt_alts: int = 12
    max_subset_alts: int = 6
    max_subset_k: int = 8
    max_search_nodes: int = 3000
    # Episode synthesis bounds
    enable_multi_txn: bool = True
    enable_m1_split_partial: bool = True
    enable_m2a_ntom_partition: bool = True
    enable_m2b_partial_boundary: bool = True
    episode_max_gap_days: int = 35
    m1_max_gap_days: int = 60
    m2a_max_items: int = 32
    m2a_max_txns: int = 4
    m2b_max_items: int = 12
    # Adaptive graph (Condition E) bounds
    adaptive_quiet_gap_days: int = 14
    adaptive_max_episode_span_days: int = 45
    # Evidence-based integer weights (identical across A', B, C, D, E)
    w_t0_t1a_cat: int = 100000
    w_t1b_batch: int = 90000
    w_t15_ra: int = 85000
    w_t2_ref_exact: int = 60000
    w_t2_ref_clause: int = 62000
    w_t2_ref_cn_or_complete: int = 52000
    w_t2_ref_partial_or_dup: int = 40000
    w_t2_ref_overpay: int = 38000
    w_t3_service_month_pdf: int = 50000
    w_t3_service_month_inf: int = 48000
    w_t3_exact_k1: int = 35000
    w_t3_clause_k1: int = 32000
    w_t3_subset_k2p: int = 28000
    w_t3_fx_single: int = 30000
    w_t3_duplicate: int = 26000
    w_t3_single_partial: int = 20000
    w_t3_single_overpay: int = 18000
    w_m1_split_partial: int = 42000       # Covers 2 txns (21,000 per txn)
    w_m2a_per_txn: int = 24000            # Multiplied by K txns
    w_m2a_unique_bonus: int = 8000
    w_m2a_nonunique_penalty: int = 6000
    w_m2b_per_txn: int = 22000            # Multiplied by K txns
    w_m2b_ref_bonus: int = 10000
    w_abstain: int = 0
    # Tie-break & parsimony penalties
    fifo_rank_penalty: int = 100
    fifo_supermod_step: int = 5
    subset_card_penalty: int = 600
    subset_ambig_penalty: int = 1500

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save(self, path: str) -> str:
        d = self.to_dict()
        d["_config_sha256"] = self.sha256()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, sort_keys=True)
        return d["_config_sha256"]

    @classmethod
    def load(cls, path: str) -> "SolverConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d.pop("_config_sha256", None)
        return cls(**d)


@dataclass
class ComponentSolveTelemetry:
    """Per-component optimization telemetry."""
    method: str                 # SINGLETON, TU_MIN_COST_FLOW, CP_SAT, CP_SAT_FALLBACK
    status: str                 # OPTIMAL, FEASIBLE, TIMEOUT_FALLBACK, INFEASIBLE_FALLBACK
    n_txns: int
    n_items: int
    n_hyps: int
    n_multi_hyps: int
    objective: int
    best_bound: int
    optimality_gap: int
    wall_time_s: float
    date_span_days: int = 0
    n_heuristic_splits: int = 0
    omitted_cross_edges: int = 0
    changed_vs_greedy: int = 0

