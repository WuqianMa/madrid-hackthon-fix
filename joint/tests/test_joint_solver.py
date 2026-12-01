"""Synthetic counterexamples (Greedy fails vs. Joint succeeds) and mathematical invariant regression tests."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from episodes import EpisodeItem, EpisodeTxn, synthesize_multi_txn_hypotheses
from models import (
    PRECOND_NONE,
    PRECOND_REQUIRE_CLEARED_GE,
    PRECOND_REQUIRE_FULL,
    PRECOND_REQUIRE_REMAINDER,
    AllocEntry,
    Hypothesis,
    SolverConfig,
)
from optimizer import (
    _is_tu_min_cost_flow_compatible,
    _solve_cp_sat_component,
    _solve_tu_min_cost_flow,
    solve_greedy_over_hypotheses,
    solve_scope_joint,
)


def _abstain(hid: int, t: int) -> Hypothesis:
    return Hypothesis(
        hid=hid,
        txns=(t,),
        allocs=(),
        category="UNIDENTIFIED",
        exc_cat="UNIDENTIFIED",
        resources=(),
        tier="T4_abstain",
        score=0,
        is_multi_txn=False,
        is_abstain=True,
    )


class TestSyntheticCounterexamples(unittest.TestCase):
    """Six controlled synthetic counterexamples proving where chronological greedy fails and joint optimization succeeds."""

    def setUp(self) -> None:
        self.cfg = SolverConfig()

    def test_ce1_item_stealing_fifo_vs_referenced(self) -> None:
        """CE1: Unreferenced t0 steals I0 by FIFO; later t1 explicitly references I0.

        Items: I0=50000 (oldest), I1=50000 (newer).
        - t0 (day 1, unreferenced, 50000): candidates I0 (35000), I1 (34950), abstain (0).
        - t1 (day 5, explicit ref I0, 50000): candidates I0 (60000), abstain (0).
        Greedy picks t0->I0, forcing t1->UNIDENTIFIED (obj=35000).
        Joint (TU Min-Cost Flow!) picks t0->I1, t1->I0 (obj=94950, OPTIMAL).
        """
        items_total = {0: 50000, 1: 50000}
        hyps = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 50000, "", 50000)),), "", "", (), "T3_k1", 35000),
            Hypothesis(1, (0,), ((0, AllocEntry(1, 50000, "", 50000)),), "", "", (), "T3_k1", 34950),
            _abstain(2, 0),
            Hypothesis(3, (1,), ((1, AllocEntry(0, 50000, "", 50000)),), "", "", (), "T2_ref", 60000),
            _abstain(4, 1),
        ]
        g_sol, g_obj, _, _ = solve_greedy_over_hypotheses([0, 1], hyps, items_total, {}, set())
        self.assertEqual(g_obj, 35000)
        self.assertEqual(g_sol[0].allocs[0][1].item_idx, 0)
        self.assertTrue(g_sol[1].is_abstain)  # Greedy fails on t1!

        j_sol, _, _, tels = solve_scope_joint([0, 1], {0: 100, 1: 105}, hyps, items_total, {}, set(), self.cfg)
        self.assertEqual(len(tels), 1)
        self.assertEqual(tels[0].method, "TU_MIN_COST_FLOW")
        self.assertEqual(tels[0].status, "OPTIMAL")
        self.assertEqual(tels[0].objective, 94950)
        by_t = {h.txns[0]: h for h in j_sol}
        self.assertEqual(by_t[0].allocs[0][1].item_idx, 1)
        self.assertEqual(by_t[1].allocs[0][1].item_idx, 0)

    def test_ce2_subset_stealing_hypergraph(self) -> None:
        """CE2: t0 has two exact subsets {I0, I1} (older) and {I2, I3}; later t1 needs {I0, I4}.

        Greedy takes {I0, I1} for t0, starving t1 -> t1 abstains.
        Joint (CP-SAT hypergraph) assigns t0->{I2, I3} and t1->{I0, I4}.
        """
        items_total = {0: 1000, 1: 2000, 2: 1400, 3: 1600, 4: 2500}
        hyps = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 1000, "", 1000)), (0, AllocEntry(1, 2000, "", 2000))), "", "", (), "T3_sub", 27400),
            Hypothesis(1, (0,), ((0, AllocEntry(2, 1400, "", 1400)), (0, AllocEntry(3, 1600, "", 1600))), "", "", (), "T3_sub", 27200),
            _abstain(2, 0),
            Hypothesis(3, (1,), ((1, AllocEntry(0, 1000, "", 1000)), (1, AllocEntry(4, 2500, "", 2500))), "", "", (), "T3_sub", 27400),
            _abstain(4, 1),
        ]
        g_sol, g_obj, _, _ = solve_greedy_over_hypotheses([0, 1], hyps, items_total, {}, set())
        self.assertEqual(g_obj, 27400)
        self.assertTrue(g_sol[1].is_abstain)

        j_sol, _, _, tels = solve_scope_joint([0, 1], {0: 100, 1: 110}, hyps, items_total, {}, set(), self.cfg)
        self.assertEqual(tels[0].method, "CP_SAT")
        self.assertEqual(tels[0].status, "OPTIMAL")
        self.assertEqual(tels[0].objective, 54600)
        by_t = {h.txns[0]: h for h in j_sol}
        self.assertEqual({ae.item_idx for _, ae in by_t[0].allocs}, {2, 3})
        self.assertEqual({ae.item_idx for _, ae in by_t[1].allocs}, {0, 4})

    def test_ce3_m1_split_invoice_2to1_partial_and_remainder(self) -> None:
        """CE3: Unreferenced 2-to-1 split invoice among 3 open invoices (I0=100000, I1=150000, I2=200000).

        t0 = 60000 (day 5), t1 = 90000 (day 18): neither matches any invoice alone -> greedy abstains on BOTH.
        M1 synthesizes exact 2-to-1 split on I1 (60000 PARTIAL + 90000 remainder) -> CP-SAT solves BOTH!
        """
        items_total = {0: 100000, 1: 150000, 2: 200000}
        ep_items = {
            ("AR", "G1", "EUR"): [
                EpisodeItem(0, "ARI", 80, 110, 100000, 100000, "EUR", "INV0", ""),
                EpisodeItem(1, "ARI", 85, 115, 150000, 150000, "EUR", "INV1", ""),
                EpisodeItem(2, "ARI", 90, 120, 200000, 200000, "EUR", "INV2", ""),
            ]
        }
        ep_txns = [
            EpisodeTxn(0, 105, 60000, "EUR", "AR", "G1", 1.0, (), 0, False),
            EpisodeTxn(1, 118, 90000, "EUR", "AR", "G1", 1.0, (), 0, False),
        ]
        base_hyps = [_abstain(0, 0), _abstain(1, 1)]
        m_hyps, _, m_stats = synthesize_multi_txn_hypotheses(ep_txns, ep_items, 2, self.cfg)
        self.assertEqual(m_stats.get("m1_emitted"), 1)
        all_hyps = base_hyps + m_hyps

        # Greedy (single-txn only) abstains on both
        g_sol, g_obj, _, _ = solve_greedy_over_hypotheses([0, 1], base_hyps, items_total, {}, set())
        self.assertEqual(g_obj, 0)
        self.assertTrue(all(h.is_abstain for h in g_sol))

        # Joint selects M1 hypothesis
        j_sol, consumed, _, tels = solve_scope_joint([0, 1], {0: 105, 1: 118}, all_hyps, items_total, {}, set(), self.cfg)
        self.assertEqual(len(j_sol), 1)
        self.assertEqual(j_sol[0].tier, "M1_split_partial_2to1")
        self.assertEqual(tels[0].status, "OPTIMAL")
        self.assertEqual(consumed[1], 150000)
        self.assertEqual(j_sol[0].allocs[0][1].exception, "PARTIAL")
        self.assertEqual(j_sol[0].allocs[1][1].exception, "")

    def test_ce4_m2a_3way_ntom_signed_partition(self) -> None:
        """CE4: 3 unreferenced transfers jointly clear 7 items (6 ARIs + 1 ARC) with unique 3-way partition."""
        ep_item_list = [
            EpisodeItem(0, "ARI", 70, 100, 111100, 111100, "EUR", "F1", ""),
            EpisodeItem(1, "ARC", 75, 0, 13400, 13400, "EUR", "CN1", "F1"),
            EpisodeItem(2, "ARI", 80, 110, 222300, 222300, "EUR", "F2", ""),
            EpisodeItem(3, "ARI", 82, 112, 333700, 333700, "EUR", "F3", ""),
            EpisodeItem(4, "ARI", 85, 115, 444900, 444900, "EUR", "F4", ""),
            EpisodeItem(5, "ARI", 88, 118, 555100, 555100, "EUR", "F5", ""),
            EpisodeItem(6, "ARI", 90, 120, 666700, 666700, "EUR", "F6", ""),
        ]
        # True 3-way partition:
        # t0 = F1 - CN1 + F3 = 111100 - 13400 + 333700 = 431400
        # t1 = F2 + F5       = 222300 + 555100 = 777400
        # t2 = F4 + F6       = 444900 + 666700 = 1111600
        items_total = {it.item_idx: it.total_cents for it in ep_item_list}
        ep_txns = [
            EpisodeTxn(0, 115, 431400, "EUR", "AR", "G2", 1.0, (), 0, False),
            EpisodeTxn(1, 122, 777400, "EUR", "AR", "G2", 1.0, (), 0, False),
            EpisodeTxn(2, 128, 1111600, "EUR", "AR", "G2", 1.0, (), 0, False),
        ]
        base_hyps = [_abstain(0, 0), _abstain(1, 1), _abstain(2, 2)]
        m_hyps, _, m_stats = synthesize_multi_txn_hypotheses(ep_txns, {("AR", "G2", "EUR"): ep_item_list}, 3, self.cfg)
        self.assertEqual(m_stats.get("m2a_emitted"), 1)
        self.assertEqual(m_stats.get("m2a_unique"), 1)

        j_sol, consumed, _, tels = solve_scope_joint(
            [0, 1, 2], {0: 115, 1: 122, 2: 128}, base_hyps + m_hyps, items_total, {}, set(), self.cfg
        )
        self.assertEqual(tels[0].status, "OPTIMAL")
        self.assertEqual(len(j_sol), 1)
        self.assertEqual(j_sol[0].tier, "M2a_ntom_unique")
        by_t = {0: set(), 1: set(), 2: set()}
        for t_loc, ae in j_sol[0].allocs:
            by_t[t_loc].add(ae.item_idx)
        self.assertEqual(by_t[0], {0, 1, 3})
        self.assertEqual(by_t[1], {2, 5})
        self.assertEqual(by_t[2], {4, 6})
        for it in ep_item_list:
            self.assertEqual(consumed[it.item_idx], it.total_cents)

    def test_ce5_m2b_coupled_partial_boundary_cfr01000043_pattern(self) -> None:
        """CE5: Exact real-world CFR01000043 pattern (no discrete partition exists; 1 split boundary invoice).

        Items: I0=58508, I1=171115, I2=25528 (sum=255151).
        t0 (day 10, unreferenced) = 183879 = I1(171115) + 12764 PARTIAL of I0.
        t1 (day 23, cites I0 & I2) = 71272 = 45744 remainder of I0 + I2(25528).
        """
        ep_item_list = [
            EpisodeItem(0, "ARI", 50, 110, 58508, 58508, "EUR", "FA0", ""),
            EpisodeItem(1, "ARI", 64, 124, 171115, 171115, "EUR", "FA1", ""),
            EpisodeItem(2, "ARI", 105, 165, 25528, 25528, "EUR", "FA2", ""),
        ]
        items_total = {0: 58508, 1: 171115, 2: 25528}
        ep_txns = [
            EpisodeTxn(0, 169, 183879, "EUR", "AR", "G3", 1.0, (), 0, False),
            EpisodeTxn(1, 182, 71272, "EUR", "AR", "G3", 1.0, (0, 2), 40000, False),
        ]
        # Single-txn greedy has abstain for t0 and mistaken partial on t1 (paying 58508 on I0 and 12764 partial on I2)
        base_hyps = [
            _abstain(0, 0),
            Hypothesis(1, (1,), ((1, AllocEntry(0, 58508, "", 58508)), (1, AllocEntry(2, 12764, "PARTIAL", 12764))), "", "", (), "T2_wrong_partial", 40000),
            _abstain(2, 1),
        ]
        m_hyps, _, m_stats = synthesize_multi_txn_hypotheses(ep_txns, {("AR", "G3", "EUR"): ep_item_list}, 3, self.cfg)
        self.assertEqual(m_stats.get("m2b_emitted"), 1)

        j_sol, consumed, _, tels = solve_scope_joint(
            [0, 1], {0: 169, 1: 182}, base_hyps + m_hyps, items_total, {}, set(), self.cfg
        )
        self.assertEqual(tels[0].status, "OPTIMAL")
        self.assertEqual(len(j_sol), 1)
        self.assertEqual(j_sol[0].tier, "M2b_partial_boundary")
        alloc_map = {(t_loc, ae.item_idx): (ae.amount_cents, ae.exception) for t_loc, ae in j_sol[0].allocs}
        self.assertEqual(alloc_map[(0, 1)], (171115, ""))
        self.assertEqual(alloc_map[(0, 0)], (12764, "PARTIAL"))
        self.assertEqual(alloc_map[(1, 0)], (45744, ""))
        self.assertEqual(alloc_map[(1, 2)], (25528, ""))
        self.assertEqual(consumed, {0: 58508, 1: 171115, 2: 25528})

    def test_ce6_chronological_return_and_duplicate_preconditions(self) -> None:
        """CE6: Chronological prefix invariants:
        (a) Settle (t0) -> RETURNED (t1, reopens) -> Re-settle (t2) is FEASIBLE and OPTIMAL.
        (b) DUPLICATE_PAYMENT before settlement (t0) is FORBIDDEN by chronological precondition!
        """
        items_total = {0: 10000}
        # Part (a): settle -> return -> re-settle
        hyps_a = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 10000, "", 10000)),), "", "", (), "T1_dd", 90000),
            _abstain(1, 0),
            Hypothesis(2, (1,), ((1, AllocEntry(0, 10000, "RETURNED", -10000, PRECOND_REQUIRE_CLEARED_GE, 10000)),), "", "", (), "T1_ret", 90000),
            _abstain(3, 1),
            Hypothesis(4, (2,), ((2, AllocEntry(0, 10000, "", 10000)),), "", "", (), "T3_repay", 35000),
            _abstain(5, 2),
        ]
        sol_a, cons_a, _, tels_a = solve_scope_joint([0, 1, 2], {0: 100, 1: 104, 2: 112}, hyps_a, items_total, {}, set(), self.cfg)
        self.assertEqual(tels_a[0].status, "OPTIMAL")
        self.assertEqual(tels_a[0].objective, 215000)
        self.assertEqual(cons_a[0], 10000)
        self.assertEqual([h.hid for h in sol_a], [0, 2, 4])

        # Part (b): duplicate attempt at t0 (BEFORE settlement at t1!) must be rejected!
        hyps_b = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 10000, "DUPLICATE_PAYMENT", 0, PRECOND_REQUIRE_FULL, 0)),), "", "", (), "T3_dup", 26000),
            _abstain(1, 0),
            Hypothesis(2, (1,), ((1, AllocEntry(0, 10000, "", 10000)),), "", "", (), "T2_ref", 60000),
            _abstain(3, 1),
        ]
        sol_b, cons_b, _, tels_b = solve_scope_joint([0, 1], {0: 100, 1: 105}, hyps_b, items_total, {}, set(), self.cfg)
        self.assertEqual(tels_b[0].status, "OPTIMAL")
        by_t = {h.txns[0]: h for h in sol_b}
        self.assertTrue(by_t[0].is_abstain)  # Pre-settlement DUPLICATE forbidden!
        self.assertEqual(by_t[1].hid, 2)
        self.assertEqual(cons_b[0], 10000)

    def test_ce7_fifo_supermodular_no_anti_fifo_swap(self) -> None:
        """CE7: Supermodular Rearrangement-Inequality weights enforce strict FIFO on uncontested identical amounts."""
        items_total = {0: 50000, 1: 50000, 2: 50000, 3: 50000}
        hyps = []
        hid = 0
        for t_pos in range(3):
            step = self.cfg.fifo_supermod_step * t_pos
            for rk in range(4):
                sc = self.cfg.w_t3_exact_k1 - (self.cfg.fifo_rank_penalty - step) * rk
                hyps.append(Hypothesis(hid, (t_pos,), ((t_pos, AllocEntry(rk, 50000, "", 50000)),), "", "", (), "T3_k1", sc))
                hid += 1
            hyps.append(_abstain(hid, t_pos))
            hid += 1
        j_sol, _, _, tels = solve_scope_joint([0, 1, 2], {0: 100, 1: 130, 2: 160}, hyps, items_total, {}, set(), self.cfg)
        self.assertEqual(tels[0].method, "TU_MIN_COST_FLOW")
        self.assertEqual(tels[0].status, "OPTIMAL")
        by_t = {h.txns[0]: h.allocs[0][1].item_idx for h in j_sol}
        self.assertEqual(by_t, {0: 0, 1: 1, 2: 2})  # Strictly chronological oldest-first FIFO!


class TestRegressionInvariants(unittest.TestCase):
    """Regression tests for TU equivalence, remainder preconditions, non-overlapping windows, and min-cut splits."""

    def test_mcf_matches_cp_sat_on_tu_component(self) -> None:
        cfg = SolverConfig()
        items_total = {0: 1000, 1: 1000, 2: 1000}
        hyps = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 1000, "", 1000)),), "", "", (), "T3", 35000),
            Hypothesis(1, (0,), ((0, AllocEntry(1, 1000, "", 1000)),), "", "", (), "T3", 34950),
            Hypothesis(2, (0,), ((0, AllocEntry(2, 1000, "", 1000)),), "", "", (), "T3", 34900),
            _abstain(3, 0),
            Hypothesis(4, (1,), ((1, AllocEntry(0, 1000, "", 1000)),), "", "", (), "T3_svc", 48000),
            _abstain(5, 1),
            Hypothesis(6, (2,), ((2, AllocEntry(1, 1000, "", 1000)),), "", "", (), "T2_ref", 60000),
            _abstain(7, 2),
        ]
        self.assertTrue(_is_tu_min_cost_flow_compatible(hyps, items_total, {}))
        mcf_sol, mcf_obj, _ = _solve_tu_min_cost_flow([0, 1, 2], hyps, items_total)
        g_sol, g_obj, _, _ = solve_greedy_over_hypotheses([0, 1, 2], hyps, items_total, {}, set())
        cp_sol, cp_tel = _solve_cp_sat_component([0, 1, 2], hyps, items_total, {}, set(), cfg, g_sol, g_obj)
        self.assertEqual(mcf_obj, cp_tel.objective)
        self.assertEqual(mcf_obj, 34900 + 48000 + 60000)

    def test_window_boundary_state_handoff_no_double_consumption(self) -> None:
        """Invoice cleared in Window 1 cannot be double-consumed in Window 2; partial leaves exact remainder."""
        cfg = SolverConfig()
        items_total = {0: 10000, 1: 10000}
        # Window 1: t0 pays full I0 (10000), t1 pays partial I1 (4000)
        hyps_w1 = [
            Hypothesis(0, (0,), ((0, AllocEntry(0, 10000, "", 10000)),), "", "", (), "T2", 60000),
            _abstain(1, 0),
            Hypothesis(2, (1,), ((1, AllocEntry(1, 4000, "PARTIAL", 4000)),), "", "", (), "T2", 40000),
            _abstain(3, 1),
        ]
        _, cons_w1, res_w1, _ = solve_scope_joint([0, 1], {0: 1, 1: 5}, hyps_w1, items_total, {}, set(), cfg)
        self.assertEqual(cons_w1, {0: 10000, 1: 4000})

        # Window 2: t2 tries I0 (already cleared -> must abstain!), t3 pays exact 6000 remainder of I1 (allowed!)
        hyps_w2 = [
            Hypothesis(4, (2,), ((2, AllocEntry(0, 10000, "", 10000)),), "", "", (), "T3", 35000),
            _abstain(5, 2),
            Hypothesis(6, (3,), ((3, AllocEntry(1, 6000, "", 6000, PRECOND_REQUIRE_REMAINDER, 6000)),), "", "", (), "T3_rem", 35000),
            _abstain(7, 3),
        ]
        sol_w2, cons_w2, _, _ = solve_scope_joint([2, 3], {2: 10, 3: 12}, hyps_w2, items_total, cons_w1, res_w1, cfg)
        by_t = {h.txns[0]: h for h in sol_w2}
        self.assertTrue(by_t[2].is_abstain)
        self.assertEqual(by_t[3].hid, 6)
        self.assertEqual(cons_w2, {0: 10000, 1: 10000})

    def test_oversized_component_min_cut_split_and_edge_accounting(self) -> None:
        """Component larger than max_comp_txns triggers adaptive min-cut split and logs omitted edges."""
        cfg = SolverConfig(max_comp_txns=4)
        # 6-txn chain linked through shared items: (0,1,2) tightly coupled, (3,4,5) tightly coupled, 1 weak bridge item
        items_total = {i: 1000 for i in range(7)}
        hyps = []
        hid = 0
        for t in range(6):
            hyps.append(Hypothesis(hid, (t,), ((t, AllocEntry(t, 1000, "", 1000)),), "", "", (), "T3", 35000))
            hid += 1
            # Overlap with next item to form a single connected chain of 6 txns
            hyps.append(Hypothesis(hid, (t,), ((t, AllocEntry(t + 1, 1000, "", 1000)),), "", "", (), "T3", 34000))
            hid += 1
            hyps.append(_abstain(hid, t))
            hid += 1
        ords = {t: 100 + t for t in range(6)}
        sol, cons, _, tels = solve_scope_joint(list(range(6)), ords, hyps, items_total, {}, set(), cfg)
        self.assertEqual(len(sol), 6)
        self.assertGreaterEqual(sum(t.n_heuristic_splits for t in tels), 1)
        self.assertGreaterEqual(sum(t.omitted_cross_edges for t in tels), 1)
        # All 6 transactions covered cleanly with zero over-clearing
        for i_idx, cval in cons.items():
            self.assertLessEqual(cval, items_total[i_idx])


if __name__ == "__main__":
    unittest.main(verbosity=2)

