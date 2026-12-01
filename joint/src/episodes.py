"""Multi-transaction joint settlement hypothesis synthesis (M1 split partials, M2a N-to-M partitions, M2b coupled flows)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ortools.sat.python import cp_model

from models import (
    PRECOND_NONE,
    AllocEntry,
    Hypothesis,
    SolverConfig,
)


@dataclass
class EpisodeTxn:
    """Lightweight view of a transaction eligible for multi-txn episode synthesis."""
    local_idx: int
    booking_ord: int
    abs_amt: int
    currency: str
    side: str
    party_group: str
    party_conf: float
    ref_item_idxs: Tuple[int, ...]
    best_single_score: int
    has_exact_k1: bool


@dataclass
class EpisodeItem:
    """Lightweight view of an open item eligible for multi-txn episode synthesis."""
    item_idx: int
    item_type: str      # ARI, ARC, API, APC
    issue_ord: int
    due_ord: int
    open_cents: int
    total_cents: int
    currency: str
    doc_num_norm: str
    related_doc_norm: str


def _solve_m2a_partition(
    ep_txns: List[EpisodeTxn],
    ep_items: List[EpisodeItem],
    config: SolverConfig,
) -> Tuple[Optional[List[List[int]]], bool]:
    """Solve exact K-way signed partition of ep_items across ep_txns using CP-SAT.

    Returns (assignment_per_txn_idx, is_proven_unique).
    """
    m = len(ep_items)
    K = len(ep_txns)
    vals = [it.open_cents if it.item_type in ("ARI", "API") else -it.open_cents for it in ep_items]
    item_idx_to_pos = {it.item_idx: p for p, it in enumerate(ep_items)}
    doc_to_pos = {it.doc_num_norm: p for p, it in enumerate(ep_items) if it.doc_num_norm}

    model = cp_model.CpModel()
    x = [[model.new_bool_var(f"x_{i}_{j}") for j in range(K)] for i in range(m)]

    # Each item assigned to exactly one transfer
    for i in range(m):
        model.add_exactly_one(x[i])
        for j in range(K):
            if ep_items[i].issue_ord > ep_txns[j].booking_ord + 3:
                model.add(x[i][j] == 0)

    # Explicit document references anchor items to the citing transfer
    ref_anchored = 0
    for j, t in enumerate(ep_txns):
        for ridx in t.ref_item_idxs:
            p = item_idx_to_pos.get(ridx)
            if p is not None and ep_items[p].issue_ord <= t.booking_ord + 3:
                model.add(x[p][j] == 1)
                ref_anchored += 1

    # Exact cash conservation per transfer (<= 2c rounding)
    for j, t in enumerate(ep_txns):
        expr = sum(vals[i] * x[i][j] for i in range(m))
        model.add(expr >= t.abs_amt - 2)
        model.add(expr <= t.abs_amt + 2)

    # Objective: FIFO chronological ordering (older items settled in earlier transfers!) + CN affinity
    obj_terms = []
    min_ord = min(it.issue_ord for it in ep_items)
    for i, it in enumerate(ep_items):
        age_rank = it.issue_ord - min_ord
        for j, t in enumerate(ep_txns):
            # Penalize putting newer items (larger age_rank) in earlier transfers (larger K-1-j)
            inv_pen = age_rank * (K - 1 - j)
            # Mild preference against paying way before due date when alternatives exist
            early_pen = max(0, (it.due_ord - t.booking_ord)) if it.due_ord > 0 else 0
            obj_terms.append(-(inv_pen + early_pen) * x[i][j])

    # Pair credit notes with their related invoice when both are in S
    for i, it in enumerate(ep_items):
        if it.item_type in ("ARC", "APC") and it.related_doc_norm:
            rel_p = doc_to_pos.get(it.related_doc_norm)
            if rel_p is not None and rel_p != i:
                for j in range(K):
                    same_j = model.new_bool_var(f"cn_{i}_{j}")
                    model.add_bool_and([x[i][j], x[rel_p][j]]).only_enforce_if(same_j)
                    model.add_bool_or([x[i][j].Not(), x[rel_p][j].Not()]).only_enforce_if(same_j.Not())
                    obj_terms.append(500 * same_j)

    model.maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = config.subproblem_time_limit_s
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    st = solver.solve(model)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, False

    sol_assign: List[List[int]] = [[] for _ in range(K)]
    chosen_vars = []
    for i in range(m):
        for j in range(K):
            if solver.value(x[i][j]) == 1:
                sol_assign[j].append(i)
                chosen_vars.append(x[i][j])

    # Every transfer must receive at least one item
    if any(len(lst) == 0 for lst in sol_assign):
        return None, False

    # Fast uniqueness verification via no-good cut (only if first solve was fast)
    is_unique = False
    if solver.wall_time < config.subproblem_time_limit_s * 0.7:
        model.add(sum(chosen_vars) <= m - 1)
        solver2 = cp_model.CpSolver()
        solver2.parameters.max_time_in_seconds = config.uniqueness_check_time_limit_s
        solver2.parameters.num_search_workers = 1
        solver2.parameters.random_seed = 42
        st2 = solver2.solve(model)
        if st2 == cp_model.INFEASIBLE:
            is_unique = True

    return sol_assign, is_unique


def _solve_m2b_partial_boundary(
    ep_txns: List[EpisodeTxn],
    ep_items: List[EpisodeItem],
    config: SolverConfig,
) -> Optional[List[List[Tuple[int, int, str]]]]:
    """Solve coupled partial-boundary integer monetary flow via CP-SAT (e.g. CFR01000043).

    Used strictly when exact joint cash sum holds, discrete partition M2a is INFEASIBLE,
    and at most K-1 boundary invoices are split across transfers.
    Returns per-txn list of (item_pos, alloc_cents, exception).
    """
    m = len(ep_items)
    K = len(ep_txns)
    item_idx_to_pos = {it.item_idx: p for p, it in enumerate(ep_items)}

    model = cp_model.CpModel()
    f = [[None for _ in range(K)] for _ in range(m)]
    u = [[model.new_bool_var(f"u_{i}_{j}") for j in range(K)] for i in range(m)]

    for i, it in enumerate(ep_items):
        is_cn = it.item_type in ("ARC", "APC")
        for j, t in enumerate(ep_txns):
            if it.issue_ord > t.booking_ord + 3:
                model.add(u[i][j] == 0)
            if is_cn:
                # Credit notes cannot be partially split
                f[i][j] = it.open_cents * u[i][j]
            else:
                fv = model.new_int_var(0, it.open_cents, f"f_{i}_{j}")
                model.add(fv == 0).only_enforce_if(u[i][j].Not())
                model.add(fv >= 1).only_enforce_if(u[i][j])
                f[i][j] = fv

        # Exact total clearance of every item across the K transfers
        if is_cn:
            model.add_exactly_one(u[i])
        else:
            model.add(sum(f[i][j] for j in range(K)) == it.open_cents)

    # Explicit document references must be active on the citing transfer
    has_ref_anchor = False
    for j, t in enumerate(ep_txns):
        for ridx in t.ref_item_idxs:
            p = item_idx_to_pos.get(ridx)
            if p is not None and ep_items[p].issue_ord <= t.booking_ord + 3:
                model.add(u[p][j] == 1)
                has_ref_anchor = True

    # Exact cash conservation per transfer (exact == when total sum is exact, else penalize residual)
    tot_open_signed = sum((-it.open_cents if it.item_type in ("ARC", "APC") else it.open_cents) for it in ep_items)
    exact_tot = (tot_open_signed == sum(t.abs_amt for t in ep_txns))
    dev_vars = []
    for j, t in enumerate(ep_txns):
        signed_flow = sum(
            (-f[i][j] if ep_items[i].item_type in ("ARC", "APC") else f[i][j])
            for i in range(m)
        )
        if exact_tot:
            model.add(signed_flow == t.abs_amt)
        else:
            dev = model.new_int_var(0, 2, f"dev_{j}")
            model.add(signed_flow - t.abs_amt <= dev)
            model.add(t.abs_amt - signed_flow <= dev)
            dev_vars.append(dev)

    # Bound total number of split events to at most K - 1 (parsimony: minimal partial splits!)
    total_splits = sum(sum(u[i][j] for j in range(K)) - 1 for i in range(m))
    model.add(total_splits >= 1)
    model.add(total_splits <= K - 1)

    # Objective: minimize split count & cash deviation heavily, then FIFO chronological ordering
    obj = [-100000 * total_splits]
    for dv in dev_vars:
        obj.append(-50000 * dv)
    min_ord = min(it.issue_ord for it in ep_items)
    for i, it in enumerate(ep_items):
        age_rank = it.issue_ord - min_ord
        for j, t in enumerate(ep_txns):
            obj.append(-(age_rank * (K - 1 - j)) * u[i][j])
    model.maximize(sum(obj))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = config.subproblem_time_limit_s
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    st = solver.solve(model)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    # Extract per-txn allocations and exact POLICIES.md §3 exception labels
    out: List[List[Tuple[int, int, str]]] = [[] for _ in range(K)]
    for i, it in enumerate(ep_items):
        active_js = [j for j in range(K) if solver.value(u[i][j]) == 1]
        if not active_js:
            return None
        last_j = max(active_js)
        for j in active_js:
            amt = it.open_cents if it.item_type in ("ARC", "APC") else int(solver.value(f[i][j]))
            if amt <= 0:
                continue
            # Split invoice: earlier payment(s) -> PARTIAL; final completing payment -> ""
            exc = "PARTIAL" if (len(active_js) >= 2 and j < last_j) else ""
            out[j].append((i, amt, exc))

    if any(len(lst) == 0 for lst in out):
        return None
    return out


def synthesize_multi_txn_hypotheses(
    ep_txns: List[EpisodeTxn],
    open_items_by_group: Dict[Tuple[str, str, str], List[EpisodeItem]],
    next_hid: int,
    config: SolverConfig,
    claimed_high_conf_items: Optional[Set[int]] = None,
) -> Tuple[List[Hypothesis], int, Dict[str, int]]:
    """Generate M1 (2-to-1 split partial), M2a (K-way exact partition), and M2b (partial-boundary) hypotheses.

    Groups transactions by (side, party_group, currency) strictly within the current scope.
    """
    if not config.enable_multi_txn or len(ep_txns) < 2:
        return [], next_hid, {}

    by_grp: Dict[Tuple[str, str, str], List[EpisodeTxn]] = defaultdict(list)
    for et in ep_txns:
        if et.party_group and et.party_conf >= 0.85:
            by_grp[(et.side, et.party_group, et.currency)].append(et)

    hyps: List[Hypothesis] = []
    stats: Dict[str, int] = defaultdict(int)

    for key, tlist in by_grp.items():
        if len(tlist) < 2:
            continue
        tlist.sort(key=lambda x: (x.booking_ord, x.local_idx))
        ilist = open_items_by_group.get(key)
        if not ilist:
            continue

        # ------------------------------------------------------------------
        # M1: 2-to-1 Split-Invoice Partial + Remainder (y1 + y2 == open_cents)
        # ------------------------------------------------------------------
        if config.enable_m1_split_partial:
            invs_by_amt: Dict[int, List[EpisodeItem]] = defaultdict(list)
            for it in ilist:
                if it.item_type in ("ARI", "API") and it.open_cents > 0:
                    invs_by_amt[it.open_cents].append(it)

            # Focus on transfers lacking an exact high-confidence reference full match
            m1_cands = [t for t in tlist if t.best_single_score < config.w_t2_ref_exact]
            if 2 <= len(m1_cands) <= 18 and invs_by_amt:
                for a in range(len(m1_cands)):
                    t1 = m1_cands[a]
                    for b in range(a + 1, len(m1_cands)):
                        t2 = m1_cands[b]
                        gap = t2.booking_ord - t1.booking_ord
                        if gap > config.m1_max_gap_days:
                            break
                        # Skip if BOTH already have clean exact single-invoice full matches
                        if t1.has_exact_k1 and t2.has_exact_k1:
                            continue
                        s2 = t1.abs_amt + t2.abs_amt
                        matches: List[EpisodeItem] = []
                        for d in (0, 1, -1, 2, -2):
                            for it in invs_by_amt.get(s2 + d, ()):
                                if it.issue_ord <= t1.booking_ord + 3 and t1.abs_amt < it.open_cents - 2 and t2.abs_amt < it.open_cents - 2:
                                    matches.append(it)
                        if not matches or len(matches) > 3:
                            continue
                        ref_set = set(t1.ref_item_idxs) | set(t2.ref_item_idxs)
                        matches.sort(key=lambda it: (0 if it.item_idx in ref_set else 1, it.issue_ord, it.item_idx))
                        for rank, it in enumerate(matches[:2]):
                            sc = config.w_m1_split_partial - 150 * gap - 3000 * (len(matches) - 1) - 100 * rank
                            if it.item_idx in ref_set:
                                sc += 18000
                            if sc <= 0:
                                continue
                            # Ensure exact balance consumption sum == open_cents (absorb <=2c rounding on remainder)
                            d1 = t1.abs_amt
                            d2 = max(1, it.open_cents - d1)
                            allocs = (
                                (t1.local_idx, AllocEntry(it.item_idx, t1.abs_amt, "PARTIAL", d1, PRECOND_NONE, 0)),
                                (t2.local_idx, AllocEntry(it.item_idx, t2.abs_amt, "", d2, PRECOND_NONE, 0)),
                            )
                            hyps.append(
                                Hypothesis(
                                    hid=next_hid,
                                    txns=(t1.local_idx, t2.local_idx),
                                    allocs=allocs,
                                    category="",
                                    exc_cat="",
                                    resources=(),
                                    tier="M1_split_partial_2to1",
                                    score=sc,
                                    is_multi_txn=True,
                                    is_abstain=False,
                                )
                            )
                            next_hid += 1
                            stats["m1_emitted"] += 1

        # ------------------------------------------------------------------
        # M2a & M2b: K-way Multi-Transfer Episode Clearing Exact Item Prefix
        # ------------------------------------------------------------------
        if not (config.enable_m2a_ntom_partition or config.enable_m2b_partial_boundary):
            continue
        if key[0] != "AR" or len(ilist) < 2:
            continue

        # Candidate transfers: AR transfers that are NOT already clean full-ref 1:1 / exact single matches
        # (Include transfers with refs whose ref didn't cleanly exact-solve, e.g., CFR01000043 / CDE01000037!)
        ep_cands = [t for t in tlist if t.best_single_score < config.w_t2_ref_exact]
        if len(ep_cands) < 2:
            continue

        # Precompute chronological prefix sums of open items (both full open list & excluding high-conf claimed items)
        cand_ilists: List[List[EpisodeItem]] = [ilist]
        if claimed_high_conf_items:
            filt = [it for it in ilist if it.item_idx not in claimed_high_conf_items]
            if 2 <= len(filt) < len(ilist):
                cand_ilists.append(filt)

        pref_hits_lookup: List[Tuple[List[EpisodeItem], Dict[int, List[int]]]] = []
        for cur_il in cand_ilists:
            max_m = min(len(cur_il), config.m2a_max_items)
            pmap: Dict[int, List[int]] = defaultdict(list)
            running = 0
            for m_cnt in range(1, max_m + 1):
                it = cur_il[m_cnt - 1]
                running += it.open_cents if it.item_type == "ARI" else -it.open_cents
                if m_cnt >= 2 and running > 0:
                    pmap[running].append(m_cnt)
            pref_hits_lookup.append((cur_il, pmap))

        # Build candidate contiguous and small-pair/triple transaction subsets within episode_max_gap_days
        cand_groups_t: List[List[EpisodeTxn]] = []
        seen_tkeys: Set[Tuple[int, ...]] = set()
        n_ec = len(ep_cands)
        # Contiguous windows of length K = 2..m2a_max_txns
        for start in range(n_ec):
            for K in range(2, min(config.m2a_max_txns, n_ec - start) + 1):
                grp = ep_cands[start: start + K]
                if grp[-1].booking_ord - grp[0].booking_ord <= config.episode_max_gap_days:
                    tk = tuple(x.local_idx for x in grp)
                    if tk not in seen_tkeys:
                        seen_tkeys.add(tk)
                        cand_groups_t.append(grp)
        # Non-contiguous pairs when n_ec is modest (e.g., an exact 1:1 transfer sat between two N-to-M wires)
        if 3 <= n_ec <= 10:
            for a in range(n_ec):
                for b in range(a + 2, n_ec):
                    if ep_cands[b].booking_ord - ep_cands[a].booking_ord <= config.episode_max_gap_days:
                        grp = [ep_cands[a], ep_cands[b]]
                        tk = (grp[0].local_idx, grp[1].local_idx)
                        if tk not in seen_tkeys:
                            seen_tkeys.add(tk)
                            cand_groups_t.append(grp)

        for grp in cand_groups_t:
            K = len(grp)
            # Skip if ALL transfers in grp already have clean exact single-invoice matches
            if all(t.has_exact_k1 for t in grp):
                continue
            Y = sum(t.abs_amt for t in grp)
            max_t_ord = grp[-1].booking_ord

            hit_pair: Optional[Tuple[List[EpisodeItem], int]] = None
            for cur_il, pmap in pref_hits_lookup:
                for d in (0, 1, -1, 2, -2):
                    for m_cnt in pmap.get(Y + d, ()):
                        if m_cnt >= K and cur_il[m_cnt - 1].issue_ord <= max_t_ord + 3:
                            hit_pair = (cur_il, m_cnt)
                            break
                    if hit_pair is not None:
                        break
                if hit_pair is not None:
                    break
            if hit_pair is None:
                continue

            cur_il, m_cnt = hit_pair
            sub_items = cur_il[:m_cnt]
            sub_item_set = {it.item_idx for it in sub_items}
            n_ref_in_s = sum(1 for t in grp for r in t.ref_item_idxs if r in sub_item_set)

            # Try M2a exact discrete K-way partition first
            part_sol = None
            is_unique = False
            if config.enable_m2a_ntom_partition:
                stats["m2a_attempted"] += 1
                part_sol, is_unique = _solve_m2a_partition(grp, sub_items, config)

            if part_sol is not None:
                # Guard against high-density spurious collisions when K==2, non-unique, unreferenced, and large m
                if not is_unique and K == 2 and n_ref_in_s == 0 and m_cnt > 18:
                    stats["m2a_skipped_ambig"] += 1
                    continue
                sc = config.w_m2a_per_txn * K
                if is_unique:
                    sc += config.w_m2a_unique_bonus
                else:
                    sc -= config.w_m2a_nonunique_penalty
                if n_ref_in_s > 0:
                    sc += 12000 * min(n_ref_in_s, 3)
                allocs_list: List[Tuple[int, AllocEntry]] = []
                for j, pos_list in enumerate(part_sol):
                    tloc = grp[j].local_idx
                    for p in pos_list:
                        it = sub_items[p]
                        allocs_list.append(
                            (tloc, AllocEntry(it.item_idx, it.open_cents, "", it.open_cents, PRECOND_NONE, 0))
                        )
                hyps.append(
                    Hypothesis(
                        hid=next_hid,
                        txns=tuple(t.local_idx for t in grp),
                        allocs=tuple(allocs_list),
                        category="",
                        exc_cat="",
                        resources=(),
                        tier="M2a_ntom_unique" if is_unique else "M2a_ntom_partition",
                        score=sc,
                        is_multi_txn=True,
                        is_abstain=False,
                    )
                )
                next_hid += 1
                stats["m2a_emitted"] += 1
                if is_unique:
                    stats["m2a_unique"] += 1
            elif config.enable_m2b_partial_boundary and K <= 3 and m_cnt <= config.m2b_max_items:
                # M2a proved INFEASIBLE -> check M2b coupled partial-boundary flow (requires ref anchor or small m<=6!)
                if n_ref_in_s > 0 or (K == 2 and m_cnt <= 6):
                    stats["m2b_attempted"] += 1
                    flow_sol = _solve_m2b_partial_boundary(grp, sub_items, config)
                    if flow_sol is not None:
                        sc = config.w_m2b_per_txn * K + (config.w_m2b_ref_bonus if n_ref_in_s > 0 else 0)
                        allocs_list = []
                        for j, entries in enumerate(flow_sol):
                            tloc = grp[j].local_idx
                            for p, amt_c, exc in entries:
                                it = sub_items[p]
                                allocs_list.append(
                                    (tloc, AllocEntry(it.item_idx, amt_c, exc, amt_c, PRECOND_NONE, 0))
                                )
                        hyps.append(
                            Hypothesis(
                                hid=next_hid,
                                txns=tuple(t.local_idx for t in grp),
                                allocs=tuple(allocs_list),
                                category="",
                                exc_cat="",
                                resources=(),
                                tier="M2b_partial_boundary",
                                score=sc,
                                is_multi_txn=True,
                                is_abstain=False,
                            )
                        )
                        next_hid += 1
                        stats["m2b_emitted"] += 1

    return hyps, next_hid, dict(stats)
