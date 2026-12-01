"""Exact conflict-graph decomposition, controlled greedy baseline (A'), Min-Cost Flow, and CP-SAT joint solver."""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ortools.graph.python import min_cost_flow
from ortools.sat.python import cp_model

from models import (
    PRECOND_NONE,
    PRECOND_REQUIRE_CLEARED_GE,
    PRECOND_REQUIRE_FULL,
    PRECOND_REQUIRE_REMAINDER,
    ComponentSolveTelemetry,
    Hypothesis,
    SolverConfig,
)


def _check_hyp_feasible_sequential(
    h: Hypothesis,
    items_total: Dict[int, int],
    consumed: Dict[int, int],
    used_resources: Set[str],
) -> bool:
    """Verify exact sequential feasibility of a single-txn hypothesis against current ledger state."""
    for r in h.resources:
        if r in used_resources:
            return False
    # Aggregate delta per item within this single hypothesis
    delta_by_item: Dict[int, int] = defaultdict(int)
    for _t, ae in h.allocs:
        c0 = consumed.get(ae.item_idx, 0)
        tot = items_total[ae.item_idx]
        if ae.precond_kind == PRECOND_REQUIRE_FULL:
            if c0 < tot - 2:
                return False
        elif ae.precond_kind == PRECOND_REQUIRE_CLEARED_GE:
            if c0 < ae.precond_val - 2:
                return False
        elif ae.precond_kind == PRECOND_REQUIRE_REMAINDER:
            rem_after = c0 + ae.amount_cents
            if not (tot - 2 <= rem_after <= tot + 2):
                return False
        delta_by_item[ae.item_idx] += ae.delta_consumed
    for i_idx, d in delta_by_item.items():
        c1 = consumed.get(i_idx, 0) + d
        tot = items_total[i_idx]
        if c1 < 0 or c1 > tot + 2:
            return False
    return True


def _apply_hyp_to_state(
    h: Hypothesis,
    items_total: Dict[int, int],
    consumed: Dict[int, int],
    used_resources: Set[str],
) -> None:
    """Commit a selected hypothesis to mutable ledger state (clamped within [0, total] for <=2c rounding)."""
    for r in h.resources:
        used_resources.add(r)
    for _t, ae in h.allocs:
        if ae.delta_consumed != 0:
            nv = consumed.get(ae.item_idx, 0) + ae.delta_consumed
            tot = items_total[ae.item_idx]
            if nv < 0:
                nv = 0
            elif nv > tot:
                nv = tot
            consumed[ae.item_idx] = nv


def solve_greedy_over_hypotheses(
    txn_indices: Sequence[int],
    hyps: Sequence[Hypothesis],
    items_total: Dict[int, int],
    init_consumed: Dict[int, int],
    init_resources: Set[str],
) -> Tuple[List[Hypothesis], int, Dict[int, int], Set[str]]:
    """Condition A': Strictly chronological greedy selection over single-txn hypotheses using identical weights w(h).

    Also serves as the verified feasible warm-start / fallback solution for CP-SAT.
    """
    by_txn: Dict[int, List[Hypothesis]] = defaultdict(list)
    for h in hyps:
        if len(h.txns) == 1:
            by_txn[h.txns[0]].append(h)

    # Slice ONLY items & resources actually referenced in hyps (O(|hyps|) instead of copying entire 4-yr ledger!)
    touched_items = {ae.item_idx for h in hyps for _, ae in h.allocs}
    touched_res = {r for h in hyps for r in h.resources}
    consumed = {i: init_consumed[i] for i in touched_items if i in init_consumed}
    used_res = {r for r in touched_res if r in init_resources}
    selected: List[Hypothesis] = []
    total_obj = 0

    for t in sorted(txn_indices):
        cands = by_txn.get(t, [])
        # Deterministic descending score, then lowest hid
        cands.sort(key=lambda x: (-x.score, x.hid))
        chosen: Optional[Hypothesis] = None
        for h in cands:
            if _check_hyp_feasible_sequential(h, items_total, consumed, used_res):
                chosen = h
                break
        if chosen is None:
            # Must exist abstention hypothesis
            abst = [h for h in cands if h.is_abstain]
            chosen = abst[0] if abst else cands[-1]
        _apply_hyp_to_state(chosen, items_total, consumed, used_res)
        selected.append(chosen)
        total_obj += chosen.score

    return selected, total_obj, consumed, used_res


def build_exact_conflict_components(
    txn_indices: Sequence[int],
    hyps: Sequence[Hypothesis],
) -> List[Tuple[List[int], List[Hypothesis]]]:
    """Build exact connected components of the transaction-item-resource-episode conflict graph."""
    if not txn_indices:
        return []
    parent: Dict[int, int] = {t: t for t in txn_indices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    item_owner: Dict[int, int] = {}
    res_owner: Dict[str, int] = {}

    for h in hyps:
        if not h.txns:
            continue
        t0 = h.txns[0]
        if t0 not in parent:
            continue
        for tk in h.txns[1:]:
            if tk in parent:
                union(t0, tk)
        for _t, ae in h.allocs:
            prev = item_owner.get(ae.item_idx)
            if prev is None:
                item_owner[ae.item_idx] = t0
            else:
                union(prev, t0)
        for r in h.resources:
            prev = res_owner.get(r)
            if prev is None:
                res_owner[r] = t0
            else:
                union(prev, t0)

    comp_txns: Dict[int, List[int]] = defaultdict(list)
    for t in txn_indices:
        comp_txns[find(t)].append(t)

    comp_hyps: Dict[int, List[Hypothesis]] = defaultdict(list)
    for h in hyps:
        if h.txns and h.txns[0] in parent:
            comp_hyps[find(h.txns[0])].append(h)

    # Sort components chronologically by earliest txn index
    out = []
    for root in sorted(comp_txns.keys()):
        txs = sorted(comp_txns[root])
        out.append((txs, comp_hyps[root]))
    return out


def _is_tu_min_cost_flow_compatible(
    comp_hyps: Sequence[Hypothesis],
    items_total: Dict[int, int],
    init_consumed: Dict[int, int],
) -> bool:
    """Check whether component has Totally Unimodular 1-to-1 bipartite matching structure."""
    for h in comp_hyps:
        if len(h.txns) != 1 or h.is_multi_txn:
            return False
        if h.resources:
            return False
        if len(h.allocs) > 1:
            return False
        if len(h.allocs) == 1:
            _t, ae = h.allocs[0]
            if ae.precond_kind != PRECOND_NONE:
                return False
            if init_consumed.get(ae.item_idx, 0) != 0:
                return False
            tot = items_total[ae.item_idx]
            # Must consume full item (exact capacity 1)
            if ae.delta_consumed <= 0 or ae.delta_consumed < tot - 2:
                return False
    return True


def _solve_tu_min_cost_flow(
    comp_txns: Sequence[int],
    comp_hyps: Sequence[Hypothesis],
    items_total: Dict[int, int],
) -> Tuple[List[Hypothesis], int, float]:
    """Polynomial-time exact global optimum via OR-Tools SimpleMinCostFlow for TU 1-to-1 components."""
    t0 = time.perf_counter()
    # Deduplicate multiple hypotheses mapping the same (txn, item) or same (txn, non-item) by keeping max score
    best_pair: Dict[Tuple[int, Optional[int]], Hypothesis] = {}
    items_set: Set[int] = set()
    for h in comp_hyps:
        t = h.txns[0]
        key_item = h.allocs[0][1].item_idx if h.allocs else None
        if key_item is not None:
            items_set.add(key_item)
        prev = best_pair.get((t, key_item))
        if prev is None or h.score > prev.score or (h.score == prev.score and h.hid < prev.hid):
            best_pair[(t, key_item)] = h

    txns_sorted = sorted(comp_txns)
    items_sorted = sorted(items_set)
    n_t = len(txns_sorted)
    n_i = len(items_sorted)

    # Node layout:
    # 0 .. n_t-1             : transaction nodes (supply = +1)
    # n_t .. n_t+n_i-1       : item nodes (supply = 0, arc to sink with cap=1, cost=0)
    # n_t + n_i              : sink node (supply = -n_t)
    sink = n_t + n_i
    t_to_node = {t: idx for idx, t in enumerate(txns_sorted)}
    i_to_node = {i: n_t + idx for idx, i in enumerate(items_sorted)}

    mcf = min_cost_flow.SimpleMinCostFlow()
    arc_to_hyp: List[Tuple[int, Hypothesis]] = []

    for (t, key_item), h in best_pair.items():
        u = t_to_node[t]
        v = sink if key_item is None else i_to_node[key_item]
        # Minimize -score
        arc_id = mcf.add_arc_with_capacity_and_unit_cost(u, v, 1, -h.score)
        arc_to_hyp.append((arc_id, h))

    for i_idx in items_sorted:
        mcf.add_arc_with_capacity_and_unit_cost(i_to_node[i_idx], sink, 1, 0)

    for u in range(n_t):
        mcf.set_node_supply(u, 1)
    mcf.set_node_supply(sink, -n_t)

    st = mcf.solve()
    wall = time.perf_counter() - t0
    if st != mcf.OPTIMAL:
        raise RuntimeError(f"SimpleMinCostFlow returned non-optimal status {st}")

    chosen: List[Hypothesis] = []
    obj = 0
    for arc_id, h in arc_to_hyp:
        if mcf.flow(arc_id) == 1:
            chosen.append(h)
            obj += h.score
    chosen.sort(key=lambda x: x.txns[0])
    return chosen, obj, wall


def _solve_cp_sat_component(
    comp_txns: Sequence[int],
    comp_hyps: Sequence[Hypothesis],
    items_total: Dict[int, int],
    init_consumed: Dict[int, int],
    init_resources: Set[str],
    config: SolverConfig,
    greedy_sol: Sequence[Hypothesis],
    greedy_obj: int,
) -> Tuple[List[Hypothesis], ComponentSolveTelemetry]:
    """Solve general conflict hypergraph via OR-Tools CP-SAT with exact chronological balance constraints."""
    t0 = time.perf_counter()
    model = cp_model.CpModel()

    # Map hid -> BoolVar
    z_vars: Dict[int, cp_model.IntVar] = {}
    hyps_by_txn: Dict[int, List[Hypothesis]] = defaultdict(list)
    hyps_by_res: Dict[str, List[Hypothesis]] = defaultdict(list)

    # Track per-item chronological events: item_idx -> txn_idx -> list of (h, AllocEntry)
    item_txn_events: Dict[int, Dict[int, List[Tuple[Hypothesis, Any]]]] = defaultdict(lambda: defaultdict(list))
    item_needs_prefix: Set[int] = set()
    n_multi = 0

    for h in comp_hyps:
        v = model.new_bool_var(f"z_{h.hid}")
        z_vars[h.hid] = v
        if h.is_multi_txn or len(h.txns) > 1:
            n_multi += 1
        for t in h.txns:
            hyps_by_txn[t].append(h)
        for r in h.resources:
            hyps_by_res[r].append(h)
        for t, ae in h.allocs:
            item_txn_events[ae.item_idx][t].append((h, ae))
            if ae.delta_consumed < 0 or ae.precond_kind != PRECOND_NONE:
                item_needs_prefix.add(ae.item_idx)

    # 1. Exact transaction coverage & mutual exclusion
    for t in comp_txns:
        t_hyps = hyps_by_txn.get(t, [])
        model.add_exactly_one([z_vars[h.hid] for h in t_hyps])

    # 2. External resource uniqueness
    for r, r_hyps in hyps_by_res.items():
        if r in init_resources:
            for h in r_hyps:
                model.add(z_vars[h.hid] == 0)
        elif len(r_hyps) > 1:
            model.add_at_most_one([z_vars[h.hid] for h in r_hyps])

    # 3. Item balance & chronological prefix consistency + preconditions
    for i_idx, txn_map in item_txn_events.items():
        c0 = init_consumed.get(i_idx, 0)
        tot = items_total[i_idx]
        # Allow <=2c rounding tolerance on upper bound when summing multiple partial/full lines
        ub = tot + 2

        if i_idx not in item_needs_prefix:
            # All deltas are >= 0 and no preconditions => monotone non-decreasing!
            # Single total inequality is 100% equivalent to enforcing all prefix inequalities.
            terms = []
            for _t, evs in txn_map.items():
                for h, ae in evs:
                    if ae.delta_consumed != 0:
                        terms.append(ae.delta_consumed * z_vars[h.hid])
            if terms:
                # Special fast-path: if all deltas equal full item (or close) and c0==0, use AtMostOne!
                if c0 == 0 and all(ae.delta_consumed >= tot - 2 for evs in txn_map.values() for _, ae in evs if ae.delta_consumed > 0):
                    full_vars = [z_vars[h.hid] for evs in txn_map.values() for h, ae in evs if ae.delta_consumed > 0]
                    if len(full_vars) > 1:
                        model.add_at_most_one(full_vars)
                else:
                    model.add(c0 + sum(terms) <= ub)
        else:
            # Full chronological prefix balance enforcement at EVERY event touching item i_idx!
            ordered_txns = sorted(txn_map.keys())
            cum_expr = c0
            for t in ordered_txns:
                evs = txn_map[t]
                # Preconditions evaluated strictly against cum_before (= cum_expr before t)
                for h, ae in evs:
                    zh = z_vars[h.hid]
                    if ae.precond_kind == PRECOND_REQUIRE_FULL:
                        model.add(cum_expr >= tot - 2).only_enforce_if(zh)
                    elif ae.precond_kind == PRECOND_REQUIRE_CLEARED_GE:
                        model.add(cum_expr >= ae.precond_val - 2).only_enforce_if(zh)
                    elif ae.precond_kind == PRECOND_REQUIRE_REMAINDER:
                        model.add(cum_expr + ae.amount_cents >= tot - 2).only_enforce_if(zh)
                        model.add(cum_expr + ae.amount_cents <= tot + 2).only_enforce_if(zh)
                # Advance cumulative consumed balance after event t
                step_terms = [ae.delta_consumed * z_vars[h.hid] for h, ae in evs if ae.delta_consumed != 0]
                if step_terms:
                    cum_expr = cum_expr + sum(step_terms)
                    model.add(cum_expr >= 0)
                    model.add(cum_expr <= ub)

    # 4. Objective: maximize evidence-and-consistency integer score
    model.maximize(sum(h.score * z_vars[h.hid] for h in comp_hyps))

    # 5. Feasible greedy warm-start hint
    greedy_hids = {h.hid for h in greedy_sol}
    for h in comp_hyps:
        model.add_hint(z_vars[h.hid], 1 if h.hid in greedy_hids else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = config.cp_sat_time_limit_s
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42

    st = solver.solve(model)
    wall = time.perf_counter() - t0

    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj_val = int(round(solver.objective_value))
        bound_val = int(round(solver.best_objective_bound))
        gap_val = max(0, bound_val - obj_val)
        # Never accept a solution worse than verified greedy feasible solution
        if obj_val >= greedy_obj:
            chosen = [h for h in comp_hyps if solver.value(z_vars[h.hid]) == 1]
            chosen.sort(key=lambda x: x.txns[0])
            status_str = "OPTIMAL" if st == cp_model.OPTIMAL else "FEASIBLE"
            chosen_hids = {h.hid for h in chosen}
            changed = len(comp_txns) if chosen_hids != greedy_hids else 0
            if changed:
                # Exact count of txns whose hypothesis differs
                g_by_t = {t: h.hid for h in greedy_sol for t in h.txns}
                c_by_t = {t: h.hid for h in chosen for t in h.txns}
                changed = sum(1 for t in comp_txns if g_by_t.get(t) != c_by_t.get(t))
            tel = ComponentSolveTelemetry(
                method="CP_SAT",
                status=status_str,
                n_txns=len(comp_txns),
                n_items=len(item_txn_events),
                n_hyps=len(comp_hyps),
                n_multi_hyps=n_multi,
                objective=obj_val,
                best_bound=bound_val,
                optimality_gap=gap_val,
                wall_time_s=round(wall, 5),
                changed_vs_greedy=changed,
            )
            return chosen, tel

    # Safe fallback to verified feasible greedy solution
    bound_val = int(round(solver.best_objective_bound)) if st != cp_model.MODEL_INVALID else greedy_obj
    tel = ComponentSolveTelemetry(
        method="CP_SAT_FALLBACK",
        status="TIMEOUT_FALLBACK" if st == cp_model.UNKNOWN else "INFEASIBLE_FALLBACK",
        n_txns=len(comp_txns),
        n_items=len(item_txn_events),
        n_hyps=len(comp_hyps),
        n_multi_hyps=n_multi,
        objective=greedy_obj,
        best_bound=max(greedy_obj, bound_val),
        optimality_gap=max(0, bound_val - greedy_obj),
        wall_time_s=round(wall, 5),
        changed_vs_greedy=0,
    )
    return list(greedy_sol), tel


def _min_cut_temporal_split(
    comp_txns: List[int],
    comp_hyps: List[Hypothesis],
) -> Tuple[List[int], List[int], int]:
    """Split an oversized component along chronological order at the minimum-cut boundary.

    Minimizes the number of active candidate items + multi-txn hypotheses crossing the cut
    within the central [35%, 65%] index band.
    Returns (left_txns, right_txns, omitted_cross_edges).
    """
    n = len(comp_txns)
    pos = {t: idx for idx, t in enumerate(comp_txns)}
    # Interval [min_pos, max_pos] of every item and every multi-txn hypothesis
    intervals: List[Tuple[int, int]] = []
    item_min: Dict[int, int] = {}
    item_max: Dict[int, int] = {}
    for h in comp_hyps:
        if len(h.txns) > 1:
            ps = [pos[t] for t in h.txns if t in pos]
            if len(ps) >= 2:
                intervals.append((min(ps), max(ps)))
        for t, ae in h.allocs:
            p = pos.get(t)
            if p is None:
                continue
            ii = ae.item_idx
            if ii not in item_min or p < item_min[ii]:
                item_min[ii] = p
            if ii not in item_max or p > item_max[ii]:
                item_max[ii] = p
    for ii in item_min:
        if item_min[ii] < item_max[ii]:
            intervals.append((item_min[ii], item_max[ii]))

    # Difference array for crossing count at every split s (left = 0..s-1, right = s..n-1)
    diff = [0] * (n + 1)
    for lo, hi in intervals:
        # Crossed iff lo < s <= hi
        diff[lo + 1] += 1
        if hi + 1 <= n:
            diff[hi + 1] -= 1
    cross = [0] * n
    cur = 0
    for s in range(1, n):
        cur += diff[s]
        cross[s] = cur

    lo_s = max(1, int(n * 0.35))
    hi_s = min(n - 1, int(n * 0.65))
    best_s = min(range(lo_s, hi_s + 1), key=lambda s: (cross[s], abs(s - n // 2)))
    return comp_txns[:best_s], comp_txns[best_s:], cross[best_s]


def solve_scope_joint(
    txn_indices: Sequence[int],
    txn_ords: Dict[int, int],
    hyps: Sequence[Hypothesis],
    items_total: Dict[int, int],
    init_consumed: Dict[int, int],
    init_resources: Set[str],
    config: SolverConfig,
) -> Tuple[List[Hypothesis], Dict[int, int], Set[str], List[ComponentSolveTelemetry]]:
    """Decompose a scope (window or adaptive graph) into exact conflict components and solve jointly.

    Exact decomposition via connected components; oversized components (> max_comp_txns)
    are recursively partitioned via minimum-cut temporal splits with sequential balance handoff
    and explicit accounting of omitted cross-cut edges.
    """
    # Slice ONLY items & resources actually touched in this scope (O(|hyps|) instead of O(|all_4yr_items|)!)
    touched_items = {ae.item_idx for h in hyps for _, ae in h.allocs}
    touched_res = {r for h in hyps for r in h.resources}
    consumed = {i: init_consumed[i] for i in touched_items if i in init_consumed}
    used_res = {r for r in touched_res if r in init_resources}
    all_selected: List[Hypothesis] = []
    all_tel: List[ComponentSolveTelemetry] = []

    components = build_exact_conflict_components(txn_indices, hyps)

    def _solve_comp_rec(
        c_txns: List[int],
        c_hyps: List[Hypothesis],
        cur_consumed: Dict[int, int],
        cur_res: Set[str],
    ) -> List[Hypothesis]:
        n_t = len(c_txns)
        span_days = (txn_ords[c_txns[-1]] - txn_ords[c_txns[0]]) if n_t >= 2 else 0

        # Case 1: Exact Singleton Component (O(1) proven optimal!)
        if n_t == 1:
            t0 = time.perf_counter()
            best_h = None
            for h in sorted(c_hyps, key=lambda x: (-x.score, x.hid)):
                if len(h.txns) == 1 and _check_hyp_feasible_sequential(h, items_total, cur_consumed, cur_res):
                    best_h = h
                    break
            if best_h is None:
                best_h = [h for h in c_hyps if h.is_abstain][0]
            _apply_hyp_to_state(best_h, items_total, cur_consumed, cur_res)
            wall = time.perf_counter() - t0
            all_tel.append(
                ComponentSolveTelemetry(
                    method="SINGLETON",
                    status="OPTIMAL",
                    n_txns=1,
                    n_items=len({ae.item_idx for h in c_hyps for _, ae in h.allocs}),
                    n_hyps=len(c_hyps),
                    n_multi_hyps=0,
                    objective=best_h.score,
                    best_bound=best_h.score,
                    optimality_gap=0,
                    wall_time_s=round(wall, 6),
                    date_span_days=0,
                    changed_vs_greedy=0,
                )
            )
            return [best_h]

        # Case 2: Oversized component -> bounded adaptive minimum-cut temporal split
        if n_t > config.max_comp_txns:
            left_txns, right_txns, omitted_edges = _min_cut_temporal_split(c_txns, c_hyps)
            left_set = set(left_txns)
            right_set = set(right_txns)
            left_hyps = [h for h in c_hyps if all(t in left_set for t in h.txns)]
            right_hyps = [h for h in c_hyps if all(t in right_set for t in h.txns)]
            # Solve left first, updating cur_consumed and cur_res in-place, then right!
            sel_l = _solve_comp_rec(left_txns, left_hyps, cur_consumed, cur_res)
            # Record split metadata on first telemetry entry of left sub-solve
            if all_tel:
                all_tel[-1].n_heuristic_splits += 1
                all_tel[-1].omitted_cross_edges += omitted_edges
            sel_r = _solve_comp_rec(right_txns, right_hyps, cur_consumed, cur_res)
            return sel_l + sel_r

        # Compute controlled greedy solution on this exact component (for warm-start, fallback & diff count)
        greedy_sol, greedy_obj, _, _ = solve_greedy_over_hypotheses(
            c_txns, c_hyps, items_total, cur_consumed, cur_res
        )

        # Case 3: Totally Unimodular 1-to-1 component -> exact polynomial Min-Cost Flow!
        if _is_tu_min_cost_flow_compatible(c_hyps, items_total, cur_consumed):
            chosen, obj_val, wall = _solve_tu_min_cost_flow(c_txns, c_hyps, items_total)
            g_by_t = {t: h.hid for h in greedy_sol for t in h.txns}
            c_by_t = {t: h.hid for h in chosen for t in h.txns}
            changed = sum(1 for t in c_txns if g_by_t.get(t) != c_by_t.get(t))
            for h in chosen:
                _apply_hyp_to_state(h, items_total, cur_consumed, cur_res)
            all_tel.append(
                ComponentSolveTelemetry(
                    method="TU_MIN_COST_FLOW",
                    status="OPTIMAL",
                    n_txns=n_t,
                    n_items=len({ae.item_idx for h in c_hyps for _, ae in h.allocs}),
                    n_hyps=len(c_hyps),
                    n_multi_hyps=0,
                    objective=obj_val,
                    best_bound=obj_val,
                    optimality_gap=0,
                    wall_time_s=round(wall, 5),
                    date_span_days=span_days,
                    changed_vs_greedy=changed,
                )
            )
            return chosen

        # Case 4: General conflict hypergraph -> OR-Tools CP-SAT!
        chosen, tel = _solve_cp_sat_component(
            c_txns, c_hyps, items_total, cur_consumed, cur_res, config, greedy_sol, greedy_obj
        )
        tel.date_span_days = span_days
        for h in chosen:
            _apply_hyp_to_state(h, items_total, cur_consumed, cur_res)
        all_tel.append(tel)
        return chosen

    for c_txns, c_hyps in components:
        sel = _solve_comp_rec(c_txns, c_hyps, consumed, used_res)
        all_selected.extend(sel)

    return all_selected, consumed, used_res, all_tel

