"""Shared Evidence Extraction, Explicit Hypothesis Generation, and Windowed / Adaptive-Graph Joint Engine.

Strictly reuses frozen V4 helpers (FXOracle, PartyIndex, ItemRec, regexes, POLICIES.md predicates)
and read-only SQLite databases WITHOUT modifying any frozen baseline file and WITHOUT ever reading
golden_allocations.csv.gz.

Supports all controlled experimental conditions with identical evidence & integer weights:
  - greedy_online   (A'_online) : Strictly chronological greedy (lookahead = 0), 1 txn at a time.
  - greedy_same_hyp (A'_same)   : Strictly chronological greedy over the EXACT SAME H_1 pool as E0.
  - joint_7d_single (B0)        : Joint MCF + CP-SAT over H_1 only in 7-day non-overlapping windows.
  - joint_7d        (B)         : Joint MCF + CP-SAT over H_1 U H_M in 7-day non-overlapping windows.
  - joint_30d       (C)         : Joint MCF + CP-SAT over H_1 U H_M in 30-day non-overlapping windows.
  - joint_90d       (D)         : Joint MCF + CP-SAT over H_1 U H_M in 90-day non-overlapping windows.
  - joint_adaptive_single (E0)  : Joint MCF + CP-SAT over H_1 only on relationship/quiet-gap episodes.
  - joint_adaptive  (E)         : Joint MCF + CP-SAT over H_1 U H_M on relationship/quiet-gap episodes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import resource
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Import read-only helpers from frozen V4 (never modifies src/)
ROOT_DIR = "/Users/q/Desktop/hackthon-try"
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "joint", "src"))

import solver as V4
from utils import digits_only, norm_alnum, norm_name

from episodes import EpisodeItem, EpisodeTxn, synthesize_multi_txn_hypotheses
from models import (
    PRECOND_NONE,
    PRECOND_REQUIRE_CLEARED_GE,
    PRECOND_REQUIRE_FULL,
    PRECOND_REQUIRE_REMAINDER,
    AllocEntry,
    ComponentSolveTelemetry,
    Hypothesis,
    SolverConfig,
)
from optimizer import (
    _apply_hyp_to_state,
    _check_hyp_feasible_sequential,
    solve_greedy_over_hypotheses,
    solve_scope_joint,
)

VALID_MODES = (
    "greedy_online",
    "greedy_same_hyp",
    "joint_7d_single",
    "joint_7d",
    "joint_30d",
    "joint_90d",
    "joint_adaptive_single",
    "joint_adaptive",
)


# ---------------------------------------------------------------------------
# Multi-Alternative Subset-Sum Enumerator (non-mutating, bounded, deterministic)
# ---------------------------------------------------------------------------

def search_subsets_multi(
    cands: List[V4.ItemRec],
    open_bal: Dict[int, int],
    target: int,
    max_same_k1: int = 12,
    max_multi_alts: int = 6,
    max_k: int = 8,
    tol: int = 2,
    node_budget: int = 3000,
) -> Tuple[List[List[V4.ItemRec]], int]:
    """Enumerate multiple distinct exact subsets summing to target (within tol).

    Returns (list_of_distinct_item_lists, nodes_expanded).
    Crucial upgrade over V4's first-hit search: returns ALL competing k=1 matches (up to max_same_k1)
    and multiple distinct k>=2 subsets (up to max_multi_alts) so joint optimization can resolve conflicts.
    """
    nodes = 0
    if not cands or target <= 0:
        return [], 0

    signed_all: List[Tuple[int, V4.ItemRec]] = []
    invs: List[Tuple[int, V4.ItemRec]] = []
    cns: List[Tuple[int, V4.ItemRec]] = []
    for it in cands:
        bal = open_bal.get(it.idx, 0)
        if bal <= 0:
            continue
        if it.item_type in ("ARC", "APC"):
            signed_all.append((-bal, it))
            cns.append((bal, it))
        else:
            signed_all.append((bal, it))
            invs.append((bal, it))

    results: List[List[V4.ItemRec]] = []
    seen_keys: Set[Tuple[int, ...]] = set()

    def add_res(sub: List[V4.ItemRec]) -> None:
        key = tuple(sorted(x.idx for x in sub))
        if key not in seen_keys:
            seen_keys.add(key)
            results.append(sub)

    # 1. ALL exact single-invoice matches (FIFO order, up to max_same_k1)
    k1_count = 0
    for v, it in invs:
        nodes += 1
        if abs(v - target) <= tol:
            add_res([it])
            k1_count += 1
            if k1_count >= max_same_k1:
                break

    if k1_count > 0:
        return results, nodes

    multi_found = 0

    # 2. Invoice minus single credit note (collect up to max_multi_alts distinct)
    if cns and invs:
        cn_by_val: Dict[int, List[V4.ItemRec]] = defaultdict(list)
        for cv, cit in cns:
            cn_by_val[cv].append(cit)
        for iv, iit in invs[:300]:
            nodes += 1
            need_cn = iv - target
            if need_cn > 0:
                for d in (0, 1, -1):
                    cits = cn_by_val.get(need_cn + d)
                    if cits:
                        add_res([iit, cits[0]])
                        multi_found += 1
                        break
            if multi_found >= max_multi_alts:
                break
        if multi_found > 0:
            return results, nodes

    # 3. Pairs of invoices (k=2), collecting up to max_multi_alts distinct pairs!
    seen_inv: Dict[int, List[V4.ItemRec]] = defaultdict(list)
    for iv, iit in invs[:300]:
        nodes += 1
        need = target - iv
        if need > 0:
            for d in (0, 1, -1):
                others = seen_inv.get(need + d)
                if others:
                    for oth in others[:2]:
                        add_res([oth, iit])
                        multi_found += 1
                        if multi_found >= max_multi_alts:
                            break
                if multi_found >= max_multi_alts:
                    break
        if iv < target and len(seen_inv[iv]) < 2:
            seen_inv[iv].append(iit)
        if multi_found >= max_multi_alts:
            break

    if multi_found > 0:
        return results, nodes

    # 4. Contiguous sliding-window sum over chronologically ordered invoices (k >= 3)
    if len(invs) >= 3 and multi_found < max_multi_alts:
        cn_map = {cv: cit for cv, cit in reversed(cns)}
        tot_cn = sum(cv for cv, _ in cns)
        for start in range(min(15, len(invs) - 1)):
            running = 0
            for end in range(start, min(len(invs), start + 80)):
                running += invs[end][0]
                nodes += 1
                if end > start and abs(running - target) <= tol:
                    add_res([it for _, it in invs[start: end + 1]])
                    multi_found += 1
                elif tot_cn > 0 and abs((running - tot_cn) - target) <= tol:
                    add_res([it for _, it in invs[start: end + 1]] + [it for _, it in cns])
                    multi_found += 1
                elif cns and running > target:
                    need_cn = running - target
                    for d in (0, 1, -1):
                        cit = cn_map.get(need_cn + d)
                        if cit is not None:
                            add_res([it for _, it in invs[start: end + 1]] + [cit])
                            multi_found += 1
                            break
                if multi_found >= max_multi_alts or running > target + tot_cn + tol:
                    break
            if multi_found >= max_multi_alts:
                break

    if multi_found > 0:
        return results, nodes

    # 5. Exact Meet-in-the-Middle when total open items <= 20 (using live open_bal!)
    if len(signed_all) <= 20:
        hit, mnodes = V4._mitm_signed(signed_all, target, tol)
        nodes += mnodes
        if hit is not None:
            add_res(hit)
            # Also try excluding the first invoice of hit to discover 1 competing alternative subset!
            if len(signed_all) <= 18 and len(hit) >= 2:
                drop_idx = hit[0].idx
                alt_pool = [(v, it) for v, it in signed_all if it.idx != drop_idx]
                hit2, mnodes2 = V4._mitm_signed(alt_pool, target, tol)
                nodes += mnodes2
                if hit2 is not None:
                    add_res(hit2)
        return results, nodes

    # 6. Pair of invoices minus 1 CN
    if cns and len(invs) >= 2:
        lim = min(len(invs), 50)
        for cv, cit in cns[:20]:
            t2 = target + cv
            s2: Dict[int, V4.ItemRec] = {}
            for iv, iit in invs[:lim]:
                nodes += 1
                need = t2 - iv
                if need > 0 and need in s2:
                    add_res([s2[need], iit, cit])
                    multi_found += 1
                    if multi_found >= max_multi_alts:
                        return results, nodes
                if iv < t2:
                    s2.setdefault(iv, iit)
        if multi_found > 0:
            return results, nodes

    # 7. Triple of invoices (k=3)
    feas_invs = [(iv, it) for iv, it in invs if 0 < iv < target]
    if len(feas_invs) >= 3 and max_k >= 3:
        sub = feas_invs[:65]
        m = len(sub)
        val_to_idx: Dict[int, List[int]] = defaultdict(list)
        for j, (iv, _) in enumerate(sub):
            val_to_idx[iv].append(j)
        for i in range(m - 2):
            v1 = sub[i][0]
            if v1 >= target:
                continue
            for j in range(i + 1, m - 1):
                nodes += 1
                if nodes > node_budget:
                    break
                need = target - v1 - sub[j][0]
                if need <= 0:
                    continue
                for d in (0, 1, -1):
                    ks = val_to_idx.get(need + d)
                    if ks:
                        for k_idx in ks:
                            if k_idx > j:
                                add_res([sub[i][1], sub[j][1], sub[k_idx][1]])
                                multi_found += 1
                                break
                if multi_found >= max_multi_alts:
                    return results, nodes
            if nodes > node_budget:
                break
        if multi_found > 0:
            return results, nodes

    # 8. Pruned MITM when > 20 items
    if len(signed_all) > 20:
        tot_cn = sum(cv for cv, _ in cns)
        pruned = [(v, it) for v, it in signed_all if v < 0 or v <= target + tot_cn]
        if 4 <= len(pruned) <= 20:
            hit, mnodes = V4._mitm_signed(pruned, target, tol)
            nodes += mnodes
            if hit is not None:
                add_res(hit)
                return results, nodes
        elif len(pruned) > 20:
            old_slice = [(v, it) for v, it in pruned if v < 0][:4] + [(v, it) for v, it in pruned if v > 0][:14]
            hit, mnodes = V4._mitm_signed(old_slice, target, tol)
            nodes += mnodes
            if hit is not None:
                add_res(hit)
                return results, nodes

    # 9. Bounded Branch-and-Bound for k=4..max_k
    if len(feas_invs) >= 4 and max_k >= 4 and nodes < node_budget:
        sub = sorted(feas_invs[:40], key=lambda x: -x[0])
        n_s = len(sub)
        suffix_sum = [0] * (n_s + 1)
        for i in range(n_s - 1, -1, -1):
            suffix_sum[i] = suffix_sum[i + 1] + sub[i][0]
        chosen: List[V4.ItemRec] = []

        def dfs(pos: int, rem: int, k_left: int):
            nonlocal nodes, multi_found
            if multi_found >= 2 or nodes >= node_budget:
                return
            if abs(rem) <= tol and len(chosen) >= 4:
                add_res(list(chosen))
                multi_found += 1
                return
            if k_left == 0 or pos >= n_s or rem < -tol:
                return
            if suffix_sum[pos] < rem - tol:
                return
            nodes += 1
            v, it = sub[pos]
            if v <= rem + tol:
                chosen.append(it)
                dfs(pos + 1, rem - v, k_left - 1)
                chosen.pop()
                if multi_found >= 2:
                    return
            dfs(pos + 1, rem, k_left)

        dfs(0, target, max_k)

    return results, nodes


# ---------------------------------------------------------------------------
# Per-Entity-Component Joint Reconciliation Engine
# ---------------------------------------------------------------------------

def solve_entity_component(
    args: Tuple[str, str, List[str], Dict[str, Tuple[str, str]], str, Dict[str, Any]]
) -> Dict[str, Any]:
    db_path, comp_name, entities, global_pre, mode, cfg_dict = args
    config = SolverConfig(**cfg_dict)
    t_start = time.time()

    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA cache_size = -100000;")

    fx = V4.FXOracle(conn)
    pterms = {r[0]: (r[2], r[3]) for r in conn.execute("SELECT code, days, early_payment_discount_pct, discount_days FROM payment_terms")}
    ent_ph = ",".join("?" * len(entities))
    acct_ids = [r[0] for r in conn.execute(f"SELECT account_id FROM bank_accounts WHERE entity IN ({ent_ph})", entities)]

    # 1. Load Parties (identical to V4)
    cust_idx = V4.PartyIndex()
    sup_idx = V4.PartyIndex()
    for r in conn.execute(
        f"SELECT customer_id, entity, name, trade_name, group_id, sepa_mandate_id, iban, country FROM customers WHERE entity IN ({ent_ph})",
        entities,
    ):
        cust_idx.add_party(r[0], r[1], r[2], r[3] or "", r[4] or "", r[5] or "", r[7] or "")
        if r[6]:
            cust_idx.add_iban(r[6], r[0])

    for r in conn.execute(
        f"SELECT supplier_id, entity, name, iban, account_number, country FROM suppliers WHERE entity IN ({ent_ph})",
        entities,
    ):
        sup_idx.add_party(r[0], r[1], r[2], country=r[5] or "")
        if r[3]:
            sup_idx.add_iban(r[3], r[0])
        if r[4]:
            sup_idx.add_iban(r[4], r[0])

    for iban, pid, ent, side in conn.execute(
        f"SELECT iban, party_id, entity, side FROM party_ibans WHERE entity IN ({ent_ph})",
        entities,
    ):
        if side == "AR":
            cust_idx.add_iban(iban, pid)
        else:
            sup_idx.add_iban(iban, pid)

    # 2. Load Items + historical party_name aliases (identical to V4)
    items: List[V4.ItemRec] = []
    by_doc_ar: Dict[str, List[int]] = defaultdict(list)
    by_doc_ap: Dict[str, List[int]] = defaultdict(list)
    by_po_ar: Dict[str, List[int]] = defaultdict(list)
    by_po_ap: Dict[str, List[int]] = defaultdict(list)
    by_party_ar: Dict[str, List[int]] = defaultdict(list)
    by_party_ap: Dict[str, List[int]] = defaultdict(list)
    open_by_party_ar: Dict[str, Set[int]] = defaultdict(set)
    open_by_party_ap: Dict[str, Set[int]] = defaultdict(set)
    closed_by_party_amt_ar: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    closed_by_party_amt_ap: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    by_card_amt: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    seen_alias_ar: Set[Tuple[str, str]] = set()
    seen_alias_ap: Set[Tuple[str, str]] = set()

    for row in conn.execute(
        f"SELECT * FROM items WHERE entity IN ({ent_ph}) ORDER BY issue_date, item_id",
        entities,
    ):
        idx = len(items)
        dp, dd = pterms.get(row[15], (0.0, 0))
        side_r = row[2]
        pid_r = row[4]
        pname_r = row[5]
        p_ctry = cust_idx.party_country.get(pid_r, "") if side_r == "AR" else sup_idx.party_country.get(pid_r, "")
        it = V4.ItemRec(idx, row, dp, dd, p_ctry)
        items.append(it)
        if side_r == "AR":
            if (pid_r, pname_r) not in seen_alias_ar:
                seen_alias_ar.add((pid_r, pname_r))
                cust_idx.add_alias(pid_r, pname_r)
            by_doc_ar[it.doc_num_norm].append(idx)
            if it.po_num_norm:
                by_po_ar[it.po_num_norm].append(idx)
            by_party_ar[pid_r].append(idx)
            open_by_party_ar[pid_r].add(idx)
            if it.payment_method == "card":
                by_card_amt[(it.entity, it.total_cents)].append(idx)
        else:
            if (pid_r, pname_r) not in seen_alias_ap:
                seen_alias_ap.add((pid_r, pname_r))
                sup_idx.add_alias(pid_r, pname_r)
            by_doc_ap[it.doc_num_norm].append(idx)
            if it.po_num_norm:
                by_po_ap[it.po_num_norm].append(idx)
            by_party_ap[pid_r].append(idx)
            open_by_party_ap[pid_r].add(idx)

    seen_alias_ar.clear()
    seen_alias_ap.clear()
    cust_idx.finalize()
    sup_idx.finalize()

    # Persistent ledger state across scopes/windows
    consumed_global: Dict[int, int] = {}
    used_resources_global: Set[str] = set()
    items_total_map: Dict[int, int] = {it.idx: it.total_cents for it in items}

    def mark_cancelled(idx: int) -> None:
        it = items[idx]
        it.cancelled = True
        it.open_cents = 0
        consumed_global[idx] = it.total_cents
        if it.side == "AR":
            open_by_party_ar[it.party_id].discard(idx)
        else:
            open_by_party_ap[it.party_id].discard(idx)

    # 3. Attach PDF facts (identical to V4)
    proformas_by_party: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
    replaces_pairs: List[Tuple[str, int]] = []
    for row in conn.execute(
        f"SELECT document_type, doc_num_norm, entity, party_id, replaces_doc_norm, cancels_doc_norm, "
        f"service_month, instalments_json, retention_cents, retention_due_cents, advance_pf_doc, net_due_cents, "
        f"cn_disposition, factor_name, proforma_advance_cents, proforma_ccy "
        f"FROM pdf_facts WHERE entity IN ({ent_ph})",
        entities,
    ):
        dtype, dnorm, ent, pid, repl, canc, smon, inst_j, ret_c, ret_due, adv_pf, net_due, cndisp, fact, pf_adv, pf_ccy = row
        if dtype == "proforma":
            if dnorm and pf_adv is not None:
                proformas_by_party[pid].append((dnorm, pf_adv, pf_ccy))
            continue
        if dtype == "bank_account_notice":
            continue
        pool = by_doc_ar.get(dnorm, []) if dtype in ("invoice", "credit_note") else by_doc_ap.get(dnorm, [])
        matched_idxs = [i for i in pool if (not pid or items[i].party_id == pid) and items[i].entity == ent]
        if not matched_idxs:
            matched_idxs = [i for i in pool if items[i].entity == ent]
        for idx in matched_idxs:
            it = items[idx]
            if smon:
                it.service_month = smon
            if inst_j:
                try:
                    it.schedule = [int(pair[1]) for pair in json.loads(inst_j)]
                except Exception:
                    pass
            if ret_c is not None and ret_due is not None:
                it.retention_amt = ret_c
                it.retention_due = ret_due
            if adv_pf and net_due is not None:
                it.advance_net_due = net_due
            if cndisp:
                it.cn_disposition = cndisp
            if fact:
                it.factor_name = fact
            if repl:
                replaces_pairs.append((repl, idx))
            if canc:
                mark_cancelled(idx)
                for old_i in by_doc_ar.get(canc, []):
                    if items[old_i].entity == ent:
                        mark_cancelled(old_i)

    for it in items:
        if it.item_type == "ARC" and it.reason == "Anulación de factura":
            mark_cancelled(it.idx)
            if it.related_doc_norm:
                for old_i in by_doc_ar.get(it.related_doc_norm, []):
                    if items[old_i].entity == it.entity and items[old_i].party_id == it.party_id:
                        mark_cancelled(old_i)

    for old_norm, new_idx in replaces_pairs:
        new_it = items[new_idx]
        for old_i in by_doc_ar.get(old_norm, []):
            if items[old_i].entity == new_it.entity:
                mark_cancelled(old_i)
                items[old_i].replaced_by = new_idx

    def resolve_redirect(idx: int) -> int:
        hops = 0
        while items[idx].replaced_by is not None and hops < 5:
            idx = items[idx].replaced_by
            hops += 1
        return idx

    def item_open_now(idx: int) -> int:
        it = items[idx]
        return 0 if it.cancelled else it.open_cents

    def lookup_item_by_doc(
        doc_norm: str,
        side: str,
        ent: str,
        party_ids: Optional[Set[str]] = None,
        prefer_open: bool = True,
        target_amt: Optional[int] = None,
        want_type: Optional[str] = None,
    ) -> Optional[int]:
        if not doc_norm:
            return None
        pool = by_doc_ar.get(doc_norm, []) if side == "AR" else by_doc_ap.get(doc_norm, [])
        if not pool:
            return None
        cands = []
        for raw_i in pool:
            i = resolve_redirect(raw_i)
            it = items[i]
            if it.cancelled:
                continue
            if want_type and it.item_type != want_type:
                continue
            op = item_open_now(i)
            sc = 0
            if it.entity == ent:
                sc += 20
            if party_ids and it.party_id in party_ids:
                sc += 60
            if prefer_open and op > 0:
                sc += 30
            if target_amt is not None:
                if abs(op - target_amt) <= 2:
                    sc += 50
                elif abs(it.total_cents - target_amt) <= 2:
                    sc += 40
            cands.append((sc, -it.issue_ord, i))
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][2]

    # 4. Load Remittance Advices & Batch tables (identical to V4)
    ra_by_ref: Dict[str, List[int]] = defaultdict(list)
    ra_by_amt: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    ra_hdrs: Dict[int, Tuple] = {}
    for r in conn.execute(
        f"SELECT ra_id, entity, payer_name, payer_norm, received_date, format, payment_ref_norm, "
        f"payment_date, currency, header_total_cents, sum_paid_cents, line_count "
        f"FROM ra_headers WHERE entity IN ({ent_ph})",
        entities,
    ):
        ra_id = r[0]
        ra_hdrs[ra_id] = r
        if r[6]:
            ra_by_ref[r[6]].append(ra_id)
        if r[9] is not None:
            ra_by_amt[(r[8] or "", r[9])].append(ra_id)

    ra_lines_map: Dict[int, List[Tuple]] = defaultdict(list)
    if ra_hdrs:
        ra_ids = list(ra_hdrs.keys())
        for start in range(0, len(ra_ids), 900):
            chunk = ra_ids[start:start + 900]
            ph = ",".join("?" * len(chunk))
            for r in conn.execute(
                f"SELECT ra_id, doc_num_norm, doc_date, gross_cents, deduction_cents, reason, paid_cents, your_order_norm "
                f"FROM ra_lines WHERE ra_id IN ({ph})",
                chunk,
            ):
                ra_lines_map[r[0]].append(r[1:])

    acct_ph = ",".join("?" * len(acct_ids)) if acct_ids else "''"
    dd_by_batch: Dict[str, List[Tuple]] = defaultdict(list)
    dd_by_acct_tot: Dict[Tuple[str, int], List[Tuple[str, str]]] = defaultdict(list)
    dd_by_mandate_amt: Dict[Tuple[str, int], List[Tuple[str, str, str]]] = defaultdict(list)
    if acct_ids:
        seen_dd_batch = set()
        for r in conn.execute(
            f"SELECT batch_id, collection_date, account_id, currency, batch_total_cents, end_to_end_id, "
            f"mandate_id, debtor_name, debtor_iban, amount_cents, remit_norm, re_presentation "
            f"FROM dd_batches WHERE account_id IN ({acct_ph})",
            acct_ids,
        ):
            dd_by_batch[r[0]].append(r)
            if r[0] not in seen_dd_batch:
                seen_dd_batch.add(r[0])
                dd_by_acct_tot[(r[2], r[4])].append((r[0], r[1]))
            dd_by_mandate_amt[(r[6], r[9])].append((r[0], r[1], r[10]))

    card_by_sid: Dict[Tuple[str, str], List[Tuple]] = defaultdict(list)
    card_by_acct_net: Dict[Tuple[str, int], List[Tuple[str, str, str]]] = defaultdict(list)
    card_by_acct_mid_card: Dict[Tuple[str, str, str, int], List[Tuple[str, str]]] = defaultdict(list)
    if acct_ids:
        tmp_card: Dict[Tuple[str, str], List[Tuple]] = defaultdict(list)
        for r in conn.execute(
            f"SELECT settlement_id, merchant_id, settlement_date, account_id, currency, order_norm, card, operation_date, gross_cents, net_cents "
            f"FROM card_settlements WHERE account_id IN ({acct_ph})",
            acct_ids,
        ):
            tmp_card[(r[3], r[0])].append(r)
            card_by_acct_mid_card[(r[3], r[1], r[6], r[8])].append((r[2], r[5]))
        for (aid_c, sid), crows in tmp_card.items():
            card_by_sid[(aid_c, sid)] = crows
            tot_net = sum(x[9] for x in crows)
            card_by_acct_net[(aid_c, tot_net)].append((sid, crows[0][1], crows[0][2]))

    chq_by_dep: Dict[str, List[Tuple]] = defaultdict(list)
    chq_by_acct_tot: Dict[Tuple[str, int], List[Tuple[str, str]]] = defaultdict(list)
    chq_by_num: Dict[Tuple[str, str], List[Tuple]] = defaultdict(list)
    if acct_ids:
        seen_cd = set()
        for r in conn.execute(
            f"SELECT deposit_id, deposit_date, account_id, currency, deposit_total_cents, cheque_number, drawer, amount_cents, stub_norm "
            f"FROM cheque_deposits WHERE account_id IN ({acct_ph})",
            acct_ids,
        ):
            chq_by_dep[r[0]].append(r)
            chq_by_num[(r[2], r[5])].append(r)
            if r[0] not in seen_cd:
                seen_cd.add(r[0])
                chq_by_acct_tot[(r[2], r[4])].append((r[0], r[1]))

    pr_agg_by_run: Dict[str, List[Tuple]] = defaultdict(list)
    pr_agg_by_acct_tot: Dict[Tuple[str, int], List[Tuple[str, str]]] = defaultdict(list)
    pr_conf_by_run_e2e: Dict[str, Dict[str, List[Tuple]]] = defaultdict(lambda: defaultdict(list))
    pr_by_e2e: Dict[str, List[Tuple]] = defaultdict(list)
    pr_trf_by_acct_amt: Dict[Tuple[str, int], List[Tuple[str, str, str, str]]] = defaultdict(list)
    if acct_ids:
        agg_totals: Dict[Tuple[str, str, str], int] = defaultdict(int)
        seen_e2e = set()
        for r in conn.execute(
            f"SELECT run_id, run_type, execution_date, debtor_account_id, end_to_end_id, beneficiary, "
            f"beneficiary_iban, currency, transfer_amount_cents, doc_num_norm, document_type, document_amount_cents "
            f"FROM payment_runs WHERE debtor_account_id IN ({acct_ph})",
            acct_ids,
        ):
            run_id, rtype, exdate, daid, e2e_r, benef, biban, ccy_r, tamt, dnorm, dtype, damt = r
            if rtype == "aggregated":
                pr_agg_by_run[run_id].append(r)
                agg_totals[(run_id, daid, exdate)] += damt
            elif rtype == "confirming":
                pr_conf_by_run_e2e[run_id][e2e_r].append(r)
            else:
                pr_by_e2e[e2e_r].append(r)
                if e2e_r not in seen_e2e:
                    seen_e2e.add(e2e_r)
                    pr_trf_by_acct_amt[(daid, tamt)].append((e2e_r, exdate, ccy_r, benef))
        for (run_id, daid, exdate), tot in agg_totals.items():
            pr_agg_by_acct_tot[(daid, tot)].append((run_id, exdate))

    conf_run_e2es: Dict[str, List[Tuple[str, int, str, List[Tuple]]]] = {}
    for run_id, e2e_map in pr_conf_by_run_e2e.items():
        lst = []
        for e2e_r, rows_e in e2e_map.items():
            tamt = rows_e[0][8]
            ent_hint = rows_e[0][3].split("-")[0]
            benef = rows_e[0][5]
            biban = rows_e[0][6]
            is_factor_ben = any(fk in benef.upper() for fk in V4.FACTOR_KEYWORDS)
            spids = []
            if not is_factor_ben:
                spids = sup_idx.by_iban.get(biban, []) if biban else []
                if not spids:
                    spids, _ = sup_idx.match_name(benef)
            pset = set(spids) if spids else None
            max_due = ""
            for pr_r in rows_e:
                dnorm, dtype, damt = pr_r[9], pr_r[10], pr_r[11]
                wtype = "APC" if (dtype == "CREDIT_NOTE" or damt < 0) else "API"
                idx = lookup_item_by_doc(dnorm, "AP", ent_hint, pset, prefer_open=False, target_amt=abs(damt), want_type=wtype)
                if idx is None and pset:
                    idx = lookup_item_by_doc(dnorm, "AP", ent_hint, None, prefer_open=False, target_amt=abs(damt), want_type=wtype)
                if idx is not None and items[idx].due_date and items[idx].due_date > max_due:
                    max_due = items[idx].due_date
            mat_dt = V4._next_bday(max_due) if max_due else ""
            lst.append((e2e_r, tamt, mat_dt, rows_e))
        conf_run_e2es[run_id] = lst

    # Live settling caches updated when scopes commit (for returns across windows/episodes)
    live_dd_settled: Dict[Tuple[str, str, int], List[Tuple[int, int, int]]] = defaultdict(list)
    live_dd_by_mandate: Dict[Tuple[str, int], List[Tuple[int, int, int]]] = defaultdict(list)
    live_chq_settled: Dict[Tuple[str, str], List[Tuple[int, List[Tuple[int, int]]]]] = defaultdict(list)
    live_pr_settled: Dict[str, List[Tuple[int, int]]] = {}
    settled_e2e_by_item: Dict[int, str] = {}

    # Load all bank transactions for this legal-entity component in exact chronological order
    txn_rows = conn.execute(
        f"SELECT bank_txn_id, account_id, entity, bank, statement_format, booking_date, value_date, "
        f"amount_cents, currency, bank_code, bank_subcode, ref1, ref2, text, text_stitched, "
        f"counterparty_name, counterparty_account, end_to_end_id, remittance_info, "
        f"orig_amount_cents, orig_currency, xml_chrgs_cents, xml_chrgs_ccy, xml_chrgs_br, "
        f"xml_rtr_rsn, xml_xchg_rate, xml_ultmt_dbtr, xml_btch_cnt "
        f"FROM bank_txns WHERE entity IN ({ent_ph}) ORDER BY booking_date, bank_txn_id",
        entities,
    ).fetchall()
    conn.close()

    n_txns = len(txn_rows)
    txn_ords: Dict[int, int] = {i: V4._date_to_ord(txn_rows[i][5]) for i in range(n_txns)}

    # Helper functions identical to V4 evidence extraction
    def get_open_items_snapshot(side: str, party_ids: List[str], max_issue_ord: int) -> List[V4.ItemRec]:
        open_map = open_by_party_ar if side == "AR" else open_by_party_ap
        out = []
        seen_p = set()
        for pid in party_ids:
            if pid in seen_p:
                continue
            seen_p.add(pid)
            for idx in open_map.get(pid, ()):
                it = items[idx]
                if not it.cancelled and it.issue_ord <= max_issue_ord and item_open_now(idx) > 0:
                    out.append(it)
        return out

    def resolve_parties(
        side: str, ent: str, cp_name: str, cp_acct: str, txt: str, txt_sp: str, txt_s: str, rmt: str, xml_ultmt: str
    ) -> Tuple[List[str], float, str]:
        """Exact parity with frozen V4 resolve_parties."""
        pidx = cust_idx if side == "AR" else sup_idx

        def filter_ent(pids: List[str]) -> List[str]:
            if ent != "ES00" or side == "AR":
                ep = [p for p in pids if pidx.party_entity.get(p) == ent]
                if ep:
                    return ep
            return pids

        if side == "AR":
            m = V4._RE_MANDATE.search(txt_sp + " " + rmt)
            if m:
                pid = pidx.by_mandate.get(m.group(1).upper())
                if pid:
                    return pidx.expand_group([pid]), 1.0, "mandate"

        if xml_ultmt:
            pids, conf = pidx.match_name(xml_ultmt)
            if pids and conf >= 0.68:
                return pidx.expand_group(filter_ent(pids)), conf, "ultmt_dbtr"

        for pat in V4._RE_ULTIMATE_PATTERNS:
            for src_s in (txt_sp, rmt, txt_s):
                if not src_s:
                    continue
                m = pat.search(src_s)
                if m:
                    pids, conf = pidx.match_name(m.group(1).strip())
                    if pids and conf >= 0.62:
                        return pidx.expand_group(filter_ent(pids)), conf, "ultimate_text"

        ibans = []
        if cp_acct:
            ibans.append(cp_acct)
        for im in V4._RE_IBAN.findall(txt_sp + " " + txt_s):
            if im not in ibans:
                ibans.append(im)
        for ib in ibans:
            pids = pidx.by_iban.get(ib)
            if pids:
                return pidx.expand_group(filter_ent(pids)), 1.0, "iban"

        if cp_name:
            pids, conf = pidx.match_name(cp_name)
            if pids and conf >= 0.58:
                return pidx.expand_group(filter_ent(pids)), conf, "cp_name"

        m_n43_de = re.search(r"TRANSFERENCIA\s+(?:DE|A)\s+(.+?)\s*\|\s*CONCEPTO:", txt or "", re.I)
        if m_n43_de:
            stitched_nm = m_n43_de.group(1).replace(" | ", "").strip()
            pids, conf = pidx.match_name(stitched_nm)
            if pids and conf >= 0.56:
                return pidx.expand_group(filter_ent(pids)), conf, "text_payer_n43_de"

        if "SPEI RECIBIDO" in txt_sp.upper():
            spei_nm = V4._extract_spei_payer(txt_sp)
            if spei_nm:
                pids, conf = pidx.match_name(spei_nm)
                if pids and conf >= 0.56:
                    return pidx.expand_group(filter_ent(pids)), conf, "text_payer_spei"

        for pat in V4._RE_PAYER_PATTERNS:
            m = pat.search(txt or "") or pat.search(txt_sp or "")
            if m:
                cand_nm = m.group(1).strip()
                pids, conf = pidx.match_name(cand_nm)
                if pids and conf >= 0.56:
                    return pidx.expand_group(filter_ent(pids)), conf, "text_payer"

        if side == "AP" and "|" in (txt or ""):
            head = (txt or "").split("|", 1)[0].strip()
            if len(head) >= 6 and not any(head.upper().startswith(k) for k in ("TRANSFER", "TRANSF.", "PAGO ", "ABONO ", "DEVOLUCION", "ADEUDO", "COMISION", "CUOTA")):
                pids, conf = pidx.match_name(head)
                if pids and conf >= 0.58:
                    return pidx.expand_group(filter_ent(pids)), conf, "text_payer_n43_head"

        return [], 0.0, "none"

    def extract_doc_refs(
        side: str, ent: str, u_space: str, u_stitch: str, party_ids: List[str], book_ord: int,
        claimed_exclude: Optional[Set[int]] = None,
    ) -> List[int]:
        doc_map = by_doc_ar if side == "AR" else by_doc_ap
        po_map = by_po_ar if side == "AR" else by_po_ap
        pset = set(party_ids) if party_ids else None
        found_idxs: List[int] = []
        seen: Set[int] = set()
        seen_toks: Set[str] = set()

        for mrm in V4._RE_RMR_DOC.finditer(u_space):
            dn = norm_alnum(mrm.group(1))
            seen_toks.add(dn)
            idx = lookup_item_by_doc(dn, side, ent, pset, prefer_open=True)
            if idx is not None and idx not in seen and items[idx].issue_ord <= book_ord + 10:
                seen.add(idx)
                found_idxs.append(idx)

        raw_toks = V4._RE_DOC_TOK.findall(u_space) + V4._RE_DOC_TOK.findall(u_stitch)
        for tok in raw_toks:
            dn = norm_alnum(tok)
            if len(dn) < 5 or dn in seen_toks:
                continue
            seen_toks.add(dn)
            if dn in doc_map:
                idx = lookup_item_by_doc(dn, side, ent, pset, prefer_open=True)
                if idx is not None and idx not in seen and items[idx].issue_ord <= book_ord + 10:
                    if items[idx].entity == ent or (ent == "ES00" and side == "AP"):
                        seen.add(idx)
                        found_idxs.append(idx)

        for tok in V4._RE_PO_TOK.findall(u_space):
            pn = norm_alnum(tok)
            for raw_i in po_map.get(pn, []):
                i = resolve_redirect(raw_i)
                it = items[i]
                if it.cancelled or i in seen or it.issue_ord > book_ord + 10:
                    continue
                if it.entity != ent and not (ent == "ES00" and side == "AP"):
                    continue
                if pset and it.party_id not in pset:
                    continue
                seen.add(i)
                found_idxs.append(i)

        if party_ids:
            p_open = get_open_items_snapshot(side, party_ids, book_ord + 3)
            if p_open and len(p_open) <= 600:
                def _unique_hit(c_hits: List[V4.ItemRec]) -> Optional[V4.ItemRec]:
                    if len(c_hits) == 1:
                        return c_hits[0]
                    if len(c_hits) > 1 and claimed_exclude:
                        rem = [it for it in c_hits if it.idx not in claimed_exclude]
                        if len(rem) == 1:
                            return rem[0]
                    return None

                num_toks = list(dict.fromkeys(
                    [t for t in V4._RE_NUM_TOK.findall(u_space) if 5 <= len(t) <= 10]
                    + [t for t in V4._RE_NUM_TOK.findall(u_stitch) if 5 <= len(t) <= 10]
                ))
                al_toks = list(dict.fromkeys(
                    [norm_alnum(t) for t in re.split(r"[\s|,;:/\*\\]+", u_space) if 5 <= len(norm_alnum(t)) <= 16]
                    + [norm_alnum(t) for t in re.split(r"[\s|,;:/\*\\]+", u_stitch) if 5 <= len(norm_alnum(t)) <= 16]
                ))
                matched_toks: Set[str] = set()
                for nt in num_toks:
                    hits = [it for it in p_open if it.doc_num_digits.endswith(nt) or it.doc_num_norm.endswith(nt)]
                    uh = _unique_hit(hits)
                    if uh is not None:
                        i = resolve_redirect(uh.idx)
                        matched_toks.add(nt)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)
                    elif not hits and len(nt) >= 5:
                        shits = [it for it in p_open if nt in it.doc_num_digits]
                        uh2 = _unique_hit(shits)
                        if uh2 is not None:
                            i = resolve_redirect(uh2.idx)
                            matched_toks.add(nt)
                            if i not in seen:
                                seen.add(i)
                                found_idxs.append(i)
                for at in al_toks:
                    if at.isalpha() or at.isdigit() or len(at) < 6 or at in matched_toks:
                        continue
                    phits = [it for it in p_open if it.doc_num_norm.startswith(at) and it.doc_num_norm != at]
                    uh3 = _unique_hit(phits)
                    if uh3 is not None:
                        i = resolve_redirect(uh3.idx)
                        matched_toks.add(at)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)
                for at in al_toks:
                    if len(at) < 6 or at.isalpha() or at in matched_toks or at in seen_toks:
                        continue
                    if sum(c.isdigit() for c in at) < 4:
                        continue
                    thits = [it for it in p_open if V4.one_edit_close(at, it.doc_num_norm)]
                    uh4 = _unique_hit(thits)
                    if uh4 is not None:
                        i = resolve_redirect(uh4.idx)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)
        return found_idxs

    def resolve_pr_rows_entries(
        pr_rows: List[Tuple],
        ent: str,
        ccy: str,
        bord: int,
        is_transfer: bool,
        e2e_tag: str,
        proj_ap_consumed: Optional[Dict[int, int]] = None,
        proj_ap_e2e: Optional[Dict[int, str]] = None,
    ) -> List[AllocEntry]:
        entries: List[AllocEntry] = []
        for pr_r in pr_rows:
            _, _, _, _, _, benef, biban, pr_ccy, _, dnorm, dtype, damt = pr_r
            is_factor_ben = any(fk in benef.upper() for fk in V4.FACTOR_KEYWORDS)
            spids = []
            if not is_factor_ben:
                spids = sup_idx.by_iban.get(biban, []) if biban else []
                if not spids:
                    spids, _ = sup_idx.match_name(benef)
            pset = set(spids) if spids else None
            wtype = "APC" if (dtype == "CREDIT_NOTE" or damt < 0) else "API"
            idx = lookup_item_by_doc(dnorm, "AP", ent, pset, prefer_open=True, target_amt=abs(damt), want_type=wtype)
            if idx is None:
                idx = lookup_item_by_doc(dnorm, "AP", ent, None, prefer_open=True, target_amt=abs(damt), want_type=wtype)
            if idx is None:
                continue
            it = items[idx]
            p_cons = proj_ap_consumed.get(idx, 0) if proj_ap_consumed is not None else 0
            op = max(0, item_open_now(idx) - p_cons)
            prior_e2e = (proj_ap_e2e.get(idx) if proj_ap_e2e is not None else None) or settled_e2e_by_item.get(idx)
            a_val = abs(damt)
            exc = ""
            delta = a_val
            pre_k = PRECOND_NONE
            if is_transfer and op == 0 and it.item_type == "API" and prior_e2e and prior_e2e != e2e_tag:
                exc = "DUPLICATE_PAYMENT"
                delta = 0
                pre_k = PRECOND_REQUIRE_FULL
            elif it.item_type == "API" and op > 0 and a_val < op - 2:
                it.open_cents = op
                dc = V4.check_discount(it, a_val, bord)
                if dc:
                    a_val, exc = dc
                    delta = op if exc == "SHORT_DISCOUNT" else a_val
                else:
                    exc = "PARTIAL"
                    delta = a_val
            else:
                delta = min(op, a_val) if op > 0 else 0
            a_val, exc = V4.apply_fx_policy(it, ccy, a_val, exc)
            entries.append(AllocEntry(idx, a_val, exc, delta, pre_k, 0))
            if proj_ap_consumed is not None and delta > 0:
                proj_ap_consumed[idx] = p_cons + delta
                if proj_ap_e2e is not None and is_transfer and op - delta <= 2:
                    proj_ap_e2e[idx] = e2e_tag
        return entries

    def build_ra_entries(
        bdate: str, bord: int, txn_amt: int, txn_ccy: str, orig_amt: Optional[int], orig_ccy: str, ra_id: int, ent: str
    ) -> Optional[List[AllocEntry]]:
        _, ra_ent, payer_nm, payer_n, recv_d, fmt, pref, pdate, ra_ccy, hdr_tot, sum_paid, lcnt = ra_hdrs[ra_id]
        lines = ra_lines_map.get(ra_id, [])
        if not lines:
            return None
        pids, _ = cust_idx.match_name(payer_nm)
        pset = set(cust_idx.expand_group(pids)) if pids else None
        if ra_ccy and ra_ccy == txn_ccy:
            cash_ra = txn_amt
        elif orig_amt is not None and orig_ccy == ra_ccy:
            cash_ra = orig_amt
        elif hdr_tot is not None:
            cash_ra = hdr_tot
        else:
            cash_ra = txn_amt

        p_open_cache: Optional[List[V4.ItemRec]] = None
        resolved: List[Tuple[V4.ItemRec, int, int, int, str]] = []
        for doc_norm, ddate, gross, ded, reason, paid, order_norm in lines:
            idx = lookup_item_by_doc(doc_norm, "AR", ent, pset, prefer_open=True, target_amt=abs(gross or paid))
            if idx is None and order_norm:
                for raw_i in by_po_ar.get(order_norm, []):
                    i = resolve_redirect(raw_i)
                    if items[i].entity == ent and (not pset or items[i].party_id in pset):
                        idx = i
                        break
            if idx is None and pset and len(doc_norm) >= 5:
                if p_open_cache is None:
                    p_open_cache = get_open_items_snapshot("AR", list(pset), bord + 7)
                ddig = digits_only(doc_norm)
                for it in p_open_cache:
                    if (ddig and len(ddig) >= 5 and it.doc_num_digits.endswith(ddig)) or V4.one_edit_close(doc_norm, it.doc_num_norm):
                        idx = resolve_redirect(it.idx)
                        break
            if idx is None:
                continue
            it = items[idx]
            resolved.append((it, gross if gross is not None else paid, ded or 0, paid, (reason or "").strip().upper()))
        if not resolved:
            return None

        line_paid_sum = sum(x[3] for x in resolved)
        txt_residual = line_paid_sum - cash_ra if (fmt == "txt" and line_paid_sum > cash_ra + 2) else 0
        txt_override: Dict[int, Tuple[int, str]] = {}
        if txt_residual > 2:
            disc_lines = []
            for k_i, (it, gr, dd, pd, rsn) in enumerate(resolved):
                if it.item_type == "ARI" and not rsn and dd == 0:
                    dc = V4.discount_cash_cents(it)
                    if dc is not None:
                        disc_lines.append((k_i, it, it.total_cents - dc))
            if disc_lines:
                tot_d = sum(d for _, _, d in disc_lines)
                if abs(tot_d - txt_residual) <= len(disc_lines) + 2:
                    for k_i, it, d_amt in disc_lines:
                        op = item_open_now(it.idx) or it.total_cents
                        if bord <= it.issue_ord + it.disc_days + V4.DISCOUNT_GRACE_DAYS:
                            txt_override[k_i] = (op, "SHORT_DISCOUNT")
                        else:
                            txt_override[k_i] = (it.total_cents - d_amt, "PARTIAL")
                    txt_residual = 0
                else:
                    for k_i, it, d_amt in disc_lines:
                        if abs(d_amt - txt_residual) <= 2:
                            op = item_open_now(it.idx) or it.total_cents
                            if bord <= it.issue_ord + it.disc_days + V4.DISCOUNT_GRACE_DAYS:
                                txt_override[k_i] = (op, "SHORT_DISCOUNT")
                            else:
                                txt_override[k_i] = (it.total_cents - d_amt, "PARTIAL")
                            txt_residual = 0
                            break
            if txt_residual > 2:
                for rate in V4.WITHHOLDING_RATES:
                    wh_tot = sum(
                        int(round(it.total_cents * rate))
                        for it, _, _, _, _ in resolved
                        if it.item_type == "ARI" and (it.entity in V4.WITHHOLDING_ENTITIES or it.party_country in V4.WITHHOLDING_COUNTRIES)
                    )
                    if wh_tot > 0 and abs(wh_tot - txt_residual) <= len(resolved) + 2:
                        for k_i, (it, _, _, _, _) in enumerate(resolved):
                            if it.item_type == "ARI" and (it.entity in V4.WITHHOLDING_ENTITIES or it.party_country in V4.WITHHOLDING_COUNTRIES):
                                txt_override[k_i] = (item_open_now(it.idx) or it.total_cents, "SHORT_WITHHOLDING")
                        txt_residual = 0
                        break
            if txt_residual > 2:
                best_k = None
                best_sc = -1
                for k_i, (it, gr, dd, pd, rsn) in enumerate(resolved):
                    if it.item_type != "ARI" or rsn or pd <= txt_residual:
                        continue
                    rem_paid = pd - txt_residual
                    it.open_cents = item_open_now(it.idx) or it.total_cents
                    sc = 100 if V4.check_pdf_tranche(it, rem_paid) is not None else 0
                    ratio = rem_paid / max(1, it.total_cents)
                    for clean_r in (0.5, 0.4, 0.6, 0.3, 0.7, 0.25, 0.75, 0.8, 0.2):
                        if abs(ratio - clean_r) < 0.002:
                            sc += 50
                            break
                    if sc > best_sc:
                        best_sc = sc
                        best_k = k_i
                if best_k is not None and best_sc >= 50:
                    txt_override[best_k] = (resolved[best_k][3] - txt_residual, "PARTIAL")
                    txt_residual = 0

        entries: List[AllocEntry] = []
        for k_i, (it, gross, ded, paid, reason) in enumerate(resolved):
            op = item_open_now(it.idx)
            it.open_cents = op if op > 0 else it.total_cents
            if it.item_type == "ARC" or paid < 0:
                amt = abs(paid) if paid else (op or it.total_cents)
                entries.append(AllocEntry(it.idx, amt, "", amt))
                continue
            if k_i in txt_override:
                amt, exc = txt_override[k_i]
            elif reason == "DISCOUNT":
                if bord <= it.issue_ord + it.disc_days + V4.DISCOUNT_GRACE_DAYS:
                    amt, exc = (op if op > 0 else it.total_cents), "SHORT_DISCOUNT"
                else:
                    amt, exc = paid, "PARTIAL"
            elif reason == "RET":
                amt, exc = (op if op > 0 else it.total_cents), "SHORT_WITHHOLDING"
            elif reason in V4.DISPUTE_REASONS or (reason and reason not in ("", "DISCOUNT", "RET")):
                amt, exc = paid, "SHORT_DISPUTE"
            elif gross > paid + 2:
                wh = V4.check_withholding(it, paid)
                dc = V4.check_discount(it, paid, bord) if wh is None else None
                tr = V4.check_pdf_tranche(it, paid) if (wh is None and dc is None) else None
                if wh is not None:
                    amt, exc = wh
                elif dc is not None:
                    amt, exc = dc
                elif tr is not None:
                    amt, exc = tr
                else:
                    amt, exc = paid, "PARTIAL"
            else:
                if op > 0 and paid < op - 2:
                    tr = V4.check_pdf_tranche(it, paid)
                    if tr is not None:
                        amt, exc = tr
                    else:
                        amt, exc = paid, "PARTIAL"
                else:
                    amt, exc = (op if op > 0 else paid), ""
            amt, exc = V4.apply_fx_policy(it, txn_ccy, amt, exc)
            raw_d = (op if op > 0 else it.total_cents) if exc in ("", "SHORT_DISCOUNT", "SHORT_WITHHOLDING", "SHORT_BANK_CHARGES", "FX_DIFFERENCE", "OVERPAYMENT") else amt
            delta = min(op, raw_d) if op > 0 else 0
            entries.append(AllocEntry(it.idx, amt, exc, delta))
        return entries

    # -----------------------------------------------------------------------
    # Scope Hypothesis Generator (100% non-mutating over window-start ledger state!)
    # -----------------------------------------------------------------------
    total_nodes_expanded = 0
    total_hyps_generated = 0
    cand_pool_sizes: List[int] = []
    episode_stats_agg: Counter = Counter()

    def generate_scope_hypotheses(
        scope_tidxs: List[int],
        enable_multi: bool,
    ) -> Tuple[List[Hypothesis], Dict[str, Any]]:
        nonlocal total_nodes_expanded, total_hyps_generated
        hyps: List[Hypothesis] = []
        hid = 0

        # Track within-scope projected settlements/partials for exact conditional preconditions!
        proj_dd_by_bm: Dict[Tuple[str, str, int], List[int]] = defaultdict(list)
        proj_dd_by_m: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        proj_chq: Dict[Tuple[str, str], List[List[Tuple[int, int]]]] = defaultdict(list)
        proj_pr_e2e: Dict[str, List[Tuple[int, int]]] = {}
        proj_full_items: Set[int] = set()
        # Items projected to be reopened by an earlier RETURNED hypothesis within the same scope!
        proj_reopened_items: Dict[int, int] = {}
        # item_idx -> list of projected remaining balances after an earlier within-scope partial/dispute
        proj_remainders: Dict[int, List[int]] = defaultdict(list)
        # Items exclusively claimed by high-conf T1/T1.5/T2 exact refs or projected full (O(1) incremental set!)
        claimed_high_conf: Set[int] = set()
        scope_claimed_or_full: Set[int] = set()
        proj_conf_e2es: Set[str] = set()
        proj_used_res: Set[str] = set()
        proj_ap_consumed: Dict[int, int] = {}
        proj_ap_e2e: Dict[int, str] = {}
        proj_ar_partial: Dict[int, int] = {}
        party_t_counter: Counter = Counter()
        # Episode candidates for M1/M2a/M2b
        ep_txns: List[EpisodeTxn] = []
        ep_group_keys: Set[Tuple[str, str, str]] = set()
        # Cache for confirming run allocations & side effects
        post_commit_hooks: Dict[int, Tuple[str, Any]] = {}

        def add_h(
            tidx: int,
            allocs: Sequence[AllocEntry],
            cat: str,
            exc_cat: str,
            resources: Tuple[str, ...],
            tier: str,
            score: int,
            is_abstain: bool = False,
            hook: Optional[Tuple[str, Any]] = None,
        ) -> int:
            nonlocal hid
            h_id = hid
            hid += 1
            # For multi-line external batch/RA schedules, ensure duplicate-item rows within the same batch
            # cannot overflow item_open_now and cause an entire 200-line batch to be rejected!
            if len(allocs) >= 2 and tier.startswith("T1_"):
                rem_cap: Dict[int, int] = {}
                safe_allocs: List[AllocEntry] = []
                for ae in allocs:
                    if ae.delta_consumed > 0:
                        cap_i = rem_cap.get(ae.item_idx, item_open_now(ae.item_idx))
                        d_use = min(ae.delta_consumed, max(0, cap_i))
                        rem_cap[ae.item_idx] = cap_i - d_use
                        if d_use != ae.delta_consumed:
                            ae = AllocEntry(ae.item_idx, ae.amount_cents, ae.exception, d_use, ae.precond_kind, ae.precond_val)
                    safe_allocs.append(ae)
                allocs = safe_allocs
            hyps.append(
                Hypothesis(
                    hid=h_id,
                    txns=(tidx,),
                    allocs=tuple((tidx, ae) for ae in allocs),
                    category=cat,
                    exc_cat=exc_cat,
                    resources=resources,
                    tier=tier,
                    score=score,
                    is_multi_txn=False,
                    is_abstain=is_abstain,
                )
            )
            if hook is not None:
                post_commit_hooks[h_id] = hook
            # Record within-scope projected full settlements, reopenings & partial remainders
            for ae in allocs:
                if ae.delta_consumed < 0:
                    proj_reopened_items[ae.item_idx] = max(proj_reopened_items.get(ae.item_idx, 0), -ae.delta_consumed)
                    proj_full_items.discard(ae.item_idx)
                    scope_claimed_or_full.discard(ae.item_idx)
                    claimed_high_conf.discard(ae.item_idx)
                    if ae.item_idx in proj_ap_consumed:
                        proj_ap_consumed[ae.item_idx] = max(0, proj_ap_consumed[ae.item_idx] + ae.delta_consumed)
                    proj_ap_e2e.pop(ae.item_idx, None)
                elif ae.delta_consumed > 0:
                    proj_reopened_items.pop(ae.item_idx, None)
                    op0 = item_open_now(ae.item_idx)
                    if ae.delta_consumed >= op0 - 2:
                        proj_full_items.add(ae.item_idx)
                        scope_claimed_or_full.add(ae.item_idx)
                    elif 0 < ae.delta_consumed < op0 - 2:
                        rem = op0 - ae.delta_consumed
                        if rem not in proj_remainders[ae.item_idx]:
                            proj_remainders[ae.item_idx].append(rem)
            return h_id

        def scope_open_amt(i_idx: int) -> int:
            op = item_open_now(i_idx)
            if op > 0:
                return op
            return proj_reopened_items.get(i_idx, 0)

        def get_scope_open_items(side_s: str, pids_s: List[str], max_iord: int) -> List[V4.ItemRec]:
            out_s = get_open_items_snapshot(side_s, pids_s, max_iord)
            if proj_reopened_items:
                have = {x.idx for x in out_s}
                pset_s = set(pids_s)
                for r_idx, r_amt in proj_reopened_items.items():
                    if r_idx not in have and r_amt > 0:
                        it_r = items[r_idx]
                        if not it_r.cancelled and it_r.side == side_s and it_r.party_id in pset_s and it_r.issue_ord <= max_iord:
                            out_s.append(it_r)
            return out_s

        for tidx in scope_tidxs:
            (
                tid, aid, ent, bank, sfmt, bdate, vdate,
                amt, ccy, bcode, bsub, r1, r2, txt, txt_s,
                cp_name, cp_acct, e2e, rmt,
                orig_amt, orig_ccy, xml_chrgs, xml_chrgs_ccy, xml_chrgs_br,
                xml_rtr_rsn, xml_xchg, xml_ultmt, xml_btch_cnt,
            ) = txn_rows[tidx]

            # Always emit explicit abstention hypothesis (score = 0, guarantees feasibility)
            if amt > 0:
                add_h(tidx, (), "UNIDENTIFIED", "UNIDENTIFIED", (), "T4_abstain_unidentified", config.w_abstain, is_abstain=True)
            else:
                add_h(tidx, (), "BANK_FEES", "", (), "T4_abstain_debit_fallback", config.w_abstain, is_abstain=True)

            # ---- T0: Global Double-Entry Bank Graph ----
            pre = global_pre.get(tid)
            if pre is not None:
                add_h(tidx, (), pre[0], pre[1], (), f"T0_double_entry_{pre[0]}", config.w_t0_t1a_cat)
                continue

            bord = txn_ords[tidx]
            abs_amt = abs(amt)
            txt_sp = (txt or "").replace(" | ", " ")
            u_sp = txt_sp.upper()
            u_st = (txt_s or txt or "").upper()
            u_rmt = (rmt or "").upper()
            u_meta = " ".join(p for p in (u_rmt, (r1 or "").upper(), (r2 or "").upper(), (e2e or "").upper()) if p)
            u_space = (u_sp + " " + u_meta).strip()
            u_stitch = (u_st + " " + u_meta).strip()

            if orig_amt is None and "/OCMT/" in u_sp:
                mo = V4._RE_OCMT.search(u_sp)
                if mo:
                    orig_ccy = mo.group(1).upper()
                    orig_amt = int(round(float(mo.group(2).replace(",", ".")) * 100))

            # ---- T1A: Deterministic No-Item Categories ----
            cat_hit: Optional[Tuple[str, str, str]] = None
            if bcode in ("ACMT/MCOP/CHRG", "NCHG") or (sfmt == "n43" and bcode == "17" and amt < 0 and "INTERES" not in u_space):
                cat_hit = ("BANK_FEES", "", "T1_cat_bank_fees")
            elif amt < 0 and any(k in u_space for k in ("COMISION ", "COMISIONES ", "LIQUIDACION CTA.CTO", "SERV. EM. TRANSF", "ACCOUNT MAINTENANCE FEE", "LIQUIDACION DE INTERESES, COMISIONES")):
                cat_hit = ("BANK_FEES", "", "T1_cat_bank_fees_txt")
            elif bcode in ("ACMT/MDOP/INTR", "NINT") or "LIQUIDACION INTERESES" in u_space:
                cat_hit = ("INTEREST_INCOME" if amt > 0 else "INTEREST_EXPENSE", "", "T1_cat_interest")
            elif bcode in ("PMNT/ICDT/SALA", "NSAL") or (amt < 0 and any(k in u_space for k in ("NOMINAS ", "NOMINA ", "PAYROLL ", "PAG NOMINAS"))):
                cat_hit = ("PAYROLL", "", "T1_cat_payroll")
            elif bcode == "PMNT/IDDT/OODD" or (amt < 0 and any(k in u_space for k in ("SOCIAL CHARGES", "TGSS.", "SEG. SOCIAL COTIZ"))):
                cat_hit = ("SOCIAL_SECURITY", "", "T1_cat_social")
            elif bcode == "PMNT/ICDT/TAXS" or any(k in u_space for k in ("IMPUESTOS MOD", "TAX PAYMENT", "TAX AUTHORITY", "VAT RETURN", "DEVOLUCION AEAT", "TAX REFUND")):
                cat_hit = ("TAX_REFUND" if amt > 0 else "TAX_PAYMENT", "", "T1_cat_tax")
            elif amt > 0 and ("DISPOSICION POLIZA CREDITO" in u_space or "LOAN DRAWDOWN" in u_space):
                cat_hit = ("LOAN_DRAWDOWN", "", "T1_cat_loan_drawdown")
            elif bcode in ("LDAS/CSLN/PPAY", "NLDP") or (sfmt == "n43" and bcode == "05") or (amt < 0 and ("AMORTIZACION DE PRESTAMO" in u_space or u_sp.startswith("PRES."))):
                cat_hit = ("LOAN_REPAYMENT", "", "T1_cat_loan_repay")
            elif amt < 0 and any(k in u_space for k in ("CUOTA LEASING", "CUOTA RENTING", "CUOTA ARRENDAMIENTO", "CUOTA LSG")):
                cat_hit = ("LEASING", "", "T1_cat_leasing")
            elif amt < 0 and any(k in u_space for k in ("PRIMA SEGURO", "INSURANCE PREMIUM", "SEGUROS MULTIRRIESGO")):
                cat_hit = ("INSURANCE", "", "T1_cat_insurance")
            elif bcode == "PMNT/CCRD/OTHR" or (amt < 0 and "ADEUDO MENSUAL DE TARJETA" in u_space):
                cat_hit = ("CARD_EXPENSES", "", "T1_cat_card_exp")
            elif "DEVOLUCION PAGO DUPLICADO" in u_space or "REFUND DUPLICATE PAYMENT" in u_space:
                cat_hit = ("CUSTOMER_REFUND" if amt < 0 else "SUPPLIER_REFUND", "", "T1_cat_dup_refund")
            elif amt > 0 and (
                bcode == "PMNT/CNTR/CDPT"
                or any(k in u_space for k in ("INGRESO EFECTIVO", "INGRESO CAJERO", "VERSEMENT ESPECES", "VERSAMENTO CONTANTI", "DEPOSITO EN EFECTIVO"))
            ):
                cat_hit = ("UNIDENTIFIED", "UNIDENTIFIED", "T1_cat_cash_deposit")
            elif amt > 0 and ("PROFORMA" in u_space or V4._RE_PROFORMA.search(u_space) or V4._RE_PROFORMA.search(u_stitch)):
                if V4._RE_PROFORMA.search(u_space) or V4._RE_PROFORMA.search(u_stitch) or "ANTICIPO PROFORMA" in u_space:
                    cat_hit = ("CUSTOMER_ADVANCE", "", "T1_cat_proforma")

            if cat_hit is not None:
                add_h(tidx, (), cat_hit[0], cat_hit[1], (), cat_hit[2], config.w_t0_t1a_cat)
                continue

            # ---- T1B: Deterministic Channel / Batch Joins & Returns ----
            t1_emitted = False

            # 1. Returned Cheques
            if amt < 0 and (bcode == "PMNT/RCHQ/UPCQ" or "RETURNED ITEM CHK" in u_space or "CHEQUE IMPAYE" in u_space):
                mchk = V4._RE_CHQ_RET.search(u_space)
                if mchk:
                    cnum = mchk.group(1)
                    recs_live = live_chq_settled.get((aid, cnum))
                    if not recs_live:
                        for oaid in acct_ids:
                            recs_live = live_chq_settled.get((oaid, cnum))
                            if recs_live:
                                break
                    recs_proj = proj_chq.get((aid, cnum))
                    if not recs_proj:
                        for oaid in acct_ids:
                            recs_proj = proj_chq.get((oaid, cnum))
                            if recs_proj:
                                break
                    if recs_proj:
                        ents_ret = [AllocEntry(i, a, "RETURNED", -a, PRECOND_REQUIRE_CLEARED_GE, a) for i, a in recs_proj[-1]]
                        add_h(tidx, ents_ret, "", "", (), "T1_chq_return", config.w_t1b_batch)
                        t1_emitted = True
                    elif recs_live:
                        ents_ret = [AllocEntry(i, a, "RETURNED", -a, PRECOND_REQUIRE_CLEARED_GE, a) for i, a in recs_live[-1][1]]
                        add_h(tidx, ents_ret, "", "", (), "T1_chq_return", config.w_t1b_batch)
                        t1_emitted = True
                    else:
                        dep_rows = chq_by_num.get((aid, cnum), [])
                        if not dep_rows:
                            for oaid in acct_ids:
                                dep_rows = chq_by_num.get((oaid, cnum), [])
                                if dep_rows:
                                    break
                        if dep_rows:
                            dr = dep_rows[-1]
                            pids, _ = cust_idx.match_name(dr[6])
                            pset = set(cust_idx.expand_group(pids)) if pids else None
                            idx = lookup_item_by_doc(dr[8], "AR", ent, pset, prefer_open=False, target_amt=abs_amt) if dr[8] else None
                            if idx is not None:
                                add_h(tidx, [AllocEntry(idx, abs_amt, "RETURNED", -abs_amt, PRECOND_REQUIRE_CLEARED_GE, abs_amt)], "", "", (), "T1_chq_return_db", config.w_t1b_batch)
                                t1_emitted = True
                if t1_emitted:
                    continue

            # 2. Direct Debit Returns
            is_dd_ret = amt < 0 and (
                bcode == "PMNT/RDDT/UPDD"
                or (bcode == "NRTI" and amt < 0)
                or (sfmt == "n43" and bcode == "14" and amt < 0)
                or any(k in u_space for k in ("DEVOLUCION RECIBO", "RUECKLASTSCHRIFT", "IMPAYE PRLV", "SDD RETURN"))
            )
            if is_dd_ret:
                mm = V4._RE_MANDATE.search(u_space)
                mb = V4._RE_DD_BATCH.search(u_space)
                mand = mm.group(1).upper() if mm else ""
                bid = mb.group(1) if mb else ""
                hit_idx = None
                if bid and mand:
                    if proj_dd_by_bm.get((bid, mand, abs_amt)):
                        hit_idx = proj_dd_by_bm[(bid, mand, abs_amt)][-1]
                    else:
                        recs = live_dd_settled.get((bid, mand, abs_amt))
                        if recs:
                            hit_idx = recs[-1][1]
                if hit_idx is None and mand:
                    # Check MOST RECENT within-scope DD collection FIRST before prior-window live cache!
                    if proj_dd_by_m.get((mand, abs_amt)):
                        hit_idx = proj_dd_by_m[(mand, abs_amt)][-1]
                    else:
                        recs = live_dd_by_mandate.get((mand, abs_amt))
                        if recs:
                            valid = [x for x in recs if x[0] <= bord]
                            hit_idx = (valid[-1] if valid else recs[-1])[1]
                if hit_idx is None and mand:
                    cand_dds = dd_by_mandate_amt.get((mand, abs_amt), [])
                    best_dd = None
                    for dbid, ddt, drem in cand_dds:
                        if bid and dbid != bid:
                            continue
                        dord = V4._date_to_ord(ddt)
                        if dord <= bord + 2:
                            if best_dd is None or dord > best_dd[0]:
                                best_dd = (dord, drem)
                    if best_dd is not None:
                        pid = cust_idx.by_mandate.get(mand)
                        pset = {pid} if pid else None
                        drem = best_dd[1]
                        hit_idx = lookup_item_by_doc(drem, "AR", ent, pset, prefer_open=False, target_amt=abs_amt)
                        if hit_idx is None and pid and drem.startswith("RECIBO"):
                            suf = digits_only(drem)
                            if len(suf) >= 5:
                                for raw_i in by_party_ar.get(pid, []):
                                    it = items[raw_i]
                                    if not it.cancelled and it.doc_num_digits.endswith(suf) and it.total_cents == abs_amt:
                                        hit_idx = resolve_redirect(raw_i)
                                        break
                if hit_idx is None and mand:
                    pid = cust_idx.by_mandate.get(mand)
                    if pid:
                        cands = [
                            items[i] for i in by_party_ar.get(pid, [])
                            if items[i].item_type == "ARI" and not items[i].cancelled
                            and items[i].total_cents == abs_amt and items[i].issue_ord <= bord
                        ]
                        if cands:
                            hit_idx = cands[-1].idx
                if hit_idx is not None:
                    # If item was settled pre-phase (not yet cleared in our DB), allow return without blocking on c0==0
                    is_tracked = (consumed_global.get(hit_idx, 0) >= abs_amt - 2) or (hit_idx in proj_full_items)
                    pk = PRECOND_REQUIRE_CLEARED_GE if is_tracked else PRECOND_NONE
                    delta_r = -abs_amt if is_tracked else 0
                    add_h(tidx, [AllocEntry(hit_idx, abs_amt, "RETURNED", delta_r, pk, abs_amt)], "", "", (), "T1_dd_return", config.w_t1b_batch)
                    continue

            # 3. Direct Debit Collection Batches
            is_dd_batch = amt > 0 and (
                bcode == "PMNT/RDDT/ESDD"
                or (bcode == "NDDT" and amt > 0)
                or (sfmt == "n43" and bcode == "03" and amt > 0)
                or any(k in u_space for k in ("REMESA SEPA", "LASTSCHRIFT EINZUG", "PRELEVEMENTS SEPA", "SDD COLLECTION", "ACH DEBIT ORIGINATION"))
            )
            if is_dd_batch:
                mb = V4._RE_DD_BATCH.search(u_space)
                bid = mb.group(1) if mb else ""
                if not bid or bid not in dd_by_batch:
                    for cbid, cdt in dd_by_acct_tot.get((aid, amt), []):
                        rk_dd = f"DD:{cbid}"
                        if rk_dd not in used_resources_global and rk_dd not in proj_used_res and abs(V4._date_to_ord(cdt) - bord) <= 7:
                            bid = cbid
                            break
                if bid and bid in dd_by_batch and f"DD:{bid}" not in used_resources_global and f"DD:{bid}" not in proj_used_res:
                    proj_used_res.add(f"DD:{bid}")
                    entries = []
                    hook_dd = []
                    for row_dd in dd_by_batch[bid]:
                        _, cdate, _, _, _, _, mand, dname, diban, ramt, rnorm, rep = row_dd
                        pid = cust_idx.by_mandate.get(mand)
                        if not pid and diban:
                            ps = cust_idx.by_iban.get(diban)
                            if ps:
                                pid = ps[0]
                        pset = {pid} if pid else None
                        idx = lookup_item_by_doc(rnorm, "AR", ent, pset, prefer_open=True, target_amt=ramt)
                        if idx is None and pid and rnorm:
                            suf = digits_only(rnorm)
                            if len(suf) >= 5:
                                open_hits = []
                                any_hits = []
                                for raw_i in by_party_ar.get(pid, []):
                                    it = items[raw_i]
                                    if it.cancelled or it.item_type != "ARI":
                                        continue
                                    if it.doc_num_digits.endswith(suf) or it.doc_num_norm.endswith(rnorm):
                                        if item_open_now(raw_i) > 0:
                                            open_hits.append(raw_i)
                                        any_hits.append(raw_i)
                                if open_hits:
                                    idx = resolve_redirect(open_hits[0])
                                elif any_hits:
                                    idx = resolve_redirect(any_hits[-1])
                        if idx is None and pid:
                            for raw_i in open_by_party_ar.get(pid, ()):
                                it = items[raw_i]
                                if not it.cancelled and it.item_type == "ARI" and item_open_now(raw_i) == ramt and it.issue_ord <= bord + 3:
                                    idx = raw_i
                                    break
                        if idx is None and pid and rep == "Y":
                            cands_rep = closed_by_party_amt_ar.get((pid, ramt), [])
                            if cands_rep:
                                idx = cands_rep[-1]
                        if idx is not None:
                            dlt_dd = min(ramt, item_open_now(idx))
                            entries.append(AllocEntry(idx, ramt, "", dlt_dd))
                            proj_dd_by_bm[(bid, mand, ramt)].append(idx)
                            proj_dd_by_m[(mand, ramt)].append(idx)
                            hook_dd.append((bid, mand, ramt, bord, idx))
                            claimed_high_conf.add(idx)
                    if entries:
                        add_h(tidx, entries, "", "", (f"DD:{bid}",), "T1_dd_batch", config.w_t1b_batch + 500 * len(entries), hook=("DD", hook_dd))
                        continue

            # 4. Card Chargebacks
            if amt < 0 and (bcode == "PMNT/CCRD/CHRG" or "CHARGEBACK" in u_space):
                mc4 = V4._RE_CARD4.search(u_space)
                mmid = V4._RE_MID.search(u_space)
                hit_idx = None
                if mc4 and mmid:
                    card_mask = "****" + mc4.group(1)
                    mid = mmid.group(1)
                    recs = card_by_acct_mid_card.get((aid, mid, card_mask, abs_amt), [])
                    if not recs:
                        for oaid in acct_ids:
                            recs = card_by_acct_mid_card.get((oaid, mid, card_mask, abs_amt), [])
                            if recs:
                                break
                    if recs:
                        valid = [x for x in recs if V4._date_to_ord(x[0]) <= bord]
                        ord_norm = (valid[-1] if valid else recs[-1])[1]
                        hit_idx = lookup_item_by_doc(ord_norm, "AR", ent, None, prefer_open=False, target_amt=abs_amt)
                if hit_idx is None:
                    ccands = [items[i] for i in by_card_amt.get((ent, abs_amt), []) if items[i].issue_ord <= bord and not items[i].cancelled]
                    if ccands:
                        hit_idx = ccands[-1].idx
                if hit_idx is not None:
                    is_tracked = (consumed_global.get(hit_idx, 0) >= abs_amt - 2) or (hit_idx in proj_full_items)
                    pk = PRECOND_REQUIRE_CLEARED_GE if is_tracked else PRECOND_NONE
                    delta_r = -abs_amt if is_tracked else 0
                    add_h(tidx, [AllocEntry(hit_idx, abs_amt, "RETURNED", delta_r, pk, abs_amt)], "", "", (), "T1_card_chargeback", config.w_t1b_batch)
                    continue

            # 5. Card Acquirer Settlements
            is_card = amt > 0 and (
                bcode == "PMNT/CCRD/POSD"
                or (sfmt == "n43" and bcode == "12" and amt > 0)
                or any(k in u_space for k in ("CARD SETTLEMENT", "LIQUIDACION REMESA DE COMERCIOS", "REMISE CB "))
                or u_sp.startswith("ON ")
            )
            if is_card:
                mmid = V4._RE_MID.search(u_space)
                mid_hint = mmid.group(1) if mmid else ""
                chosen_sids = []
                for d_net in (0, 1, -1, 2, -2):
                    for sid, cmid, sdt in card_by_acct_net.get((aid, amt + d_net), []):
                        rk_c = f"CARD:{aid}:{sid}"
                        if rk_c in used_resources_global or rk_c in proj_used_res:
                            continue
                        if mid_hint and cmid != mid_hint:
                            continue
                        if abs(V4._date_to_ord(sdt) - bord) <= 7:
                            chosen_sids.append((abs(V4._date_to_ord(sdt) - bord), sid))
                    if chosen_sids:
                        break
                if chosen_sids:
                    chosen_sids.sort()
                    for rank_c, (_, sid) in enumerate(chosen_sids[:1]):
                        rk_c = f"CARD:{aid}:{sid}"
                        entries = []
                        for crow in card_by_sid[(aid, sid)]:
                            order_norm = crow[5]
                            gross_c = crow[8]
                            idx = lookup_item_by_doc(order_norm, "AR", ent, None, prefer_open=True, target_amt=gross_c)
                            if idx is None:
                                for raw_i in by_po_ar.get(order_norm, []):
                                    i = resolve_redirect(raw_i)
                                    if items[i].entity == ent and not items[i].cancelled:
                                        idx = i
                                        break
                            if idx is not None:
                                entries.append(AllocEntry(idx, gross_c, "", min(gross_c, item_open_now(idx))))
                                claimed_high_conf.add(idx)
                                scope_claimed_or_full.add(idx)
                        if entries:
                            proj_used_res.add(rk_c)
                            add_h(tidx, entries, "", "", (rk_c,), "T1_card_settlement", config.w_t1b_batch + 500 * len(entries) - 100 * rank_c)
                    if chosen_sids:
                        continue

            # 6. Cheque / Lockbox Deposits
            is_chq = amt > 0 and (
                bcode in ("PMNT/RCHQ/CCHQ", "NCHK")
                or any(k in u_space for k in ("LOCKBOX ", "REMISE DE CHEQUES", "CHEQUE DEPOSIT"))
            )
            if is_chq:
                mdep = V4._RE_CHQ_DEP.search(u_space)
                dep_id = mdep.group(1).upper() if mdep else ""
                if not dep_id or dep_id not in chq_by_dep:
                    for cdid, cdt in chq_by_acct_tot.get((aid, amt), []):
                        rk_ch = f"CHQ:{cdid}"
                        if rk_ch not in used_resources_global and rk_ch not in proj_used_res and abs(V4._date_to_ord(cdt) - bord) <= 7:
                            dep_id = cdid
                            break
                if dep_id and dep_id in chq_by_dep and f"CHQ:{dep_id}" not in used_resources_global and f"CHQ:{dep_id}" not in proj_used_res:
                    proj_used_res.add(f"CHQ:{dep_id}")
                    entries = []
                    hook_chq = []
                    for chq in chq_by_dep[dep_id]:
                        _, _, _, _, _, cnum, drawer, camt, stub = chq
                        chq_ents: List[AllocEntry] = []
                        pids, _ = cust_idx.match_name(drawer)
                        pids = cust_idx.expand_group(pids) if pids else []
                        pset = set(pids) if pids else None
                        idx = lookup_item_by_doc(stub, "AR", ent, pset, prefer_open=True, target_amt=camt) if stub else None
                        if idx is None and stub and pids:
                            sdig = digits_only(stub)
                            for it in get_open_items_snapshot("AR", pids, bord):
                                if (sdig and len(sdig) >= 4 and it.doc_num_digits.endswith(sdig)) or it.doc_num_norm.endswith(stub):
                                    idx = resolve_redirect(it.idx)
                                    break
                        if idx is not None:
                            it = items[idx]
                            op = item_open_now(idx) or it.total_cents
                            it.open_cents = op
                            if abs(op - camt) <= 2:
                                chq_ents.append(AllocEntry(idx, op, "", op))
                            else:
                                dc = V4.check_discount(it, camt, bord) or V4.check_withholding(it, camt) or V4.check_pdf_tranche(it, camt)
                                if dc:
                                    dlt = op if dc[1] in ("SHORT_DISCOUNT", "SHORT_WITHHOLDING", "") else dc[0]
                                    chq_ents.append(AllocEntry(idx, dc[0], dc[1], dlt))
                                elif camt < op:
                                    chq_ents.append(AllocEntry(idx, camt, "PARTIAL", camt))
                                else:
                                    chq_ents.append(AllocEntry(idx, op, "OVERPAYMENT", op))
                        elif pids:
                            cands = [it for it in get_open_items_snapshot("AR", pids, bord) if it.currency == ccy]
                            cands.sort(key=lambda x: (x.issue_ord, x.idx))
                            ob = {it.idx: item_open_now(it.idx) for it in cands}
                            subs, nd = search_subsets_multi(cands, ob, camt, max_same_k1=1, max_multi_alts=1, max_k=5)
                            total_nodes_expanded += nd
                            if subs:
                                for it in subs[0]:
                                    op = ob[it.idx]
                                    chq_ents.append(AllocEntry(it.idx, op, "", op))
                            else:
                                for it in cands:
                                    if it.item_type != "ARI":
                                        continue
                                    it.open_cents = ob[it.idx]
                                    dc = V4.check_discount(it, camt, bord) or V4.check_withholding(it, camt) or V4.check_pdf_tranche(it, camt)
                                    if dc:
                                        dlt = ob[it.idx] if dc[1] in ("SHORT_DISCOUNT", "SHORT_WITHHOLDING", "") else dc[0]
                                        chq_ents.append(AllocEntry(it.idx, dc[0], dc[1], dlt))
                                        break
                        if chq_ents:
                            entries.extend(chq_ents)
                            proj_chq[(aid, cnum)].append([(ae.item_idx, ae.amount_cents) for ae in chq_ents])
                            hook_chq.append((aid, cnum, bord, [(ae.item_idx, ae.amount_cents) for ae in chq_ents]))
                            for ae in chq_ents:
                                claimed_high_conf.add(ae.item_idx)
                    if entries:
                        add_h(tidx, entries, "", "", (f"CHQ:{dep_id}",), "T1_cheque_deposit", config.w_t1b_batch + 500 * len(entries), hook=("CHQ", hook_chq))
                        continue

            # 7. Rejected Outgoing Supplier Transfers
            is_pr_ret = amt > 0 and (
                bcode == "PMNT/ICDT/RRTN"
                or (bcode == "NRTI" and amt > 0)
                or (sfmt == "n43" and bcode == "14" and amt > 0)
                or "DEVOLUCION TRANSFERENCIA" in u_space
                or (u_sp.startswith("RETURN ") and (V4._RE_PR_E2E.search(u_space) or V4._RE_PR_E2E.search(u_stitch)))
            )
            if is_pr_ret:
                me = V4._RE_PR_E2E.search(u_space) or V4._RE_PR_E2E.search(u_stitch)
                ret_entries = None
                if me:
                    e2e_k = me.group(1).upper()
                    if e2e_k in proj_pr_e2e:
                        ret_entries = [AllocEntry(i, a, "RETURNED", -a, PRECOND_REQUIRE_CLEARED_GE, a) for i, a in proj_pr_e2e[e2e_k]]
                    elif e2e_k in live_pr_settled:
                        ret_entries = [AllocEntry(i, a, "RETURNED", -a, PRECOND_REQUIRE_CLEARED_GE, a) for i, a in live_pr_settled[e2e_k]]
                    elif e2e_k in pr_by_e2e:
                        tmp = resolve_pr_rows_entries(pr_by_e2e[e2e_k], ent, ccy, bord, False, e2e_k)
                        if tmp:
                            ret_entries = []
                            for ae in tmp:
                                is_tr = (consumed_global.get(ae.item_idx, 0) >= ae.amount_cents - 2) or (ae.item_idx in proj_full_items)
                                ret_entries.append(AllocEntry(ae.item_idx, ae.amount_cents, "RETURNED", -ae.amount_cents if is_tr else 0, PRECOND_REQUIRE_CLEARED_GE if is_tr else PRECOND_NONE, ae.amount_cents))
                if ret_entries is None:
                    sup_hint = cp_name
                    if not sup_hint and "|" in (txt or ""):
                        parts = [p.strip() for p in txt.split("|")]
                        if len(parts) >= 2:
                            sup_hint = parts[1]
                    spids, _, _ = resolve_parties("AP", ent, sup_hint, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                    if spids:
                        tgt_r = orig_amt if orig_amt is not None else abs_amt
                        single = []
                        for pid in spids:
                            for raw_i in closed_by_party_amt_ap.get((pid, tgt_r), []):
                                if items[raw_i].issue_ord <= bord:
                                    single.append(items[raw_i])
                        if single:
                            it0 = single[-1]
                            ret_entries = [AllocEntry(it0.idx, it0.total_cents, "RETURNED", -it0.total_cents, PRECOND_REQUIRE_CLEARED_GE, it0.total_cents)]
                        else:
                            open_ap = [it for it in get_open_items_snapshot("AP", spids, bord) if it.currency == (orig_ccy or ccy)]
                            open_ap.sort(key=lambda x: (-x.issue_ord, x.idx))
                            ob = {it.idx: item_open_now(it.idx) for it in open_ap}
                            subs, nd = search_subsets_multi(open_ap, ob, tgt_r, max_same_k1=1, max_multi_alts=1, max_k=5)
                            total_nodes_expanded += nd
                            if subs:
                                ret_entries = [AllocEntry(x.idx, x.total_cents, "RETURNED", 0, PRECOND_NONE, 0) for x in subs[0]]
                if ret_entries:
                    add_h(tidx, ret_entries, "", "", (), "T1_pr_return", config.w_t1b_batch)
                    continue

            # 8. Outgoing Payment Runs (confirming, transfers, aggregated)
            if amt < 0:
                mconf = V4._RE_CONF_PROV.search(u_space) or V4._RE_CONF_PROV.search(u_stitch)
                if mconf or ("PAGO CONFIRMING" in u_space):
                    run_id = mconf.group(1).upper() if mconf else ""
                    want_n = int(mconf.group(2)) if mconf else None
                    if not run_id:
                        mr = V4._RE_PR_RUN.search(u_space) or V4._RE_PR_RUN.search(u_stitch)
                        if mr:
                            run_id = mr.group(1).upper()
                    if run_id and run_id in conf_run_e2es:
                        avail = [x for x in conf_run_e2es[run_id] if f"CONF_E2E:{x[0]}" not in used_resources_global and x[0] not in proj_conf_e2es]
                        due_today = [x for x in avail if x[2] == bdate]
                        chosen_e2es: Optional[List[str]] = None
                        if due_today and abs(sum(x[1] for x in due_today) - abs_amt) <= 2:
                            chosen_e2es = [x[0] for x in due_today]
                        if chosen_e2es is None:
                            near = [x for x in avail if (not x[2]) or abs(V4._date_to_ord(x[2]) - bord) <= 3]
                            chosen_e2es = V4._subset_confirming_e2es([(x[0], x[1], x[2]) for x in near], abs_amt, want_n)
                        if chosen_e2es is None:
                            chosen_e2es = V4._subset_confirming_e2es([(x[0], x[1], x[2]) for x in avail], abs_amt, want_n)
                        if chosen_e2es:
                            e2e_lookup = {x[0]: x[3] for x in avail}
                            entries = []
                            res_list = []
                            for ce in chosen_e2es:
                                proj_conf_e2es.add(ce)
                                res_list.append(f"CONF_E2E:{ce}")
                                entries.extend(resolve_pr_rows_entries(e2e_lookup[ce], ent, ccy, bord, False, ce))
                            if entries:
                                add_h(tidx, entries, "", "", tuple(res_list), "T1_pr_confirming", config.w_t1b_batch + 500 * len(entries))
                                continue

                me = V4._RE_PR_E2E.search(u_space) or V4._RE_PR_E2E.search(u_stitch)
                e2e_cands: List[str] = []
                if me and me.group(1).upper() in pr_by_e2e:
                    e2e_cands.append(me.group(1).upper())
                elif e2e and e2e.upper() in pr_by_e2e:
                    e2e_cands.append(e2e.upper())
                if not e2e_cands:
                    target_pr_amt = orig_amt if orig_amt is not None else abs_amt
                    cands_e2e = pr_trf_by_acct_amt.get((aid, target_pr_amt), [])
                    if cands_e2e:
                        bpids_txn, _, _ = resolve_parties("AP", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                        bset = set(bpids_txn)
                        scored_e2e = []
                        for ce2e, exdt, pr_ccy, benef in cands_e2e:
                            if f"PR_E2E:{ce2e}" in used_resources_global or f"PR_E2E:{ce2e}" in proj_used_res:
                                continue
                            ddiff = abs(V4._date_to_ord(exdt) - bord)
                            if ddiff > 7:
                                continue
                            if orig_ccy and pr_ccy != orig_ccy:
                                continue
                            if bset and not any(fk in benef.upper() for fk in V4.FACTOR_KEYWORDS):
                                spids, _ = sup_idx.match_name(benef)
                                if spids and not (bset & set(spids)):
                                    continue
                            scored_e2e.append((ddiff, ce2e))
                        scored_e2e.sort()
                        e2e_cands = [x[1] for x in scored_e2e[:1]]
                if e2e_cands:
                    emitted_pr = False
                    for rank_e, e2e_key in enumerate(e2e_cands):
                        rk_pr = f"PR_E2E:{e2e_key}"
                        if rk_pr in used_resources_global or rk_pr in proj_used_res:
                            continue
                        entries = resolve_pr_rows_entries(pr_by_e2e[e2e_key], ent, ccy, bord, True, e2e_key, proj_ap_consumed, proj_ap_e2e)
                        if entries:
                            proj_used_res.add(rk_pr)
                            proj_pr_e2e[e2e_key] = [(ae.item_idx, ae.amount_cents) for ae in entries]
                            for ae in entries:
                                claimed_high_conf.add(ae.item_idx)
                                scope_claimed_or_full.add(ae.item_idx)
                            add_h(
                                tidx, entries, "", "", (rk_pr,), "T1_pr_transfer",
                                config.w_t1b_batch + 500 * len(entries) - 100 * rank_e,
                                hook=("PR_E2E", (e2e_key, [(ae.item_idx, ae.amount_cents) for ae in entries])),
                            )
                            emitted_pr = True
                    if emitted_pr:
                        continue

                mrun = V4._RE_PR_RUN.search(u_space) or V4._RE_PR_RUN.search(u_stitch)
                run_key = mrun.group(1).upper() if mrun else ""
                if (not run_key or run_key not in pr_agg_by_run) and ("FICHERO C34" in u_space or "REMESA" in u_space):
                    for crun, exdt in pr_agg_by_acct_tot.get((aid, abs_amt), []):
                        if f"PR_RUN:{crun}" not in used_resources_global and abs(V4._date_to_ord(exdt) - bord) <= 7:
                            run_key = crun
                            break
                if run_key and run_key in pr_agg_by_run and f"PR_RUN:{run_key}" not in used_resources_global:
                    entries = resolve_pr_rows_entries(pr_agg_by_run[run_key], ent, ccy, bord, False, run_key)
                    if entries:
                        for ae in entries:
                            claimed_high_conf.add(ae.item_idx)
                        add_h(tidx, entries, "", "", (f"PR_RUN:{run_key}",), "T1_pr_aggregated", config.w_t1b_batch + 500 * len(entries))
                        continue

            # ---- T1.5: Remittance Advices ----
            if amt > 0:
                matched_ras: List[Tuple[int, int]] = []  # (penalty, ra_id)
                ra_refs = [norm_alnum(x) for x in V4._RE_RA_REF.findall(u_space)]
                for x in V4._RE_RA_REF.findall(u_stitch):
                    rn = norm_alnum(x)
                    if rn not in ra_refs:
                        ra_refs.append(rn)
                for cand_ref in (e2e, r1, r2):
                    if cand_ref:
                        rn = norm_alnum(cand_ref)
                        if len(rn) >= 6 and rn not in ra_refs:
                            ra_refs.append(rn)
                seen_rids: Set[int] = set()
                for rn in ra_refs:
                    for rid in ra_by_ref.get(rn, ()):
                        if rid in seen_rids or f"RA:{rid}" in used_resources_global or f"RA:{rid}" in proj_used_res:
                            continue
                        hdr = ra_hdrs[rid]
                        if hdr[1] != ent:
                            continue
                        ra_ccy = hdr[8] or ccy
                        ra_tot = hdr[9]
                        if ra_tot is None:
                            continue
                        ok_ra = False
                        if ra_ccy == ccy and abs(ra_tot - amt) <= 5:
                            ok_ra = True
                        elif orig_amt is not None and orig_ccy == ra_ccy and abs(ra_tot - orig_amt) <= 5:
                            ok_ra = True
                        elif ra_ccy != ccy:
                            exp_ra = fx.convert(bdate, amt, ccy, ra_ccy)
                            if abs(ra_tot - exp_ra) <= max(50, int(ra_tot * V4.FX_TOL_RATIO)):
                                ok_ra = True
                        elif ra_ccy == ccy and 0 < ra_tot - amt <= max(5, int(ra_tot * V4.BANK_CHARGE_MAX_RATIO) + 5):
                            if fx.to_eur_cents(bdate, ra_tot - amt, ccy) <= V4.BANK_CHARGE_MAX_EUR_CENTS:
                                ok_ra = True
                        if ok_ra:
                            seen_rids.add(rid)
                            matched_ras.append((0, rid))

                if not matched_ras:
                    search_ccy = orig_ccy if (orig_amt is not None and orig_ccy) else ccy
                    search_tot = orig_amt if orig_amt is not None else amt
                    cands_ra = ra_by_amt.get((search_ccy, search_tot), []) or ra_by_amt.get(("", search_tot), [])
                    if cands_ra:
                        pids_tmp, _, _ = resolve_parties("AR", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                        pset_tmp = set(pids_tmp)
                        for rid in cands_ra:
                            if rid in seen_rids or f"RA:{rid}" in used_resources_global or f"RA:{rid}" in proj_used_res:
                                continue
                            hdr = ra_hdrs[rid]
                            if hdr[1] != ent:
                                continue
                            pdt = V4._date_to_ord(hdr[7]) if hdr[7] else V4._date_to_ord(hdr[4])
                            dt_diff = abs(pdt - bord)
                            if dt_diff > 20:
                                continue
                            if pset_tmp:
                                rpids, _ = cust_idx.match_name(hdr[2])
                                if not (pset_tmp & set(cust_idx.expand_group(rpids))):
                                    continue
                            elif len(cands_ra) > 1:
                                continue
                            seen_rids.add(rid)
                            matched_ras.append((dt_diff * 50, rid))

                if matched_ras:
                    matched_ras.sort()
                    ra_emitted = False
                    for pen_ra, rid in matched_ras[:1]:
                        ents_ra = build_ra_entries(bdate, bord, amt, ccy, orig_amt, orig_ccy, rid, ent)
                        if ents_ra:
                            fmt = ra_hdrs[rid][5]
                            proj_used_res.add(f"RA:{rid}")
                            add_h(tidx, ents_ra, "", "", (f"RA:{rid}",), f"T1_ra_{fmt}", config.w_t15_ra + 500 * len(ents_ra) - pen_ra)
                            for ae in ents_ra:
                                claimed_high_conf.add(ae.item_idx)
                                scope_claimed_or_full.add(ae.item_idx)
                            ra_emitted = True
                    if ra_emitted:
                        continue

            # ---- T1.8: Cross-Side Special Cases (AR Rappel Payouts & AP Supplier Refunds) ----
            if amt < 0 and ("RAPPEL" in u_space or "REBATE" in u_space):
                pids_ar, _, _ = resolve_parties("AR", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                ref_idxs_r = extract_doc_refs("AR", ent, u_space, u_stitch, pids_ar, bord)
                arc_hits = [i for i in ref_idxs_r if items[i].item_type == "ARC"]
                if arc_hits:
                    ents_r = [AllocEntry(i, item_open_now(i) or abs_amt, "", item_open_now(i) or abs_amt) for i in arc_hits]
                    add_h(tidx, ents_r, "", "", (), "T2_ar_rappel_payout", config.w_t2_ref_exact)
                    continue
                elif pids_ar:
                    cands_arc = [it for it in get_open_items_snapshot("AR", pids_ar, bord) if it.item_type == "ARC" and abs(item_open_now(it.idx) - abs_amt) <= 2]
                    if cands_arc:
                        for rk, cit in enumerate(cands_arc[:3]):
                            op = item_open_now(cit.idx)
                            add_h(tidx, [AllocEntry(cit.idx, op, "", op)], "", "", (), "T2_ar_rappel_party", config.w_t3_exact_k1 - 50 * rk)
                        continue

            if amt > 0:
                is_sup_refund_hint = any(k in u_space for k in ("REEMBOLSO", "DEVOLUCION SALDO A FAVOR", "ABONO "))
                spids_hint, sconf_hint, _ = resolve_parties("AP", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                if spids_hint and (is_sup_refund_hint or sconf_hint >= 0.90):
                    m_rmb = V4._RE_REEMBOLSO_DOC.search(u_space)
                    rel_doc_hint = norm_alnum(m_rmb.group(1)) if m_rmb else ""
                    m_ab = V4._RE_ABONO_DOC.search(u_space)
                    ab_doc_hint = norm_alnum(m_ab.group(1)) if m_ab else ""
                    apc_cands = []
                    for it in get_open_items_snapshot("AP", spids_hint, bord):
                        if it.item_type != "APC":
                            continue
                        op = item_open_now(it.idx)
                        tgt_ap = orig_amt if (orig_amt is not None and orig_ccy == it.currency) else (abs_amt if it.currency == ccy else fx.convert(bdate, abs_amt, ccy, it.currency))
                        tol_ap = 2 if (it.currency == ccy or (orig_amt is not None and orig_ccy == it.currency)) else max(50, int(op * V4.FX_TOL_RATIO))
                        if abs(op - tgt_ap) <= tol_ap:
                            sc = 10
                            if ab_doc_hint and (it.doc_num_norm == ab_doc_hint or it.doc_num_norm.endswith(ab_doc_hint)):
                                sc += 100
                            if rel_doc_hint and it.related_doc_norm and (it.related_doc_norm == rel_doc_hint or it.related_doc_norm.endswith(rel_doc_hint)):
                                sc += 90
                            if it.cn_disposition == "REFUND":
                                sc += 30
                            apc_cands.append((sc, -it.issue_ord, it, op))
                    if apc_cands:
                        apc_cands.sort(reverse=True)
                        for rk, (sc_ap, _, it0, op0) in enumerate(apc_cands[:3]):
                            a0, e0 = V4.apply_fx_policy(it0, ccy, op0, "")
                            add_h(tidx, [AllocEntry(it0.idx, a0, e0, op0)], "", "", (), "T2_ap_cn_refund", config.w_t2_ref_exact + sc_ap * 10 - 50 * rk)
                        continue
                    elif is_sup_refund_hint and "REEMBOLSO" in u_space:
                        has_api_match = False
                        for pid in spids_hint:
                            if closed_by_party_amt_ap.get((pid, abs_amt)):
                                has_api_match = True
                                break
                            for raw_i in by_party_ap.get(pid, []):
                                it = items[raw_i]
                                if it.item_type == "API" and not it.cancelled and ((rel_doc_hint and it.doc_num_norm == rel_doc_hint) or abs(it.total_cents - abs_amt) <= 2):
                                    has_api_match = True
                                    break
                            if has_api_match:
                                break
                        if has_api_match:
                            add_h(tidx, (), "SUPPLIER_REFUND", "", (), "T2_cat_supplier_dup_refund", config.w_t2_ref_exact)
                            continue

            # ===================================================================
            # TIER 2 & TIER 3: Multi-Alternative Explicit Hypothesis Enumeration
            # ===================================================================
            side = "AR" if amt > 0 else "AP"
            has_explicit_sha = ("GASTOS SHA" in u_space or "GASTOS BEN" in u_space or xml_chrgs is not None)
            is_cross_border = (
                bcode in ("PMNT/RCDT/XBCT", "PMNT/ICDT/XBCT")
                or (sfmt == "n43" and bcode == "13")
                or "WIRE IN" in u_space
                or has_explicit_sha
            )
            m_ikn = V4._RE_INSTAL_KN.search(u_space)
            instal_kn = (int(m_ikn.group(1)), int(m_ikn.group(2))) if m_ikn else None
            is_ret_release = ("LIBERACION RETENCION" in u_space or "RETENTION RELEASE" in u_space)
            is_dispute_settle = ("REGULARIZACION" in u_space) or ("SETTLEMENT " in u_space and "CARD SETTLEMENT" not in u_space)

            party_ids, party_conf, party_src = resolve_parties(side, ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
            ref_idxs = extract_doc_refs(side, ent, u_space, u_stitch, party_ids, bord, claimed_exclude=(scope_claimed_or_full if len(scope_tidxs) > 1 else None))
            if ref_idxs and not party_ids:
                pidx = cust_idx if side == "AR" else sup_idx
                party_ids = pidx.expand_group(list(dict.fromkeys(items[i].party_id for i in ref_idxs)))
                party_conf = 0.90
                party_src = "inferred_from_ref"

            def target_in_ccy(item_ccy: str) -> Tuple[int, bool]:
                if item_ccy == ccy:
                    return abs_amt, True
                if orig_amt is not None and orig_ccy == item_ccy:
                    return orig_amt, True
                if xml_xchg is not None and xml_xchg > 0:
                    return int(round(abs_amt / xml_xchg)), False
                return fx.convert(bdate, abs_amt, ccy, item_ccy), False

            best_single_score = 0
            has_exact_k1 = False
            emitted_sigs: Set[Tuple] = set()

            def add_dedup(
                allocs: Sequence[AllocEntry], tier: str, score: int, cat: str = "", exc_cat: str = ""
            ) -> None:
                nonlocal best_single_score
                sig = (cat, tuple((ae.item_idx, ae.amount_cents, ae.exception, ae.precond_kind) for ae in allocs))
                if sig in emitted_sigs:
                    return
                emitted_sigs.add(sig)
                if score > best_single_score:
                    best_single_score = score
                add_h(tidx, allocs, cat, exc_cat, (), tier, score)

            # ---- TIER 2: Reference-Anchored Hypotheses ----
            if ref_idxs:
                if len(ref_idxs) > 1:
                    p_cnt = Counter(items[i].party_id for i in ref_idxs)
                    dom_p = p_cnt.most_common(1)[0][0]
                    pidx = cust_idx if side == "AR" else sup_idx
                    dom_grp = set(pidx.expand_group([dom_p]))
                    ref_idxs = [i for i in ref_idxs if items[i].party_id in dom_grp]

                if len(ref_idxs) == 1:
                    it = items[ref_idxs[0]]
                    op = scope_open_amt(it.idx)
                    it.open_cents = op
                    tgt, is_exact = target_in_ccy(it.currency)
                    fx_tol = 2 if is_exact else max(50, int(it.total_cents * V4.FX_TOL_RATIO))

                    if item_open_now(it.idx) == 0 and proj_reopened_items.get(it.idx, 0) == 0:
                        pass
                    # Duplicate hypothesis if already closed (and not reopened) OR projected full earlier in scope!
                    if ((item_open_now(it.idx) == 0 and it.idx not in proj_reopened_items) or it.idx in proj_full_items) and abs(tgt - it.total_cents) <= fx_tol:
                        add_dedup([AllocEntry(it.idx, it.total_cents, "DUPLICATE_PAYMENT", 0, PRECOND_REQUIRE_FULL, 0)], "T2_ref_duplicate", config.w_t2_ref_partial_or_dup)

                    if op > 0:
                        if is_dispute_settle and 0 < tgt <= op + 2:
                            a0, e0 = V4.apply_fx_policy(it, ccy, tgt, "")
                            add_dedup([AllocEntry(it.idx, a0, e0, tgt, PRECOND_NONE, 0)], "T2_ref_dispute_settle", config.w_t2_ref_clause)
                        if is_ret_release and 0 < tgt <= op + 2:
                            a0, e0 = V4.apply_fx_policy(it, ccy, tgt, "")
                            add_dedup([AllocEntry(it.idx, a0, e0, tgt, PRECOND_NONE, 0)], "T2_ref_ret_release", config.w_t2_ref_clause)
                        if abs(tgt - op) <= fx_tol:
                            a0, e0 = V4.apply_fx_policy(it, ccy, op, "")
                            add_dedup([AllocEntry(it.idx, a0, e0, op)], "T2_ref_exact_1", config.w_t2_ref_exact)
                            claimed_high_conf.add(it.idx)
                            has_exact_k1 = True
                        # Within-scope projected remainder after an earlier partial on the same invoice!
                        for rem_p in proj_remainders.get(it.idx, ()):
                            if abs(tgt - rem_p) <= fx_tol and rem_p < op - 2:
                                a0, e0 = V4.apply_fx_policy(it, ccy, tgt, "")
                                add_dedup([AllocEntry(it.idx, a0, e0, tgt, PRECOND_REQUIRE_REMAINDER, tgt)], "T2_ref_proj_remainder", config.w_t2_ref_exact - 500)

                        # Check PDF instalment/retention/advance tranche against effective remaining balance
                        # (accounting for earlier tranches of the same instalment plan within this scope!)
                        op_tr = max(0, op - proj_ar_partial.get(it.idx, 0))
                        it.open_cents = op_tr if op_tr > 0 else op
                        tr = V4.check_pdf_tranche(it, tgt, instal_kn, is_ret_release)
                        it.open_cents = op
                        if tr is not None:
                            a0, e0 = V4.apply_fx_policy(it, ccy, tr[0], tr[1])
                            add_dedup([AllocEntry(it.idx, a0, e0, a0)], "T2_ref_pdf_tranche", config.w_t2_ref_clause)
                            proj_ar_partial[it.idx] = proj_ar_partial.get(it.idx, 0) + a0
                        elif instal_kn is not None and 0 < tgt < op:
                            exc_i = "" if instal_kn[0] == instal_kn[1] else "PARTIAL"
                            a0, e0 = V4.apply_fx_policy(it, ccy, tgt, exc_i)
                            add_dedup([AllocEntry(it.idx, a0, e0, a0)], "T2_ref_instal_kn", config.w_t2_ref_clause - 500)
                            proj_ar_partial[it.idx] = proj_ar_partial.get(it.idx, 0) + a0
                        dc = V4.check_discount(it, tgt, bord)
                        if dc is not None:
                            a0, e0 = V4.apply_fx_policy(it, ccy, dc[0], dc[1])
                            dlt = op if e0 in ("SHORT_DISCOUNT", "FX_DIFFERENCE") else a0
                            add_dedup([AllocEntry(it.idx, a0, e0, dlt)], "T2_ref_discount", config.w_t2_ref_clause)
                        wh = V4.check_withholding(it, tgt)
                        if wh is not None:
                            a0, e0 = V4.apply_fx_policy(it, ccy, wh[0], wh[1])
                            add_dedup([AllocEntry(it.idx, a0, e0, op)], "T2_ref_withholding", config.w_t2_ref_clause)
                        if V4.check_bank_charges(op, tgt, it.currency, bdate, fx, xml_chrgs, is_cross_border, has_explicit_sha):
                            a0, e0 = V4.apply_fx_policy(it, ccy, op, "SHORT_BANK_CHARGES")
                            add_dedup([AllocEntry(it.idx, a0, e0, op)], "T2_ref_bank_charges", config.w_t2_ref_clause - 1000)

                        # Only enumerate ref+CN / ref+trunc / ref+partial / ref+overpay if NOT already exact full match
                        if best_single_score < config.w_t2_ref_exact:
                            p_open_ref = [x for x in get_open_items_snapshot(side, cust_idx.expand_group([it.party_id]) if side == "AR" else [it.party_id], bord) if x.currency == it.currency]
                            if tgt < op:
                                open_cns = [x for x in p_open_ref if x.item_type in ("ARC", "APC")]
                                cn_emitted = False
                                for cit in open_cns:
                                    cop = item_open_now(cit.idx)
                                    if abs((op - cop) - tgt) <= fx_tol:
                                        a0, e0 = V4.apply_fx_policy(it, ccy, op, "")
                                        add_dedup([AllocEntry(it.idx, a0, e0, op), AllocEntry(cit.idx, cop, "", cop)], "T2_ref_plus_cn", config.w_t2_ref_cn_or_complete)
                                        cn_emitted = True
                                if not cn_emitted and len(open_cns) >= 2:
                                    need_c = op - tgt
                                    cmap: Dict[int, V4.ItemRec] = {}
                                    for cit in open_cns:
                                        cop = item_open_now(cit.idx)
                                        if need_c - cop in cmap:
                                            c1 = cmap[need_c - cop]
                                            a0, e0 = V4.apply_fx_policy(it, ccy, op, "")
                                            add_dedup([AllocEntry(it.idx, a0, e0, op), AllocEntry(c1.idx, item_open_now(c1.idx), "", item_open_now(c1.idx)), AllocEntry(cit.idx, cop, "", cop)], "T2_ref_plus_cn", config.w_t2_ref_cn_or_complete - 300)
                                            break
                                        cmap.setdefault(cop, cit)
                                # Always also offer T2_ref_partial (lower score than CN match so CN wins when available!)
                                add_dedup([AllocEntry(it.idx, tgt, "PARTIAL", tgt)], "T2_ref_partial", config.w_t2_ref_partial_or_dup)
                            elif tgt > op + fx_tol:
                                rem_tgt = tgt - op
                                others = [x for x in p_open_ref if x.idx != it.idx]
                                others.sort(key=lambda x: (x.issue_ord, x.idx))
                                ob = {x.idx: item_open_now(x.idx) for x in others}
                                subs, nd = search_subsets_multi(others, ob, rem_tgt, max_same_k1=3, max_multi_alts=3, max_k=8, tol=2 if is_exact else fx_tol)
                                total_nodes_expanded += nd
                                if len(scope_tidxs) > 1 and scope_claimed_or_full and (not subs or any(any(x.idx in scope_claimed_or_full for x in s) for s in subs)):
                                    oth_u = [x for x in others if x.idx not in scope_claimed_or_full]
                                    if 0 < len(oth_u) < len(others):
                                        subs2, nd2 = search_subsets_multi(oth_u, ob, rem_tgt, max_same_k1=3, max_multi_alts=3, max_k=8, tol=2 if is_exact else fx_tol)
                                        total_nodes_expanded += nd2
                                        seen_sk = {tuple(sorted(x.idx for x in s)) for s in subs}
                                        for s2 in subs2:
                                            k2 = tuple(sorted(x.idx for x in s2))
                                            if k2 not in seen_sk:
                                                seen_sk.add(k2)
                                                subs.append(s2)
                                for rk_s, sub_rest in enumerate(subs[:3]):
                                    ents_s = []
                                    for xit in [it] + sub_rest:
                                        xop = item_open_now(xit.idx)
                                        ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                        ents_s.append(AllocEntry(xit.idx, ax, ex, xop))
                                    add_dedup(ents_s, "T2_ref_trunc_complete", config.w_t2_ref_cn_or_complete - 300 * len(sub_rest) - 100 * rk_s)
                                looks_plural = ("FRAS " in u_space or (len(others) >= 2 and tgt > int(op * 1.25)))
                                if it.item_type == "ARI" and not looks_plural and tgt <= int(op * 1.35):
                                    add_dedup([AllocEntry(it.idx, op, "OVERPAYMENT", op)], "T2_ref_overpayment", config.w_t2_ref_overpay)
                else:
                    open_refs = [items[i] for i in ref_idxs if item_open_now(i) > 0]
                    if open_refs:
                        ref_ccy = open_refs[0].currency
                        tgt, is_exact = target_in_ccy(ref_ccy)
                        fx_tol = 3 if is_exact else max(50, int(sum(item_open_now(x.idx) for x in open_refs) * V4.FX_TOL_RATIO))
                        net_sum = sum((-item_open_now(x.idx) if x.item_type in ("ARC", "APC") else item_open_now(x.idx)) for x in open_refs)
                        if abs(net_sum - tgt) <= fx_tol:
                            ents_m = []
                            for xit in open_refs:
                                xop = item_open_now(xit.idx)
                                ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                ents_m.append(AllocEntry(xit.idx, ax, ex, xop))
                            add_dedup(ents_m, "T2_ref_exact_multi", config.w_t2_ref_exact + 500)
                            for xit in open_refs:
                                claimed_high_conf.add(xit.idx)
                        else:
                            ref_set = {x.idx for x in open_refs}
                            grp_pids = cust_idx.expand_group([open_refs[0].party_id]) if side == "AR" else [open_refs[0].party_id]
                            p_open_ref = [x for x in get_open_items_snapshot(side, grp_pids, bord) if x.currency == ref_ccy and x.idx not in ref_set]
                            if tgt > net_sum + fx_tol:
                                rem_tgt = tgt - net_sum
                                p_open_ref.sort(key=lambda x: (x.issue_ord, x.idx))
                                ob = {x.idx: item_open_now(x.idx) for x in p_open_ref}
                                subs, nd = search_subsets_multi(p_open_ref, ob, rem_tgt, max_same_k1=3, max_multi_alts=3, max_k=8, tol=2 if is_exact else fx_tol)
                                total_nodes_expanded += nd
                                if len(scope_tidxs) > 1 and scope_claimed_or_full and (not subs or any(any(x.idx in scope_claimed_or_full for x in s) for s in subs)):
                                    pr_u = [x for x in p_open_ref if x.idx not in scope_claimed_or_full]
                                    if 0 < len(pr_u) < len(p_open_ref):
                                        subs2, nd2 = search_subsets_multi(pr_u, ob, rem_tgt, max_same_k1=3, max_multi_alts=3, max_k=8, tol=2 if is_exact else fx_tol)
                                        total_nodes_expanded += nd2
                                        seen_sk = {tuple(sorted(x.idx for x in s)) for s in subs}
                                        for s2 in subs2:
                                            k2 = tuple(sorted(x.idx for x in s2))
                                            if k2 not in seen_sk:
                                                seen_sk.add(k2)
                                                subs.append(s2)
                                for rk_s, sub_rest in enumerate(subs[:3]):
                                    ents_s = []
                                    for xit in open_refs + sub_rest:
                                        xop = item_open_now(xit.idx)
                                        ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                        ents_s.append(AllocEntry(xit.idx, ax, ex, xop))
                                    add_dedup(ents_s, "T2_ref_multi_complete", config.w_t2_ref_cn_or_complete - 250 * len(sub_rest) - 100 * rk_s)
                            if net_sum > tgt + fx_tol:
                                need_cn = net_sum - tgt
                                open_cns = [x for x in p_open_ref if x.item_type in ("ARC", "APC")]
                                for c_it in open_cns:
                                    cop = item_open_now(c_it.idx)
                                    if abs(cop - need_cn) <= fx_tol:
                                        ents_c = []
                                        for xit in open_refs + [c_it]:
                                            xop = item_open_now(xit.idx)
                                            ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                            ents_c.append(AllocEntry(xit.idx, ax, ex, xop))
                                        add_dedup(ents_c, "T2_ref_multi_minus_cn", config.w_t2_ref_cn_or_complete)
                                        break
                                if V4.check_bank_charges(net_sum, tgt, ref_ccy, bdate, fx, xml_chrgs, is_cross_border, has_explicit_sha):
                                    ents_b = []
                                    for xit in open_refs:
                                        xop = item_open_now(xit.idx)
                                        ax, ex = V4.apply_fx_policy(xit, ccy, xop, "SHORT_BANK_CHARGES" if xit.item_type in ("ARI", "API") else "")
                                        ents_b.append(AllocEntry(xit.idx, ax, ex, xop))
                                    add_dedup(ents_b, "T2_ref_multi_bank_chg", config.w_t2_ref_clause - 1000)
                                disc_tot = sum((xit.total_cents - (V4.discount_cash_cents(xit) or xit.total_cents)) for xit in open_refs if xit.item_type in ("ARI", "API"))
                                if disc_tot > 0 and abs((net_sum - disc_tot) - tgt) <= len(open_refs) + 2:
                                    ents_d = []
                                    for xit in open_refs:
                                        xop = item_open_now(xit.idx)
                                        dc = V4.discount_cash_cents(xit)
                                        if dc is not None and xit.item_type in ("ARI", "API"):
                                            if bord <= xit.issue_ord + xit.disc_days + V4.DISCOUNT_GRACE_DAYS:
                                                ax, ex = V4.apply_fx_policy(xit, ccy, xop, "SHORT_DISCOUNT")
                                                dlt = xop
                                            else:
                                                ax, ex = V4.apply_fx_policy(xit, ccy, dc, "PARTIAL")
                                                dlt = dc
                                        else:
                                            ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                            dlt = xop
                                        ents_d.append(AllocEntry(xit.idx, ax, ex, dlt))
                                    add_dedup(ents_d, "T2_ref_multi_disc", config.w_t2_ref_clause)
                                for rate in V4.WITHHOLDING_RATES:
                                    wh_tot = sum(
                                        int(round(xit.total_cents * rate)) for xit in open_refs
                                        if xit.item_type == "ARI" and (xit.entity in V4.WITHHOLDING_ENTITIES or xit.party_country in V4.WITHHOLDING_COUNTRIES)
                                    )
                                    if wh_tot > 0 and abs((net_sum - wh_tot) - tgt) <= len(open_refs) + 2:
                                        ents_w = []
                                        for xit in open_refs:
                                            xop = item_open_now(xit.idx)
                                            ax, ex = V4.apply_fx_policy(xit, ccy, xop, "SHORT_WITHHOLDING" if xit.item_type == "ARI" else "")
                                            ents_w.append(AllocEntry(xit.idx, ax, ex, xop))
                                        add_dedup(ents_w, "T2_ref_multi_wh", config.w_t2_ref_clause)
                                        break
                                if len(open_refs) >= 2:
                                    invs_ref = [x for x in open_refs if x.item_type in ("ARI", "API")]
                                    cns_ref = [x for x in open_refs if x.item_type in ("ARC", "APC")]
                                    if invs_ref:
                                        invs_ref.sort(key=lambda x: (x.issue_ord, x.idx))
                                        base_sum = sum(item_open_now(x.idx) for x in invs_ref[:-1]) - sum(item_open_now(x.idx) for x in cns_ref)
                                        rem_last = tgt - base_sum
                                        last_op = item_open_now(invs_ref[-1].idx)
                                        if 0 < rem_last < last_op:
                                            ents_p = []
                                            for xit in invs_ref[:-1] + cns_ref:
                                                xop = item_open_now(xit.idx)
                                                ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                                ents_p.append(AllocEntry(xit.idx, ax, ex, xop))
                                            ents_p.append(AllocEntry(invs_ref[-1].idx, rem_last, "PARTIAL", rem_last))
                                            add_dedup(ents_p, "T2_ref_multi_partial_tail", config.w_t2_ref_partial_or_dup)

            # ---- TIER 3: Party-Partitioned Combinatorial & Multi-Alternative Hypotheses ----
            # Skip expensive T3 search if T2 already found a clean exact reference match!
            if party_ids and best_single_score < config.w_t2_ref_exact:
                pidx = cust_idx if side == "AR" else sup_idx
                is_ap_dd = (side == "AP" and (bcode in ("NDDT", "PMNT/IDDT/ESDD") or (sfmt == "n43" and bcode == "03") or "DIRECT DEBIT" in u_space or "PRLV SEPA" in u_space or "ADEUDO A SU CARGO" in u_space))
                svc_month_hint = V4._extract_service_month(u_space, bdate) if side == "AR" else ""
                next_ym_hint = V4._next_month_ym(svc_month_hint) if svc_month_hint else ""

                cand_groups = pidx.partition_groups(party_ids)
                for grp_rk, grp in enumerate(cand_groups):
                    grp_open = get_scope_open_items(side, grp, bord)
                    if not grp_open:
                        continue
                    if is_ap_dd:
                        grp_open.sort(key=lambda x: (0 if x.payment_method == "dd" else 1, x.issue_ord, x.idx))
                    else:
                        grp_open.sort(key=lambda x: (x.issue_ord, x.idx))
                    cand_pool_sizes.append(len(grp_open))
                    grp_pen = 500 * grp_rk

                    # 3.0 Service-month hypotheses (strongly prioritized over unreferenced FIFO!)
                    svc_emitted = False
                    if svc_month_hint:
                        for rk_sm, it in enumerate(grp_open):
                            op = item_open_now(it.idx)
                            if it.service_month == svc_month_hint and it.currency == ccy and abs(op - abs_amt) <= 2:
                                add_dedup([AllocEntry(it.idx, op, "", op)], "T3_service_month_pdf", config.w_t3_service_month_pdf - grp_pen - 50 * rk_sm)
                                svc_emitted = True
                                has_exact_k1 = True
                        if not svc_emitted:
                            inf_rk = 0
                            for it in grp_open:
                                op = item_open_now(it.idx)
                                if it.item_type == "ARI" and it.currency == ccy and abs(op - abs_amt) <= 2 and it.issue_date[:7] == next_ym_hint and int(it.issue_date[8:10]) <= 10:
                                    add_dedup([AllocEntry(it.idx, op, "", op)], "T3_service_month_inferred", config.w_t3_service_month_inf - grp_pen - 50 * inf_rk)
                                    inf_rk += 1
                                    svc_emitted = True
                                    has_exact_k1 = True

                    by_ccy: Dict[str, List[V4.ItemRec]] = defaultdict(list)
                    for it in grp_open:
                        by_ccy[it.currency].append(it)
                    ccy_order = []
                    if orig_ccy and orig_ccy in by_ccy:
                        ccy_order.append(orig_ccy)
                    if ccy in by_ccy and ccy not in ccy_order:
                        ccy_order.append(ccy)
                    for oc in by_ccy:
                        if oc not in ccy_order:
                            ccy_order.append(oc)

                    found_in_grp = svc_emitted
                    for iccy in ccy_order:
                        cands = by_ccy[iccy]
                        tgt, is_exact = target_in_ccy(iccy)
                        ob = {it.idx: scope_open_amt(it.idx) for it in cands}

                        if is_exact:
                            if is_ret_release:
                                for rk_r, it in enumerate(cands):
                                    if it.retention_amt is not None and abs(tgt - it.retention_amt) <= 2:
                                        a0, e0 = V4.apply_fx_policy(it, ccy, tgt, "")
                                        add_dedup([AllocEntry(it.idx, a0, e0, tgt, PRECOND_NONE, 0)], "T3_ret_release", config.w_t3_clause_k1 + 4000 - grp_pen - 50 * rk_r)
                                        found_in_grp = True

                            # Multi-alternative exact subset search (ALL competing k=1 + up to max_subset_alts k>=2!)
                            subs, nd = search_subsets_multi(
                                cands, ob, tgt,
                                max_same_k1=config.max_same_amt_alts,
                                max_multi_alts=config.max_subset_alts,
                                max_k=config.max_subset_k,
                                tol=2,
                                node_budget=config.max_search_nodes,
                            )
                            total_nodes_expanded += nd
                            # Also search excluding items already claimed/projected-full in the same scope so
                            # CP-SAT always has conflict-free subset alternatives when earlier txns use overlapping items!
                            if len(scope_tidxs) > 1 and scope_claimed_or_full and ((not subs) or any(any(x.idx in scope_claimed_or_full for x in s) for s in subs)):
                                cands_uncl = [it for it in cands if it.idx not in scope_claimed_or_full]
                                if 0 < len(cands_uncl) < len(cands):
                                    subs2, nd2 = search_subsets_multi(
                                        cands_uncl, ob, tgt,
                                        max_same_k1=config.max_same_amt_alts,
                                        max_multi_alts=config.max_subset_alts,
                                        max_k=config.max_subset_k,
                                        tol=2,
                                        node_budget=config.max_search_nodes,
                                    )
                                    total_nodes_expanded += nd2
                                    seen_sk = {tuple(sorted(x.idx for x in s)) for s in subs}
                                    for s2 in subs2:
                                        k2 = tuple(sorted(x.idx for x in s2))
                                        if k2 not in seen_sk:
                                            seen_sk.add(k2)
                                            subs.append(s2)
                            if subs:
                                k1_subs = [s for s in subs if len(s) == 1]
                                multi_subs = [s for s in subs if len(s) >= 2]
                                if k1_subs:
                                    # Supermodular Rearrangement-Inequality FIFO coupling:
                                    # Guarantees strictly FIFO assignment across identical-amount txns while still
                                    # yielding cleanly to any explicit reference (+25,000) or service-month (+13,000)!
                                    pk_cnt = (side, grp[0], iccy, tgt)
                                    t_pos_p = party_t_counter[pk_cnt]
                                    party_t_counter[pk_cnt] += 1
                                    step_boost = config.fifo_supermod_step * min(t_pos_p, 14)
                                    for rk1, s1 in enumerate(k1_subs):
                                        it0 = s1[0]
                                        op0 = ob[it0.idx]
                                        a0, e0 = V4.apply_fx_policy(it0, ccy, op0, "")
                                        sc = config.w_t3_exact_k1 - grp_pen - (config.fifo_rank_penalty - step_boost) * rk1
                                        add_dedup([AllocEntry(it0.idx, a0, e0, op0)], "T3_subset_k1", sc)
                                        has_exact_k1 = True
                                        found_in_grp = True
                                if multi_subs:
                                    n_alts = len(multi_subs)
                                    amb_pen = int(round(config.subset_ambig_penalty * math.log2(max(1, n_alts))))
                                    for rkm, sm in enumerate(multi_subs):
                                        ents_s = []
                                        for xit in sm:
                                            xop = ob[xit.idx]
                                            ax, ex = V4.apply_fx_policy(xit, ccy, xop, "")
                                            ents_s.append(AllocEntry(xit.idx, ax, ex, xop))
                                        sc = config.w_t3_subset_k2p - grp_pen - config.subset_card_penalty * (len(sm) - 1) - amb_pen - config.fifo_rank_penalty * rkm
                                        if sc > 0:
                                            add_dedup(ents_s, f"T3_subset_k{min(len(sm), 8)}", sc)
                                            found_in_grp = True

                            # Within-scope projected partial remainder matches (only when proj_remainders non-empty!)
                            if proj_remainders:
                                for rk_pr, it in enumerate(cands):
                                    rems_i = proj_remainders.get(it.idx)
                                    if rems_i:
                                        for rem_p in rems_i:
                                            if abs(tgt - rem_p) <= 2 and rem_p < ob[it.idx] - 2:
                                                a0, e0 = V4.apply_fx_policy(it, ccy, tgt, "")
                                                add_dedup([AllocEntry(it.idx, a0, e0, tgt, PRECOND_REQUIRE_REMAINDER, tgt)], "T3_proj_remainder", config.w_t3_exact_k1 - 2000 - grp_pen - 50 * rk_pr)

                            # PDF tranches / discounts / withholding / bank charges
                            # Check whenever there is no exact unclaimed single-invoice match (never let a k>=2 subset suppress a 1-item discount/tranche!)
                            has_uncl_k1 = has_exact_k1 and (len(scope_tidxs) == 1 or any(len(s) == 1 and s[0].idx not in scope_claimed_or_full for s in subs))
                            if not has_uncl_k1:
                                tr_rk = 0
                                for it in cands:
                                    if it.item_type not in ("ARI", "API"):
                                        continue
                                    op_tr = max(0, ob[it.idx] - proj_ar_partial.get(it.idx, 0))
                                    it.open_cents = op_tr if op_tr > 0 else ob[it.idx]
                                    tr = V4.check_pdf_tranche(it, tgt, instal_kn, is_ret_release)
                                    it.open_cents = ob[it.idx]
                                    if tr is not None:
                                        a0, e0 = V4.apply_fx_policy(it, ccy, tr[0], tr[1])
                                        add_dedup([AllocEntry(it.idx, a0, e0, a0)], "T3_pdf_tranche", config.w_t3_clause_k1 - grp_pen - 50 * tr_rk)
                                        if tr_rk == 0:
                                            proj_ar_partial[it.idx] = proj_ar_partial.get(it.idx, 0) + a0
                                        tr_rk += 1
                                        found_in_grp = True
                                        if tr_rk >= 4:
                                            break

                                dc_rk = 0
                                for it in cands:
                                    if it.item_type not in ("ARI", "API"):
                                        continue
                                    it.open_cents = ob[it.idx]
                                    dc = V4.check_discount(it, tgt, bord)
                                    if dc is not None:
                                        a0, e0 = V4.apply_fx_policy(it, ccy, dc[0], dc[1])
                                        dlt = ob[it.idx] if e0 in ("SHORT_DISCOUNT", "FX_DIFFERENCE") else a0
                                        add_dedup([AllocEntry(it.idx, a0, e0, dlt)], "T3_discount", config.w_t3_clause_k1 - grp_pen - 50 * dc_rk)
                                        dc_rk += 1
                                        found_in_grp = True
                                        if dc_rk >= 4:
                                            break

                                if side == "AR":
                                    wh_cands = [it for it in cands if it.item_type == "ARI" and (it.entity in V4.WITHHOLDING_ENTITIES or it.party_country in V4.WITHHOLDING_COUNTRIES)]
                                    wh_rk = 0
                                    for it in wh_cands:
                                        it.open_cents = ob[it.idx]
                                        wh = V4.check_withholding(it, tgt)
                                        if wh is not None:
                                            a0, e0 = V4.apply_fx_policy(it, ccy, wh[0], wh[1])
                                            add_dedup([AllocEntry(it.idx, a0, e0, ob[it.idx])], "T3_withholding", config.w_t3_clause_k1 - grp_pen - 50 * wh_rk)
                                            wh_rk += 1
                                            found_in_grp = True
                                            if wh_rk >= 4:
                                                break
                                    if wh_rk == 0 and len(wh_cands) >= 2:
                                        for rate in V4.WITHHOLDING_RATES:
                                            s_wh: Dict[int, V4.ItemRec] = {}
                                            wh_pair_done = False
                                            for it in wh_cands:
                                                net_w = it.total_cents - int(round(it.total_cents * rate))
                                                need = tgt - net_w
                                                if need in s_wh:
                                                    i1, i2 = s_wh[need], it
                                                    a1, e1 = V4.apply_fx_policy(i1, ccy, ob[i1.idx], "SHORT_WITHHOLDING")
                                                    a2, e2 = V4.apply_fx_policy(i2, ccy, ob[i2.idx], "SHORT_WITHHOLDING")
                                                    add_dedup([AllocEntry(i1.idx, a1, e1, ob[i1.idx]), AllocEntry(i2.idx, a2, e2, ob[i2.idx])], "T3_withholding_pair", config.w_t3_subset_k2p - grp_pen)
                                                    wh_pair_done = True
                                                    found_in_grp = True
                                                    break
                                                s_wh.setdefault(net_w, it)
                                            if wh_pair_done:
                                                break

                                if is_cross_border:
                                    if xml_chrgs is not None:
                                        subs_bc, nd = search_subsets_multi(cands, ob, tgt + xml_chrgs, max_same_k1=3, max_multi_alts=2, max_k=4, tol=2)
                                        total_nodes_expanded += nd
                                        for rkb, sbc in enumerate(subs_bc[:2]):
                                            ents_bc = []
                                            for xit in sbc:
                                                ax, ex = V4.apply_fx_policy(xit, ccy, ob[xit.idx], "SHORT_BANK_CHARGES" if xit.item_type in ("ARI", "API") else "")
                                                ents_bc.append(AllocEntry(xit.idx, ax, ex, ob[xit.idx]))
                                            add_dedup(ents_bc, "T3_xml_bank_charges", config.w_t3_clause_k1 - grp_pen - 50 * rkb)
                                            found_in_grp = True
                                    bc_hits = [
                                        (ob[it.idx] - tgt, it)
                                        for it in cands
                                        if it.item_type in ("ARI", "API")
                                        and V4.check_bank_charges(ob[it.idx], tgt, iccy, bdate, fx, xml_chrgs, True, has_explicit_sha)
                                    ]
                                    if bc_hits:
                                        bc_hits.sort(key=lambda x: (x[0], x[1].issue_ord))
                                        for rkb, (_, it0) in enumerate(bc_hits[:3]):
                                            a0, e0 = V4.apply_fx_policy(it0, ccy, ob[it0.idx], "SHORT_BANK_CHARGES")
                                            add_dedup([AllocEntry(it0.idx, a0, e0, ob[it0.idx])], "T3_xborder_bank_charges", config.w_t3_clause_k1 - 1500 - grp_pen - 50 * rkb)
                                            found_in_grp = True
                        else:
                            fx_hits = [
                                (abs(ob[it.idx] - tgt), it)
                                for it in cands
                                if it.item_type in ("ARI", "API") and abs(ob[it.idx] - tgt) <= max(50, int(ob[it.idx] * V4.FX_TOL_RATIO))
                            ]
                            if fx_hits:
                                fx_hits.sort(key=lambda x: (x[0], x[1].issue_ord))
                                for rkf, (_, it0) in enumerate(fx_hits[:4]):
                                    add_dedup([AllocEntry(it0.idx, ob[it0.idx], "FX_DIFFERENCE", ob[it0.idx])], "T3_fx_single", config.w_t3_fx_single - grp_pen - 50 * rkf)
                                    found_in_grp = True

                    if found_in_grp:
                        break

                # 3.6 Fast O(1) DUPLICATE_PAYMENT hypotheses
                # Always check within-scope proj_full_items (even if T3_k1 matched the same window-start item!),
                # so CP-SAT can legally select DUPLICATE_PAYMENT instead of forcing abstention!
                if party_conf >= 0.85:
                    closed_map = closed_by_party_amt_ar if side == "AR" else closed_by_party_amt_ap
                    dup_hits = []
                    seen_d: Set[int] = set()
                    if best_single_score < config.w_t3_exact_k1 - 1000:
                        for pid in party_ids:
                            for raw_i in closed_map.get((pid, abs_amt), []):
                                it = items[raw_i]
                                if raw_i not in seen_d and not it.cancelled and it.item_type in ("ARI", "API") and it.currency == ccy and it.issue_ord <= bord:
                                    seen_d.add(raw_i)
                                    dup_hits.append(it)
                            if orig_amt is not None and orig_ccy:
                                for raw_i in closed_map.get((pid, orig_amt), []):
                                    it = items[raw_i]
                                    if raw_i not in seen_d and not it.cancelled and it.item_type in ("ARI", "API") and it.currency == orig_ccy and it.issue_ord <= bord:
                                        seen_d.add(raw_i)
                                        dup_hits.append(it)
                    if proj_full_items:
                        open_p_map = open_by_party_ar if side == "AR" else open_by_party_ap
                        for pid in party_ids:
                            for raw_i in open_p_map.get(pid, ()):
                                if raw_i in proj_full_items and raw_i not in seen_d:
                                    it = items[raw_i]
                                    if not it.cancelled and it.item_type in ("ARI", "API") and it.issue_ord <= bord:
                                        if (it.currency == ccy and it.total_cents == abs_amt) or (orig_amt is not None and it.currency == orig_ccy and it.total_cents == orig_amt):
                                            seen_d.add(raw_i)
                                            dup_hits.append(it)
                    if dup_hits:
                        dup_hits.sort(key=lambda x: -x.issue_ord)
                        for rkd, it0 in enumerate(dup_hits[:3]):
                            add_dedup([AllocEntry(it0.idx, it0.total_cents, "DUPLICATE_PAYMENT", 0, PRECOND_REQUIRE_FULL, 0)], "T3_duplicate", config.w_t3_duplicate - 50 * rkd)

                # 3.7 Proforma advance by party + exact amount
                if side == "AR" and party_conf >= 0.85 and best_single_score == 0:
                    for pid in party_ids:
                        for _pfdoc, pf_adv, pf_ccy in proformas_by_party.get(pid, []):
                            if (not pf_ccy or pf_ccy == ccy) and abs(pf_adv - abs_amt) <= 2:
                                add_dedup((), "T3_proforma_party_amt", config.w_t3_duplicate + 1000, cat="CUSTOMER_ADVANCE")
                                break

                # 3.8 Safe single-open-invoice PARTIAL / OVERPAYMENT
                if party_conf >= 0.85 and cand_groups and (best_single_score < config.w_t3_single_partial or (len(scope_tidxs) > 1 and not has_exact_k1)):
                    top_open = [it for it in get_scope_open_items(side, cand_groups[0], bord) if it.currency == ccy and it.item_type in ("ARI", "API")]
                    top_eff = top_open if len(top_open) == 1 else ([it for it in top_open if it.idx not in scope_claimed_or_full] if (len(scope_tidxs) > 1 and scope_claimed_or_full) else top_open)
                    if len(top_eff) == 1:
                        it0 = top_eff[0]
                        op0 = scope_open_amt(it0.idx)
                        if 0 < abs_amt < op0:
                            exc_p = "" if (is_dispute_settle or is_ret_release or (instal_kn and instal_kn[0] == instal_kn[1])) else "PARTIAL"
                            add_dedup([AllocEntry(it0.idx, abs_amt, exc_p, abs_amt)], "T3_single_open_partial", config.w_t3_single_partial)
                        elif it0.item_type == "ARI" and op0 < abs_amt <= int(op0 * 1.25):
                            add_dedup([AllocEntry(it0.idx, op0, "OVERPAYMENT", op0)], "T3_single_open_overpay", config.w_t3_single_overpay)
                    elif len(top_open) > 1 and ("A CUENTA" in u_space or "PARTIAL" in u_space or "PARCIAL" in u_space):
                        top_open.sort(key=lambda x: (x.issue_ord, x.idx))
                        bigger = [it for it in top_open if scope_open_amt(it.idx) > abs_amt]
                        for rkp, it0 in enumerate(bigger[:2]):
                            add_dedup([AllocEntry(it0.idx, abs_amt, "PARTIAL", abs_amt)], "T3_explicit_partial", config.w_t3_single_partial - 200 * rkp)

            # Register transaction for multi-transaction episode synthesis (M1 / M2a / M2b)
            if enable_multi and party_ids and party_conf >= 0.85:
                pidx = cust_idx if side == "AR" else sup_idx
                g0 = pidx.party_group.get(party_ids[0]) or party_ids[0]
                ep_txns.append(
                    EpisodeTxn(
                        local_idx=tidx,
                        booking_ord=bord,
                        abs_amt=abs_amt,
                        currency=ccy,
                        side=side,
                        party_group=g0,
                        party_conf=party_conf,
                        ref_item_idxs=tuple(ref_idxs),
                        best_single_score=best_single_score,
                        has_exact_k1=has_exact_k1,
                    )
                )
                ep_group_keys.add((side, g0, ccy))

        # ---- Multi-Transaction Joint Hypothesis Synthesis (M1 / M2a / M2b) ----
        if enable_multi and len(ep_txns) >= 2:
            # Only materialize EpisodeItem lists for groups that actually have >=2 candidate txns in this scope!
            grp_counts = Counter((et.side, et.party_group, et.currency) for et in ep_txns)
            active_keys = [k for k, cnt in grp_counts.items() if cnt >= 2]
            if active_keys:
                max_bord_scope = max(et.booking_ord for et in ep_txns)
                open_items_by_grp: Dict[Tuple[str, str, str], List[EpisodeItem]] = {}
                for sk, gk, ck in active_keys:
                    pidx = cust_idx if sk == "AR" else sup_idx
                    members = pidx.group_members.get(gk, [gk])
                    olist = [it for it in get_open_items_snapshot(sk, members, max_bord_scope + 3) if it.currency == ck]
                    olist.sort(key=lambda x: (x.issue_ord, x.idx))
                    if olist:
                        open_items_by_grp[(sk, gk, ck)] = [
                            EpisodeItem(
                                item_idx=it.idx,
                                item_type=it.item_type,
                                issue_ord=it.issue_ord,
                                due_ord=V4._date_to_ord(it.due_date) if it.due_date else it.issue_ord,
                                open_cents=item_open_now(it.idx),
                                total_cents=it.total_cents,
                                currency=it.currency,
                                doc_num_norm=it.doc_num_norm,
                                related_doc_norm=it.related_doc_norm,
                            )
                            for it in olist
                        ]
                if open_items_by_grp:
                    m_hyps, hid, m_stats = synthesize_multi_txn_hypotheses(
                        ep_txns, open_items_by_grp, hid, config, claimed_high_conf_items=claimed_high_conf
                    )
                    hyps.extend(m_hyps)
                    episode_stats_agg.update(m_stats)

        total_hyps_generated += len(hyps)
        return hyps, post_commit_hooks

    # Commit helper: updates persistent global ledger state + open_by_party / closed_by_party_amt + live return caches
    out_rows_by_txn: Dict[int, List[Tuple[str, str, str, str, str]]] = {}
    tier_counts: Counter = Counter()

    def commit_selected_hyps(selected: List[Hypothesis], post_hooks: Dict[int, Tuple[str, Any]]) -> None:
        # Sort selected hypotheses by earliest txn to maintain accurate chronological live caches
        for h in sorted(selected, key=lambda x: x.txns[0]):
            tier_counts[h.tier] += len(h.txns)
            # Apply external resources
            for r in h.resources:
                used_resources_global.add(r)
            # Run post-commit live cache hooks (DD, CHQ, PR_E2E)
            hk = post_hooks.get(h.hid)
            if hk is not None:
                hkind, hdata = hk
                if hkind == "DD":
                    for bid, mand, ramt, bord_h, i_idx in hdata:
                        live_dd_settled[(bid, mand, ramt)].append((bord_h, i_idx, ramt))
                        live_dd_by_mandate[(mand, ramt)].append((bord_h, i_idx, ramt))
                elif hkind == "CHQ":
                    for aid_h, cnum_h, bord_h, pairs_h in hdata:
                        live_chq_settled[(aid_h, cnum_h)].append((bord_h, pairs_h))
                elif hkind == "PR_E2E":
                    e2e_k, pairs_h = hdata
                    live_pr_settled[e2e_k] = pairs_h
                    for i_idx, _ in pairs_h:
                        settled_e2e_by_item[i_idx] = e2e_k

            # Group allocations by local txn index
            allocs_by_t: Dict[int, List[AllocEntry]] = defaultdict(list)
            for t_loc, ae in h.allocs:
                allocs_by_t[t_loc].append(ae)

            for t_loc in h.txns:
                tid = txn_rows[t_loc][0]
                t_allocs = allocs_by_t.get(t_loc, [])
                if not t_allocs:
                    out_rows_by_txn[t_loc] = [(tid, "", "", h.category, h.exc_cat)]
                else:
                    # Merge duplicate item_id rows within the same bank_txn_id (official uniqueness invariant!)
                    merged: Dict[int, List[Any]] = {}
                    for ae in t_allocs:
                        if ae.item_idx in merged:
                            merged[ae.item_idx][0] += ae.amount_cents
                            merged[ae.item_idx][2] += ae.delta_consumed
                            if not merged[ae.item_idx][1] and ae.exception:
                                merged[ae.item_idx][1] = ae.exception
                        else:
                            merged[ae.item_idx] = [ae.amount_cents, ae.exception, ae.delta_consumed]
                    rows_t = []
                    for i_idx, (a_sum, exc_s, d_sum) in merged.items():
                        it = items[i_idx]
                        rows_t.append((tid, it.item_id, f"{a_sum / 100:.2f}", "", exc_s))
                        # Update persistent consumed balance & fast active/closed indexes!
                        if d_sum != 0:
                            old_c = consumed_global.get(i_idx, 0)
                            new_c = min(it.total_cents, max(0, old_c + d_sum))
                            consumed_global[i_idx] = new_c
                            it.open_cents = it.total_cents - new_c
                            if it.open_cents == 0:
                                if it.side == "AR":
                                    open_by_party_ar[it.party_id].discard(i_idx)
                                    closed_by_party_amt_ar[(it.party_id, it.total_cents)].append(i_idx)
                                else:
                                    open_by_party_ap[it.party_id].discard(i_idx)
                                    closed_by_party_amt_ap[(it.party_id, it.total_cents)].append(i_idx)
                            else:
                                if it.side == "AR":
                                    open_by_party_ar[it.party_id].add(i_idx)
                                else:
                                    open_by_party_ap[it.party_id].add(i_idx)
                    out_rows_by_txn[t_loc] = rows_t

    # -----------------------------------------------------------------------
    # Build Scopes According to Experimental Condition (A', B0, B, C, D, E0, E)
    # -----------------------------------------------------------------------
    scopes: List[List[int]] = []
    adaptive_split_count = 0

    if mode == "greedy_online":
        scopes = [[i] for i in range(n_txns)]
    elif mode in ("joint_7d_single", "joint_7d", "joint_30d", "joint_90d"):
        W = 7 if mode.startswith("joint_7d") else (30 if mode == "joint_30d" else 90)
        if n_txns > 0:
            min_ord = txn_ords[0]
            by_win: Dict[int, List[int]] = defaultdict(list)
            for i in range(n_txns):
                wk = (txn_ords[i] - min_ord) // W
                by_win[wk].append(i)
            for wk in sorted(by_win.keys()):
                scopes.append(by_win[wk])
    elif mode in ("greedy_same_hyp", "joint_adaptive_single", "joint_adaptive"):
        # Adaptive Relationship & Natural Quiet-Gap Episode Partitioning (Condition E!)
        # Step 1: Lightweight pre-scan assigning each item-bearing txn to its party group (including ref-inferred!)
        party_txns: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        batch_ords_by_party: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        unanchored_txns: List[int] = []
        singleton_direct: List[int] = []

        for tidx in range(n_txns):
            (
                tid, aid, ent, bank, sfmt, bdate, vdate,
                amt, ccy, bcode, bsub, r1, r2, txt, txt_s,
                cp_name, cp_acct, e2e, rmt,
                orig_amt, orig_ccy, xml_chrgs, xml_chrgs_ccy, xml_chrgs_br,
                xml_rtr_rsn, xml_xchg, xml_ultmt, xml_btch_cnt,
            ) = txn_rows[tidx]
            if tid in global_pre:
                singleton_direct.append(tidx)
                continue
            txt_sp = (txt or "").replace(" | ", " ")
            u_sp = txt_sp.upper()
            u_st = (txt_s or txt or "").upper()
            u_meta = " ".join(p for p in ((rmt or "").upper(), (r1 or "").upper(), (r2 or "").upper(), (e2e or "").upper()) if p)
            u_space = (u_sp + " " + u_meta).strip()
            u_stitch = (u_st + " " + u_meta).strip()
            if bcode in ("ACMT/MCOP/CHRG", "NCHG", "ACMT/MDOP/INTR", "NINT", "PMNT/ICDT/SALA", "NSAL", "PMNT/IDDT/OODD", "PMNT/ICDT/TAXS", "LDAS/CSLN/PPAY", "NLDP", "PMNT/CCRD/OTHR", "PMNT/CNTR/CDPT"):
                singleton_direct.append(tidx)
                continue
            # Multi-customer batches (DD, Card, Cheque) stay chronologically anchored; record touched party dates
            is_dd_b = amt > 0 and (bcode in ("PMNT/RDDT/ESDD", "NDDT") or (sfmt == "n43" and bcode == "03") or any(k in u_space for k in ("REMESA SEPA", "LASTSCHRIFT EINZUG", "PRELEVEMENTS SEPA", "SDD COLLECTION", "ACH DEBIT ORIGINATION")))
            is_card_b = amt > 0 and (bcode == "PMNT/CCRD/POSD" or (sfmt == "n43" and bcode == "12") or any(k in u_space for k in ("CARD SETTLEMENT", "LIQUIDACION REMESA DE COMERCIOS", "REMISE CB ")) or u_sp.startswith("ON "))
            is_chq_b = amt > 0 and (bcode in ("PMNT/RCHQ/CCHQ", "NCHK") or any(k in u_space for k in ("LOCKBOX ", "REMISE DE CHEQUES", "CHEQUE DEPOSIT")))
            if is_dd_b or is_card_b or is_chq_b:
                unanchored_txns.append(tidx)
                if is_dd_b:
                    mb = V4._RE_DD_BATCH.search(u_space)
                    bid = mb.group(1) if mb else ""
                    if bid in dd_by_batch:
                        bord_b = txn_ords[tidx]
                        for row_dd in dd_by_batch[bid]:
                            pid_d = cust_idx.by_mandate.get(row_dd[6])
                            if pid_d:
                                g_d = cust_idx.party_group.get(pid_d) or pid_d
                                batch_ords_by_party[("AR", g_d)].append(bord_b)
                continue
            # Direct debit returns belong to their AR customer's timeline!
            is_dd_r = amt < 0 and (bcode in ("PMNT/RDDT/UPDD", "NRTI") or (sfmt == "n43" and bcode == "14") or any(k in u_space for k in ("DEVOLUCION RECIBO", "RUECKLASTSCHRIFT", "IMPAYE PRLV", "SDD RETURN")))
            if is_dd_r:
                mm = V4._RE_MANDATE.search(u_space)
                if mm:
                    pid_d = cust_idx.by_mandate.get(mm.group(1).upper())
                    if pid_d:
                        g_d = cust_idx.party_group.get(pid_d) or pid_d
                        party_txns[("AR", g_d)].append(tidx)
                        continue
            # Rejected outgoing supplier transfers (amt > 0) belong to their AP supplier's timeline!
            is_pr_r = amt > 0 and (bcode in ("PMNT/ICDT/RRTN", "NRTI") or (sfmt == "n43" and bcode == "14") or "DEVOLUCION TRANSFERENCIA" in u_space or (u_sp.startswith("RETURN ") and (V4._RE_PR_E2E.search(u_space) or V4._RE_PR_E2E.search(u_stitch))))
            if is_pr_r:
                me_r = V4._RE_PR_E2E.search(u_space) or V4._RE_PR_E2E.search(u_stitch)
                spids_r: List[str] = []
                if me_r and me_r.group(1).upper() in pr_by_e2e:
                    pr0 = pr_by_e2e[me_r.group(1).upper()][0]
                    spids_r = sup_idx.by_iban.get(pr0[6], []) if pr0[6] else []
                    if not spids_r:
                        spids_r, _ = sup_idx.match_name(pr0[5])
                if not spids_r:
                    spids_r, _, _ = resolve_parties("AP", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                if spids_r:
                    g_s = sup_idx.party_group.get(spids_r[0]) or spids_r[0]
                    party_txns[("AP", g_s)].append(tidx)
                    continue
            side = "AR" if amt > 0 else "AP"
            pids, pconf, _ = resolve_parties(side, ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
            if not pids:
                # Infer party from explicit doc ref so ref-only txns stay inside their party's episode!
                r_idxs = extract_doc_refs(side, ent, u_space, u_stitch, [], txn_ords[tidx])
                if r_idxs:
                    pidx = cust_idx if side == "AR" else sup_idx
                    pids = pidx.expand_group([items[r_idxs[0]].party_id])
            if pids:
                pidx = cust_idx if side == "AR" else sup_idx
                g0 = pidx.party_group.get(pids[0]) or pids[0]
                party_txns[(side, g0)].append(tidx)
            else:
                unanchored_txns.append(tidx)

        # Step 2: Partition each party group's timeline at natural quiet gaps (> adaptive_quiet_gap_days)
        # OR across multi-party batch dates touching that party (preserves strict chronological batch handoff!)
        raw_episodes: List[List[int]] = []
        for idx_s in singleton_direct:
            raw_episodes.append([idx_s])
        for idx_u in unanchored_txns:
            raw_episodes.append([idx_u])

        for pkey, tlist in party_txns.items():
            tlist.sort()
            bdates = sorted(set(batch_ords_by_party.get(pkey, ())))
            cur_ep: List[int] = [tlist[0]]
            for tk in tlist[1:]:
                prev_ord = txn_ords[cur_ep[-1]]
                cur_ord = txn_ords[tk]
                gap = cur_ord - prev_ord
                span = cur_ord - txn_ords[cur_ep[0]]
                crosses_batch = any(prev_ord < bd <= cur_ord for bd in bdates) if bdates else False
                # Adaptive episode boundary: sparse counterparties (<=3 txns in episode) keep up to 45d gap / 75d span
                # to capture cross-month split partials & remainders; dense counterparties (>=4 txns) close tightly at
                # 14d quiet gaps or 35d billing-cycle spans to prevent multi-month open-pool bloat!
                is_dense_ep = len(cur_ep) >= 4
                gap_lim = config.adaptive_quiet_gap_days if is_dense_ep else 45
                span_lim = config.adaptive_max_episode_span_days if is_dense_ep else 75
                if crosses_batch or gap > gap_lim or (len(cur_ep) >= config.max_comp_txns and gap >= 5) or span > span_lim:
                    raw_episodes.append(cur_ep)
                    cur_ep = [tk]
                else:
                    cur_ep.append(tk)
            if cur_ep:
                raw_episodes.append(cur_ep)

        raw_episodes.sort(key=lambda ep: (txn_ords[ep[0]], ep[0]))
        scopes = raw_episodes
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # -----------------------------------------------------------------------
    # Execute All Scopes
    # -----------------------------------------------------------------------
    enable_multi = mode in ("joint_7d", "joint_30d", "joint_90d", "joint_adaptive") and config.enable_multi_txn
    is_greedy_mode = mode in ("greedy_online", "greedy_same_hyp")

    all_tels: List[ComponentSolveTelemetry] = []
    for scope_tidxs in scopes:
        hyps, post_hooks = generate_scope_hypotheses(scope_tidxs, enable_multi=enable_multi)
        if is_greedy_mode:
            sel, obj_g, _, _ = solve_greedy_over_hypotheses(
                scope_tidxs, hyps, items_total_map, consumed_global, used_resources_global
            )
            all_tels.append(
                ComponentSolveTelemetry(
                    method="GREEDY",
                    status="GREEDY",
                    n_txns=len(scope_tidxs),
                    n_items=len({ae.item_idx for h in hyps for _, ae in h.allocs}),
                    n_hyps=len(hyps),
                    n_multi_hyps=0,
                    objective=obj_g,
                    best_bound=obj_g,
                    optimality_gap=0,
                    wall_time_s=0.0,
                    date_span_days=(txn_ords[scope_tidxs[-1]] - txn_ords[scope_tidxs[0]]) if len(scope_tidxs) >= 2 else 0,
                )
            )
            commit_selected_hyps(sel, post_hooks)
        else:
            sel, _, _, tels = solve_scope_joint(
                scope_tidxs, txn_ords, hyps, items_total_map, consumed_global, used_resources_global, config
            )
            all_tels.extend(tels)
            commit_selected_hyps(sel, post_hooks)

    # Assemble final CSV rows in exact transaction order
    out_rows: List[Tuple[str, str, str, str, str]] = []
    for i in range(n_txns):
        out_rows.extend(out_rows_by_txn[i])

    # Aggregate solver telemetry cleanly
    method_counts = Counter(t.method for t in all_tels)
    status_counts = Counter(t.status for t in all_tels)
    nontrivial = [t for t in all_tels if t.n_txns >= 2]
    size_hist = Counter()
    for t in nontrivial:
        if t.n_txns == 2: size_hist["2"] += 1
        elif t.n_txns <= 5: size_hist["3-5"] += 1
        elif t.n_txns <= 15: size_hist["6-15"] += 1
        elif t.n_txns <= 40: size_hist["16-40"] += 1
        else: size_hist["41+"] += 1

    neg_v = sum(1 for it in items if it.open_cents < 0)
    over_v = sum(1 for it in items if it.open_cents > it.total_cents)

    return {
        "component": comp_name,
        "entities": entities,
        "n_txns": n_txns,
        "n_rows": len(out_rows),
        "rows": out_rows,
        "tier_counts": dict(tier_counts),
        "total_nodes_expanded": total_nodes_expanded,
        "total_hyps_generated": total_hyps_generated,
        "avg_cand_pool": round(sum(cand_pool_sizes) / len(cand_pool_sizes), 2) if cand_pool_sizes else 0.0,
        "max_cand_pool": max(cand_pool_sizes) if cand_pool_sizes else 0,
        "episode_stats": dict(episode_stats_agg),
        "opt_telemetry": {
            "total_components": len(all_tels),
            "nontrivial_components": len(nontrivial),
            "nontrivial_txns": sum(t.n_txns for t in nontrivial),
            "max_component_txns": max((t.n_txns for t in all_tels), default=0),
            "max_component_span_days": max((t.date_span_days for t in nontrivial), default=0),
            "size_histogram": dict(size_hist),
            "method_counts": dict(method_counts),
            "status_counts": dict(status_counts),
            "total_objective": sum(t.objective for t in all_tels),
            "total_best_bound": sum(t.best_bound for t in all_tels),
            "total_optimality_gap": sum(t.optimality_gap for t in all_tels),
            "n_nonzero_gap_comps": sum(1 for t in all_tels if t.optimality_gap > 0),
            "n_timeouts_or_fallbacks": sum(1 for t in all_tels if "FALLBACK" in t.status),
            "n_feasible_nonoptimal": sum(1 for t in all_tels if t.status == "FEASIBLE"),
            "n_heuristic_splits": sum(t.n_heuristic_splits for t in all_tels),
            "omitted_cross_edges": sum(t.omitted_cross_edges for t in all_tels),
            "txns_changed_vs_greedy": sum(t.changed_vs_greedy for t in all_tels),
            "total_opt_wall_s": round(sum(t.wall_time_s for t in all_tels), 3),
        },
        "accounting_consistency": {
            "negative_open_balance_violations": neg_v,
            "exceeds_total_violations": over_v,
        },
        "runtime_s": round(time.time() - t_start, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Windowed and Graph-Based Joint Assignment Solver")
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    ap.add_argument("--mode", choices=VALID_MODES, required=True)
    ap.add_argument("--entities", type=str, default="", help="Optional comma-separated entity filter (e.g. DE01,FR01 for dev slice)")
    ap.add_argument("--config", type=str, default="", help="Optional frozen JSON config path")
    ap.add_argument("--out-prefix", type=str, required=True, help="Output prefix inside joint/results/ (writes .csv.gz and _report.json)")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    a = ap.parse_args()

    t_all = time.time()
    cfg = SolverConfig.load(a.config) if a.config else SolverConfig()
    db_path = os.path.join(ROOT_DIR, "work", f"bankrec_{a.phase}.sqlite")
    out_csv = a.out_prefix + ".csv.gz"
    rep_path = a.out_prefix + "_report.json"
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    global_pre, pre_stats = V4.run_global_double_entry_pass(conn)
    present_ents = {r[0] for r in conn.execute("SELECT DISTINCT entity FROM bank_txns")}
    conn.close()

    ent_filter = {e.strip() for e in a.entities.split(",") if e.strip()} if a.entities else None

    tasks = []
    for cname, ents in V4.ENTITY_COMPONENTS:
        active = [e for e in ents if e in present_ents and (ent_filter is None or e in ent_filter)]
        if active:
            tasks.append((db_path, cname, active, global_pre, a.mode, cfg.to_dict()))

    print(f"[joint:{a.mode}] phase={a.phase} comps={len(tasks)} workers={a.workers} cfg_sha={cfg.sha256()[:10]}", flush=True)

    if len(tasks) == 1 or a.workers <= 1:
        results = [solve_entity_component(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
            results = list(ex.map(solve_entity_component, tasks))

    all_rows: List[Tuple[str, str, str, str, str]] = []
    comp_reports = []
    agg_tiers: Counter = Counter()
    agg_ep: Counter = Counter()
    agg_methods: Counter = Counter()
    agg_status: Counter = Counter()
    agg_size_hist: Counter = Counter()
    total_nodes = 0
    total_hyps = 0
    total_txns = 0
    neg_v = 0
    over_v = 0
    tot_nontriv = 0
    tot_nontriv_txns = 0
    tot_changed = 0
    tot_splits = 0
    tot_omitted = 0
    tot_timeouts = 0
    tot_feas_nonopt = 0
    tot_gap = 0
    tot_obj = 0
    tot_bound = 0
    tot_opt_s = 0.0
    max_comp_txns = 0
    max_comp_span = 0

    for res in results:
        all_rows.extend(res["rows"])
        agg_tiers.update(res["tier_counts"])
        agg_ep.update(res["episode_stats"])
        total_nodes += res["total_nodes_expanded"]
        total_hyps += res["total_hyps_generated"]
        total_txns += res["n_txns"]
        neg_v += res["accounting_consistency"]["negative_open_balance_violations"]
        over_v += res["accounting_consistency"]["exceeds_total_violations"]
        ot = res["opt_telemetry"]
        agg_methods.update(ot["method_counts"])
        agg_status.update(ot["status_counts"])
        agg_size_hist.update(ot["size_histogram"])
        tot_nontriv += ot["nontrivial_components"]
        tot_nontriv_txns += ot["nontrivial_txns"]
        tot_changed += ot["txns_changed_vs_greedy"]
        tot_splits += ot["n_heuristic_splits"]
        tot_omitted += ot["omitted_cross_edges"]
        tot_timeouts += ot["n_timeouts_or_fallbacks"]
        tot_feas_nonopt += ot["n_feasible_nonoptimal"]
        tot_gap += ot["total_optimality_gap"]
        tot_obj += ot["total_objective"]
        tot_bound += ot["total_best_bound"]
        tot_opt_s += ot["total_opt_wall_s"]
        max_comp_txns = max(max_comp_txns, ot["max_component_txns"])
        max_comp_span = max(max_comp_span, ot["max_component_span_days"])
        comp_reports.append({k: v for k, v in res.items() if k != "rows"})
        print(
            f"  [comp {res['component']:5s}] txns={res['n_txns']:7,} rows={res['n_rows']:7,} "
            f"nontriv={ot['nontrivial_components']:5,}({ot['nontrivial_txns']:6,}) "
            f"chg={ot['txns_changed_vs_greedy']:4,} opt={ot['total_opt_wall_s']:5.2f}s t={res['runtime_s']:6.2f}s",
            flush=True,
        )

    t_w = time.time()
    with gzip.open(out_csv, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bank_txn_id", "item_id", "amount", "category", "exception"])
        w.writerows(all_rows)
    write_s = round(time.time() - t_w, 2)
    total_s = round(time.time() - t_all, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

    report = {
        "phase": a.phase,
        "mode": a.mode,
        "entities_filter": sorted(ent_filter) if ent_filter else "ALL",
        "config_sha256": cfg.sha256(),
        "total_txns": total_txns,
        "total_rows": len(all_rows),
        "total_runtime_s": total_s,
        "write_s": write_s,
        "txns_per_sec": round(total_txns / max(0.01, total_s), 1),
        "peak_rss_mb_main": peak_rss_mb,
        "total_search_nodes": total_nodes,
        "total_hyps_generated": total_hyps,
        "avg_hyps_per_txn": round(total_hyps / max(1, total_txns), 2),
        "episode_stats": dict(agg_ep),
        "opt_summary": {
            "total_components": sum(agg_methods.values()),
            "nontrivial_components": tot_nontriv,
            "nontrivial_txns": tot_nontriv_txns,
            "max_component_txns": max_comp_txns,
            "max_component_span_days": max_comp_span,
            "size_histogram": dict(agg_size_hist),
            "method_counts": dict(agg_methods),
            "status_counts": dict(agg_status),
            "total_objective": tot_obj,
            "total_best_bound": tot_bound,
            "total_optimality_gap": tot_gap,
            "n_timeouts_or_fallbacks": tot_timeouts,
            "n_feasible_nonoptimal": tot_feas_nonopt,
            "n_heuristic_splits": tot_splits,
            "omitted_cross_edges": tot_omitted,
            "txns_changed_vs_greedy": tot_changed,
            "total_opt_wall_s": round(tot_opt_s, 3),
        },
        "tier_counts": dict(agg_tiers.most_common()),
        "accounting_consistency": {
            "negative_open_balance_violations": neg_v,
            "exceeds_total_violations": over_v,
        },
        "components": comp_reports,
        "output_file": out_csv,
    }
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[joint:{a.mode}] DONE: {total_txns:,} txns -> {len(all_rows):,} rows in {total_s}s "
        f"| hyps={total_hyps:,} nontriv={tot_nontriv:,} chg_vs_greedy={tot_changed:,} "
        f"| timeouts={tot_timeouts} splits={tot_splits} omitted_edges={tot_omitted}",
        flush=True,
    )


if __name__ == "__main__":
    main()
