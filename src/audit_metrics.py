"""Independent input-only audit of accounting consistency, cash conservation, candidate coverage,
search complexity, runtime, and memory consumption.

Strictly NEVER reads golden_allocations.csv.gz.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_audit(phase: str):
    t0 = time.time()
    db_path = os.path.join(ROOT, "work", f"bankrec_{phase}.sqlite")
    pred_path = os.path.join(ROOT, "work", f"predictions_{phase}.csv.gz")
    build_rep = json.load(open(os.path.join(ROOT, "work", f"build_report_{phase}.json")))
    solver_rep = json.load(open(os.path.join(ROOT, "work", f"solver_report_{phase}.json")))

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    # Load minimal item totals & types (item_id -> (item_type, currency, total_cents))
    item_meta = {}
    for iid, itype, ccy, tot in conn.execute("SELECT item_id, item_type, currency, total_cents FROM items"):
        item_meta[iid] = (itype, ccy, tot)

    # Load minimal bank txn amounts & currencies
    txn_meta = {}
    for tid, amt, ccy, oamt, occy in conn.execute(
        "SELECT bank_txn_id, amount_cents, currency, orig_amount_cents, orig_currency FROM bank_txns"
    ):
        txn_meta[tid] = (amt, ccy, oamt, occy)
    conn.close()

    # Stream predictions and verify accounting invariants
    item_cleared_sum = defaultdict(int)   # item_id -> net cleared cents (excluding RETURNED/DUPLICATE)
    item_dup_cnt = 0
    item_ret_cnt = 0
    txn_allocs = defaultdict(list)
    cat_counts = Counter()
    exc_counts = Counter()
    n_item_rows = 0
    n_cat_rows = 0

    with gzip.open(pred_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tid = r["bank_txn_id"]
            iid = r["item_id"]
            amt_s = r["amount"]
            cat = r["category"]
            exc = r["exception"]
            if exc:
                exc_counts[exc] += 1
            if iid:
                n_item_rows += 1
                amt_c = int(round(float(amt_s) * 100))
                txn_allocs[tid].append((iid, amt_c, exc))
                if exc == "RETURNED":
                    item_ret_cnt += 1
                    item_cleared_sum[iid] -= amt_c
                elif exc == "DUPLICATE_PAYMENT":
                    item_dup_cnt += 1
                else:
                    item_cleared_sum[iid] += amt_c
            else:
                n_cat_rows += 1
                cat_counts[cat] += 1

    # Accounting Consistency Check 1: Over-clearing (cleared_sum > total_cents + 2)
    over_cleared_items = 0
    under_zero_items = 0
    fully_cleared_items = 0
    partially_cleared_items = 0
    for iid, net_c in item_cleared_sum.items():
        tot = item_meta[iid][2]
        if net_c > tot + 2:
            over_cleared_items += 1
        elif net_c < -2:
            under_zero_items += 1
        elif abs(net_c - tot) <= 2:
            fully_cleared_items += 1
        elif 0 < net_c < tot - 2:
            partially_cleared_items += 1

    # Accounting Consistency Check 2: Per-transaction cash balance conservation on same-currency non-exception lines
    same_ccy_exact_txns = 0
    same_ccy_exact_conserved = 0
    same_ccy_exact_residual_cents = []
    for tid, allocs in txn_allocs.items():
        amt, ccy, oamt, occy = txn_meta[tid]
        # Skip if any row has an exception (partial/discount/etc.) or cross-currency
        if any(exc for _, _, exc in allocs):
            continue
        if any(item_meta[iid][1] != ccy for iid, _, _ in allocs):
            continue
        same_ccy_exact_txns += 1
        # Signed net document sum in direction of txn
        if amt > 0:
            # AR receipt (ARI +, ARC -) or AP CN refund (APC +)
            net_doc = sum((-a if item_meta[i][0] == "ARC" else a) for i, a, _ in allocs)
        else:
            # AP payment (API +, APC -) or AR rappel payout (ARC +)
            net_doc = sum((-a if item_meta[i][0] == "APC" else a) for i, a, _ in allocs)
        resid = abs(net_doc - abs(amt))
        # Note: card settlements clear at GROSS while bank receives NET (gross - acquirer fee)
        if resid <= 2:
            same_ccy_exact_conserved += 1
        else:
            same_ccy_exact_residual_cents.append(resid)

    # Tier breakdown: group into high-level stages
    tiers = solver_rep["tier_counts"]
    n_txns = solver_rep["total_txns"]
    tier_groups = {
        "T0_double_entry_graph": sum(v for k, v in tiers.items() if k.startswith("T0_")),
        "T1_nonitem_categories": sum(v for k, v in tiers.items() if k.startswith("T1_cat_")),
        "T1_batch_channels_and_returns": sum(
            v for k, v in tiers.items()
            if k.startswith(("T1_dd_", "T1_card_", "T1_cheque_", "T1_chq_", "T1_pr_"))
        ),
        "T1.5_remittance_advices": sum(v for k, v in tiers.items() if k.startswith("T1_ra_")),
        "T2_reference_anchored": sum(v for k, v in tiers.items() if k.startswith("T2_")),
        "T3_party_subset_search": sum(v for k, v in tiers.items() if k.startswith("T3_")),
        "T4_abstention": sum(v for k, v in tiers.items() if k.startswith("T4_")),
    }

    audit = {
        "phase": phase,
        "build_metrics": {
            "total_build_s": build_rep["total_s"],
            "db_size_mb": build_rep["db_size_mb"],
            "peak_rss_mb": build_rep["peak_rss_mb"],
            "pdfs_parsed": f"{build_rep['counts']['pdfs_ok']}/{build_rep['counts']['pdfs_total']}",
            "ras_parsed": f"{build_rep['counts']['ra_ok']}/{build_rep['counts']['ra_headers']}",
            "ras_arith_conserved": build_rep["counts"]["ra_conserved"],
            "camt_xml_enriched": build_rep["counts"]["camt_xml_enriched_txns"],
        },
        "solver_metrics": {
            "total_txns": n_txns,
            "total_pred_rows": solver_rep["total_rows"],
            "item_rows": n_item_rows,
            "category_rows": n_cat_rows,
            "total_solve_s": solver_rep["total_runtime_s"],
            "txns_per_sec": round(n_txns / max(0.01, solver_rep["total_runtime_s"]), 1),
            "total_search_nodes": solver_rep["total_search_nodes"],
            "avg_nodes_per_txn": round(solver_rep["total_search_nodes"] / max(1, n_txns), 2),
            "tier_group_counts": tier_groups,
            "tier_group_pct": {k: round(100.0 * v / max(1, n_txns), 2) for k, v in tier_groups.items()},
        },
        "accounting_consistency": {
            "distinct_items_touched": len(item_cleared_sum),
            "fully_cleared_items": fully_cleared_items,
            "partially_cleared_items": partially_cleared_items,
            "over_cleared_items_gt_total": over_cleared_items,
            "under_zero_items": under_zero_items,
            "same_ccy_clean_txns": same_ccy_exact_txns,
            "same_ccy_clean_exact_cash_conserved": same_ccy_exact_conserved,
            "same_ccy_clean_conserved_pct": round(100.0 * same_ccy_exact_conserved / max(1, same_ccy_exact_txns), 2),
            "non_conserved_clean_count_incl_card_fees": len(same_ccy_exact_residual_cents),
            "duplicate_rows_emitted": item_dup_cnt,
            "returned_rows_emitted": item_ret_cnt,
        },
        "predicted_exception_counts": dict(exc_counts.most_common()),
        "predicted_category_counts": dict(cat_counts.most_common()),
        "audit_time_s": round(time.time() - t0, 2),
    }

    out_path = os.path.join(ROOT, "work", f"audit_report_{phase}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2))
    print(f"Saved audit report to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    run_audit(ap.parse_args().phase)


if __name__ == "__main__":
    main()

