"""Empirical mathematical analysis of open-item cardinality, subset-sum density,
and documentary graph coverage across customer types in TRAIN (INPUTS ONLY, zero golden).
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    conn = sqlite3.connect(f"file:{ROOT}/work/bankrec_train.sqlite?mode=ro", uri=True)

    # 1. Customer type distribution and invoice volume
    ctype_map = {r[0]: r[1] for r in conn.execute("SELECT customer_id, customer_type FROM customers")}

    # Measure monthly invoice count per (customer_id, YYYY-MM) as a proxy for concurrent open items
    # (exact concurrent open count per txn is measured directly in solver_report_train.json!)
    cust_inv_tot = defaultdict(int)
    cust_max_month_cnt = defaultdict(int)
    cust_month_cnt = Counter()
    cust_max_amt = defaultdict(int)

    for pid, idate, tot in conn.execute("SELECT party_id, substr(issue_date,1,7), total_cents FROM items WHERE item_type='ARI'"):
        cust_inv_tot[pid] += 1
        cust_month_cnt[(pid, idate)] += 1
        if tot > cust_max_amt[pid]:
            cust_max_amt[pid] = tot

    for (pid, _mo), cnt in cust_month_cnt.items():
        if cnt > cust_max_month_cnt[pid]:
            cust_max_month_cnt[pid] = cnt

    # Summarize by customer_type
    by_type = defaultdict(lambda: {"n_cust": 0, "total_invs": 0, "max_monthly_vals": [], "densities": []})
    for pid, tot_i in cust_inv_tot.items():
        ct = ctype_map.get(pid, "UNKNOWN")
        rec = by_type[ct]
        rec["n_cust"] += 1
        rec["total_invs"] += tot_i
        mm = cust_max_month_cnt[pid]
        rec["max_monthly_vals"].append(mm)
        # Lagarias-Odlyzko density d = n / log2(max A_i) for typical 2-month open window (2 * monthly)
        n_win = max(1, int(round(1.5 * mm)))
        bits = math.log2(max(2, cust_max_amt[pid]))
        rec["densities"].append(n_win / bits)

    summary = {}
    for ct, rec in sorted(by_type.items(), key=lambda x: -x[1]["total_invs"]):
        vals = sorted(rec["max_monthly_vals"])
        dens = sorted(rec["densities"])
        n = len(vals)
        summary[ct] = {
            "active_customers": rec["n_cust"],
            "total_ar_invoices": rec["total_invs"],
            "p50_peak_monthly_invs": vals[n // 2],
            "p90_peak_monthly_invs": vals[int(0.9 * n)],
            "p99_peak_monthly_invs": vals[min(n - 1, int(0.99 * n))],
            "max_peak_monthly_invs": vals[-1],
            "pct_customers_density_gt_1": round(100.0 * sum(1 for d in dens if d >= 1.0) / max(1, n), 2),
        }

    # 2. Remittance advice line cardinality distribution
    ra_cnts = [r[0] for r in conn.execute("SELECT line_count FROM ra_headers WHERE line_count > 0")]
    ra_cnts.sort()
    ra_stats = {
        "n_ras": len(ra_cnts),
        "total_ra_lines": sum(ra_cnts),
        "p50_lines": ra_cnts[len(ra_cnts) // 2],
        "p90_lines": ra_cnts[int(0.9 * len(ra_cnts))],
        "p99_lines": ra_cnts[int(0.99 * len(ra_cnts))],
        "max_lines": ra_cnts[-1],
        "pct_ras_gt_20_lines": round(100.0 * sum(1 for x in ra_cnts if x > 20) / len(ra_cnts), 2),
    }

    # 3. Batch channel line cardinalities
    dd_cnts = sorted(r[0] for r in conn.execute("SELECT COUNT(*) FROM dd_batches GROUP BY batch_id"))
    card_cnts = sorted(r[0] for r in conn.execute("SELECT COUNT(*) FROM card_settlements GROUP BY account_id, settlement_id"))
    chq_cnts = sorted(r[0] for r in conn.execute("SELECT COUNT(*) FROM cheque_deposits GROUP BY deposit_id"))
    pr_agg = sorted(r[0] for r in conn.execute("SELECT COUNT(*) FROM payment_runs WHERE run_type='aggregated' GROUP BY run_id"))
    pr_conf = sorted(r[0] for r in conn.execute("SELECT COUNT(*) FROM payment_runs WHERE run_type='confirming' GROUP BY run_id"))

    def _q(arr):
        if not arr: return {}
        return {"n_batches": len(arr), "total_lines": sum(arr), "p50": arr[len(arr)//2], "p90": arr[int(0.9*len(arr))], "max": arr[-1]}

    out = {
        "customer_type_complexity": summary,
        "ra_cardinality": ra_stats,
        "batch_cardinalities": {
            "direct_debit_batches": _q(dd_cnts),
            "card_settlements": _q(card_cnts),
            "cheque_deposits": _q(chq_cnts),
            "payment_runs_aggregated": _q(pr_agg),
            "payment_runs_confirming": _q(pr_conf),
        },
    }
    conn.close()
    p = os.path.join(ROOT, "work", "density_analysis_train.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

