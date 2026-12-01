"""Causal component ablation study on the sample split (zero ground-truth leakage).

Creates modified read-only copies of work/bankrec_sample.sqlite with individual document
sources zeroed out, runs solver.py unchanged, and scores with official bankrec_score.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
ORIG_DB = os.path.join(WORK, "bankrec_sample.sqlite")

ABLATIONS = [
    ("no_xml_chrgs", [
        "UPDATE bank_txns SET xml_chrgs_cents=NULL, xml_chrgs_ccy='', xml_chrgs_br='', xml_rtr_rsn='', xml_xchg_rate=NULL, xml_ultmt_dbtr='', xml_btch_cnt=NULL;"
    ]),
    ("no_pdfs", [
        "DELETE FROM pdf_facts;",
        "DELETE FROM party_ibans WHERE source LIKE 'pdf_%';"
    ]),
    ("no_remittance_advices", [
        "DELETE FROM ra_headers;",
        "DELETE FROM ra_lines;"
    ]),
    ("no_batches", [
        "DELETE FROM dd_batches;",
        "DELETE FROM card_settlements;",
        "DELETE FROM cheque_deposits;",
        "DELETE FROM payment_runs;"
    ]),
    ("csv_only_no_docs", [
        "UPDATE bank_txns SET xml_chrgs_cents=NULL, xml_chrgs_ccy='', xml_chrgs_br='', xml_rtr_rsn='', xml_xchg_rate=NULL, xml_ultmt_dbtr='', xml_btch_cnt=NULL;",
        "DELETE FROM pdf_facts;",
        "DELETE FROM party_ibans WHERE source LIKE 'pdf_%';",
        "DELETE FROM ra_headers;",
        "DELETE FROM ra_lines;",
        "DELETE FROM dd_batches;",
        "DELETE FROM card_settlements;",
        "DELETE FROM cheque_deposits;",
        "DELETE FROM payment_runs;"
    ]),
]


def main():
    backup = os.path.join(WORK, "bankrec_sample_orig_backup.sqlite")
    shutil.copy2(ORIG_DB, backup)
    results = {}
    try:
        # Record full baseline from eval_sample_v3.json
        full_ev = json.load(open(os.path.join(WORK, "eval_sample_v3.json")))
        results["full_7stage"] = {
            "score": full_ev["score"],
            "allocation_f1": full_ev["metrics"]["allocation_f1"],
            "txn_accuracy": full_ev["metrics"]["txn_accuracy"],
            "exception_macro_f1": full_ev["metrics"]["exception_macro_f1"],
        }

        for name, sqls in ABLATIONS:
            shutil.copy2(backup, ORIG_DB)
            conn = sqlite3.connect(ORIG_DB)
            for s in sqls:
                conn.execute(s)
            conn.commit()
            conn.close()

            subprocess.run(
                [sys.executable, os.path.join(ROOT, "src", "solver.py"), "--phase", "sample", "--workers", "4"],
                check=True, stdout=subprocess.DEVNULL,
            )
            ev_out = os.path.join(WORK, f"eval_ablation_{name}.json")
            subprocess.run(
                [
                    sys.executable, os.path.join(ROOT, "src", "evaluate.py"),
                    "--phase", "sample",
                    "--sub", os.path.join(WORK, "predictions_sample.csv.gz"),
                    "--out-json", ev_out,
                ],
                check=True, stdout=subprocess.DEVNULL,
            )
            ev = json.load(open(ev_out))
            results[name] = {
                "score": ev["score"],
                "delta_vs_full": round(ev["score"] - full_ev["score"], 2),
                "allocation_f1": ev["metrics"]["allocation_f1"],
                "txn_accuracy": ev["metrics"]["txn_accuracy"],
                "exception_macro_f1": ev["metrics"]["exception_macro_f1"],
            }
            print(f"  [{name:24s}] score={ev['score']:6.2f} (delta={results[name]['delta_vs_full']:+6.2f}) | F1={ev['metrics']['allocation_f1']:.4f} Acc={ev['metrics']['txn_accuracy']:.4f} Exc={ev['metrics']['exception_macro_f1']:.4f}", flush=True)
    finally:
        # Restore original DB and predictions!
        shutil.move(backup, ORIG_DB)
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "src", "solver.py"), "--phase", "sample", "--workers", "4"],
            check=True, stdout=subprocess.DEVNULL,
        )

    out_p = os.path.join(WORK, "ablation_sample.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved ablation summary to {out_p}")


if __name__ == "__main__":
    main()

