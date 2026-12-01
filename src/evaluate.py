"""Stage 7: Independent evaluator using the official starter/bankrec_score.py scorer.

ONLY this script is allowed to read golden_allocations.csv.gz.
Computes official Score = 100 * (0.5 * Alloc F1 + 0.3 * Txn Acc + 0.2 * Exc Macro-F1),
per-exception F1 breakdown, per-segment accuracy, and (for TRAIN) unmodified 6-month window scores.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import tempfile
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER_DIR = os.path.join(ROOT, "bankrec-docs-and-masters", "starter")
sys.path.insert(0, STARTER_DIR)
import bankrec_score as S  # noqa: E402

EXC = [
    "PARTIAL", "OVERPAYMENT", "SHORT_DISCOUNT", "SHORT_BANK_CHARGES",
    "SHORT_WITHHOLDING", "SHORT_DISPUTE", "DUPLICATE_PAYMENT",
    "UNIDENTIFIED", "RETURNED", "FX_DIFFERENCE",
]


def load_categories() -> list:
    p = os.path.join(ROOT, "bankrec-docs-and-masters", "masters", "categories.csv")
    with open(p, encoding="utf-8") as f:
        return [r["category"] for r in csv.DictReader(f)]


def compute_exception_breakdown(golden: S.Golden, sub_path: str) -> dict:
    """Compute exact per-exception precision/recall/F1 matching bankrec_score.py lines 253-324."""
    exc_tp = {c: 0 for c in golden.exceptions}
    exc_fp = {c: 0 for c in golden.exceptions}
    gold_cnt = {c: 0 for c in golden.exceptions}
    for _t, (gitems, _gcat, gexc, _seg) in golden.txns.items():
        if gitems:
            for _ga, ge in gitems.values():
                if ge in gold_cnt:
                    gold_cnt[ge] += 1
        elif gexc in gold_cnt:
            gold_cnt[gexc] += 1

    op = gzip.open if sub_path.endswith(".gz") else open
    with op(sub_path, "rt", encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        hdr = [h.strip().lower() for h in next(rd)]
        ix_t, ix_i, ix_e = hdr.index("bank_txn_id"), hdr.index("item_id"), hdr.index("exception")
        for row in rd:
            if not row:
                continue
            t = row[ix_t].strip()
            item = row[ix_i].strip()
            exc = row[ix_e].strip().upper()
            if not exc or exc not in exc_tp:
                continue
            g = golden.txns.get(t)
            if g is None:
                continue
            if item:
                gi = g[0].get(item)
                ge = gi[1] if gi is not None else None
                if exc == ge:
                    exc_tp[exc] += 1
                else:
                    exc_fp[exc] += 1
            else:
                if not g[0] and exc == g[2]:
                    exc_tp[exc] += 1
                else:
                    exc_fp[exc] += 1

    out = {}
    for c in golden.exceptions:
        tp = exc_tp[c]
        fp = exc_fp[c]
        fn = gold_cnt[c] - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out[c] = {
            "gold": gold_cnt[c], "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        }
    return out


def score_full(phase: str, sub_path: str, out_json: str | None = None, by_half_year: bool = False):
    t0 = time.time()
    cats = load_categories()
    folder = os.path.join(ROOT, "bankrec-docs-and-masters", "sample") if phase == "sample" else os.path.join(ROOT, "train")
    txns_path = os.path.join(folder, "bank_transactions.csv.gz")
    gold_path = os.path.join(folder, "golden_allocations.csv.gz")

    # Build temporary phase_txns file (same pattern as official score_train.py) and collect txn dates
    txn_half = {}
    with tempfile.NamedTemporaryFile("wb", suffix=".csv.gz", delete=False) as tmp:
        tmp_path = tmp.name
    with gzip.open(txns_path, "rt", encoding="utf-8") as fh, gzip.open(tmp_path, "wt", encoding="utf-8") as out:
        out.write("bank_txn_id\n")
        for r in csv.DictReader(fh):
            tid = r["bank_txn_id"]
            out.write(tid + "\n")
            d = r["booking_date"]
            hy = f"{d[:4]}H{1 if int(d[5:7]) <= 6 else 2}"
            txn_half[tid] = hy

    g = S.load_golden(gold_path, tmp_path, EXC, cats)
    os.unlink(tmp_path)

    raw_bytes = open(sub_path, "rb").read()
    # Check if full 4-year TRAIN exceeds the 6-month server upload cap (60 MB / 3M rows)
    orig_max_u, orig_max_d, orig_max_r = S.MAX_UNCOMPRESSED, S.MAX_DECOMPRESS, S.MAX_ROWS
    cap_relaxed = False
    if phase == "train":
        S.MAX_UNCOMPRESSED = 1024 * 1024 * 1024
        S.MAX_DECOMPRESS = 1024 * 1024 * 1024
        S.MAX_ROWS = 20_000_000
        cap_relaxed = True

    res = S.score_submission(g, raw_bytes, sub_path)
    S.MAX_UNCOMPRESSED, S.MAX_DECOMPRESS, S.MAX_ROWS = orig_max_u, orig_max_d, orig_max_r

    exc_detail = compute_exception_breakdown(g, sub_path) if res["ok"] else {}

    half_scores = {}
    if by_half_year and phase == "train" and res["ok"]:
        # Score each 6-month window with 100% UNMODIFIED official bankrec_score limits!
        by_hy_rows = defaultdict(list)
        op = gzip.open if sub_path.endswith(".gz") else open
        with op(sub_path, "rt", encoding="utf-8-sig", newline="") as fh:
            rd = csv.reader(fh)
            hdr = next(rd)
            ix_t = [h.strip().lower() for h in hdr].index("bank_txn_id")
            for row in rd:
                if row:
                    hy = txn_half.get(row[ix_t].strip())
                    if hy:
                        by_hy_rows[hy].append(row)
        for hy in sorted(by_hy_rows):
            gh = S.Golden()
            gh.exceptions = g.exceptions
            gh.categories = g.categories
            for tid, rec in g.txns.items():
                if txn_half.get(tid) == hy:
                    gh.txns[tid] = rec
                    gh.weight[tid] = g.weight[tid]
                    gh.n_pairs += len(rec[0])
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(hdr)
            w.writerows(by_hy_rows[hy])
            hres = S.score_submission(gh, buf.getvalue().encode("utf-8"), f"{hy}.csv")
            half_scores[hy] = {
                "ok": hres["ok"],
                "score": hres["score"],
                "metrics": hres["metrics"],
                "errors": hres["errors"][:3],
            }

    summary = {
        "phase": phase,
        "submission": sub_path,
        "official_cap_relaxed_for_4yr_train": cap_relaxed,
        "ok": res["ok"],
        "errors": res["errors"][:10],
        "score": res["score"],
        "metrics": res["metrics"],
        "exception_breakdown": exc_detail,
        "segments": res["segments"],
        "half_year_unmodified_scores": half_scores,
        "eval_time_s": round(time.time() - t0, 2),
    }

    print(json.dumps({k: summary[k] for k in ("phase", "ok", "score", "metrics", "errors", "eval_time_s")}, indent=2))
    if exc_detail:
        print("\n=== EXCEPTION BREAKDOWN ===")
        for c, d in exc_detail.items():
            print(f"  {c:20s} gold={d['gold']:7d} tp={d['tp']:7d} fp={d['fp']:7d} P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}")
    if res["segments"]:
        print("\n=== SEGMENT ACCURACY (sorted by n) ===")
        for k, v in sorted(res["segments"].items(), key=lambda x: -x[1]["n"]):
            print(f"  {k:34s} n={v['n']:7d} acc={v['accuracy']:.4f}")
    if half_scores:
        print("\n=== 6-MONTH HALF-YEAR SCORES (100% unmodified official scorer) ===")
        for hy, hs in half_scores.items():
            m = hs["metrics"]
            print(f"  {hy}: ok={hs['ok']} score={hs['score']:6.2f} | F1={m.get('allocation_f1',0):.4f} Acc={m.get('txn_accuracy',0):.4f} ExcF1={m.get('exception_macro_f1',0):.4f} rows={m.get('rows',0):,}")

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved evaluation report to {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--half-years", action="store_true")
    a = ap.parse_args()
    score_full(a.phase, a.sub, a.out_json, a.half_years)


if __name__ == "__main__":
    main()

