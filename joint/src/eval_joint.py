"""Independent Evaluator, Transaction-Level Diff Engine (vs. Frozen V4), and Accounting Auditor.

This is the ONLY module in joint/ permitted to read golden_allocations.csv.gz.
Invokes the original organizer scorer (bankrec-docs-and-masters/starter/bankrec_score.py) verbatim
on sample, on entity-filtered dev slices, and on all 8 six-month windows of full TRAIN.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = "/Users/q/Desktop/hackthon-try"
sys.path.insert(0, os.path.join(ROOT_DIR, "bankrec-docs-and-masters", "starter"))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
import bankrec_score as BS  # noqa: E402
from evaluate import EXC, compute_exception_breakdown, load_categories  # noqa: E402


def _load_txn_dates_and_entities(db_path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dates = {}
    ents = {}
    for tid, dt, ent in conn.execute("SELECT bank_txn_id, booking_date, entity FROM bank_txns"):
        dates[tid] = dt
        ents[tid] = ent
    conn.close()
    return dates, ents


def _half_year_key(iso: str) -> str:
    yr = iso[:4]
    mo = int(iso[5:7])
    return f"{yr}H1" if mo <= 6 else f"{yr}H2"


def _subset_golden(g: BS.Golden, keep_tids: Set[str]) -> BS.Golden:
    gh = BS.Golden()
    gh.exceptions = g.exceptions
    gh.categories = g.categories
    for tid, rec in g.txns.items():
        if tid in keep_tids:
            gh.txns[tid] = rec
            gh.weight[tid] = g.weight[tid]
            gh.n_pairs += len(rec[0])
    return gh


def _filter_sub_bytes(sub_gz: str, keep_tids: Optional[Set[str]]) -> bytes:
    if keep_tids is None:
        with open(sub_gz, "rb") as f:
            return f.read()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    op = gzip.open if sub_gz.endswith(".gz") else open
    with op(sub_gz, "rt", encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        w.writerow(hdr)
        ix_t = [h.strip().lower() for h in hdr].index("bank_txn_id")
        for row in rd:
            if row and row[ix_t].strip() in keep_tids:
                w.writerow(row)
    return buf.getvalue().encode("utf-8")


def _score_bytes_official(g: BS.Golden, raw_bytes: bytes, label: str, relax_4yr_cap: bool = False) -> Dict[str, Any]:
    orig_u, orig_d, orig_r = BS.MAX_UNCOMPRESSED, BS.MAX_DECOMPRESS, BS.MAX_ROWS
    if relax_4yr_cap:
        BS.MAX_UNCOMPRESSED = 1024 * 1024 * 1024
        BS.MAX_DECOMPRESS = 1024 * 1024 * 1024
        BS.MAX_ROWS = 20_000_000
    try:
        res = BS.score_submission(g, raw_bytes, label)
    finally:
        BS.MAX_UNCOMPRESSED, BS.MAX_DECOMPRESS, BS.MAX_ROWS = orig_u, orig_d, orig_r
    return res


def _per_txn_correctness(g: BS.Golden, sub_gz: str, keep_tids: Optional[Set[str]] = None) -> Tuple[Dict[str, bool], Dict[str, str]]:
    """Compute exact per-bank-line correctness matching bankrec_score.py verbatim."""
    sub_by_t: Dict[str, List[Tuple[str, float, str, str]]] = defaultdict(list)
    op = gzip.open if sub_gz.endswith(".gz") else open
    with op(sub_gz, "rt", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tid = r["bank_txn_id"].strip()
            if keep_tids is not None and tid not in keep_tids:
                continue
            amt = float(r["amount"]) if r["amount"].strip() else 0.0
            sub_by_t[tid].append((r["item_id"].strip(), amt, r["category"].strip(), r["exception"].strip().upper()))

    correct: Dict[str, bool] = {}
    seg_by_t: Dict[str, str] = {}
    for tid, (gitems, gcat, gexc, gseg) in g.txns.items():
        if keep_tids is not None and tid not in keep_tids:
            continue
        seg_by_t[tid] = gseg
        srows = sub_by_t.get(tid, [])
        if not gitems:
            correct[tid] = (len(srows) == 1 and srows[0][0] == "" and srows[0][2] == gcat and srows[0][3] == gexc)
        else:
            if len(srows) != len(gitems):
                correct[tid] = False
                continue
            smap = {iid: (amt, exc) for iid, amt, _c, exc in srows}
            if set(smap.keys()) != set(gitems.keys()):
                correct[tid] = False
                continue
            ok = True
            for iid, (ga, ge) in gitems.items():
                sa, se = smap[iid]
                tol = max(0.01, 0.005 * abs(ga))
                if abs(sa - ga) > tol + 1e-9 or se != ge:
                    ok = False
                    break
            correct[tid] = ok
    return correct, seg_by_t


def run_accounting_audit(db_path: str, sub_gz: str, keep_tids: Optional[Set[str]] = None, entities: Optional[List[str]] = None) -> Dict[str, Any]:
    """Input-only accounting consistency audit (NEVER reads golden)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    txn_meta: Dict[str, Tuple[int, str]] = {}
    if entities:
        ph = ",".join("?" * len(entities))
        q_t = conn.execute(f"SELECT bank_txn_id, amount_cents, currency FROM bank_txns WHERE entity IN ({ph})", entities)
        q_i = conn.execute(f"SELECT item_id, item_type, total_cents, currency FROM items WHERE entity IN ({ph})", entities)
    else:
        q_t = conn.execute("SELECT bank_txn_id, amount_cents, currency FROM bank_txns")
        q_i = conn.execute("SELECT item_id, item_type, total_cents, currency FROM items")
    for tid, amt, ccy in q_t:
        if keep_tids is None or tid in keep_tids:
            txn_meta[tid] = (amt, ccy)

    item_meta: Dict[str, Tuple[str, int, str]] = {}
    for iid, itype, tot, ccy in q_i:
        item_meta[iid] = (itype, tot, ccy)
    conn.close()

    by_txn: Dict[str, List[Tuple[str, int, str, str]]] = defaultdict(list)
    item_net: Dict[str, int] = defaultdict(int)
    dup_rows = 0
    ret_rows = 0
    with gzip.open(sub_gz, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            tid = r["bank_txn_id"]
            if keep_tids is not None and tid not in keep_tids:
                continue
            iid = r["item_id"]
            amt_c = int(round(float(r["amount"]) * 100)) if r["amount"] else 0
            exc = r["exception"]
            by_txn[tid].append((iid, amt_c, r["category"], exc))
            if iid:
                if exc == "DUPLICATE_PAYMENT":
                    dup_rows += 1
                elif exc == "RETURNED":
                    ret_rows += 1
                    item_net[iid] -= amt_c
                else:
                    item_net[iid] += amt_c

    clean_txns = 0
    clean_conserved = 0
    for tid, rows in by_txn.items():
        if not rows or rows[0][0] == "":
            continue
        if any(r[3] != "" for r in rows):
            continue
        t_amt, t_ccy = txn_meta[tid]
        ccys = {item_meta[r[0]][2] for r in rows if r[0] in item_meta}
        if ccys != {t_ccy}:
            continue
        clean_txns += 1
        signed_sum = 0
        for iid, ac, _cat, _exc in rows:
            itype = item_meta[iid][0]
            if itype in ("ARC", "APC"):
                signed_sum -= ac
            else:
                signed_sum += ac
        if abs(abs(signed_sum) - abs(t_amt)) <= 5:
            clean_conserved += 1

    over_cleared = 0
    under_zero = 0
    fully_cleared = 0
    partially_cleared = 0
    for iid, net in item_net.items():
        tot = item_meta[iid][1]
        if net < -2:
            under_zero += 1
        elif net > tot + 2:
            over_cleared += 1
        elif abs(net - tot) <= 2:
            fully_cleared += 1
        elif net > 0:
            partially_cleared += 1

    return {
        "distinct_items_touched": len(item_net),
        "fully_cleared_items": fully_cleared,
        "partially_cleared_items": partially_cleared,
        "over_cleared_items_gt_total": over_cleared,
        "under_zero_items": under_zero,
        "same_ccy_clean_txns": clean_txns,
        "same_ccy_clean_exact_cash_conserved": clean_conserved,
        "same_ccy_clean_conserved_pct": round(100.0 * clean_conserved / max(1, clean_txns), 2),
        "duplicate_rows_emitted": dup_rows,
        "returned_rows_emitted": ret_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    ap.add_argument("--sub", required=True, help="Submission .csv.gz to evaluate")
    ap.add_argument("--baseline-sub", default="", help="Optional frozen baseline .csv.gz for exact per-txn diff")
    ap.add_argument("--entities", default="", help="Optional comma-separated entity filter (scores on identical subset)")
    ap.add_argument("--half-years", action="store_true", help="Also score all 8 six-month windows with 100% unmodified bankrec_score.py")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    t0 = time.time()
    db_path = os.path.join(ROOT_DIR, "work", f"bankrec_{a.phase}.sqlite")
    folder = os.path.join(ROOT_DIR, "bankrec-docs-and-masters", "sample") if a.phase == "sample" else os.path.join(ROOT_DIR, "train")
    txns_path = os.path.join(folder, "bank_transactions.csv.gz")
    gold_path = os.path.join(folder, "golden_allocations.csv.gz")

    cats = load_categories()
    txn_dates, txn_ents = _load_txn_dates_and_entities(db_path)

    keep_tids: Optional[Set[str]] = None
    if a.entities:
        ef = {e.strip() for e in a.entities.split(",") if e.strip()}
        keep_tids = {tid for tid, e in txn_ents.items() if e in ef}

    with tempfile.NamedTemporaryFile("wb", suffix=".csv.gz", delete=False) as tmp:
        tmp_tpath = tmp.name
    try:
        with gzip.open(txns_path, "rt", encoding="utf-8") as fh, gzip.open(tmp_tpath, "wt", encoding="utf-8") as out:
            out.write("bank_txn_id\n")
            for r in csv.DictReader(fh):
                out.write(r["bank_txn_id"] + "\n")
        g_full = BS.load_golden(gold_path, tmp_tpath, EXC, cats)
    finally:
        if os.path.exists(tmp_tpath):
            os.unlink(tmp_tpath)

    g_eval = _subset_golden(g_full, keep_tids) if keep_tids is not None else g_full
    raw_bytes = _filter_sub_bytes(a.sub, keep_tids)
    label = a.sub if keep_tids is None else "filtered.csv"
    relax = (a.phase == "train" and keep_tids is None)
    res = _score_bytes_official(g_eval, raw_bytes, label, relax_4yr_cap=relax)

    # Exception breakdown on g_eval
    if keep_tids is None:
        exc_detail = compute_exception_breakdown(g_eval, a.sub) if res["ok"] else {}
    else:
        with tempfile.NamedTemporaryFile("wb", suffix=".csv", delete=False) as tmp_s:
            tmp_s.write(raw_bytes)
            tmp_sp = tmp_s.name
        try:
            exc_detail = compute_exception_breakdown(g_eval, tmp_sp) if res["ok"] else {}
        finally:
            os.unlink(tmp_sp)

    ent_list = sorted(ef) if a.entities else None
    audit = run_accounting_audit(db_path, a.sub, keep_tids, entities=ent_list)

    diff_info: Dict[str, Any] = {}
    if a.baseline_sub and res["ok"]:
        c_base, seg_map = _per_txn_correctness(g_eval, a.baseline_sub, keep_tids)
        c_new, _ = _per_txn_correctness(g_eval, a.sub, keep_tids)
        gained_by_seg: Counter = Counter()
        lost_by_seg: Counter = Counter()
        n_gained = 0
        n_lost = 0
        for tid, b_ok in c_base.items():
            n_ok = c_new.get(tid, False)
            if not b_ok and n_ok:
                n_gained += 1
                gained_by_seg[seg_map[tid]] += 1
            elif b_ok and not n_ok:
                n_lost += 1
                lost_by_seg[seg_map[tid]] += 1
        diff_info = {
            "baseline_sub": a.baseline_sub,
            "newly_corrected_txns": n_gained,
            "regressed_txns": n_lost,
            "net_txns_delta": n_gained - n_lost,
            "top_gained_segments": gained_by_seg.most_common(15),
            "top_regressed_segments": lost_by_seg.most_common(15),
        }

    half_year_scores: Dict[str, Any] = {}
    if a.half_years and a.phase == "train" and res["ok"]:
        by_hy_rows: Dict[str, List[List[str]]] = defaultdict(list)
        op = gzip.open if a.sub.endswith(".gz") else open
        with op(a.sub, "rt", encoding="utf-8-sig", newline="") as fh:
            rd = csv.reader(fh)
            hdr = next(rd)
            ix_t = [h.strip().lower() for h in hdr].index("bank_txn_id")
            for row in rd:
                if row:
                    tid = row[ix_t].strip()
                    if keep_tids is None or tid in keep_tids:
                        hy = _half_year_key(txn_dates[tid])
                        by_hy_rows[hy].append(row)
        for hy in sorted(by_hy_rows.keys()):
            hy_tids = {tid for tid in g_eval.txns if _half_year_key(txn_dates[tid]) == hy}
            gh = _subset_golden(g_eval, hy_tids)
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(hdr)
            w.writerows(by_hy_rows[hy])
            hres = _score_bytes_official(gh, buf.getvalue().encode("utf-8"), f"{hy}.csv", relax_4yr_cap=False)
            half_year_scores[hy] = {
                "ok": hres["ok"],
                "score": hres["score"],
                "allocation_f1": hres["metrics"]["allocation_f1"],
                "precision": hres["metrics"]["precision"],
                "recall": hres["metrics"]["recall"],
                "txn_accuracy": hres["metrics"]["txn_accuracy"],
                "exception_macro_f1": hres["metrics"]["exception_macro_f1"],
                "rows": hres["metrics"]["rows"],
            }

    out_doc = {
        "phase": a.phase,
        "entities_filter": a.entities or "ALL",
        "submission": a.sub,
        "official_cap_relaxed_for_4yr_train": relax,
        "ok": res["ok"],
        "errors": res["errors"],
        "score": res["score"],
        "metrics": res["metrics"],
        "exception_breakdown": exc_detail,
        "segments": res.get("segments", {}),
        "accounting_audit": audit,
        "diff_vs_baseline": diff_info,
        "half_years": half_year_scores,
        "eval_time_s": round(time.time() - t0, 2),
    }
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)

    m = res["metrics"]
    print(
        f"[eval] {os.path.basename(a.sub):32s} | ok={res['ok']} score={res['score']:6.2f} "
        f"| F1={m['allocation_f1']:.4f} (P={m['precision']:.4f}, R={m['recall']:.4f}) "
        f"| Acc={m['txn_accuracy']:.4f} | ExcF1={m['exception_macro_f1']:.4f} "
        f"| Cons={audit['same_ccy_clean_conserved_pct']:.2f}%",
        flush=True,
    )
    if diff_info:
        print(
            f"  [diff vs V4] +{diff_info['newly_corrected_txns']:,} / -{diff_info['regressed_txns']:,} (net {diff_info['net_txns_delta']:+,}) "
            f"| gained={diff_info['top_gained_segments'][:4]} | lost={diff_info['top_regressed_segments'][:4]}",
            flush=True,
        )
    if half_year_scores:
        for hy, hd in half_year_scores.items():
            print(f"  [{hy}] ok={hd['ok']} score={hd['score']:.2f} F1={hd['allocation_f1']:.4f} Acc={hd['txn_accuracy']:.4f} ExcF1={hd['exception_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
