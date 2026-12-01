"""Post-hoc Audit, Controlled Pairwise Diffs, Hypothesis Coverage, and Frozen Baseline Integrity Check.

Strictly evaluator-only: reads golden_allocations.csv.gz ONLY to measure post-hoc performance,
controlled pairwise diffs (e.g., E0 vs A'_same on identical H1 pools), and candidate/feasible-hypothesis
coverage on sample. Does NOT alter any solver code, frozen config, or frozen V4 outputs.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = "/Users/q/Desktop/hackthon-try"
JOINT = os.path.join(ROOT, "joint")
sys.path.insert(0, os.path.join(ROOT, "bankrec-docs-and-masters", "starter"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(JOINT, "src"))

import bankrec_score as BS  # noqa: E402
from evaluate import EXC, load_categories  # noqa: E402
from models import SolverConfig  # noqa: E402
import joint_engine as JE  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v4_manifest() -> Dict[str, Any]:
    mpath = os.path.join(JOINT, "results", "baseline_v4_manifest.json")
    with open(mpath) as f:
        manifest = json.load(f)
    checks = {}
    all_ok = True
    for rel, meta in manifest["files"].items():
        full = os.path.join(ROOT, rel)
        st = os.stat(full)
        size_ok = st.st_size == meta["size_bytes"]
        sha_ok = True
        cur_sha = None
        if "sha256" in meta:
            cur_sha = sha256_file(full)
            sha_ok = cur_sha == meta["sha256"]
        ok = size_ok and sha_ok
        if not ok:
            all_ok = False
        checks[rel] = {
            "ok": ok,
            "size_bytes": st.st_size,
            "size_ok": size_ok,
            "sha256_checked": "sha256" in meta,
            "sha256_ok": sha_ok,
            "mtime_ok": abs(st.st_mtime - meta["mtime"]) < 1e-3,
        }
    return {"all_ok": all_ok, "frozen_at": manifest["frozen_at"], "files": checks}


def verify_frozen_config_hashes() -> Dict[str, Any]:
    cfg_path = os.path.join(JOINT, "results", "frozen_config.json")
    cfg = SolverConfig.load(cfg_path)
    expected_sha = cfg.sha256()
    checked = {}
    all_ok = True
    for sub in ("sample", "dev_de_fr", "train"):
        d = os.path.join(JOINT, "results", sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith("_report.json"):
                with open(os.path.join(d, fn)) as f:
                    rep = json.load(f)
                got = rep.get("config_sha256")
                ok = got == expected_sha
                if not ok:
                    all_ok = False
                checked[f"{sub}/{fn}"] = {"ok": ok, "sha256": got}
    return {"all_ok": all_ok, "expected_sha256": expected_sha, "reports": checked}


def load_per_txn_correct(g: BS.Golden, sub_gz: str) -> Tuple[Dict[str, bool], Dict[str, str], Dict[str, str]]:
    sub_by_t: Dict[str, List[Tuple[str, float, str, str]]] = defaultdict(list)
    with gzip.open(sub_gz, "rt", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tid = r["bank_txn_id"].strip()
            amt = float(r["amount"]) if r["amount"].strip() else 0.0
            sub_by_t[tid].append((r["item_id"].strip(), amt, r["category"].strip(), r["exception"].strip().upper()))

    correct: Dict[str, bool] = {}
    seg_by_t: Dict[str, str] = {}
    gold_exc_by_t: Dict[str, str] = {}
    for tid, (gitems, gcat, gexc, gseg) in g.txns.items():
        seg_by_t[tid] = gseg
        if not gitems:
            gold_exc_by_t[tid] = gexc
        else:
            excs = sorted({ge for _, ge in gitems.values() if ge})
            gold_exc_by_t[tid] = excs[0] if excs else ""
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
                if abs(sa - ga) > tol or se != ge:
                    ok = False
                    break
            correct[tid] = ok
    return correct, seg_by_t, gold_exc_by_t


def compute_pairwise_diffs_train() -> Dict[str, Any]:
    t0 = time.time()
    gold_path = os.path.join(ROOT, "train", "golden_allocations.csv.gz")
    txns_path = os.path.join(ROOT, "train", "bank_transactions.csv.gz")
    cats = load_categories()
    g = BS.load_golden(gold_path, txns_path, EXC, cats)

    modes = {
        "V4_frozen": os.path.join(ROOT, "work", "predictions_train.csv.gz"),
        "greedy_online": os.path.join(JOINT, "results", "train", "greedy_online.csv.gz"),
        "greedy_same_hyp": os.path.join(JOINT, "results", "train", "greedy_same_hyp.csv.gz"),
        "joint_7d": os.path.join(JOINT, "results", "train", "joint_7d.csv.gz"),
        "joint_30d": os.path.join(JOINT, "results", "train", "joint_30d.csv.gz"),
        "joint_90d": os.path.join(JOINT, "results", "train", "joint_90d.csv.gz"),
        "joint_adaptive_single": os.path.join(JOINT, "results", "train", "joint_adaptive_single.csv.gz"),
        "joint_adaptive": os.path.join(JOINT, "results", "train", "joint_adaptive.csv.gz"),
    }

    corr_by_mode: Dict[str, Dict[str, bool]] = {}
    seg_by_t: Dict[str, str] = {}
    exc_by_t: Dict[str, str] = {}
    for m, path in modes.items():
        c, s, e = load_per_txn_correct(g, path)
        corr_by_mode[m] = c
        if not seg_by_t:
            seg_by_t, exc_by_t = s, e

    pairs = [
        ("joint_adaptive_single", "greedy_same_hyp"),   # E0 vs A'_same (exact identical H1 pool!)
        ("joint_adaptive", "joint_adaptive_single"),    # E vs E0 (marginal H_M effect)
        ("joint_adaptive", "greedy_same_hyp"),          # E vs A'_same
        ("joint_7d", "greedy_online"),                  # B vs A'_online
        ("joint_30d", "greedy_online"),                 # C vs A'_online
        ("joint_90d", "greedy_online"),                 # D vs A'_online
        ("joint_7d", "V4_frozen"),                      # B vs A
        ("joint_adaptive", "V4_frozen"),                # E vs A
        ("joint_7d", "joint_adaptive"),                 # B vs E
    ]
    out: Dict[str, Any] = {}
    for cand_m, base_m in pairs:
        cc = corr_by_mode[cand_m]
        cb = corr_by_mode[base_m]
        gained_seg = Counter()
        lost_seg = Counter()
        gained_exc = Counter()
        lost_exc = Counter()
        n_gain = 0
        n_loss = 0
        for tid, ok_c in cc.items():
            ok_b = cb[tid]
            if ok_c and not ok_b:
                n_gain += 1
                gained_seg[seg_by_t[tid]] += 1
                gained_exc[exc_by_t[tid] or "(none)"] += 1
            elif ok_b and not ok_c:
                n_loss += 1
                lost_seg[seg_by_t[tid]] += 1
                lost_exc[exc_by_t[tid] or "(none)"] += 1
        net_by_seg = {}
        for seg in set(gained_seg) | set(lost_seg):
            d = gained_seg[seg] - lost_seg[seg]
            if d != 0:
                net_by_seg[seg] = {"gained": gained_seg[seg], "lost": lost_seg[seg], "net": d}
        out[f"{cand_m}_vs_{base_m}"] = {
            "newly_corrected": n_gain,
            "regressed": n_loss,
            "net_delta": n_gain - n_loss,
            "top_gained_segments": gained_seg.most_common(10),
            "top_lost_segments": lost_seg.most_common(10),
            "net_by_segment_sorted": sorted(net_by_seg.items(), key=lambda kv: -kv[1]["net"]),
            "gained_by_gold_exc": dict(gained_exc),
            "lost_by_gold_exc": dict(lost_exc),
        }
    print(f"[audit] pairwise diffs on 1,489,931 TRAIN txns computed in {time.time()-t0:.1f}s")
    return out


def _hyp_matches_golden_for_txn(
    h: Any,
    t_idx: int,
    item_ids: List[str],
    grec: Tuple[Dict[str, Tuple[float, str]], str, str, str],
) -> bool:
    gitems, gcat, gexc, _gseg = grec
    t_allocs = [ae for tt, ae in h.allocs if tt == t_idx]
    if not gitems:
        return (len(t_allocs) == 0 and h.category == gcat and h.exc_cat == gexc)
    if len(t_allocs) != len(gitems):
        return False
    smap = {item_ids[ae.item_idx]: (ae.amount_cents / 100.0, ae.exception) for ae in t_allocs}
    if set(smap.keys()) != set(gitems.keys()):
        return False
    for iid, (ga, ge) in gitems.items():
        sa, se = smap[iid]
        tol = max(0.01, 0.005 * abs(ga))
        if abs(sa - ga) > tol or se != ge:
            return False
    return True


def audit_sample_hypothesis_coverage() -> Dict[str, Any]:
    """Post-hoc measurement of candidate-item coverage and exact feasible-hypothesis coverage on sample (8,499 txns)."""
    db_path = os.path.join(ROOT, "work", "bankrec_sample.sqlite")
    gold_path = os.path.join(ROOT, "bankrec-docs-and-masters", "sample", "golden_allocations.csv.gz")
    txns_path = os.path.join(ROOT, "bankrec-docs-and-masters", "sample", "bank_transactions.csv.gz")
    cfg = SolverConfig.load(os.path.join(JOINT, "results", "frozen_config.json"))
    cats = load_categories()
    g = BS.load_golden(gold_path, txns_path, EXC, cats)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    global_pre, _ = JE.V4.run_global_double_entry_pass(conn)
    present_ents = {r[0] for r in conn.execute("SELECT DISTINCT entity FROM bank_txns")}

    comp_meta = []
    all_txn_ids: List[str] = []
    for cname, ents in JE.V4.ENTITY_COMPONENTS:
        active = [e for e in ents if e in present_ents]
        if not active:
            continue
        ent_ph = ",".join(["?"] * len(active))
        c_item_ids = [
            r[0]
            for r in conn.execute(
                f"SELECT item_id FROM items WHERE entity IN ({ent_ph}) ORDER BY issue_date, item_id",
                active,
            )
        ]
        c_txn_ids = [
            r[0]
            for r in conn.execute(
                f"SELECT bank_txn_id FROM bank_txns WHERE entity IN ({ent_ph}) ORDER BY booking_date, bank_txn_id",
                active,
            )
        ]
        comp_meta.append((cname, active, c_item_ids, c_txn_ids))
        all_txn_ids.extend(c_txn_ids)
    conn.close()

    results = {}
    orig_solve_scope = JE.solve_scope_joint
    orig_solve_greedy = JE.solve_greedy_over_hypotheses

    for mode in ("greedy_online", "greedy_same_hyp", "joint_adaptive_single", "joint_adaptive", "joint_7d", "joint_30d"):
        h1_item_union: Dict[str, Set[str]] = defaultdict(set)
        hm_item_union: Dict[str, Set[str]] = defaultdict(set)
        h1_exact_hit: Dict[str, bool] = {}
        hm_exact_hit: Dict[str, bool] = {}
        sel_exact_hit: Dict[str, bool] = {}
        n_hyps_per_txn: Dict[str, int] = Counter()

        cur_item_ids: List[str] = []
        cur_txn_ids: List[str] = []

        def record_scope(hyps: List[Any], sel: List[Any]) -> None:
            for h in hyps:
                for t_idx in h.txns:
                    tid = cur_txn_ids[t_idx]
                    n_hyps_per_txn[tid] += 1
                    grec = g.txns[tid]
                    t_items = {cur_item_ids[ae.item_idx] for tt, ae in h.allocs if tt == t_idx}
                    if h.is_multi_txn:
                        hm_item_union[tid].update(t_items)
                    else:
                        h1_item_union[tid].update(t_items)
                    if _hyp_matches_golden_for_txn(h, t_idx, cur_item_ids, grec):
                        if h.is_multi_txn:
                            hm_exact_hit[tid] = True
                        else:
                            h1_exact_hit[tid] = True
            for h in sel:
                for t_idx in h.txns:
                    tid = cur_txn_ids[t_idx]
                    sel_exact_hit[tid] = _hyp_matches_golden_for_txn(h, t_idx, cur_item_ids, g.txns[tid])

        def wrapped_joint(*args, **kwargs):
            hyps = args[2]
            res = orig_solve_scope(*args, **kwargs)
            record_scope(hyps, res[0])
            return res

        def wrapped_greedy(*args, **kwargs):
            hyps = args[1]
            res = orig_solve_greedy(*args, **kwargs)
            record_scope(hyps, res[0])
            return res

        JE.solve_scope_joint = wrapped_joint
        JE.solve_greedy_over_hypotheses = wrapped_greedy
        try:
            for cname, active, c_item_ids, c_txn_ids in comp_meta:
                cur_item_ids = c_item_ids
                cur_txn_ids = c_txn_ids
                JE.solve_entity_component((db_path, cname, active, global_pre, mode, cfg.to_dict()))
        finally:
            JE.solve_scope_joint = orig_solve_scope
            JE.solve_greedy_over_hypotheses = orig_solve_greedy

        txn_ids = all_txn_ids

        n_all = len(txn_ids)
        item_bearing_tids = [tid for tid in txn_ids if g.txns[tid][0]]
        n_ib = len(item_bearing_tids)

        ib_cand_h1 = sum(1 for tid in item_bearing_tids if set(g.txns[tid][0].keys()).issubset(h1_item_union[tid]))
        ib_cand_all = sum(
            1 for tid in item_bearing_tids if set(g.txns[tid][0].keys()).issubset(h1_item_union[tid] | hm_item_union[tid])
        )
        all_exact_h1 = sum(1 for tid in txn_ids if h1_exact_hit.get(tid, False))
        all_exact_any = sum(1 for tid in txn_ids if h1_exact_hit.get(tid, False) or hm_exact_hit.get(tid, False))
        all_sel_ok = sum(1 for tid in txn_ids if sel_exact_hit.get(tid, False))

        ib_exact_h1 = sum(1 for tid in item_bearing_tids if h1_exact_hit.get(tid, False))
        ib_exact_any = sum(1 for tid in item_bearing_tids if h1_exact_hit.get(tid, False) or hm_exact_hit.get(tid, False))
        ib_sel_ok = sum(1 for tid in item_bearing_tids if sel_exact_hit.get(tid, False))

        # Per target segment coverage
        target_segs = [
            "ar_n_to_m",
            "ar_same_amount_fifo",
            "ar_1toN_credit_note",
            "ar_partial",
            "ar_overpayment",
            "ar_ref_noise",
            "ar_short_discount",
        ]
        seg_cov = {}
        for seg in target_segs:
            stids = [tid for tid in txn_ids if g.txns[tid][3] == seg]
            if not stids:
                continue
            seg_cov[seg] = {
                "n": len(stids),
                "cand_items_in_pool": sum(
                    1
                    for tid in stids
                    if set(g.txns[tid][0].keys()).issubset(h1_item_union[tid] | hm_item_union[tid])
                ),
                "exact_in_h1": sum(1 for tid in stids if h1_exact_hit.get(tid, False)),
                "exact_in_h1_or_hm": sum(
                    1 for tid in stids if h1_exact_hit.get(tid, False) or hm_exact_hit.get(tid, False)
                ),
                "selected_exact": sum(1 for tid in stids if sel_exact_hit.get(tid, False)),
            }

        results[mode] = {
            "total_txns": n_all,
            "item_bearing_txns": n_ib,
            "avg_hyps_per_txn": round(sum(n_hyps_per_txn.values()) / n_all, 3),
            "item_bearing_cand_item_cov_h1": round(ib_cand_h1 / n_ib, 5),
            "item_bearing_cand_item_cov_h1_hm": round(ib_cand_all / n_ib, 5),
            "all_exact_hyp_cov_h1": round(all_exact_h1 / n_all, 5),
            "all_exact_hyp_cov_h1_hm": round(all_exact_any / n_all, 5),
            "all_exact_hyp_cov_h1_count": all_exact_h1,
            "all_exact_hyp_cov_h1_hm_count": all_exact_any,
            "all_selected_exact_count": all_sel_ok,
            "selection_acc_given_oracle_in_pool": round(all_sel_ok / all_exact_any, 5) if all_exact_any else 0.0,
            "selection_gap_txns": all_exact_any - all_sel_ok,
            "generation_gap_txns": n_all - all_exact_any,
            "item_bearing_exact_hyp_cov_h1": round(ib_exact_h1 / n_ib, 5),
            "item_bearing_exact_hyp_cov_h1_hm": round(ib_exact_any / n_ib, 5),
            "item_bearing_selected_exact": ib_sel_ok,
            "item_bearing_sel_acc_given_oracle": round(ib_sel_ok / ib_exact_any, 5) if ib_exact_any else 0.0,
            "segments": seg_cov,
        }
    return results


def collect_split_summary(split: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    base_dir = os.path.join(JOINT, "results", split)

    # Load frozen V4 reference
    if split == "sample":
        v4_ev_path = os.path.join(base_dir, "A_v4_frozen_eval.json")
        v4_rep_path = None
    elif split == "dev_de_fr":
        v4_ev_path = os.path.join(base_dir, "A_v4_frozen_eval.json")
        v4_rep_path = None
    else:
        v4_ev_path = os.path.join(ROOT, "work", "eval_train_v4.json")
        v4_rep_path = os.path.join(ROOT, "work", "solver_report_train.json")

    if os.path.exists(v4_ev_path):
        with open(v4_ev_path) as f:
            ev = json.load(f)
        rep = None
        if v4_rep_path and os.path.exists(v4_rep_path):
            with open(v4_rep_path) as f:
                rep = json.load(f)
        audit = None
        if split == "train" and os.path.exists(os.path.join(ROOT, "work", "audit_report_train.json")):
            with open(os.path.join(ROOT, "work", "audit_report_train.json")) as f:
                audit = json.load(f)
        out["V4_frozen"] = {"eval": ev, "report": rep, "audit": audit}

    modes = [
        "greedy_online",
        "greedy_same_hyp",
        "joint_7d_single",
        "joint_7d",
        "joint_30d",
        "joint_90d",
        "joint_adaptive_single",
        "joint_adaptive",
    ]
    for m in modes:
        ev_p = os.path.join(base_dir, f"{m}_eval.json")
        rep_p = os.path.join(base_dir, f"{m}_report.json")
        rss_p = os.path.join(base_dir, f"{m}_rss.json")
        if not os.path.exists(ev_p):
            continue
        with open(ev_p) as f:
            ev = json.load(f)
        rep = json.load(open(rep_p)) if os.path.exists(rep_p) else None
        rss = json.load(open(rss_p)) if os.path.exists(rss_p) else None
        out[m] = {"eval": ev, "report": rep, "rss": rss}
    return out


def summarize_condition(name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    ev = entry["eval"]
    rep = entry.get("report") or {}
    rss = entry.get("rss") or {}
    m = ev["metrics"]
    opt = rep.get("opt_summary") or {}
    ep = rep.get("episode_stats") or {}
    ac = rep.get("accounting_consistency") or {}
    diff = ev.get("diff_vs_baseline") or {}
    aa = ev.get("accounting_audit") or {}
    if not aa and entry.get("audit"):
        aa = entry["audit"].get("accounting_consistency", {})

    hy = ev.get("half_years") or {}
    if not hy and ev.get("half_year_unmodified_scores"):
        hy = {k: {"score": v["score"], "metrics": v["metrics"]} for k, v in ev["half_year_unmodified_scores"].items()}

    target_segs = [
        "ar_n_to_m",
        "ar_same_amount_fifo",
        "ar_1toN_credit_note",
        "ar_partial",
        "ar_overpayment",
        "ar_ref_noise",
        "ar_short_discount",
        "ar_dd_returned",
        "ap_payment_multi",
        "ar_1toN_text",
        "ar_dispute_settlement",
        "ar_instalment",
        "ar_dd_represented_transfer",
    ]
    segs = {k: ev["segments"][k] for k in target_segs if k in ev.get("segments", {})}
    excs = ev.get("exception_breakdown", {})

    cons_pct = aa.get("same_ccy_clean_conserved_pct")
    if cons_pct is None:
        cons_pct = aa.get("accounting_consistency_pct", aa.get("consistent_pct", aa.get("consistency_pct")))

    return {
        "name": name,
        "ok": ev["ok"],
        "score": ev["score"],
        "allocation_f1": m["allocation_f1"],
        "precision": m["precision"],
        "recall": m["recall"],
        "txn_accuracy": m["txn_accuracy"],
        "exception_macro_f1": m["exception_macro_f1"],
        "amount_weighted_accuracy": m.get("amount_weighted_accuracy"),
        "rows": m["rows"],
        "txns_total": m["txns_total"],
        "consistency_pct": cons_pct,
        "accounting_audit": aa,
        "neg_open_violations": ac.get("negative_open_balance_violations"),
        "exceeds_total_violations": ac.get("exceeds_total_violations"),
        "diff_vs_v4": {
            "newly_corrected": diff.get("newly_corrected_txns", diff.get("newly_corrected", 0)),
            "regressed": diff.get("regressed_txns", diff.get("regressed", 0)),
            "net_delta": diff.get("net_txns_delta", diff.get("net_delta", 0)),
        }
        if diff
        else None,
        "runtime_s": rep.get("total_runtime_s") or rep.get("wall_time_s"),
        "peak_combined_rss_mb": rss.get("peak_combined_rss_mb"),
        "peak_single_proc_rss_mb": rss.get("peak_single_proc_rss_mb") or rep.get("peak_rss_mb_main"),
        "total_hyps_generated": rep.get("total_hyps_generated"),
        "avg_hyps_per_txn": rep.get("avg_hyps_per_txn"),
        "total_search_nodes": rep.get("total_search_nodes"),
        "episode_stats": ep,
        "opt_summary": opt,
        "segments": segs,
        "exceptions": excs,
        "half_years": {k: v["score"] for k, v in sorted(hy.items())} if hy else {},
    }


def main() -> None:
    print("=== 1. VERIFYING FROZEN V4 BASELINE INTEGRITY ===")
    v4_check = verify_v4_manifest()
    print(f"V4 manifest all_ok={v4_check['all_ok']} (frozen_at={v4_check['frozen_at']})")
    for rel, info in v4_check["files"].items():
        if not info["ok"]:
            print("  MISMATCH:", rel, info)

    print("\n=== 2. VERIFYING FROZEN CONFIG SHA-256 ACROSS ALL REPORTS ===")
    cfg_check = verify_frozen_config_hashes()
    print(f"Config all_ok={cfg_check['all_ok']} sha256={cfg_check['expected_sha256']} ({len(cfg_check['reports'])} reports)")

    print("\n=== 3. COLLECTING CONSOLIDATED METRICS (SAMPLE, DEV_DE_FR, TRAIN) ===")
    summary: Dict[str, Any] = {
        "v4_integrity": v4_check,
        "config_integrity": cfg_check,
        "splits": {},
    }
    for split in ("sample", "dev_de_fr", "train"):
        raw = collect_split_summary(split)
        summary["splits"][split] = {k: summarize_condition(k, v) for k, v in raw.items()}

    print("\n--- FULL 4-YEAR TRAIN SUMMARY TABLE ---")
    hdr = f"{'Condition':22s} | {'Score':6s} | {'AllocF1':7s} | {'Prec':6s} | {'Rec':6s} | {'TxnAcc':6s} | {'ExcF1':6s} | {'NetV4':7s} | {'Time(s)':7s} | {'RSS(MB)':7s} | {'Splits':6s}"
    print(hdr)
    print("-" * len(hdr))
    for k, s in summary["splits"]["train"].items():
        nv = s["diff_vs_v4"]["net_delta"] if s["diff_vs_v4"] else 0
        rt = s["runtime_s"] or 0.0
        rs = s["peak_combined_rss_mb"] or 0.0
        sp = (s["opt_summary"] or {}).get("n_heuristic_splits", 0)
        print(
            f"{k:22s} | {s['score']:6.2f} | {s['allocation_f1']:7.4f} | {s['precision']:6.4f} | {s['recall']:6.4f} | "
            f"{s['txn_accuracy']:6.4f} | {s['exception_macro_f1']:6.4f} | {nv:+7d} | {rt:7.1f} | {rs:7.1f} | {sp:6d}"
        )

    print("\n--- FULL TRAIN TARGET SEGMENTS ---")
    t_segs = ["ar_n_to_m", "ar_same_amount_fifo", "ar_1toN_credit_note", "ar_partial", "ar_overpayment", "ar_ref_noise", "ar_short_discount", "ar_dd_returned", "ap_payment_multi"]
    print(f"{'Condition':22s} | " + " | ".join(f"{sg[:10]:10s}" for sg in t_segs))
    for k, s in summary["splits"]["train"].items():
        vals = [f"{s['segments'].get(sg, {}).get('accuracy', 0.0)*100:9.2f}%" for sg in t_segs]
        print(f"{k:22s} | " + " | ".join(vals))

    print("\n--- FULL TRAIN EXCEPTION F1s + UNIDENTIFIED P/R ---")
    ex_keys = ["PARTIAL", "OVERPAYMENT", "SHORT_DISCOUNT", "SHORT_BANK_CHARGES", "SHORT_WITHHOLDING", "SHORT_DISPUTE", "DUPLICATE_PAYMENT", "UNIDENTIFIED", "RETURNED", "FX_DIFFERENCE"]
    print(f"{'Condition':22s} | " + " | ".join(f"{ek[:8]:8s}" for ek in ex_keys) + " | UNID_P  UNID_R")
    for k, s in summary["splits"]["train"].items():
        ex = s["exceptions"]
        vals = [f"{ex.get(ek, {}).get('f1', 0.0):8.4f}" for ek in ex_keys]
        up = ex.get("UNIDENTIFIED", {}).get("precision", 0.0)
        ur = ex.get("UNIDENTIFIED", {}).get("recall", 0.0)
        print(f"{k:22s} | " + " | ".join(vals) + f" | {up:6.4f}  {ur:6.4f}")

    print("\n--- FULL TRAIN OPTIMIZATION TELEMETRY ---")
    for k, s in summary["splits"]["train"].items():
        opt = s["opt_summary"]
        ep = s["episode_stats"]
        if not opt:
            continue
        print(
            f"{k:22s}: hyps={s['total_hyps_generated']:,} ({s['avg_hyps_per_txn']:.2f}/t) "
            f"nontriv={opt.get('nontrivial_components',0):,} ({opt.get('nontrivial_txns',0):,} txns, max={opt.get('max_component_txns',0)}) "
            f"methods={opt.get('method_counts')} statuses={opt.get('status_counts')} "
            f"gap={opt.get('total_optimality_gap',0)} to={opt.get('n_timeouts_or_fallbacks',0)} "
            f"splits={opt.get('n_heuristic_splits',0)} omit={opt.get('omitted_cross_edges',0)} "
            f"chg={opt.get('txns_changed_vs_greedy',0):,} opt_s={opt.get('total_opt_wall_s',0):.2f}s ep={ep}"
        )

    print("\n=== 4. CONTROLLED PAIRWISE TRANSACTION DIFFS ON FULL TRAIN ===")
    pw = compute_pairwise_diffs_train()
    summary["train_pairwise_diffs"] = pw
    for pair_name, d in pw.items():
        print(
            f"  {pair_name:44s}: +{d['newly_corrected']:,} / -{d['regressed']:,} (net {d['net_delta']:+,}) | "
            f"top_gain={d['top_gained_segments'][:4]} | top_loss={d['top_lost_segments'][:4]}"
        )

    print("\n=== 5. POST-HOC CANDIDATE & FEASIBLE-HYPOTHESIS COVERAGE AUDIT ON SAMPLE ===")
    cov = audit_sample_hypothesis_coverage()
    summary["sample_hypothesis_coverage"] = cov
    for m, c in cov.items():
        print(
            f"  {m:22s}: avg_hyps={c['avg_hyps_per_txn']:.2f} "
            f"ib_cand_cov(H1)={c['item_bearing_cand_item_cov_h1']*100:.2f}% "
            f"ib_cand_cov(H1+HM)={c['item_bearing_cand_item_cov_h1_hm']*100:.2f}% | "
            f"all_exact(H1)={c['all_exact_hyp_cov_h1']*100:.2f}% ({c['all_exact_hyp_cov_h1_count']}) "
            f"all_exact(H1+HM)={c['all_exact_hyp_cov_h1_hm']*100:.2f}% ({c['all_exact_hyp_cov_h1_hm_count']}) | "
            f"selected={c['all_selected_exact_count']} (sel|oracle={c['selection_acc_given_oracle_in_pool']*100:.2f}%, "
            f"sel_gap={c['selection_gap_txns']}, gen_gap={c['generation_gap_txns']})"
        )

    out_path = os.path.join(JOINT, "results", "summary_all_conditions.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[audit] Saved consolidated summary to {out_path}")


if __name__ == "__main__":
    main()
