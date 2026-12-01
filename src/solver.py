"""Stage 4-6: Deterministic relational retrieval, subset search, and constrained allocation solver (v4).

Zero trained ML candidate-ranking models. Strictly isolated from ground-truth allocations
(opens only the indexed SQLite DB built from original inputs, in read-only URI mode).

v4 upgrades (100% deterministic, evidence-based from POLICIES.md & input profiling):
  1. Historical party-name indexing from items.party_name (resolves renamed M&A customers/suppliers).
  2. Active O(1) open-item index per party + LPT component scheduling (US01/ES_PT first).
  3. POLICIES §5.6 service-month inference (monthly fees invoiced at start of month+1) + broader month patterns.
  4. Direct-debit 'RECIBO <suffix>' resolution within mandate customer items.
  5. Complete payer extractors for BR01 (LIQUIDACAO BOLETO), UK01 (FP ...), MX01 (SPEI RECIBIDO), NL01 (/NAME/).
  6. Per-customer/group partitioned Tier-3 search (prevents cross-customer pool blowup).
  7. SEGUROS MULTIRRIESGO insurance rule & tightened overpayment/bank-charge guards.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import os
import re
import resource
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from utils import MONTH_MAP, digits_only, name_tokens, norm_alnum, norm_name, strip_accents

# ---------------------------------------------------------------------------
# Constants & Accounting Policy Parameters (strictly from POLICIES.md)
# ---------------------------------------------------------------------------

DISCOUNT_GRACE_DAYS = 3
FX_TOL_RATIO = 0.03               # 3% FX tolerance (POLICIES §3)
BANK_CHARGE_MAX_EUR_CENTS = 6000  # 60 EUR equivalent (POLICIES §3)
BANK_CHARGE_MAX_RATIO = 0.02      # 2% of item (POLICIES §3)
WITHHOLDING_ENTITIES = {"MX01", "BR01", "MA01"}
WITHHOLDING_COUNTRIES = {"MX", "BR", "MA"}
WITHHOLDING_RATES = (0.0125, 0.015, 0.10)  # POLICIES §3
MAX_SEARCH_NODES = 3000

DISPUTE_REASONS = {
    "COOP MKT", "PRICE DIFF", "LOGISTIC FEE", "DAMAGED GOODS",
    "SHORT DELIVERY", "PENAL. RETRASO",
}

FACTOR_KEYWORDS = ("CONFIRMING", "FACTOR", "CREDIFACIL", "NORTE PAGOS", "RIBAGORZA CONFIRMING")

# LPT ordering (largest components first to minimize parallel makespan!)
ENTITY_COMPONENTS = [
    ("US01", ["US01"]),
    ("ES_PT", ["ES00", "ES01", "ES02", "PT01"]),
    ("AU01", ["AU01"]),
    ("FR01", ["FR01"]),
    ("CN01", ["CN01"]),
    ("DE01", ["DE01"]),
    ("IT01", ["IT01"]),
    ("BR01", ["BR01"]),
    ("MX01", ["MX01"]),
    ("NL01", ["NL01"]),
    ("PL01", ["PL01"]),
    ("UK01", ["UK01"]),
    ("CH01", ["CH01"]),
    ("MA01", ["MA01"]),
]

# Precompiled regexes
_RE_ANUL = re.compile(r"ANULACION OPERACION INDEBIDA\s+N\s*(\d+)\s*(.*)", re.I)
_RE_TRASP_CTA = re.compile(r"TRASPASO\s+(A|DE)\s+CTA\s+(\d{4})", re.I)
_RE_CASH_CONC = re.compile(r"CASH CONCENTRATION\s+([A-Z]{2}\d{2})\s+(\d{4})", re.I)
_RE_PROFORMA = re.compile(r"\b(PF\d{2}-?\d{5,8})\b", re.I)
_RE_PR_E2E = re.compile(r"\b((?:PR|CF)\d{10,14}-\d{4})\b", re.I)
_RE_PR_RUN = re.compile(r"\b((?:PR|CF)\d{10,14})\b", re.I)
_RE_CONF_PROV = re.compile(r"REMESA\s+(CF\d{10,14})\s+(\d+)\s+PROVEEDORES", re.I)
_RE_MANDATE = re.compile(r"\b(VTM-[A-Z]{2}-\d{5,9})\b", re.I)
_RE_DD_BATCH = re.compile(r"(?:REMESA SEPA CORE|REM|EINZUG|REMISE|BATCH)\s+(\d{10,12})\b", re.I)
_RE_CHQ_DEP = re.compile(r"\b((?:LBX|RCH)\d{10,14})\b", re.I)
_RE_CHQ_RET = re.compile(r"(?:RETURNED ITEM CHK|CHEQUE IMPAYE)\s+(\d{5,10})", re.I)
_RE_MID = re.compile(r"(?:MID|COMERC|REMISE CB|ON)\s+(\d{9})\b", re.I)
_RE_CARD4 = re.compile(r"\*{4}(\d{4})")
_RE_IBAN = re.compile(r"\b([A-Z]{2}\d{2}[A-Z0-9]{12,30})\b")
_RE_RA_REF = re.compile(r"\b(PAY-\d{4}-\d{5,8}|REM/\d{4}/\d{3,6}|\d{10,14})\b", re.I)
_RE_DOC_TOK = re.compile(r"\b([A-Z]{1,4}\d{2}[-/]?\d{4,9}|\d{10}|[A-Z]{2,4}[-/]?\d{2}[-/]?\d{4,7}|[A-Z]\d{6,8}|20\d{2}[-/]\d{4,6})\b", re.I)
_RE_RMR_DOC = re.compile(r"RMR\*IV\*([A-Z0-9/\-]+)\*PI\*([0-9.]+)", re.I)
_RE_NUM_TOK = re.compile(r"\b(\d{4,10})\b")
_RE_PO_TOK = re.compile(r"\b(OC\d{5,8}|PED-\d{4,8}|(?:45|55)\d{8}|20\d{2}/\d{3,6})\b", re.I)
_RE_OCMT = re.compile(r"/OCMT/([A-Z]{3})([0-9]+[.,][0-9]{1,2})", re.I)
_RE_INSTAL_KN = re.compile(r"\b(?:PLAZO|RATE|ECHEANCE|INSTALMENT|INSTALLMENT|RATA|PARCELA)\s+(\d+)\s*/\s*(\d+)\b", re.I)
_RE_REEMBOLSO_DOC = re.compile(r"REEMBOLSO\s+(?:FRA\.?\s+|FACT\.?\s+|ABONO\s+)?([A-Z0-9][A-Z0-9/\-]{2,})", re.I)
_RE_ABONO_DOC = re.compile(r"ABONO\s+([A-Z0-9][A-Z0-9/\-]{3,})", re.I)
_RE_SPEI_CONCEPTO = re.compile(r"SPEI RECIBIDO.*?CONCEPTO\s+(.*)", re.I)

# Month detection: build exact regex over all MONTH_MAP keys (length >= 4 or common 3-letter with context)
_MONTH_WORDS = sorted([k for k in MONTH_MAP if len(k) >= 4 or k in ("MAY", "MAI", "MEI")], key=len, reverse=True)
_RE_MONTH_WITH_YEAR = re.compile(r"\b(" + "|".join(_MONTH_WORDS) + r")\s+(20\d{2}|\d{2})\b", re.I)
_RE_SVC_MONTH_CTX = re.compile(
    r"(?:SERVICIOS?|SERVICES?|MANT\.?|MANTENIMIENTO|MAINTENANCE|CUOTA|FEES?|MES(?:\s+DE)?|MONTH(?:\s+OF)?|ENTRET\.?|WARTUNG|MANUTENZIONE)\s+("
    + "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))
    + r")(?:\s+(20\d{2}|\d{2}))?\b",
    re.I,
)
_RE_MONTH_BEFORE_CTX = re.compile(
    r"\b(" + "|".join(_MONTH_WORDS) + r")(?:\s+(20\d{2}|\d{2}))?\s+(?:SERVICE|SERVICES|FEE|FEES|MAINTENANCE|SERVICIOS|CUOTA|MANTENIMIENTO)\b",
    re.I,
)

# Ultimate-debtor patterns (override paying factor/parent/agency!)
_RE_ULTIMATE_PATTERNS = [
    re.compile(r"ABWA\+([^|]+?)(?:\s+[A-Z]{4}\+|$)", re.I),
    re.compile(r"ORD\.\s+([A-Z0-9ÁÉÍÓÚÑÇÜ&.,' /\-]{3,45}?)(?:\s+FRA|\s+INV|\s+FACT|\s+VTO|\s*\||$)", re.I),
    re.compile(r"EXPTE\s+\d+\s+([A-Z0-9ÁÉÍÓÚÑÇÜ&.,' /\-]{3,45}?)(?:\s+\d{5,}|\s*\||$)", re.I),
]

_RE_PAYER_PATTERNS = [
    re.compile(r"/ORDP/([^/]+)/", re.I),
    re.compile(r"/NAME/([^/]+)/", re.I),
    re.compile(r"VIR SEPA RECU\s+/DE\s+(.+?)\s+/MOTIF", re.I),
    re.compile(r"VIR SEPA EMIS\s+/A\s+(.+?)\s+/MOTIF", re.I),
    re.compile(r"BONIFICO DA\s+(.+?)\s+CAUSALE", re.I),
    re.compile(r"BONIFICO A FAVORE DI\s+(.+?)\s+CAUSALE", re.I),
    re.compile(r"TRANSFERENCIA DE\s+([^|]+?)(?:\s*\|\s*CONCEPTO|\s*\||$)", re.I),
    re.compile(r"TRANSFERENCIA A\s+([^|]+?)(?:\s*\||$)", re.I),
    re.compile(r"TRANSFERENCIAS\s+([^|]+?)\s*\|", re.I),
    re.compile(r"(?:TRANSFER(?:ENCIA)?\s+(?:INMEDIATA|SEPA)|TRANSF\.\s+A\s+SU\s+FAVOR)\s*\|\s*\d+-([^|]+?)(?:\s*\||$)", re.I),
    re.compile(r"TRANSFER\.\s+EN DIV\.\s*\|\s*[A-Z0-9]+\s*-([^|]+?)(?:\s*\||$)", re.I),
    re.compile(r"TRF\.INTERNACIONAL\s*\|\s*([^|]+?)(?:\s*\||$)", re.I),
    re.compile(r"ADEUDO A SU CARGO\s*\|\s*([^|]+?)\s+N\s+\d+", re.I),
    re.compile(r"PRZELEW (?:PRZYCH|WYCH)\.\s+(.+?)\s+TYTUL:", re.I),
    re.compile(r"LIQUIDACAO BOLETO\s+\d+-\d+\s+(.+?)(?:\s+VIREMENT|\s+FATURA|\s+PAYMENT|\s+NF\d|\s+TRANSFER|\s+SERVICE|\s+PAGO|\s+ORDER|\s+SUPPLIES|\s*$)", re.I),
    re.compile(r"PIX (?:RECEBIDO|ENVIADO)\s+(.+?)(?:\s+FATURA|\s+FRAS|\s+REFUND|\s+REEMBOLSO|\s+NF\d|\s+FAC|\s+TRANSFER|\s+PAYMENT|\s+20\d{2}|$)", re.I),
    re.compile(r"TT (?:IN|OUT)\s+(.+?)(?:\s+\d{10,}|\s+INV|\s+FRA|\s+REEMBOLSO|\s+VTN|\s+FAC|\s+PAYMENT|\s+POOL\s*$|$)", re.I),
    re.compile(r"SPEI ENVIADO\s+(.+?)\s+CONCEPTO", re.I),
    re.compile(r"DIRECT DEBIT\s+(.+?)\s+\d{8,}", re.I),
    re.compile(r"PRLV SEPA\s+(.+?)\s+RUM\s+", re.I),
    re.compile(r"WIRE IN\s+/ORG/([^/]+)/", re.I),
    re.compile(r"ACH CREDIT\s+(.+?)\s+CCD\b", re.I),
    re.compile(r"ACH DEBIT\s+(.+?)\s+VENDOR PMT", re.I),
    re.compile(r"DIRECT CREDIT\s+(.+?)(?:\s+VENDOR PMT|\s+SUPPLIES|\s+EXPTE|\s+REEMBOLSO|\s+INV|\s+PAYMENT|$)", re.I),
    re.compile(r"FP\s+(.+?)(?:\s+(?:INV#?|INVOICE|PAYMENT|PAY-|REM/|REF\b|RETENTION|SERVICE|INSTALMENT|SUPPLIES|ORDER|TRANSFER|REMITTANCE|MAINT|PAGO|FACT|RESTO|A CUENTA|PLAZO)|\s*$)", re.I),
    re.compile(r"SEPA-UEBERWEISUNG AN\s+(.+?)$", re.I),
]


def _date_to_ord(iso: str) -> int:
    if not iso or len(iso) < 10:
        return 0
    return date(int(iso[:4]), int(iso[5:7]), int(iso[8:10])).toordinal()


def _next_bday(iso: str) -> str:
    if not iso or len(iso) < 10:
        return ""
    d = date(int(iso[:4]), int(iso[5:7]), int(iso[8:10]))
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def _next_month_ym(ym: str) -> str:
    """Given 'YYYY-MM', return the following month 'YYYY-MM' (for POLICIES §5.6 monthly fee invoicing)."""
    if not ym or len(ym) < 7:
        return ""
    y = int(ym[:4])
    m = int(ym[5:7]) + 1
    if m > 12:
        y += 1
        m = 1
    return f"{y:04d}-{m:02d}"


def _extract_service_month(u_space: str, bdate: str) -> str:
    """Extract YYYY-MM service month hint from bank narrative across all languages."""
    s = strip_accents(u_space)
    b_yr = int(bdate[:4])
    b_mo = int(bdate[5:7])
    for pat in (_RE_SVC_MONTH_CTX, _RE_MONTH_BEFORE_CTX, _RE_MONTH_WITH_YEAR):
        m = pat.search(s)
        if m:
            mo_key = m.group(1).upper()
            mo_n = MONTH_MAP.get(mo_key)
            if not mo_n:
                continue
            yr_s = m.group(2) if m.lastindex and m.lastindex >= 2 else None
            if yr_s:
                yr = int(yr_s)
                if yr < 100:
                    yr += 2000
                if not (2020 <= yr <= 2026):
                    continue
            else:
                yr = b_yr
                # If bank payment is early in year (e.g. Jan/Feb) citing Nov/Dec -> previous year
                if mo_n > b_mo + 1:
                    yr -= 1
            return f"{yr:04d}-{mo_n:02d}"
    return ""


def _extract_spei_payer(txt: str) -> str:
    """Strip concept prefix & invoice numbers after 'SPEI RECIBIDO ... CONCEPTO ' to isolate payer name."""
    m = _RE_SPEI_CONCEPTO.search(txt or "")
    if not m:
        return ""
    tail = m.group(1).strip()
    # Iteratively strip leading concept noise & doc/numeric tokens
    lead_pat = re.compile(
        r"^(?:PAGO\s+FRA\.?|PAGO\s+FACTURA|PAGO\s+PEDIDO|PAGO|FACTURA|FRAS?\.?|INV#?|INVOICE|ENVIO|TRANSFERENCIA|ANTICIPO|A\s+CUENTA|RESTO|LIQUIDACION|REGULARIZACION|SERVICIOS?\s+[A-Z]+(?:\s+\d{2,4})?|REF\.?\s*\S+|A01-\d+|AB\d+-\d+|[A-Z]{1,4}\d{2}[-/]?\d{4,9}|\d{4,10})\s+",
        re.I,
    )
    for _ in range(10):
        nt = lead_pat.sub("", tail).strip()
        if nt == tail:
            break
        tail = nt
    return tail


# ---------------------------------------------------------------------------
# FX Oracle
# ---------------------------------------------------------------------------

class FXOracle:
    def __init__(self, conn: sqlite3.Connection):
        self.dates: Dict[str, List[str]] = defaultdict(list)
        self.rates: Dict[str, List[float]] = defaultdict(list)
        for d, ccy, rate in conn.execute("SELECT date, currency, units_per_eur FROM fx_rates ORDER BY currency, date"):
            self.dates[ccy].append(d)
            self.rates[ccy].append(rate)

    def units_per_eur(self, dt: str, ccy: str) -> float:
        if ccy == "EUR":
            return 1.0
        ds = self.dates.get(ccy)
        if not ds:
            return 1.0
        idx = bisect.bisect_right(ds, dt) - 1
        if idx < 0:
            idx = 0
        return self.rates[ccy][idx]

    def convert(self, dt: str, amount_cents: int, src_ccy: str, dst_ccy: str) -> int:
        if src_ccy == dst_ccy:
            return amount_cents
        r_src = self.units_per_eur(dt, src_ccy)
        r_dst = self.units_per_eur(dt, dst_ccy)
        return int(round(amount_cents * (r_dst / r_src)))

    def to_eur_cents(self, dt: str, amount_cents: int, ccy: str) -> int:
        if ccy == "EUR":
            return amount_cents
        return int(round(amount_cents / self.units_per_eur(dt, ccy)))


# ---------------------------------------------------------------------------
# Global Pre-Pass 1: Double-Entry Bank-to-Bank Graph Pairing
# ---------------------------------------------------------------------------

def run_global_double_entry_pass(conn: sqlite3.Connection) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, int]]:
    t0 = time.time()
    acct_last4 = {}
    cp_headers = set()
    cp_participants = set()
    for aid, ent, iban, anum, purpose in conn.execute(
        "SELECT account_id, entity, iban, account_number, purpose FROM bank_accounts"
    ):
        num = iban or anum or ""
        acct_last4[aid] = num[-4:] if len(num) >= 4 else ""
        pl = (purpose or "").lower()
        if "cabecera" in pl:
            cp_headers.add(aid)
        if "participante cash pool" in pl:
            cp_participants.add(aid)

    txns_by_acct_amt: Dict[Tuple[str, int], List[Tuple[str, int, str, str, str]]] = defaultdict(list)
    anul_txns: List[Tuple[str, str, int, int, str, str]] = []
    cp_header_legs: Dict[Tuple[str, str, int], List[Tuple[str, str, str]]] = defaultdict(list)
    cp_part_legs: List[Tuple[str, str, str, str, int, str, str]] = []

    assigned: Dict[str, Tuple[str, str]] = {}
    stats = Counter()

    rows = conn.execute(
        "SELECT bank_txn_id, account_id, entity, bank, booking_date, amount_cents, currency, bank_code, text, text_stitched, ref1, ref2 "
        "FROM bank_txns ORDER BY booking_date, bank_txn_id"
    )
    for tid, aid, ent, bank, bdate, amt, ccy, bcode, txt, txt_s, r1, r2 in rows:
        u_st = (txt_s or txt or "").upper()
        u = ((txt or "").replace(" | ", " ") + " " + u_st).upper()
        bord = _date_to_ord(bdate)
        txns_by_acct_amt[(aid, amt)].append((tid, bord, u_st, r1 or "", r2 or ""))

        if "ANULACION OPERACION INDEBIDA" in u_st or bcode == "98":
            anul_txns.append((tid, aid, bord, amt, u_st, bdate))
            continue

        if bcode == "CAMT/ACCB/ZABA" or "CASH CONCENTRATION" in u or "CASH POOLING" in u or "ZBA SWEEP" in u or "TRASPASO ENTRE CUENTAS ES00" in u:
            assigned[tid] = ("CASH_POOL", "")
            stats["cash_pool_direct"] += 1
            if aid in cp_headers:
                m = _RE_CASH_CONC.search(u)
                cp_header_legs[(bdate, ccy, -amt)].append((tid, m.group(1) if m else "", m.group(2) if m else ""))
            continue
        if "TRASPASO PROPIO" in u and (aid in cp_participants or aid in cp_headers or bcode in ("99", "CAMT/ACCB/ZABA")):
            cp_part_legs.append((tid, aid, ent, bdate, amt, ccy, u))
            continue

        if bcode == "CAMT/ACCB/OTHR" or _RE_TRASP_CTA.search(u):
            assigned[tid] = ("INTERNAL_TRANSFER", "")
            stats["internal_transfer_direct"] += 1
            continue

        if bcode in ("PMNT/ICDT/BOOK", "PMNT/RCDT/BOOK") or any(
            k in u for k in ("FINANCIACION IC", "TRANSF. IC", "PRESTAMO IC", "INTERCOMPANY")
        ):
            assigned[tid] = ("INTERCOMPANY", "")
            stats["intercompany_direct"] += 1
            continue

        if bcode in ("NFEX", "FORX/SPOT/OTHR") or "FX DEAL" in u or "COMPRA DIVISA" in u or "VENTA DIVISA" in u:
            assigned[tid] = ("FX_DEAL", "")
            stats["fx_deal_direct"] += 1
            continue

    for tid, aid, ent, bdate, amt, ccy, u in cp_part_legs:
        cands = cp_header_legs.get((bdate, ccy, amt))
        matched = False
        if cands:
            last4 = acct_last4.get(aid, "")
            for i, (htid, hent, h4) in enumerate(cands):
                if (not hent or hent == ent) and (not h4 or h4 == last4):
                    cands.pop(i)
                    matched = True
                    break
        if matched or aid in cp_participants:
            assigned[tid] = ("CASH_POOL", "")
            stats["cash_pool_paired" if matched else "cash_pool_participant"] += 1
        else:
            assigned[tid] = ("INTERNAL_TRANSFER", "")
            stats["traspaso_propio_internal"] += 1

    used_orig: Set[str] = set()
    for tid, aid, bord, amt, u, bdate in anul_txns:
        assigned[tid] = ("BANK_REVERSAL", "")
        stats["bank_reversal_cancel"] += 1
        m = _RE_ANUL.search(u)
        ref_num = m.group(1) if m else ""
        desc_tail = (m.group(2).strip() if m else "").strip()
        cands = txns_by_acct_amt.get((aid, -amt), [])
        best_orig = None
        best_score = -1
        for otid, obord, ou, or1, or2 in cands:
            if otid == tid or otid in used_orig or otid in assigned:
                continue
            dt = bord - obord
            if dt < 0 or dt > 15:
                continue
            sc = 0
            if ref_num and (ref_num in ou or ref_num in or1 or ref_num in or2):
                sc += 100
            if desc_tail and desc_tail[:12] in ou:
                sc += 40
            sc -= dt
            if sc > best_score:
                best_score = sc
                best_orig = otid
        if best_orig is not None:
            used_orig.add(best_orig)
            assigned[best_orig] = ("BANK_REVERSAL", "")
            stats["bank_reversal_orig_paired"] += 1
        else:
            stats["bank_reversal_orig_unpaired"] += 1

    stats["global_pass_ms"] = int((time.time() - t0) * 1000)
    return assigned, dict(stats)


# ---------------------------------------------------------------------------
# Deterministic Party Name Index (v4: supports historical invoice aliases!)
# ---------------------------------------------------------------------------

class PartyIndex:
    def __init__(self):
        self.by_exact: Dict[str, List[str]] = defaultdict(list)
        self.by_prefix10: Dict[str, List[str]] = defaultdict(list)
        self.by_token: Dict[str, List[str]] = defaultdict(list)
        self.party_tokens: Dict[str, Set[str]] = defaultdict(set)
        self.party_names: Dict[str, List[str]] = defaultdict(list)
        self.token_idf: Dict[str, float] = {}
        self.group_members: Dict[str, List[str]] = defaultdict(list)
        self.party_group: Dict[str, str] = {}
        self.party_entity: Dict[str, str] = {}
        self.party_country: Dict[str, str] = {}
        self.by_iban: Dict[str, List[str]] = defaultdict(list)
        self.by_mandate: Dict[str, str] = {}

    def add_alias(self, pid: str, name: str):
        """Index an additional name (e.g., trade_name or historical invoice party_name for M&A renames!)."""
        if not name or pid not in self.party_entity:
            return
        nn = norm_name(name)
        if not nn or nn in self.party_names[pid]:
            return
        self.party_names[pid].append(nn)
        if pid not in self.by_exact[nn]:
            self.by_exact[nn].append(pid)
        al = norm_alnum(name)
        if len(al) >= 10 and pid not in self.by_prefix10[al[:10]]:
            self.by_prefix10[al[:10]].append(pid)
        ptoks = self.party_tokens[pid]
        for t in name_tokens(name):
            if t not in ptoks:
                ptoks.add(t)
                self.by_token[t].append(pid)

    def add_party(self, pid: str, ent: str, name: str, trade_name: str = "", group_id: str = "", mandate: str = "", country: str = ""):
        self.party_entity[pid] = ent
        self.party_country[pid] = country or ""
        if group_id:
            self.party_group[pid] = group_id
            self.group_members[group_id].append(pid)
        if mandate:
            self.by_mandate[mandate] = pid
        self.add_alias(pid, name)
        if trade_name:
            self.add_alias(pid, trade_name)

    def add_iban(self, iban: str, pid: str):
        if iban and pid in self.party_entity:
            if pid not in self.by_iban[iban]:
                self.by_iban[iban].append(pid)

    def finalize(self):
        n = max(1, len(self.party_tokens))
        for t, plist in self.by_token.items():
            self.token_idf[t] = math.log((n + 1.0) / (len(plist) + 1.0)) + 1.0

    def expand_group(self, pids: List[str]) -> List[str]:
        out = []
        seen = set()
        for p in pids:
            if p not in seen:
                seen.add(p)
                out.append(p)
            g = self.party_group.get(p)
            if g:
                for m in self.group_members[g]:
                    if m not in seen:
                        seen.add(m)
                        out.append(m)
        return out

    def partition_groups(self, pids: List[str]) -> List[List[str]]:
        """Group candidate party_ids into distinct corporate groups (or singleton parties)."""
        groups: List[List[str]] = []
        seen: Set[str] = set()
        for p in pids:
            if p in seen:
                continue
            g = self.party_group.get(p)
            if g:
                members = [m for m in self.group_members[g] if m not in seen]
                seen.update(members)
                groups.append(members)
            else:
                seen.add(p)
                groups.append([p])
        return groups

    def match_name(self, raw_name: str, top_k: int = 8) -> Tuple[List[str], float]:
        if not raw_name:
            return [], 0.0
        nn = norm_name(raw_name)
        if len(nn) < 3:
            return [], 0.0

        hits: List[str] = []
        seen: Set[str] = set()
        best_conf = 0.0

        ex = self.by_exact.get(nn)
        if ex:
            for p in ex:
                if p not in seen:
                    seen.add(p)
                    hits.append(p)
            best_conf = 1.0

        al = norm_alnum(raw_name)
        if len(al) >= 10:
            pref = self.by_prefix10.get(al[:10])
            if pref:
                cmp_len = min(len(al), 22)
                for p in pref:
                    if p in seen:
                        continue
                    for pnm in self.party_names[p]:
                        pal = norm_alnum(pnm)
                        cl = min(cmp_len, len(pal))
                        if cl >= 10 and (pal.startswith(al[:cl]) or al.startswith(pal[:cl])):
                            seen.add(p)
                            hits.append(p)
                            best_conf = max(best_conf, 0.95)
                            break

        if hits:
            return hits[:top_k], best_conf

        qtoks = name_tokens(raw_name)
        if not qtoks:
            return [], 0.0
        scores: Dict[str, float] = defaultdict(float)
        q_weights = [(t, self.token_idf.get(t, 2.0)) for t in qtoks]
        q_tot = sum(w for _, w in q_weights) or 1.0

        for t, w in q_weights:
            plist = self.by_token.get(t)
            if plist and len(plist) <= 4500:
                for p in plist:
                    scores[p] += w

        if not scores:
            return [], 0.0

        ranked = []
        last_t = qtoks[-1]
        for p, ov in scores.items():
            ptoks = self.party_tokens[p]
            p_tot = sum(self.token_idf.get(t, 2.0) for t in ptoks) or 1.0
            if len(last_t) >= 3 and last_t not in ptoks:
                if any(pt.startswith(last_t) for pt in ptoks):
                    ov += 0.85 * self.token_idf.get(last_t, 3.0)
            q_cov = min(1.0, ov / q_tot)
            p_cov = min(1.0, ov / p_tot)
            sim = 0.68 * q_cov + 0.32 * p_cov
            if sim >= 0.48:
                ranked.append((sim, p))
        if not ranked:
            return [], 0.0
        ranked.sort(reverse=True)
        best = ranked[0][0]
        top = [p for sc, p in ranked[:top_k] if sc >= best - 0.12]
        return top, best


# ---------------------------------------------------------------------------
# Compact Item Representation
# ---------------------------------------------------------------------------

class ItemRec:
    __slots__ = (
        "idx", "item_id", "item_type", "side", "entity", "party_id", "party_country",
        "doc_num", "doc_num_norm", "doc_num_digits",
        "issue_date", "issue_ord", "due_date", "currency",
        "total_cents", "open_cents", "payment_terms",
        "disc_pct", "disc_days", "po_num_norm", "payment_method",
        "related_doc_norm", "reason",
        "cancelled", "replaced_by", "service_month",
        "schedule", "retention_due", "retention_amt",
        "advance_net_due", "cn_disposition", "factor_name",
        "settled_by_e2e",
    )

    def __init__(self, idx, row, disc_pct, disc_days, party_country):
        self.idx = idx
        self.item_id = row[0]
        self.item_type = row[1]
        self.side = row[2]
        self.entity = row[3]
        self.party_id = row[4]
        self.party_country = party_country
        self.doc_num = row[6]
        self.doc_num_norm = row[7]
        self.doc_num_digits = row[8]
        self.issue_date = row[9]
        self.issue_ord = _date_to_ord(row[9])
        self.due_date = row[10]
        self.currency = row[11]
        self.total_cents = row[14]
        self.open_cents = row[14]
        self.payment_terms = row[15]
        self.disc_pct = disc_pct
        self.disc_days = disc_days
        self.po_num_norm = row[17]
        self.payment_method = row[18]
        self.related_doc_norm = row[20]
        self.reason = row[21]
        self.cancelled = False
        self.replaced_by: Optional[int] = None
        self.service_month = ""
        self.schedule: Optional[List[int]] = None
        self.retention_due: Optional[int] = None
        self.retention_amt: Optional[int] = None
        self.advance_net_due: Optional[int] = None
        self.cn_disposition = ""
        self.factor_name = ""
        self.settled_by_e2e: str = ""


# ---------------------------------------------------------------------------
# Accounting Policy Helpers
# ---------------------------------------------------------------------------

def discount_cash_cents(it: ItemRec) -> Optional[int]:
    if it.disc_pct <= 0.0 or it.disc_days <= 0:
        return None
    disc = int(round(it.total_cents * (it.disc_pct / 100.0)))
    return it.total_cents - disc


def check_discount(it: ItemRec, cash_cents: int, book_ord: int) -> Optional[Tuple[int, str]]:
    dc = discount_cash_cents(it)
    if dc is None:
        return None
    if abs(cash_cents - dc) <= 2:
        if book_ord <= it.issue_ord + it.disc_days + DISCOUNT_GRACE_DAYS:
            return (it.open_cents, "SHORT_DISCOUNT")
        else:
            return (cash_cents, "PARTIAL")
    return None


def check_withholding(it: ItemRec, cash_cents: int) -> Optional[Tuple[int, str]]:
    if it.item_type != "ARI":
        return None
    if it.entity not in WITHHOLDING_ENTITIES and it.party_country not in WITHHOLDING_COUNTRIES:
        return None
    for rate in WITHHOLDING_RATES:
        wh = int(round(it.total_cents * rate))
        if abs(cash_cents - (it.total_cents - wh)) <= 2:
            return (it.open_cents, "SHORT_WITHHOLDING")
    return None


def check_bank_charges(
    it_open_sum: int,
    cash_cents: int,
    ccy: str,
    bdate: str,
    fx: FXOracle,
    xml_chrgs_cents: Optional[int],
    is_cross_border: bool,
    has_explicit_sha: bool = False,
) -> bool:
    shortfall = it_open_sum - cash_cents
    if shortfall <= 0:
        return False
    if xml_chrgs_cents is not None and abs(shortfall - xml_chrgs_cents) <= 2:
        return True
    if not is_cross_border:
        return False
    sf_eur = fx.to_eur_cents(bdate, shortfall, ccy)
    # Without explicit XML <Chrgs> or SHA/BEN text, require shortfall >= 5 EUR (500 cents) to avoid tiny rounding/FX false positives
    min_eur = 50 if has_explicit_sha else 400
    return min_eur <= sf_eur <= BANK_CHARGE_MAX_EUR_CENTS and shortfall <= int(round(it_open_sum * BANK_CHARGE_MAX_RATIO)) + 2


def check_pdf_tranche(
    it: ItemRec,
    cash_cents: int,
    instal_kn: Optional[Tuple[int, int]] = None,
    is_ret_release: bool = False,
) -> Optional[Tuple[int, str]]:
    if it.open_cents <= 0:
        return None
    if it.advance_net_due is not None and abs(cash_cents - it.advance_net_due) <= 2:
        return (cash_cents, "PARTIAL")
    if it.retention_amt is not None and abs(cash_cents - it.retention_amt) <= 2:
        if is_ret_release or abs(it.open_cents - it.retention_amt) <= 2 or it.open_cents == it.total_cents:
            return (cash_cents, "")
    if it.retention_due is not None and abs(cash_cents - it.retention_due) <= 2:
        return (cash_cents, "PARTIAL")
    if it.schedule:
        if abs(cash_cents - it.open_cents) <= 2:
            return (it.open_cents, "")
        for idx_tr, tr in enumerate(it.schedule):
            if abs(cash_cents - tr) <= 2:
                if instal_kn is not None and instal_kn[0] == instal_kn[1]:
                    return (cash_cents, "")
                if idx_tr == len(it.schedule) - 1 and it.schedule[-1] != it.schedule[0] and instal_kn is None:
                    return (cash_cents, "")
                return (cash_cents, "PARTIAL")
    return None


def apply_fx_policy(item: ItemRec, txn_ccy: str, amt: int, exc: str) -> Tuple[int, str]:
    if item.currency == txn_ccy:
        return amt, exc
    if item.item_type in ("ARC", "APC"):
        return amt, ""
    if exc in ("PARTIAL", "SHORT_DISPUTE", "DUPLICATE_PAYMENT", "RETURNED", "OVERPAYMENT"):
        return amt, exc
    return item.open_cents if item.open_cents > 0 else item.total_cents, "FX_DIFFERENCE"


def one_edit_close(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or min(la, lb) < 6:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return True
        return False
    short, long = (a, b) if la < lb else (b, a)
    i = j = 0
    skips = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        else:
            skips += 1
            if skips > 1:
                return False
            j += 1
    return True


# ---------------------------------------------------------------------------
# Combinatorial Subset-Sum Search (MITM + Sliding FIFO + B&B)
# ---------------------------------------------------------------------------

def _mitm_signed(items_vals: List[Tuple[int, ItemRec]], target: int, tol: int = 1) -> Tuple[Optional[List[ItemRec]], int]:
    n = len(items_vals)
    if n == 0:
        return None, 0
    mid = n // 2
    left = items_vals[:mid]
    right = items_vals[mid:]

    left_map: Dict[int, Tuple[int, int]] = {0: (0, 0)}
    nodes = 1
    for i, (v, _) in enumerate(left):
        bit = 1 << i
        new_entries = []
        for s, (cnt, mask) in left_map.items():
            ns = s + v
            nc = cnt + 1
            nm = mask | bit
            prev = left_map.get(ns)
            if prev is None or nc < prev[0]:
                new_entries.append((ns, nc, nm))
        for ns, nc, nm in new_entries:
            left_map[ns] = (nc, nm)
        nodes += len(new_entries)

    right_states: List[Tuple[int, int, int]] = [(0, 0, 0)]
    best: Optional[Tuple[int, int, int]] = None
    for i, (v, _) in enumerate(right):
        bit = 1 << i
        added = []
        for s, cnt, mask in right_states:
            added.append((s + v, cnt + 1, mask | bit))
        right_states.extend(added)
        nodes += len(added)

    for rs, rcnt, rmask in right_states:
        need = target - rs
        for d in (0, 1, -1) if tol >= 1 else (0,):
            lhit = left_map.get(need + d)
            if lhit is not None:
                lcnt, lmask = lhit
                tot_c = lcnt + rcnt
                if tot_c == 0:
                    continue
                if best is None or tot_c < best[0]:
                    best = (tot_c, lmask, rmask)
                    if tot_c <= 2 and d == 0:
                        break

    if best is None:
        return None, nodes
    _, lmask, rmask = best
    res = [left[i][1] for i in range(len(left)) if lmask & (1 << i)]
    res.extend(right[i][1] for i in range(len(right)) if rmask & (1 << i))
    return res, nodes


def search_subset_exact(
    cands: List[ItemRec],
    target: int,
    max_k: int = 8,
    tol: int = 1,
    node_budget: int = MAX_SEARCH_NODES,
) -> Tuple[Optional[List[ItemRec]], int]:
    nodes = 0
    if not cands or target <= 0:
        return None, 0

    signed_all: List[Tuple[int, ItemRec]] = []
    invs: List[Tuple[int, ItemRec]] = []
    cns: List[Tuple[int, ItemRec]] = []
    for it in cands:
        if it.item_type in ("ARC", "APC"):
            signed_all.append((-it.open_cents, it))
            cns.append((it.open_cents, it))
        else:
            signed_all.append((it.open_cents, it))
            invs.append((it.open_cents, it))

    # 1. Single invoice exact (FIFO)
    for v, it in invs:
        nodes += 1
        if abs(v - target) <= tol:
            return [it], nodes

    # 2. Invoice minus single credit note (O(n))
    cn_map: Dict[int, ItemRec] = {}
    if cns and invs:
        for cv, cit in cns:
            cn_map.setdefault(cv, cit)
        for iv, iit in invs:
            nodes += 1
            need_cn = iv - target
            if need_cn > 0:
                for d in (0, 1, -1):
                    cit = cn_map.get(need_cn + d)
                    if cit is not None:
                        return [iit, cit], nodes

    # 3. Pair of invoices exact (O(n), FIFO)
    seen_inv: Dict[int, ItemRec] = {}
    for iv, iit in invs:
        nodes += 1
        need = target - iv
        if need > 0:
            for d in (0, 1, -1):
                other = seen_inv.get(need + d)
                if other is not None:
                    return [other, iit], nodes
        if iv < target:
            seen_inv.setdefault(iv, iit)

    # 4. Contiguous sliding-window sum over chronologically ordered invoices
    if len(invs) >= 3:
        tot_cn = sum(cv for cv, _ in cns)
        for start in range(min(15, len(invs) - 1)):
            running = 0
            for end in range(start, min(len(invs), start + 80)):
                running += invs[end][0]
                nodes += 1
                if end > start and abs(running - target) <= tol:
                    return [it for _, it in invs[start: end + 1]], nodes
                if tot_cn > 0 and abs((running - tot_cn) - target) <= tol:
                    return [it for _, it in invs[start: end + 1]] + [it for _, it in cns], nodes
                if cns and running > target:
                    need_cn = running - target
                    for d in (0, 1, -1):
                        cit = cn_map.get(need_cn + d)
                        if cit is not None:
                            return [it for _, it in invs[start: end + 1]] + [cit], nodes
                if running > target + tot_cn + tol:
                    break

    # 5. Exact Meet-in-the-Middle when total open items <= 20
    if len(signed_all) <= 20:
        hit, mnodes = _mitm_signed(signed_all, target, tol)
        return hit, nodes + mnodes

    # 6. Pair of invoices minus 1 CN
    if cns and len(invs) >= 2:
        lim = min(len(invs), 50)
        for cv, cit in cns[:20]:
            t2 = target + cv
            s2: Dict[int, ItemRec] = {}
            for iv, iit in invs[:lim]:
                nodes += 1
                need = t2 - iv
                if need > 0 and need in s2:
                    return [s2[need], iit, cit], nodes
                if iv < t2:
                    s2.setdefault(iv, iit)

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
                                return [sub[i][1], sub[j][1], sub[k_idx][1]], nodes
            if nodes > node_budget:
                break

    # 8. MITM on pruned / oldest 18 signed items
    if len(signed_all) > 20:
        tot_cn = sum(cv for cv, _ in cns)
        pruned = [(v, it) for v, it in signed_all if v < 0 or v <= target + tot_cn]
        if 4 <= len(pruned) <= 20:
            hit, mnodes = _mitm_signed(pruned, target, tol)
            if hit is not None:
                return hit, nodes + mnodes
        elif len(pruned) > 20:
            old_slice = [(v, it) for v, it in pruned if v < 0][:4] + [(v, it) for v, it in pruned if v > 0][:14]
            hit, mnodes = _mitm_signed(old_slice, target, tol)
            nodes += mnodes
            if hit is not None:
                return hit, nodes

    # 9. Bounded Branch-and-Bound for k=4..max_k
    if len(feas_invs) >= 4 and max_k >= 4 and nodes < node_budget:
        sub = sorted(feas_invs[:40], key=lambda x: -x[0])
        n_s = len(sub)
        suffix_sum = [0] * (n_s + 1)
        for i in range(n_s - 1, -1, -1):
            suffix_sum[i] = suffix_sum[i + 1] + sub[i][0]

        found: Optional[List[ItemRec]] = None
        chosen: List[ItemRec] = []

        def dfs(pos: int, rem: int, k_left: int):
            nonlocal nodes, found
            if found is not None or nodes >= node_budget:
                return
            if abs(rem) <= tol and len(chosen) >= 4:
                found = list(chosen)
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
                if found is not None:
                    return
            dfs(pos + 1, rem, k_left)

        dfs(0, target, max_k)
        if found is not None:
            return found, nodes

    return None, nodes


def _subset_confirming_e2es(
    cands: List[Tuple[str, int, str]],
    target: int,
    want_n: Optional[int] = None,
) -> Optional[List[str]]:
    if not cands:
        return None
    if abs(sum(x[1] for x in cands) - target) <= 2:
        if want_n is None or len(cands) == want_n:
            return [x[0] for x in cands]
    if want_n == 1:
        for e2e, amt, _ in cands:
            if abs(amt - target) <= 2:
                return [e2e]
        return None
    if want_n == 2:
        seen: Dict[int, str] = {}
        for e2e, amt, _ in cands:
            need = target - amt
            if need in seen:
                return [seen[need], e2e]
            seen.setdefault(amt, e2e)
        return None
    sub = sorted([(amt, e2e) for e2e, amt, _ in cands if amt <= target + 2], reverse=True)[:45]
    n = len(sub)
    suf = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf[i] = suf[i + 1] + sub[i][0]
    found = None
    chosen: List[str] = []
    nodes = 0

    def dfs(pos: int, rem: int):
        nonlocal found, nodes
        if found is not None or nodes > 8000:
            return
        if abs(rem) <= 2 and (want_n is None or len(chosen) == want_n):
            found = list(chosen)
            return
        if pos >= n or rem < -2 or suf[pos] < rem - 2:
            return
        if want_n is not None and len(chosen) >= want_n:
            return
        nodes += 1
        amt, e2e = sub[pos]
        if amt <= rem + 2:
            chosen.append(e2e)
            dfs(pos + 1, rem - amt)
            chosen.pop()
            if found is not None:
                return
        dfs(pos + 1, rem)

    dfs(0, target)
    return found


# ---------------------------------------------------------------------------
# Per-Component Chronological Reconciliation Engine (v4)
# ---------------------------------------------------------------------------

def solve_component(args: Tuple[str, str, List[str], Dict[str, Tuple[str, str]]]) -> Dict[str, Any]:
    db_path, comp_name, entities, global_pre = args
    t_start = time.time()
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA cache_size = -100000;")

    fx = FXOracle(conn)
    pterms = {r[0]: (r[2], r[3]) for r in conn.execute("SELECT code, days, early_payment_discount_pct, discount_days FROM payment_terms")}

    ent_placeholders = ",".join("?" * len(entities))

    acct_ids = [
        r[0] for r in conn.execute(
            f"SELECT account_id FROM bank_accounts WHERE entity IN ({ent_placeholders})",
            entities,
        )
    ]

    # 1. Load parties (masters + historical invoice aliases!)
    cust_idx = PartyIndex()
    sup_idx = PartyIndex()
    for r in conn.execute(
        f"SELECT customer_id, entity, name, trade_name, group_id, sepa_mandate_id, iban, country FROM customers WHERE entity IN ({ent_placeholders})",
        entities,
    ):
        cust_idx.add_party(r[0], r[1], r[2], r[3] or "", r[4] or "", r[5] or "", r[7] or "")
        if r[6]:
            cust_idx.add_iban(r[6], r[0])

    for r in conn.execute(
        f"SELECT supplier_id, entity, name, iban, account_number, country FROM suppliers WHERE entity IN ({ent_placeholders})",
        entities,
    ):
        sup_idx.add_party(r[0], r[1], r[2], country=r[5] or "")
        if r[3]:
            sup_idx.add_iban(r[3], r[0])
        if r[4]:
            sup_idx.add_iban(r[4], r[0])

    for iban, pid, ent, side in conn.execute(
        f"SELECT iban, party_id, entity, side FROM party_ibans WHERE entity IN ({ent_placeholders})",
        entities,
    ):
        if side == "AR":
            cust_idx.add_iban(iban, pid)
        else:
            sup_idx.add_iban(iban, pid)

    # 2. Load items AND simultaneously register historical party_name aliases (catches M&A customer renames!)
    items: List[ItemRec] = []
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
        f"SELECT * FROM items WHERE entity IN ({ent_placeholders}) ORDER BY issue_date, item_id",
        entities,
    ):
        idx = len(items)
        dp, dd = pterms.get(row[15], (0.0, 0))
        side_r = row[2]
        pid_r = row[4]
        pname_r = row[5]
        p_ctry = cust_idx.party_country.get(pid_r, "") if side_r == "AR" else sup_idx.party_country.get(pid_r, "")
        it = ItemRec(idx, row, dp, dd, p_ctry)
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

    def mark_cancelled(idx: int):
        it = items[idx]
        it.cancelled = True
        it.open_cents = 0
        if it.side == "AR":
            open_by_party_ar[it.party_id].discard(idx)
        else:
            open_by_party_ap[it.party_id].discard(idx)

    # 3. Attach PDF facts
    proformas_by_party: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
    replaces_pairs: List[Tuple[str, int]] = []

    for row in conn.execute(
        f"SELECT document_type, doc_num_norm, entity, party_id, replaces_doc_norm, cancels_doc_norm, "
        f"service_month, instalments_json, retention_cents, retention_due_cents, advance_pf_doc, net_due_cents, "
        f"cn_disposition, factor_name, proforma_advance_cents, proforma_ccy "
        f"FROM pdf_facts WHERE entity IN ({ent_placeholders})",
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
            sc = 0
            if it.entity == ent:
                sc += 20
            if party_ids and it.party_id in party_ids:
                sc += 60
            if prefer_open and it.open_cents > 0:
                sc += 30
            if target_amt is not None:
                if abs(it.open_cents - target_amt) <= 2:
                    sc += 50
                elif abs(it.total_cents - target_amt) <= 2:
                    sc += 40
            cands.append((sc, -it.issue_ord, i))
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][2]

    # 4. Load Remittance Advices
    ra_by_ref: Dict[str, List[int]] = defaultdict(list)
    ra_by_amt: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    ra_hdrs: Dict[int, Tuple] = {}
    for r in conn.execute(
        f"SELECT ra_id, entity, payer_name, payer_norm, received_date, format, payment_ref_norm, "
        f"payment_date, currency, header_total_cents, sum_paid_cents, line_count "
        f"FROM ra_headers WHERE entity IN ({ent_placeholders})",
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
    used_ras: Set[int] = set()

    # 5. Load Batch / Channel tables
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
        tmp_card = defaultdict(list)
        for r in conn.execute(
            f"SELECT settlement_id, merchant_id, settlement_date, account_id, currency, order_norm, card, operation_date, gross_cents, net_cents "
            f"FROM card_settlements WHERE account_id IN ({acct_ph})",
            acct_ids,
        ):
            tmp_card[(r[3], r[0])].append(r)
            card_by_acct_mid_card[(r[3], r[1], r[6], r[8])].append((r[2], r[5]))
        for (aid, sid), crows in tmp_card.items():
            card_by_sid[(aid, sid)] = crows
            tot_net = sum(x[9] for x in crows)
            card_by_acct_net[(aid, tot_net)].append((sid, crows[0][1], crows[0][2]))

    chq_by_dep: Dict[str, List[Tuple]] = defaultdict(list)
    chq_by_acct_tot: Dict[Tuple[str, int], List[Tuple[str, str]]] = defaultdict(list)
    chq_by_num: Dict[Tuple[str, str], List[Tuple]] = defaultdict(list)
    if acct_ids:
        seen_chq = set()
        for r in conn.execute(
            f"SELECT deposit_id, deposit_date, account_id, currency, deposit_total_cents, cheque_number, drawer, amount_cents, stub_norm "
            f"FROM cheque_deposits WHERE account_id IN ({acct_ph})",
            acct_ids,
        ):
            chq_by_dep[r[0]].append(r)
            chq_by_num[(r[2], r[5])].append(r)
            if r[0] not in seen_chq:
                seen_chq.add(r[0])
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
            run_id, rtype, exdate, daid, e2e, benef, biban, ccy, tamt, dnorm, dtype, damt = r
            if rtype == "aggregated":
                pr_agg_by_run[run_id].append(r)
                agg_totals[(run_id, daid, exdate)] += damt
            elif rtype == "confirming":
                pr_conf_by_run_e2e[run_id][e2e].append(r)
            else:
                pr_by_e2e[e2e].append(r)
                if e2e not in seen_e2e:
                    seen_e2e.add(e2e)
                    pr_trf_by_acct_amt[(daid, tamt)].append((e2e, exdate, ccy, benef))
        for (run_id, daid, exdate), tot in agg_totals.items():
            pr_agg_by_acct_tot[(daid, tot)].append((run_id, exdate))

    conf_run_e2es: Dict[str, List[Tuple[str, int, str, List[Tuple]]]] = {}
    for run_id, e2e_map in pr_conf_by_run_e2e.items():
        lst = []
        for e2e, rows_e in e2e_map.items():
            tamt = rows_e[0][8]
            ent_hint = rows_e[0][3].split("-")[0]
            benef = rows_e[0][5]
            biban = rows_e[0][6]
            is_factor_ben = any(fk in benef.upper() for fk in FACTOR_KEYWORDS)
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
            mat_date = _next_bday(max_due) if max_due else ""
            lst.append((e2e, tamt, mat_date, rows_e))
        conf_run_e2es[run_id] = lst
    used_conf_e2es: Set[str] = set()

    # Live ledgers for exact RETURNED reversals
    live_dd_settled: Dict[Tuple[str, str, int], List[Tuple[int, int, int]]] = defaultdict(list)
    live_dd_by_mandate: Dict[Tuple[str, int], List[Tuple[int, int, int]]] = defaultdict(list)
    live_chq_settled: Dict[Tuple[str, str], List[Tuple[int, List[Tuple[int, int]]]]] = defaultdict(list)
    live_pr_settled: Dict[str, List[Tuple[int, int]]] = {}

    used_dd_batches: Set[str] = set()
    used_card_sids: Set[Tuple[str, str]] = set()
    used_chq_deps: Set[str] = set()
    used_pr_runs: Set[str] = set()
    used_pr_e2es: Set[str] = set()

    tier_counts = Counter()
    total_nodes_expanded = 0
    cand_pool_sizes: List[int] = []
    out_rows: List[Tuple[str, str, str, str, str]] = []

    def commit_allocations(tid: str, allocs: List[Tuple[int, int, str]], tier: str, e2e_tag: str = ""):
        tier_counts[tier] += 1
        merged: Dict[int, Tuple[int, str]] = {}
        for idx, amt, exc in allocs:
            if idx in merged:
                prev_amt, prev_exc = merged[idx]
                merged[idx] = (prev_amt + amt, exc or prev_exc)
            else:
                merged[idx] = (amt, exc)

        for idx, (amt, exc) in merged.items():
            it = items[idx]
            amt = max(0, int(amt))
            was_open = it.open_cents > 0
            if exc == "RETURNED":
                it.open_cents = min(it.total_cents, it.open_cents + amt)
                if it.open_cents > 0 and not it.cancelled:
                    (open_by_party_ar if it.side == "AR" else open_by_party_ap)[it.party_id].add(idx)
            elif exc == "DUPLICATE_PAYMENT":
                pass
            elif exc in ("PARTIAL", "SHORT_DISPUTE"):
                it.open_cents = max(0, it.open_cents - amt)
                if it.open_cents == 0 and was_open:
                    (open_by_party_ar if it.side == "AR" else open_by_party_ap)[it.party_id].discard(idx)
                    (closed_by_party_amt_ar if it.side == "AR" else closed_by_party_amt_ap)[(it.party_id, it.total_cents)].append(idx)
            else:
                it.open_cents = 0
                if was_open:
                    (open_by_party_ar if it.side == "AR" else open_by_party_ap)[it.party_id].discard(idx)
                    (closed_by_party_amt_ar if it.side == "AR" else closed_by_party_amt_ap)[(it.party_id, it.total_cents)].append(idx)
                if e2e_tag:
                    it.settled_by_e2e = e2e_tag
            out_rows.append((tid, it.item_id, f"{amt / 100.0:.2f}", "", exc))

    def emit_category(tid: str, cat: str, exc: str, tier: str):
        tier_counts[tier] += 1
        out_rows.append((tid, "", "", cat, exc))

    def get_open_items(side: str, pids: List[str], book_ord: int) -> List[ItemRec]:
        omap = open_by_party_ar if side == "AR" else open_by_party_ap
        out = []
        lim_ord = book_ord + 7
        for pid in pids:
            for idx in omap.get(pid, ()):
                it = items[idx]
                if it.issue_ord <= lim_ord and it.open_cents > 0:
                    out.append(it)
        return out

    def resolve_parties(
        side: str,
        ent: str,
        cp_name: str,
        cp_acct: str,
        txt: str,
        txt_sp: str,
        txt_s: str,
        rmt: str,
        ultmt: str,
    ) -> Tuple[List[str], float, str]:
        pidx = cust_idx if side == "AR" else sup_idx

        def filter_ent(pids: List[str]) -> List[str]:
            if ent != "ES00" or side == "AR":
                ep = [p for p in pids if pidx.party_entity.get(p) == ent]
                if ep:
                    return ep
            return pids

        if side == "AR":
            m = _RE_MANDATE.search(txt_sp + " " + rmt)
            if m:
                pid = pidx.by_mandate.get(m.group(1).upper())
                if pid:
                    return pidx.expand_group([pid]), 1.0, "mandate"

        if ultmt:
            pids, conf = pidx.match_name(ultmt)
            if pids and conf >= 0.68:
                return pidx.expand_group(filter_ent(pids)), conf, "ultmt_dbtr"

        for pat in _RE_ULTIMATE_PATTERNS:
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
        for im in _RE_IBAN.findall(txt_sp + " " + txt_s):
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

        # Handle N43-split company names before '| CONCEPTO:'
        m_n43_de = re.search(r"TRANSFERENCIA\s+(?:DE|A)\s+(.+?)\s*\|\s*CONCEPTO:", txt or "", re.I)
        if m_n43_de:
            stitched_nm = m_n43_de.group(1).replace(" | ", "").strip()
            pids, conf = pidx.match_name(stitched_nm)
            if pids and conf >= 0.56:
                return pidx.expand_group(filter_ent(pids)), conf, "text_payer_n43_de"

        # Handle MX01 SPEI RECIBIDO (trailing payer name after stripped CONCEPTO)
        if "SPEI RECIBIDO" in txt_sp.upper():
            spei_nm = _extract_spei_payer(txt_sp)
            if spei_nm:
                pids, conf = pidx.match_name(spei_nm)
                if pids and conf >= 0.56:
                    return pidx.expand_group(filter_ent(pids)), conf, "text_payer_spei"

        for pat in _RE_PAYER_PATTERNS:
            m = pat.search(txt) or pat.search(txt_sp)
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
        side: str,
        ent: str,
        u_space: str,
        u_stitch: str,
        party_ids: List[str],
        book_ord: int,
    ) -> List[int]:
        found_idxs: List[int] = []
        seen: Set[int] = set()
        pset = set(party_ids) if party_ids else None
        po_map = by_po_ar if side == "AR" else by_po_ap

        for m in _RE_RMR_DOC.finditer(u_space):
            dn = norm_alnum(m.group(1))
            idx = lookup_item_by_doc(dn, side, ent, pset, prefer_open=True)
            if idx is not None and idx not in seen and items[idx].issue_ord <= book_ord + 10:
                seen.add(idx)
                found_idxs.append(idx)

        seen_toks: Set[str] = set()
        for src in (u_space, u_stitch):
            for tok in _RE_DOC_TOK.findall(src):
                dn = norm_alnum(tok)
                if len(dn) < 5 or dn in seen_toks:
                    continue
                seen_toks.add(dn)
                idx = lookup_item_by_doc(dn, side, ent, pset, prefer_open=True)
                if idx is not None and idx not in seen and items[idx].issue_ord <= book_ord + 10:
                    seen.add(idx)
                    found_idxs.append(idx)

        for tok in _RE_PO_TOK.findall(u_space):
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
            # FAST: scan ONLY active open items of party_ids!
            p_open = get_open_items(side, party_ids, book_ord + 3)
            if p_open and len(p_open) <= 600:
                num_toks = list(dict.fromkeys(
                    [t for t in _RE_NUM_TOK.findall(u_space) if 5 <= len(t) <= 10]
                    + [t for t in _RE_NUM_TOK.findall(u_stitch) if 5 <= len(t) <= 10]
                ))
                al_toks = list(dict.fromkeys(
                    [norm_alnum(t) for t in re.split(r"[\s|,;:/\*\\]+", u_space) if 5 <= len(norm_alnum(t)) <= 16]
                    + [norm_alnum(t) for t in re.split(r"[\s|,;:/\*\\]+", u_stitch) if 5 <= len(norm_alnum(t)) <= 16]
                ))
                matched_toks: Set[str] = set()
                for nt in num_toks:
                    hits = [it for it in p_open if it.doc_num_digits.endswith(nt) or it.doc_num_norm.endswith(nt)]
                    if len(hits) == 1:
                        i = resolve_redirect(hits[0].idx)
                        matched_toks.add(nt)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)
                    elif not hits and len(nt) >= 5:
                        shits = [it for it in p_open if nt in it.doc_num_digits]
                        if len(shits) == 1:
                            i = resolve_redirect(shits[0].idx)
                            matched_toks.add(nt)
                            if i not in seen:
                                seen.add(i)
                                found_idxs.append(i)

                for at in al_toks:
                    if at.isalpha() or at.isdigit() or len(at) < 6 or at in matched_toks:
                        continue
                    phits = [it for it in p_open if it.doc_num_norm.startswith(at) and it.doc_num_norm != at]
                    if len(phits) == 1:
                        i = resolve_redirect(phits[0].idx)
                        matched_toks.add(at)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)

                for at in al_toks:
                    if len(at) < 6 or at.isalpha() or at in matched_toks or at in seen_toks:
                        continue
                    if sum(c.isdigit() for c in at) < 4:
                        continue
                    thits = [it for it in p_open if one_edit_close(at, it.doc_num_norm)]
                    if len(thits) == 1:
                        i = resolve_redirect(thits[0].idx)
                        if i not in seen:
                            seen.add(i)
                            found_idxs.append(i)
        return found_idxs

    def resolve_pr_rows(pr_rows: List[Tuple], ent: str, ccy: str, bord: int, is_transfer: bool, e2e_tag: str) -> List[Tuple[int, int, str]]:
        allocs = []
        for pr_r in pr_rows:
            _, _, _, _, _, benef, biban, pr_ccy, _, dnorm, dtype, damt = pr_r
            is_factor_ben = any(fk in benef.upper() for fk in FACTOR_KEYWORDS)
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
            a_val = abs(damt)
            exc = ""
            if is_transfer and it.open_cents == 0 and it.item_type == "API" and it.settled_by_e2e and it.settled_by_e2e != e2e_tag:
                exc = "DUPLICATE_PAYMENT"
            elif it.item_type == "API" and it.open_cents > 0 and a_val < it.open_cents - 2:
                dc = check_discount(it, a_val, bord)
                if dc:
                    a_val, exc = dc
                else:
                    exc = "PARTIAL"
            a_val, exc = apply_fx_policy(it, ccy, a_val, exc)
            allocs.append((idx, a_val, exc))
        return allocs

    def settle_with_ra(tid: str, bdate: str, bord: int, txn_amt: int, txn_ccy: str, orig_amt: Optional[int], orig_ccy: str, ra_id: int, ent: str) -> bool:
        _, ra_ent, payer_nm, payer_n, recv_d, fmt, pref, pdate, ra_ccy, hdr_tot, sum_paid, lcnt = ra_hdrs[ra_id]
        lines = ra_lines_map.get(ra_id, [])
        if not lines:
            return False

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

        # Lazy open-item cache for payer if suffix fallback needed
        p_open_cache: Optional[List[ItemRec]] = None
        resolved: List[Tuple[ItemRec, int, int, int, str]] = []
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
                    p_open_cache = get_open_items("AR", list(pset), bord + 7)
                ddig = digits_only(doc_norm)
                for it in p_open_cache:
                    if (ddig and len(ddig) >= 5 and it.doc_num_digits.endswith(ddig)) or one_edit_close(doc_norm, it.doc_num_norm):
                        idx = resolve_redirect(it.idx)
                        break
            if idx is None:
                continue
            it = items[idx]
            resolved.append((it, gross if gross is not None else paid, ded or 0, paid, (reason or "").strip().upper()))

        if not resolved:
            return False

        allocs: List[Tuple[int, int, str]] = []
        line_paid_sum = sum(x[3] for x in resolved)
        txt_residual = line_paid_sum - cash_ra if (fmt == "txt" and line_paid_sum > cash_ra + 2) else 0
        txt_override: Dict[int, Tuple[int, str]] = {}

        if txt_residual > 2:
            disc_lines = []
            for k_i, (it, gr, dd, pd, rsn) in enumerate(resolved):
                if it.item_type == "ARI" and not rsn and dd == 0:
                    dc = discount_cash_cents(it)
                    if dc is not None:
                        disc_lines.append((k_i, it, it.total_cents - dc))
            if disc_lines:
                tot_d = sum(d for _, _, d in disc_lines)
                if abs(tot_d - txt_residual) <= len(disc_lines) + 2:
                    for k_i, it, d_amt in disc_lines:
                        if bord <= it.issue_ord + it.disc_days + DISCOUNT_GRACE_DAYS:
                            txt_override[k_i] = (it.open_cents, "SHORT_DISCOUNT")
                        else:
                            txt_override[k_i] = (it.total_cents - d_amt, "PARTIAL")
                    txt_residual = 0
                else:
                    for k_i, it, d_amt in disc_lines:
                        if abs(d_amt - txt_residual) <= 2:
                            if bord <= it.issue_ord + it.disc_days + DISCOUNT_GRACE_DAYS:
                                txt_override[k_i] = (it.open_cents, "SHORT_DISCOUNT")
                            else:
                                txt_override[k_i] = (it.total_cents - d_amt, "PARTIAL")
                            txt_residual = 0
                            break

            if txt_residual > 2:
                for rate in WITHHOLDING_RATES:
                    wh_tot = sum(
                        int(round(it.total_cents * rate))
                        for it, _, _, _, _ in resolved
                        if it.item_type == "ARI" and (it.entity in WITHHOLDING_ENTITIES or it.party_country in WITHHOLDING_COUNTRIES)
                    )
                    if wh_tot > 0 and abs(wh_tot - txt_residual) <= len(resolved) + 2:
                        for k_i, (it, _, _, _, _) in enumerate(resolved):
                            if it.item_type == "ARI" and (it.entity in WITHHOLDING_ENTITIES or it.party_country in WITHHOLDING_COUNTRIES):
                                txt_override[k_i] = (it.open_cents, "SHORT_WITHHOLDING")
                        txt_residual = 0
                        break

            if txt_residual > 2:
                best_k = None
                best_sc = -1
                for k_i, (it, gr, dd, pd, rsn) in enumerate(resolved):
                    if it.item_type != "ARI" or rsn or pd <= txt_residual:
                        continue
                    rem_paid = pd - txt_residual
                    sc = 0
                    if check_pdf_tranche(it, rem_paid) is not None:
                        sc += 100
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

        for k_i, (it, gross, ded, paid, reason) in enumerate(resolved):
            if it.item_type == "ARC" or paid < 0:
                amt = abs(paid) if paid else it.open_cents
                allocs.append((it.idx, amt, ""))
                continue

            if k_i in txt_override:
                amt, exc = txt_override[k_i]
            elif reason == "DISCOUNT":
                if bord <= it.issue_ord + it.disc_days + DISCOUNT_GRACE_DAYS:
                    amt, exc = (it.open_cents if it.open_cents > 0 else it.total_cents), "SHORT_DISCOUNT"
                else:
                    amt, exc = paid, "PARTIAL"
            elif reason == "RET":
                amt, exc = (it.open_cents if it.open_cents > 0 else it.total_cents), "SHORT_WITHHOLDING"
            elif reason in DISPUTE_REASONS or (reason and reason not in ("", "DISCOUNT", "RET")):
                amt, exc = paid, "SHORT_DISPUTE"
            elif gross > paid + 2:
                wh = check_withholding(it, paid)
                dc = check_discount(it, paid, bord) if wh is None else None
                tr = check_pdf_tranche(it, paid) if (wh is None and dc is None) else None
                if wh is not None:
                    amt, exc = wh
                elif dc is not None:
                    amt, exc = dc
                elif tr is not None:
                    amt, exc = tr
                else:
                    amt, exc = paid, "PARTIAL"
            else:
                if it.open_cents > 0 and paid < it.open_cents - 2:
                    tr = check_pdf_tranche(it, paid)
                    if tr is not None:
                        amt, exc = tr
                    else:
                        amt, exc = paid, "PARTIAL"
                else:
                    amt, exc = (it.open_cents if it.open_cents > 0 else paid), ""

            amt, exc = apply_fx_policy(it, txn_ccy, amt, exc)
            allocs.append((it.idx, amt, exc))

        used_ras.add(ra_id)
        commit_allocations(tid, allocs, f"T1_ra_{fmt}")
        return True

    # -----------------------------------------------------------------------
    # Chronological Main Loop
    # -----------------------------------------------------------------------
    txn_rows = conn.execute(
        f"SELECT bank_txn_id, account_id, entity, bank, statement_format, booking_date, value_date, "
        f"amount_cents, currency, bank_code, bank_subcode, ref1, ref2, text, text_stitched, "
        f"counterparty_name, counterparty_account, end_to_end_id, remittance_info, "
        f"orig_amount_cents, orig_currency, xml_chrgs_cents, xml_chrgs_ccy, xml_chrgs_br, "
        f"xml_rtr_rsn, xml_xchg_rate, xml_ultmt_dbtr, xml_btch_cnt "
        f"FROM bank_txns WHERE entity IN ({ent_placeholders}) ORDER BY booking_date, bank_txn_id",
        entities,
    ).fetchall()

    for trow in txn_rows:
        (
            tid, aid, ent, bank, sfmt, bdate, vdate,
            amt, ccy, bcode, bsub, r1, r2, txt, txt_s,
            cp_name, cp_acct, e2e, rmt,
            orig_amt, orig_ccy, xml_chrgs, xml_chrgs_ccy, xml_chrgs_br,
            xml_rtr_rsn, xml_xchg, xml_ultmt, xml_btch_cnt,
        ) = trow

        pre = global_pre.get(tid)
        if pre is not None:
            emit_category(tid, pre[0], pre[1], f"T0_double_entry_{pre[0]}")
            continue

        bord = _date_to_ord(bdate)
        abs_amt = abs(amt)
        txt_sp = (txt or "").replace(" | ", " ")
        u_sp = txt_sp.upper()
        u_st = (txt_s or txt or "").upper()
        u_rmt = (rmt or "").upper()
        u_meta = " ".join(p for p in (u_rmt, (r1 or "").upper(), (r2 or "").upper(), (e2e or "").upper()) if p)
        u_space = (u_sp + " " + u_meta).strip()
        u_stitch = (u_st + " " + u_meta).strip()

        if orig_amt is None and "/OCMT/" in u_sp:
            mo = _RE_OCMT.search(u_sp)
            if mo:
                orig_ccy = mo.group(1).upper()
                orig_amt = int(round(float(mo.group(2).replace(",", ".")) * 100))

        # ===================================================================
        # TIER 1A: Deterministic No-Item Categories
        # ===================================================================
        if bcode in ("ACMT/MCOP/CHRG", "NCHG") or (sfmt == "n43" and bcode == "17" and amt < 0 and "INTERES" not in u_space):
            emit_category(tid, "BANK_FEES", "", "T1_cat_bank_fees")
            continue
        if amt < 0 and any(k in u_space for k in ("COMISION ", "COMISIONES ", "LIQUIDACION CTA.CTO", "SERV. EM. TRANSF", "ACCOUNT MAINTENANCE FEE", "LIQUIDACION DE INTERESES, COMISIONES")):
            emit_category(tid, "BANK_FEES", "", "T1_cat_bank_fees_txt")
            continue

        if bcode in ("ACMT/MDOP/INTR", "NINT") or "LIQUIDACION INTERESES" in u_space:
            emit_category(tid, "INTEREST_INCOME" if amt > 0 else "INTEREST_EXPENSE", "", "T1_cat_interest")
            continue

        if bcode in ("PMNT/ICDT/SALA", "NSAL") or (amt < 0 and any(k in u_space for k in ("NOMINAS ", "NOMINA ", "PAYROLL ", "PAG NOMINAS"))):
            emit_category(tid, "PAYROLL", "", "T1_cat_payroll")
            continue

        if bcode == "PMNT/IDDT/OODD" or (amt < 0 and any(k in u_space for k in ("SOCIAL CHARGES", "TGSS.", "SEG. SOCIAL COTIZ"))):
            emit_category(tid, "SOCIAL_SECURITY", "", "T1_cat_social")
            continue

        if bcode == "PMNT/ICDT/TAXS" or any(k in u_space for k in ("IMPUESTOS MOD", "TAX PAYMENT", "TAX AUTHORITY", "VAT RETURN", "DEVOLUCION AEAT", "TAX REFUND")):
            emit_category(tid, "TAX_REFUND" if amt > 0 else "TAX_PAYMENT", "", "T1_cat_tax")
            continue

        if amt > 0 and ("DISPOSICION POLIZA CREDITO" in u_space or "LOAN DRAWDOWN" in u_space):
            emit_category(tid, "LOAN_DRAWDOWN", "", "T1_cat_loan_drawdown")
            continue

        if bcode in ("LDAS/CSLN/PPAY", "NLDP") or (sfmt == "n43" and bcode == "05") or (amt < 0 and ("AMORTIZACION DE PRESTAMO" in u_space or u_sp.startswith("PRES."))):
            emit_category(tid, "LOAN_REPAYMENT", "", "T1_cat_loan_repay")
            continue

        if amt < 0 and any(k in u_space for k in ("CUOTA LEASING", "CUOTA RENTING", "CUOTA ARRENDAMIENTO", "CUOTA LSG")):
            emit_category(tid, "LEASING", "", "T1_cat_leasing")
            continue

        if amt < 0 and any(k in u_space for k in ("PRIMA SEGURO", "INSURANCE PREMIUM", "SEGUROS MULTIRRIESGO")):
            emit_category(tid, "INSURANCE", "", "T1_cat_insurance")
            continue

        if bcode == "PMNT/CCRD/OTHR" or (amt < 0 and "ADEUDO MENSUAL DE TARJETA" in u_space):
            emit_category(tid, "CARD_EXPENSES", "", "T1_cat_card_exp")
            continue

        if "DEVOLUCION PAGO DUPLICADO" in u_space or "REFUND DUPLICATE PAYMENT" in u_space:
            emit_category(tid, "CUSTOMER_REFUND" if amt < 0 else "SUPPLIER_REFUND", "", "T1_cat_dup_refund")
            continue

        if amt > 0 and (
            bcode == "PMNT/CNTR/CDPT"
            or any(k in u_space for k in ("INGRESO EFECTIVO", "INGRESO CAJERO", "VERSEMENT ESPECES", "VERSAMENTO CONTANTI", "DEPOSITO EN EFECTIVO"))
        ):
            emit_category(tid, "UNIDENTIFIED", "UNIDENTIFIED", "T1_cat_cash_deposit")
            continue

        if amt > 0 and ("PROFORMA" in u_space or _RE_PROFORMA.search(u_space) or _RE_PROFORMA.search(u_stitch)):
            if _RE_PROFORMA.search(u_space) or _RE_PROFORMA.search(u_stitch) or "ANTICIPO PROFORMA" in u_space:
                emit_category(tid, "CUSTOMER_ADVANCE", "", "T1_cat_proforma")
                continue

        # ===================================================================
        # TIER 1B: Deterministic Channel & Batch Joins + Returns
        # ===================================================================

        # 1. Returned Cheques
        if amt < 0 and (bcode == "PMNT/RCHQ/UPCQ" or "RETURNED ITEM CHK" in u_space or "CHEQUE IMPAYE" in u_space):
            mchk = _RE_CHQ_RET.search(u_space)
            if mchk:
                cnum = mchk.group(1)
                recs = live_chq_settled.get((aid, cnum))
                if not recs:
                    for oaid in acct_ids:
                        recs = live_chq_settled.get((oaid, cnum))
                        if recs:
                            break
                if recs:
                    commit_allocations(tid, [(i, a, "RETURNED") for i, a in recs[-1][1]], "T1_chq_return")
                    continue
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
                        commit_allocations(tid, [(idx, abs_amt, "RETURNED")], "T1_chq_return_db")
                        continue

        # 2. Direct Debit Returns
        is_dd_ret = amt < 0 and (
            bcode == "PMNT/RDDT/UPDD"
            or (bcode == "NRTI" and amt < 0)
            or (sfmt == "n43" and bcode == "14" and amt < 0)
            or any(k in u_space for k in ("DEVOLUCION RECIBO", "RUECKLASTSCHRIFT", "IMPAYE PRLV", "SDD RETURN"))
        )
        if is_dd_ret:
            mm = _RE_MANDATE.search(u_space)
            mb = _RE_DD_BATCH.search(u_space)
            mand = mm.group(1).upper() if mm else ""
            bid = mb.group(1) if mb else ""
            hit_idx = None
            if bid and mand:
                recs = live_dd_settled.get((bid, mand, abs_amt))
                if recs:
                    hit_idx = recs[-1][1]
            if hit_idx is None and mand:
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
                    dord = _date_to_ord(ddt)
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
                commit_allocations(tid, [(hit_idx, abs_amt, "RETURNED")], "T1_dd_return")
                continue

        # 3. Direct Debit Collection Batches (v4: fixes 'RECIBO <suffix>' 10% miss!)
        is_dd_batch = amt > 0 and (
            bcode == "PMNT/RDDT/ESDD"
            or (bcode == "NDDT" and amt > 0)
            or (sfmt == "n43" and bcode == "03" and amt > 0)
            or any(k in u_space for k in ("REMESA SEPA", "LASTSCHRIFT EINZUG", "PRELEVEMENTS SEPA", "SDD COLLECTION", "ACH DEBIT ORIGINATION"))
        )
        if is_dd_batch:
            mb = _RE_DD_BATCH.search(u_space)
            bid = mb.group(1) if mb else ""
            if not bid or bid not in dd_by_batch:
                for cbid, cdt in dd_by_acct_tot.get((aid, amt), []):
                    if cbid not in used_dd_batches and abs(_date_to_ord(cdt) - bord) <= 7:
                        bid = cbid
                        break
            if bid and bid in dd_by_batch:
                used_dd_batches.add(bid)
                allocs = []
                for row_dd in dd_by_batch[bid]:
                    _, cdate, _, _, _, _, mand, dname, diban, ramt, rnorm, rep = row_dd
                    pid = cust_idx.by_mandate.get(mand)
                    if not pid and diban:
                        ps = cust_idx.by_iban.get(diban)
                        if ps:
                            pid = ps[0]
                    pset = {pid} if pid else None
                    idx = lookup_item_by_doc(rnorm, "AR", ent, pset, prefer_open=True, target_amt=ramt)
                    # Handle 'RECIBO <suffix>' (10% of all DD rows!)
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
                                    if it.open_cents > 0:
                                        open_hits.append(raw_i)
                                    any_hits.append(raw_i)
                            if open_hits:
                                idx = resolve_redirect(open_hits[0])
                            elif any_hits:
                                idx = resolve_redirect(any_hits[-1])
                    if idx is None and pid:
                        for raw_i in open_by_party_ar.get(pid, ()):
                            it = items[raw_i]
                            if not it.cancelled and it.item_type == "ARI" and it.open_cents == ramt and it.issue_ord <= bord + 3:
                                idx = raw_i
                                break
                    if idx is None and pid and rep == "Y":
                        # Re-presented DD whose prior return may have happened pre-phase
                        cands_rep = closed_by_party_amt_ar.get((pid, ramt), [])
                        if cands_rep:
                            idx = cands_rep[-1]
                    if idx is not None:
                        allocs.append((idx, ramt, ""))
                        live_dd_settled[(bid, mand, ramt)].append((bord, idx, ramt))
                        live_dd_by_mandate[(mand, ramt)].append((bord, idx, ramt))
                if allocs:
                    commit_allocations(tid, allocs, "T1_dd_batch")
                    continue

        # 4. Card Chargebacks
        if amt < 0 and (bcode == "PMNT/CCRD/CHRG" or "CHARGEBACK" in u_space):
            mc4 = _RE_CARD4.search(u_space)
            mmid = _RE_MID.search(u_space)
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
                    valid = [x for x in recs if _date_to_ord(x[0]) <= bord]
                    ord_norm = (valid[-1] if valid else recs[-1])[1]
                    hit_idx = lookup_item_by_doc(ord_norm, "AR", ent, None, prefer_open=False, target_amt=abs_amt)
            if hit_idx is None:
                ccands = [items[i] for i in by_card_amt.get((ent, abs_amt), []) if items[i].issue_ord <= bord and not items[i].cancelled]
                if ccands:
                    hit_idx = ccands[-1].idx
            if hit_idx is not None:
                commit_allocations(tid, [(hit_idx, abs_amt, "RETURNED")], "T1_card_chargeback")
                continue

        # 5. Card Acquirer Settlements
        is_card = amt > 0 and (
            bcode == "PMNT/CCRD/POSD"
            or (sfmt == "n43" and bcode == "12" and amt > 0)
            or any(k in u_space for k in ("CARD SETTLEMENT", "LIQUIDACION REMESA DE COMERCIOS", "REMISE CB "))
            or u_sp.startswith("ON ")
        )
        if is_card:
            mmid = _RE_MID.search(u_space)
            mid_hint = mmid.group(1) if mmid else ""
            chosen_sid = None
            for d_net in (0, 1, -1, 2, -2):
                for sid, cmid, sdt in card_by_acct_net.get((aid, amt + d_net), []):
                    if (aid, sid) in used_card_sids:
                        continue
                    if mid_hint and cmid != mid_hint:
                        continue
                    if abs(_date_to_ord(sdt) - bord) <= 7:
                        chosen_sid = sid
                        break
                if chosen_sid:
                    break
            if chosen_sid:
                used_card_sids.add((aid, chosen_sid))
                allocs = []
                for crow in card_by_sid[(aid, chosen_sid)]:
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
                        allocs.append((idx, gross_c, ""))
                if allocs:
                    commit_allocations(tid, allocs, "T1_card_settlement")
                    continue

        # 6. Cheque / Lockbox Deposits
        is_chq = amt > 0 and (
            bcode in ("PMNT/RCHQ/CCHQ", "NCHK")
            or any(k in u_space for k in ("LOCKBOX ", "REMISE DE CHEQUES", "CHEQUE DEPOSIT"))
        )
        if is_chq:
            mdep = _RE_CHQ_DEP.search(u_space)
            dep_id = mdep.group(1).upper() if mdep else ""
            if not dep_id or dep_id not in chq_by_dep:
                for cdid, cdt in chq_by_acct_tot.get((aid, amt), []):
                    if cdid not in used_chq_deps and abs(_date_to_ord(cdt) - bord) <= 7:
                        dep_id = cdid
                        break
            if dep_id and dep_id in chq_by_dep:
                used_chq_deps.add(dep_id)
                allocs = []
                for chq in chq_by_dep[dep_id]:
                    _, _, _, _, _, cnum, drawer, camt, stub = chq
                    chq_items: List[Tuple[int, int, str]] = []
                    pids, _ = cust_idx.match_name(drawer)
                    pids = cust_idx.expand_group(pids) if pids else []
                    pset = set(pids) if pids else None
                    idx = lookup_item_by_doc(stub, "AR", ent, pset, prefer_open=True, target_amt=camt) if stub else None
                    if idx is None and stub and pids:
                        sdig = digits_only(stub)
                        for it in get_open_items("AR", pids, bord):
                            if (sdig and len(sdig) >= 4 and it.doc_num_digits.endswith(sdig)) or it.doc_num_norm.endswith(stub):
                                idx = resolve_redirect(it.idx)
                                break
                    if idx is not None:
                        it = items[idx]
                        if abs(it.open_cents - camt) <= 2:
                            chq_items.append((idx, it.open_cents, ""))
                        else:
                            dc = check_discount(it, camt, bord) or check_withholding(it, camt) or check_pdf_tranche(it, camt)
                            if dc:
                                chq_items.append((idx, dc[0], dc[1]))
                            elif camt < it.open_cents:
                                chq_items.append((idx, camt, "PARTIAL"))
                            else:
                                chq_items.append((idx, it.open_cents, "OVERPAYMENT"))
                    elif pids:
                        cands = [it for it in get_open_items("AR", pids, bord) if it.currency == ccy]
                        cands.sort(key=lambda x: (x.issue_ord, x.idx))
                        hit_sub, nd = search_subset_exact(cands, camt, max_k=5)
                        total_nodes_expanded += nd
                        if hit_sub:
                            for it in hit_sub:
                                chq_items.append((it.idx, it.open_cents, ""))
                        else:
                            for it in cands:
                                if it.item_type != "ARI":
                                    continue
                                dc = check_discount(it, camt, bord) or check_withholding(it, camt) or check_pdf_tranche(it, camt)
                                if dc:
                                    chq_items.append((it.idx, dc[0], dc[1]))
                                    break
                    if chq_items:
                        allocs.extend(chq_items)
                        live_chq_settled[(aid, cnum)].append((bord, [(i, a) for i, a, _ in chq_items]))
                if allocs:
                    commit_allocations(tid, allocs, "T1_cheque_deposit")
                    continue

        # 7. Rejected Outgoing Supplier Transfers
        is_pr_ret = amt > 0 and (
            bcode == "PMNT/ICDT/RRTN"
            or (bcode == "NRTI" and amt > 0)
            or (sfmt == "n43" and bcode == "14" and amt > 0)
            or "DEVOLUCION TRANSFERENCIA" in u_space
            or (u_sp.startswith("RETURN ") and (_RE_PR_E2E.search(u_space) or _RE_PR_E2E.search(u_stitch)))
        )
        if is_pr_ret:
            me = _RE_PR_E2E.search(u_space) or _RE_PR_E2E.search(u_stitch)
            hit_allocs = None
            if me:
                e2e_k = me.group(1).upper()
                if e2e_k in live_pr_settled:
                    hit_allocs = [(i, a, "RETURNED") for i, a in live_pr_settled[e2e_k]]
                elif e2e_k in pr_by_e2e:
                    tmp = resolve_pr_rows(pr_by_e2e[e2e_k], ent, ccy, bord, False, e2e_k)
                    if tmp:
                        hit_allocs = [(i, a, "RETURNED") for i, a, _ in tmp]
            if hit_allocs is None:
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
                        hit_allocs = [(single[-1].idx, single[-1].total_cents, "RETURNED")]
                    else:
                        open_ap = [it for it in get_open_items("AP", spids, bord) if it.currency == (orig_ccy or ccy)]
                        open_ap.sort(key=lambda x: (-x.issue_ord, x.idx))
                        sub_r, nd = search_subset_exact(open_ap, tgt_r, max_k=5)
                        total_nodes_expanded += nd
                        if sub_r:
                            hit_allocs = [(x.idx, x.total_cents, "RETURNED") for x in sub_r]
            if hit_allocs:
                commit_allocations(tid, hit_allocs, "T1_pr_return")
                continue

        # 8. Outgoing Payment Runs (confirming, transfers, aggregated)
        if amt < 0:
            mconf = _RE_CONF_PROV.search(u_space) or _RE_CONF_PROV.search(u_stitch)
            if mconf or ("PAGO CONFIRMING" in u_space):
                run_id = mconf.group(1).upper() if mconf else ""
                want_n = int(mconf.group(2)) if mconf else None
                if not run_id:
                    mr = _RE_PR_RUN.search(u_space) or _RE_PR_RUN.search(u_stitch)
                    if mr:
                        run_id = mr.group(1).upper()
                if run_id and run_id in conf_run_e2es:
                    avail = [x for x in conf_run_e2es[run_id] if x[0] not in used_conf_e2es]
                    due_today = [x for x in avail if x[2] == bdate]
                    chosen_e2es: Optional[List[str]] = None
                    if due_today and abs(sum(x[1] for x in due_today) - abs_amt) <= 2:
                        chosen_e2es = [x[0] for x in due_today]
                    if chosen_e2es is None:
                        near = [x for x in avail if (not x[2]) or abs(_date_to_ord(x[2]) - bord) <= 3]
                        chosen_e2es = _subset_confirming_e2es([(x[0], x[1], x[2]) for x in near], abs_amt, want_n)
                    if chosen_e2es is None:
                        chosen_e2es = _subset_confirming_e2es([(x[0], x[1], x[2]) for x in avail], abs_amt, want_n)
                    if chosen_e2es:
                        e2e_lookup = {x[0]: x[3] for x in avail}
                        allocs = []
                        for ce in chosen_e2es:
                            used_conf_e2es.add(ce)
                            allocs.extend(resolve_pr_rows(e2e_lookup[ce], ent, ccy, bord, False, ce))
                        if allocs:
                            commit_allocations(tid, allocs, "T1_pr_confirming")
                            continue

            me = _RE_PR_E2E.search(u_space) or _RE_PR_E2E.search(u_stitch)
            e2e_key = me.group(1).upper() if me else (e2e.upper() if e2e and e2e.upper() in pr_by_e2e else "")
            if not e2e_key or e2e_key not in pr_by_e2e:
                target_pr_amt = orig_amt if orig_amt is not None else abs_amt
                cands_e2e = pr_trf_by_acct_amt.get((aid, target_pr_amt), [])
                if cands_e2e:
                    bpids_txn, _, _ = resolve_parties("AP", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                    bset = set(bpids_txn)
                    for ce2e, exdt, pr_ccy, benef in cands_e2e:
                        if ce2e in used_pr_e2es:
                            continue
                        if abs(_date_to_ord(exdt) - bord) > 7:
                            continue
                        if orig_ccy and pr_ccy != orig_ccy:
                            continue
                        if bset and not any(fk in benef.upper() for fk in FACTOR_KEYWORDS):
                            spids, _ = sup_idx.match_name(benef)
                            if spids and not (bset & set(spids)):
                                continue
                        e2e_key = ce2e
                        break
            if e2e_key and e2e_key in pr_by_e2e:
                used_pr_e2es.add(e2e_key)
                allocs = resolve_pr_rows(pr_by_e2e[e2e_key], ent, ccy, bord, True, e2e_key)
                if allocs:
                    live_pr_settled[e2e_key] = [(i, a) for i, a, _ in allocs]
                    commit_allocations(tid, allocs, "T1_pr_transfer", e2e_tag=e2e_key)
                    continue

            mrun = _RE_PR_RUN.search(u_space) or _RE_PR_RUN.search(u_stitch)
            run_key = mrun.group(1).upper() if mrun else ""
            if (not run_key or run_key not in pr_agg_by_run) and ("FICHERO C34" in u_space or "REMESA" in u_space):
                for crun, exdt in pr_agg_by_acct_tot.get((aid, abs_amt), []):
                    if crun not in used_pr_runs and abs(_date_to_ord(exdt) - bord) <= 7:
                        run_key = crun
                        break
            if run_key and run_key in pr_agg_by_run:
                used_pr_runs.add(run_key)
                allocs = resolve_pr_rows(pr_agg_by_run[run_key], ent, ccy, bord, False, run_key)
                if allocs:
                    commit_allocations(tid, allocs, "T1_pr_aggregated", e2e_tag=run_key)
                    continue

        # ===================================================================
        # TIER 1.5: Remittance Advice Graph Join
        # ===================================================================
        if amt > 0:
            matched_ra = None
            ra_refs = [norm_alnum(x) for x in _RE_RA_REF.findall(u_space)]
            for x in _RE_RA_REF.findall(u_stitch):
                rn = norm_alnum(x)
                if rn not in ra_refs:
                    ra_refs.append(rn)
            for cand_ref in (e2e, r1, r2):
                if cand_ref:
                    rn = norm_alnum(cand_ref)
                    if len(rn) >= 6 and rn not in ra_refs:
                        ra_refs.append(rn)
            for rn in ra_refs:
                cands_ra = ra_by_ref.get(rn)
                if not cands_ra:
                    continue
                for rid in cands_ra:
                    if rid in used_ras:
                        continue
                    hdr = ra_hdrs[rid]
                    if hdr[1] != ent:
                        continue
                    ra_ccy = hdr[8] or ccy
                    ra_tot = hdr[9]
                    if ra_tot is None:
                        continue
                    if ra_ccy == ccy and abs(ra_tot - amt) <= 5:
                        matched_ra = rid
                        break
                    if orig_amt is not None and orig_ccy == ra_ccy and abs(ra_tot - orig_amt) <= 5:
                        matched_ra = rid
                        break
                    if ra_ccy != ccy:
                        exp_ra = fx.convert(bdate, amt, ccy, ra_ccy)
                        if abs(ra_tot - exp_ra) <= max(50, int(ra_tot * FX_TOL_RATIO)):
                            matched_ra = rid
                            break
                    if ra_ccy == ccy and 0 < ra_tot - amt <= max(5, int(ra_tot * BANK_CHARGE_MAX_RATIO) + 5):
                        if fx.to_eur_cents(bdate, ra_tot - amt, ccy) <= BANK_CHARGE_MAX_EUR_CENTS:
                            matched_ra = rid
                            break
                if matched_ra is not None:
                    break

            if matched_ra is None:
                search_ccy = orig_ccy if (orig_amt is not None and orig_ccy) else ccy
                search_tot = orig_amt if orig_amt is not None else amt
                cands_ra = ra_by_amt.get((search_ccy, search_tot), []) or ra_by_amt.get(("", search_tot), [])
                if cands_ra:
                    pids_tmp, _, _ = resolve_parties("AR", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
                    pset_tmp = set(pids_tmp)
                    best_rid = None
                    best_dt = 999
                    for rid in cands_ra:
                        if rid in used_ras:
                            continue
                        hdr = ra_hdrs[rid]
                        if hdr[1] != ent:
                            continue
                        pdt = _date_to_ord(hdr[7]) if hdr[7] else _date_to_ord(hdr[4])
                        dt_diff = abs(pdt - bord)
                        if dt_diff > 20:
                            continue
                        if pset_tmp:
                            rpids, _ = cust_idx.match_name(hdr[2])
                            if not (pset_tmp & set(cust_idx.expand_group(rpids))):
                                continue
                        elif len(cands_ra) > 1:
                            continue
                        if dt_diff < best_dt:
                            best_dt = dt_diff
                            best_rid = rid
                    matched_ra = best_rid

            if matched_ra is not None:
                if settle_with_ra(tid, bdate, bord, amt, ccy, orig_amt, orig_ccy, matched_ra, ent):
                    continue

        # ===================================================================
        # TIER 1.8: Cross-Side Special Cases (AR Rappel Payouts & AP Supplier Refunds)
        # ===================================================================
        if amt < 0 and ("RAPPEL" in u_space or "REBATE" in u_space):
            pids_ar, _, _ = resolve_parties("AR", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
            ref_idxs = extract_doc_refs("AR", ent, u_space, u_stitch, pids_ar, bord)
            arc_hits = [i for i in ref_idxs if items[i].item_type == "ARC"]
            if arc_hits:
                allocs = [(i, items[i].open_cents if items[i].open_cents > 0 else abs_amt, "") for i in arc_hits]
                commit_allocations(tid, allocs, "T2_ar_rappel_payout")
                continue
            elif pids_ar:
                cands_arc = [
                    it for it in get_open_items("AR", pids_ar, bord)
                    if it.item_type == "ARC" and abs(it.open_cents - abs_amt) <= 2
                ]
                if cands_arc:
                    commit_allocations(tid, [(cands_arc[0].idx, cands_arc[0].open_cents, "")], "T2_ar_rappel_party")
                    continue

        if amt > 0:
            is_sup_refund_hint = any(k in u_space for k in ("REEMBOLSO", "DEVOLUCION SALDO A FAVOR", "ABONO "))
            spids_hint, sconf_hint, _ = resolve_parties("AP", ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
            if spids_hint and (is_sup_refund_hint or sconf_hint >= 0.90):
                rel_doc_hint = ""
                m_rmb = _RE_REEMBOLSO_DOC.search(u_space)
                if m_rmb:
                    rel_doc_hint = norm_alnum(m_rmb.group(1))
                ab_doc_hint = ""
                m_ab = _RE_ABONO_DOC.search(u_space)
                if m_ab:
                    ab_doc_hint = norm_alnum(m_ab.group(1))

                apc_cands = []
                for it in get_open_items("AP", spids_hint, bord):
                    if it.item_type != "APC":
                        continue
                    tgt_ap = orig_amt if (orig_amt is not None and orig_ccy == it.currency) else (abs_amt if it.currency == ccy else fx.convert(bdate, abs_amt, ccy, it.currency))
                    tol_ap = 2 if (it.currency == ccy or (orig_amt is not None and orig_ccy == it.currency)) else max(50, int(it.open_cents * FX_TOL_RATIO))
                    if abs(it.open_cents - tgt_ap) <= tol_ap:
                        sc = 10
                        if ab_doc_hint and (it.doc_num_norm == ab_doc_hint or it.doc_num_norm.endswith(ab_doc_hint)):
                            sc += 100
                        if rel_doc_hint and it.related_doc_norm and (it.related_doc_norm == rel_doc_hint or it.related_doc_norm.endswith(rel_doc_hint)):
                            sc += 90
                        if it.cn_disposition == "REFUND":
                            sc += 30
                        apc_cands.append((sc, -it.issue_ord, it))
                if apc_cands:
                    apc_cands.sort(reverse=True)
                    it0 = apc_cands[0][2]
                    a0, e0 = apply_fx_policy(it0, ccy, it0.open_cents, "")
                    commit_allocations(tid, [(it0.idx, a0, e0)], "T2_ap_cn_refund")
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
                        emit_category(tid, "SUPPLIER_REFUND", "", "T2_cat_supplier_dup_refund")
                        continue

        # ===================================================================
        # TIER 2 & 3: Party Resolution + Reference Matching + Combinatorial Solver
        # ===================================================================
        side = "AR" if amt > 0 else "AP"
        has_explicit_sha = ("GASTOS SHA" in u_space or "GASTOS BEN" in u_space or xml_chrgs is not None)
        is_cross_border = (
            bcode in ("PMNT/RCDT/XBCT", "PMNT/ICDT/XBCT")
            or (sfmt == "n43" and bcode == "13")
            or "WIRE IN" in u_space
            or has_explicit_sha
        )
        m_ikn = _RE_INSTAL_KN.search(u_space)
        instal_kn = (int(m_ikn.group(1)), int(m_ikn.group(2))) if m_ikn else None
        is_ret_release = ("LIBERACION RETENCION" in u_space or "RETENTION RELEASE" in u_space)
        is_dispute_settle = ("REGULARIZACION" in u_space) or ("SETTLEMENT " in u_space and "CARD SETTLEMENT" not in u_space)

        party_ids, party_conf, party_src = resolve_parties(side, ent, cp_name, cp_acct, txt, txt_sp, txt_s, rmt, xml_ultmt)
        ref_idxs = extract_doc_refs(side, ent, u_space, u_stitch, party_ids, bord)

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

        # ---- TIER 2: Reference-Anchored Allocation ----
        if ref_idxs:
            if len(ref_idxs) > 1:
                p_cnt = Counter(items[i].party_id for i in ref_idxs)
                dom_p = p_cnt.most_common(1)[0][0]
                pidx = cust_idx if side == "AR" else sup_idx
                dom_grp = set(pidx.expand_group([dom_p]))
                ref_idxs = [i for i in ref_idxs if items[i].party_id in dom_grp]

            if len(ref_idxs) == 1:
                it = items[ref_idxs[0]]
                tgt, is_exact = target_in_ccy(it.currency)
                fx_tol = 2 if is_exact else max(50, int(it.total_cents * FX_TOL_RATIO))

                if it.open_cents == 0:
                    if abs(tgt - it.total_cents) <= fx_tol:
                        commit_allocations(tid, [(it.idx, it.total_cents, "DUPLICATE_PAYMENT")], "T2_ref_duplicate")
                        continue
                else:
                    if is_dispute_settle and 0 < tgt <= it.open_cents + 2:
                        a0, e0 = apply_fx_policy(it, ccy, tgt, "")
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_dispute_settle")
                        continue
                    if is_ret_release and 0 < tgt <= it.open_cents + 2:
                        a0, e0 = apply_fx_policy(it, ccy, tgt, "")
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_ret_release")
                        continue
                    if abs(tgt - it.open_cents) <= fx_tol:
                        a0, e0 = apply_fx_policy(it, ccy, it.open_cents, "")
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_exact_1")
                        continue
                    tr = check_pdf_tranche(it, tgt, instal_kn, is_ret_release)
                    if tr is not None:
                        a0, e0 = apply_fx_policy(it, ccy, tr[0], tr[1])
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_pdf_tranche")
                        continue
                    if instal_kn is not None and 0 < tgt < it.open_cents:
                        exc_i = "" if instal_kn[0] == instal_kn[1] else "PARTIAL"
                        a0, e0 = apply_fx_policy(it, ccy, tgt, exc_i)
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_instal_kn")
                        continue
                    dc = check_discount(it, tgt, bord)
                    if dc is not None:
                        a0, e0 = apply_fx_policy(it, ccy, dc[0], dc[1])
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_discount")
                        continue
                    wh = check_withholding(it, tgt)
                    if wh is not None:
                        a0, e0 = apply_fx_policy(it, ccy, wh[0], wh[1])
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_withholding")
                        continue
                    if check_bank_charges(it.open_cents, tgt, it.currency, bdate, fx, xml_chrgs, is_cross_border, has_explicit_sha):
                        a0, e0 = apply_fx_policy(it, ccy, it.open_cents, "SHORT_BANK_CHARGES")
                        commit_allocations(tid, [(it.idx, a0, e0)], "T2_ref_bank_charges")
                        continue

                    p_open_ref = [x for x in get_open_items(side, cust_idx.expand_group([it.party_id]) if side == "AR" else [it.party_id], bord) if x.currency == it.currency]
                    if tgt < it.open_cents:
                        open_cns = [x for x in p_open_ref if x.item_type in ("ARC", "APC")]
                        cn_hit = None
                        for cit in open_cns:
                            if abs((it.open_cents - cit.open_cents) - tgt) <= fx_tol:
                                cn_hit = [cit]
                                break
                        if cn_hit is None and len(open_cns) >= 2:
                            need_c = it.open_cents - tgt
                            cmap = {}
                            for cit in open_cns:
                                if need_c - cit.open_cents in cmap:
                                    cn_hit = [cmap[need_c - cit.open_cents], cit]
                                    break
                                cmap.setdefault(cit.open_cents, cit)
                        if cn_hit is not None:
                            a0, e0 = apply_fx_policy(it, ccy, it.open_cents, "")
                            allocs = [(it.idx, a0, e0)] + [(c.idx, c.open_cents, "") for c in cn_hit]
                            commit_allocations(tid, allocs, "T2_ref_plus_cn")
                            continue
                        commit_allocations(tid, [(it.idx, tgt, "PARTIAL")], "T2_ref_partial")
                        continue

                    rem_tgt = tgt - it.open_cents
                    others = [x for x in p_open_ref if x.idx != it.idx]
                    others.sort(key=lambda x: (x.issue_ord, x.idx))
                    sub_rest, nd = search_subset_exact(others, rem_tgt, max_k=8, tol=2 if is_exact else fx_tol)
                    total_nodes_expanded += nd
                    if sub_rest is not None:
                        allocs = []
                        for xit in [it] + sub_rest:
                            ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                            allocs.append((xit.idx, ax, ex))
                        commit_allocations(tid, allocs, "T2_ref_trunc_complete")
                        continue
                    # Strict overpayment guard: don't emit OVERPAYMENT if bank text clearly listed 'FRAS' (plural) or truncated second doc!
                    looks_plural = ("FRAS " in u_space or len(others) >= 2 and tgt > int(it.open_cents * 1.25))
                    if it.item_type == "ARI" and not looks_plural and tgt <= int(it.open_cents * 1.35):
                        commit_allocations(tid, [(it.idx, it.open_cents, "OVERPAYMENT")], "T2_ref_overpayment")
                        continue

            else:
                open_refs = [items[i] for i in ref_idxs if items[i].open_cents > 0]
                if open_refs:
                    ref_ccy = open_refs[0].currency
                    tgt, is_exact = target_in_ccy(ref_ccy)
                    fx_tol = 3 if is_exact else max(50, int(sum(x.open_cents for x in open_refs) * FX_TOL_RATIO))
                    net_sum = sum((-x.open_cents if x.item_type in ("ARC", "APC") else x.open_cents) for x in open_refs)
                    if abs(net_sum - tgt) <= fx_tol:
                        allocs = []
                        for xit in open_refs:
                            ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                            allocs.append((xit.idx, ax, ex))
                        commit_allocations(tid, allocs, "T2_ref_exact_multi")
                        continue
                    ref_set = {x.idx for x in open_refs}
                    grp_pids = cust_idx.expand_group([open_refs[0].party_id]) if side == "AR" else [open_refs[0].party_id]
                    p_open_ref = [x for x in get_open_items(side, grp_pids, bord) if x.currency == ref_ccy and x.idx not in ref_set]
                    if tgt > net_sum + fx_tol:
                        rem_tgt = tgt - net_sum
                        p_open_ref.sort(key=lambda x: (x.issue_ord, x.idx))
                        sub_rest, nd = search_subset_exact(p_open_ref, rem_tgt, max_k=8, tol=2 if is_exact else fx_tol)
                        total_nodes_expanded += nd
                        if sub_rest is not None:
                            allocs = []
                            for xit in open_refs + sub_rest:
                                ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                                allocs.append((xit.idx, ax, ex))
                            commit_allocations(tid, allocs, "T2_ref_multi_complete")
                            continue
                    if net_sum > tgt + fx_tol:
                        need_cn = net_sum - tgt
                        open_cns = [x for x in p_open_ref if x.item_type in ("ARC", "APC")]
                        cn_sub = [c for c in open_cns if abs(c.open_cents - need_cn) <= fx_tol]
                        if cn_sub:
                            allocs = []
                            for xit in open_refs + [cn_sub[0]]:
                                ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                                allocs.append((xit.idx, ax, ex))
                            commit_allocations(tid, allocs, "T2_ref_multi_minus_cn")
                            continue
                    if check_bank_charges(net_sum, tgt, ref_ccy, bdate, fx, xml_chrgs, is_cross_border, has_explicit_sha):
                        allocs = []
                        for xit in open_refs:
                            ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "SHORT_BANK_CHARGES" if xit.item_type in ("ARI", "API") else "")
                            allocs.append((xit.idx, ax, ex))
                        commit_allocations(tid, allocs, "T2_ref_multi_bank_chg")
                        continue
                    disc_tot = sum((xit.total_cents - (discount_cash_cents(xit) or xit.total_cents)) for xit in open_refs if xit.item_type in ("ARI", "API"))
                    if disc_tot > 0 and abs((net_sum - disc_tot) - tgt) <= len(open_refs) + 2:
                        allocs = []
                        for xit in open_refs:
                            dc = discount_cash_cents(xit)
                            if dc is not None and xit.item_type in ("ARI", "API"):
                                if bord <= xit.issue_ord + xit.disc_days + DISCOUNT_GRACE_DAYS:
                                    ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "SHORT_DISCOUNT")
                                else:
                                    ax, ex = apply_fx_policy(xit, ccy, dc, "PARTIAL")
                            else:
                                ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                            allocs.append((xit.idx, ax, ex))
                        commit_allocations(tid, allocs, "T2_ref_multi_disc")
                        continue
                    wh_done = False
                    for rate in WITHHOLDING_RATES:
                        wh_tot = sum(
                            int(round(xit.total_cents * rate)) for xit in open_refs
                            if xit.item_type == "ARI" and (xit.entity in WITHHOLDING_ENTITIES or xit.party_country in WITHHOLDING_COUNTRIES)
                        )
                        if wh_tot > 0 and abs((net_sum - wh_tot) - tgt) <= len(open_refs) + 2:
                            allocs = []
                            for xit in open_refs:
                                ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "SHORT_WITHHOLDING" if xit.item_type == "ARI" else "")
                                allocs.append((xit.idx, ax, ex))
                            commit_allocations(tid, allocs, "T2_ref_multi_wh")
                            wh_done = True
                            break
                    if wh_done:
                        continue
                    if net_sum > tgt + fx_tol and len(open_refs) >= 2:
                        invs_ref = [x for x in open_refs if x.item_type in ("ARI", "API")]
                        cns_ref = [x for x in open_refs if x.item_type in ("ARC", "APC")]
                        if invs_ref:
                            invs_ref.sort(key=lambda x: (x.issue_ord, x.idx))
                            base_sum = sum(x.open_cents for x in invs_ref[:-1]) - sum(x.open_cents for x in cns_ref)
                            rem_last = tgt - base_sum
                            if 0 < rem_last < invs_ref[-1].open_cents:
                                allocs = []
                                for xit in invs_ref[:-1] + cns_ref:
                                    ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                                    allocs.append((xit.idx, ax, ex))
                                allocs.append((invs_ref[-1].idx, rem_last, "PARTIAL"))
                                commit_allocations(tid, allocs, "T2_ref_multi_partial_tail")
                                continue

        # ---- TIER 3: Party-Partitioned Constrained Combinatorial Search ----
        if party_ids:
            pidx = cust_idx if side == "AR" else sup_idx
            is_ap_dd = (side == "AP" and (bcode in ("NDDT", "PMNT/IDDT/ESDD") or (sfmt == "n43" and bcode == "03") or "DIRECT DEBIT" in u_space or "PRLV SEPA" in u_space or "ADEUDO A SU CARGO" in u_space))
            svc_month_hint = _extract_service_month(u_space, bdate) if side == "AR" else ""
            next_ym_hint = _next_month_ym(svc_month_hint) if svc_month_hint else ""

            # Partition candidate parties into distinct corporate groups / customers!
            cand_groups = pidx.partition_groups(party_ids)
            solved_t3 = False

            for grp in cand_groups:
                grp_open = get_open_items(side, grp, bord)
                if not grp_open:
                    continue
                if is_ap_dd:
                    grp_open.sort(key=lambda x: (0 if x.payment_method == "dd" else 1, x.issue_ord, x.idx))
                else:
                    grp_open.sort(key=lambda x: (x.issue_ord, x.idx))
                cand_pool_sizes.append(len(grp_open))

                # 3.0 Service-month match (POLICIES §5.6: PDF service_month FIRST, then issued at start of month+1!)
                if svc_month_hint:
                    sm_hits = [it for it in grp_open if it.service_month == svc_month_hint and it.currency == ccy and abs(it.open_cents - abs_amt) <= 2]
                    if sm_hits:
                        commit_allocations(tid, [(sm_hits[0].idx, sm_hits[0].open_cents, "")], "T3_service_month_pdf")
                        solved_t3 = True
                        break
                    # Inferred monthly fee: issued at start of next_ym_hint (days 01..10) — POLICIES §5.6!
                    inf_hits = [
                        it for it in grp_open
                        if it.item_type == "ARI" and it.currency == ccy and abs(it.open_cents - abs_amt) <= 2
                        and it.issue_date[:7] == next_ym_hint and int(it.issue_date[8:10]) <= 10
                    ]
                    if inf_hits:
                        commit_allocations(tid, [(inf_hits[0].idx, inf_hits[0].open_cents, "")], "T3_service_month_inferred")
                        solved_t3 = True
                        break

                by_ccy: Dict[str, List[ItemRec]] = defaultdict(list)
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

                for iccy in ccy_order:
                    cands = by_ccy[iccy]
                    tgt, is_exact = target_in_ccy(iccy)

                    if is_exact:
                        if is_ret_release:
                            for it in cands:
                                if it.retention_amt is not None and abs(tgt - it.retention_amt) <= 2:
                                    a0, e0 = apply_fx_policy(it, ccy, tgt, "")
                                    commit_allocations(tid, [(it.idx, a0, e0)], "T3_ret_release")
                                    solved_t3 = True
                                    break
                            if solved_t3:
                                break

                        hit_sub, nd = search_subset_exact(cands, tgt, max_k=8, tol=2)
                        total_nodes_expanded += nd
                        if hit_sub is not None:
                            allocs = []
                            for xit in hit_sub:
                                ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "")
                                allocs.append((xit.idx, ax, ex))
                            commit_allocations(tid, allocs, f"T3_subset_k{min(len(hit_sub), 8)}")
                            solved_t3 = True
                            break

                        for it in cands:
                            if it.item_type not in ("ARI", "API"):
                                continue
                            tr = check_pdf_tranche(it, tgt, instal_kn, is_ret_release)
                            if tr is not None:
                                a0, e0 = apply_fx_policy(it, ccy, tr[0], tr[1])
                                commit_allocations(tid, [(it.idx, a0, e0)], "T3_pdf_tranche")
                                solved_t3 = True
                                break
                        if solved_t3:
                            break

                        for it in cands:
                            if it.item_type not in ("ARI", "API"):
                                continue
                            dc = check_discount(it, tgt, bord)
                            if dc is not None:
                                a0, e0 = apply_fx_policy(it, ccy, dc[0], dc[1])
                                commit_allocations(tid, [(it.idx, a0, e0)], "T3_discount")
                                solved_t3 = True
                                break
                        if solved_t3:
                            break

                        if side == "AR":
                            wh_cands = [it for it in cands if it.item_type == "ARI" and (it.entity in WITHHOLDING_ENTITIES or it.party_country in WITHHOLDING_COUNTRIES)]
                            for it in wh_cands:
                                wh = check_withholding(it, tgt)
                                if wh is not None:
                                    a0, e0 = apply_fx_policy(it, ccy, wh[0], wh[1])
                                    commit_allocations(tid, [(it.idx, a0, e0)], "T3_withholding")
                                    solved_t3 = True
                                    break
                            if solved_t3:
                                break
                            if len(wh_cands) >= 2:
                                for rate in WITHHOLDING_RATES:
                                    s_wh: Dict[int, ItemRec] = {}
                                    for it in wh_cands:
                                        net_w = it.total_cents - int(round(it.total_cents * rate))
                                        need = tgt - net_w
                                        if need in s_wh:
                                            i1, i2 = s_wh[need], it
                                            a1, e1 = apply_fx_policy(i1, ccy, i1.open_cents, "SHORT_WITHHOLDING")
                                            a2, e2 = apply_fx_policy(i2, ccy, i2.open_cents, "SHORT_WITHHOLDING")
                                            commit_allocations(tid, [(i1.idx, a1, e1), (i2.idx, a2, e2)], "T3_withholding_pair")
                                            solved_t3 = True
                                            break
                                        s_wh.setdefault(net_w, it)
                                    if solved_t3:
                                        break
                            if solved_t3:
                                break

                        if is_cross_border:
                            if xml_chrgs is not None:
                                hit_bc, nd = search_subset_exact(cands, tgt + xml_chrgs, max_k=4, tol=2)
                                total_nodes_expanded += nd
                                if hit_bc is not None:
                                    allocs = []
                                    for xit in hit_bc:
                                        ax, ex = apply_fx_policy(xit, ccy, xit.open_cents, "SHORT_BANK_CHARGES" if xit.item_type in ("ARI", "API") else "")
                                        allocs.append((xit.idx, ax, ex))
                                    commit_allocations(tid, allocs, "T3_xml_bank_charges")
                                    solved_t3 = True
                                    break
                            bc_hits = [
                                (it.open_cents - tgt, it)
                                for it in cands
                                if it.item_type in ("ARI", "API")
                                and check_bank_charges(it.open_cents, tgt, iccy, bdate, fx, xml_chrgs, True, has_explicit_sha)
                            ]
                            if bc_hits:
                                bc_hits.sort(key=lambda x: (x[0], x[1].issue_ord))
                                it0 = bc_hits[0][1]
                                a0, e0 = apply_fx_policy(it0, ccy, it0.open_cents, "SHORT_BANK_CHARGES")
                                commit_allocations(tid, [(it0.idx, a0, e0)], "T3_xborder_bank_charges")
                                solved_t3 = True
                                break
                    else:
                        fx_hits = [
                            (abs(it.open_cents - tgt), it)
                            for it in cands
                            if it.item_type in ("ARI", "API") and abs(it.open_cents - tgt) <= max(50, int(it.open_cents * FX_TOL_RATIO))
                        ]
                        if fx_hits:
                            fx_hits.sort(key=lambda x: (x[0], x[1].issue_ord))
                            it0 = fx_hits[0][1]
                            commit_allocations(tid, [(it0.idx, it0.open_cents, "FX_DIFFERENCE")], "T3_fx_single")
                            solved_t3 = True
                            break

                if solved_t3:
                    break

            if solved_t3:
                continue

            # 3.6 Fast O(1) DUPLICATE_PAYMENT lookup via closed_by_party_amt
            if party_conf >= 0.85:
                closed_map = closed_by_party_amt_ar if side == "AR" else closed_by_party_amt_ap
                dup_hits = []
                for pid in party_ids:
                    for raw_i in closed_map.get((pid, abs_amt), []):
                        it = items[raw_i]
                        if not it.cancelled and it.item_type in ("ARI", "API") and it.currency == ccy and it.issue_ord <= bord:
                            dup_hits.append(it)
                    if orig_amt is not None and orig_ccy:
                        for raw_i in closed_map.get((pid, orig_amt), []):
                            it = items[raw_i]
                            if not it.cancelled and it.item_type in ("ARI", "API") and it.currency == orig_ccy and it.issue_ord <= bord:
                                dup_hits.append(it)
                if dup_hits:
                    dup_hits.sort(key=lambda x: -x.issue_ord)
                    it0 = dup_hits[0]
                    commit_allocations(tid, [(it0.idx, it0.total_cents, "DUPLICATE_PAYMENT")], "T3_duplicate")
                    continue

            # 3.7 Proforma advance by party + exact amount
            if side == "AR" and party_conf >= 0.85:
                pf_hit = False
                for pid in party_ids:
                    for _pfdoc, pf_adv, pf_ccy in proformas_by_party.get(pid, []):
                        if (not pf_ccy or pf_ccy == ccy) and abs(pf_adv - abs_amt) <= 2:
                            emit_category(tid, "CUSTOMER_ADVANCE", "", "T3_proforma_party_amt")
                            pf_hit = True
                            break
                    if pf_hit:
                        break
                if pf_hit:
                    continue

            # 3.8 Safe single-open-invoice PARTIAL / OVERPAYMENT (per top group!)
            if party_conf >= 0.85 and cand_groups:
                top_open = [it for it in get_open_items(side, cand_groups[0], bord) if it.currency == ccy and it.item_type in ("ARI", "API")]
                if len(top_open) == 1:
                    it0 = top_open[0]
                    if 0 < abs_amt < it0.open_cents:
                        exc_p = "" if (is_dispute_settle or is_ret_release or (instal_kn and instal_kn[0] == instal_kn[1])) else "PARTIAL"
                        commit_allocations(tid, [(it0.idx, abs_amt, exc_p)], "T3_single_open_partial")
                        continue
                    if it0.item_type == "ARI" and it0.open_cents < abs_amt <= int(it0.open_cents * 1.25):
                        commit_allocations(tid, [(it0.idx, it0.open_cents, "OVERPAYMENT")], "T3_single_open_overpay")
                        continue
                elif len(top_open) > 1 and ("A CUENTA" in u_space or "PARTIAL" in u_space or "PARCIAL" in u_space):
                    top_open.sort(key=lambda x: (x.issue_ord, x.idx))
                    bigger = [it for it in top_open if it.open_cents > abs_amt]
                    if bigger:
                        commit_allocations(tid, [(bigger[0].idx, abs_amt, "PARTIAL")], "T3_explicit_partial")
                        continue

        # ===================================================================
        # TIER 4: Abstention (Do NOT force unrelated items — POLICIES §3!)
        # ===================================================================
        if amt > 0:
            emit_category(tid, "UNIDENTIFIED", "UNIDENTIFIED", "T4_abstain_unidentified")
        else:
            emit_category(tid, "BANK_FEES", "", "T4_abstain_debit_fallback")

    conn.close()

    neg_open = sum(1 for it in items if it.open_cents < 0)
    over_open = sum(1 for it in items if it.open_cents > it.total_cents)

    return {
        "component": comp_name,
        "entities": entities,
        "n_txns": len(txn_rows),
        "n_rows": len(out_rows),
        "rows": out_rows,
        "tier_counts": dict(tier_counts),
        "total_nodes_expanded": total_nodes_expanded,
        "avg_cand_pool": round(sum(cand_pool_sizes) / len(cand_pool_sizes), 2) if cand_pool_sizes else 0.0,
        "max_cand_pool": max(cand_pool_sizes) if cand_pool_sizes else 0,
        "neg_open_violations": neg_open,
        "over_open_violations": over_open,
        "runtime_s": round(time.time() - t_start, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    a = ap.parse_args()

    t_all = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(root, "work", f"bankrec_{a.phase}.sqlite")
    out_csv = os.path.join(root, "work", f"predictions_{a.phase}.csv.gz")
    rep_path = os.path.join(root, "work", f"solver_report_{a.phase}.json")

    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    global_pre, pre_stats = run_global_double_entry_pass(conn)
    present_ents = {r[0] for r in conn.execute("SELECT DISTINCT entity FROM bank_txns")}
    conn.close()
    print(f"[solver] Global double-entry pass: {len(global_pre):,} txns paired | {pre_stats}", flush=True)

    tasks = []
    for cname, ents in ENTITY_COMPONENTS:
        active = [e for e in ents if e in present_ents]
        if active:
            tasks.append((db_path, cname, active, global_pre))

    all_rows: List[Tuple[str, str, str, str, str]] = []
    comp_reports = []
    agg_tiers = Counter()
    total_nodes = 0
    total_txns = 0
    neg_v = 0
    over_v = 0

    if len(tasks) == 1 or a.workers <= 1:
        results = [solve_component(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
            results = list(ex.map(solve_component, tasks))

    for res in results:
        all_rows.extend(res["rows"])
        agg_tiers.update(res["tier_counts"])
        total_nodes += res["total_nodes_expanded"]
        total_txns += res["n_txns"]
        neg_v += res["neg_open_violations"]
        over_v += res["over_open_violations"]
        comp_reports.append({k: v for k, v in res.items() if k != "rows"})
        print(
            f"  [comp {res['component']:5s}] txns={res['n_txns']:7,} rows={res['n_rows']:7,} "
            f"nodes={res['total_nodes_expanded']:9,} avg_pool={res['avg_cand_pool']:5.1f} t={res['runtime_s']:5.2f}s",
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
        "total_txns": total_txns,
        "total_rows": len(all_rows),
        "total_runtime_s": total_s,
        "write_s": write_s,
        "peak_rss_mb_main": peak_rss_mb,
        "global_pre_stats": pre_stats,
        "tier_counts": dict(agg_tiers.most_common()),
        "total_search_nodes": total_nodes,
        "accounting_consistency": {
            "negative_open_balance_violations": neg_v,
            "exceeds_total_violations": over_v,
        },
        "components": comp_reports,
        "output_file": out_csv,
    }
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[solver] DONE phase={a.phase}: {total_txns:,} txns -> {len(all_rows):,} rows in {total_s}s | PeakRSS={peak_rss_mb} MB -> {out_csv}", flush=True)
    print(f"[solver] Top tiers: {agg_tiers.most_common(15)}", flush=True)


if __name__ == "__main__":
    main()
