"""Stage 1-3: Bulk-process all original financial documents into an indexed SQLite database.

Strictly isolated from ground truth (never opens golden_allocations.csv.gz).
Supports --phase sample and --phase train.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import re
import resource
import sqlite3
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from utils import (
    MONTH_MAP,
    digits_only,
    extract_pdf_pages,
    norm_alnum,
    norm_name,
    parse_cents,
    parse_date_iso,
    stitch_n43,
    strip_accents,
)

# ---------------------------------------------------------------------------
# PDF fact extraction worker (pure Python, ReportLab stream decoder)
# ---------------------------------------------------------------------------

_RE_REPLACES = re.compile(
    r"(?:cancels and replaces invoice|anula y sustituye a la factura)\s+([A-Z0-9][A-Z0-9/\-]{3,})",
    re.I,
)
_RE_CANCELS = re.compile(
    r"(?:CANCELLING OF INVOICE N[º°o\.]*|Abono por anulaci[oó]n total de la factura)\s+([A-Z0-9][A-Z0-9/\-]{3,})",
    re.I,
)
_RE_INSTAL = re.compile(
    r"(?:Payment terms:\s*(\d+)\s*instalments\s+at|Forma de pago:\s*(\d+)\s*vencimientos\s+a)\s*([0-9/]+)\s*(?:days|d[ií]as)\s*\(([^)]+)\)",
    re.I,
)
_RE_RETENTION_EN = re.compile(
    r"Retention\s+(\d+(?:[.,]\d+)?)\s*%\s*\(([0-9., ]+)\s+([A-Z]{3})\)\s+withheld until final acceptance\s*\((\d{2}/\d{2}/\d{4})\)\.\s*Amount payable at due date:\s*([0-9., ]+)\s+([A-Z]{3})",
    re.I,
)
_RE_RETENTION_ES = re.compile(
    r"Retenci[oó]n en garant[ií]a del\s+(\d+(?:[.,]\d+)?)\s*%\s*\(([0-9., ]+)\s+([A-Z]{3})\),\s*liberable a la recepci[oó]n definitiva\s*\((\d{2}/\d{2}/\d{4})\)\.\s*Importe a pagar al vencimiento:\s*([0-9., ]+)\s+([A-Z]{3})",
    re.I,
)
_RE_ADVANCE_EN = re.compile(
    r"Less advance received against proforma\s+([A-Z0-9/\-]+):\s*([0-9., ]+)\s+([A-Z]{3})\.\s*Net amount due\s+([0-9., ]+)\s+([A-Z]{3})",
    re.I,
)
_RE_ADVANCE_ES = re.compile(
    r"A deducir anticipo recibido seg[uú]n proforma\s+([A-Z0-9/\-]+)\s+de\s+([0-9., ]+)\s+([A-Z]{3})\.\s*Importe neto a pagar\s+([0-9., ]+)\s+([A-Z]{3})",
    re.I,
)
_RE_SVC_MONTH = re.compile(
    r"(?:Maintenance and service fee for the month of|Cuota de mantenimiento y servicio t[eé]cnico correspondiente a)\s+([A-Za-zÁÉÍÓÚáéíóúÑñçÇ]+)\s+(20\d{2})",
    re.I,
)
_RE_FACTOR = re.compile(
    r"(?:has been assigned to|ha sido cedido a)\s+([^.]+?)\.",
    re.I,
)
_RE_NEW_IBAN_SUP = re.compile(
    r"(?:from|a partir del)\s+(\d{2}/\d{2}/\d{4}).*?(?:New IBAN|Nuevo IBAN)\s+([A-Z]{2}\d{2}[A-Z0-9]{10,30})",
    re.I,
)
_RE_NOTICE_IBAN = re.compile(
    r"(?:from|a partir del)\s+(\d{2}/\d{2}/\d{4}).*?(?:account|cuenta)\s+([A-Z]{2}\d{2}[A-Z0-9]{10,30}).*?(?:replacing|in place of|previous|sustituci[oó]n de la anterior)\s+(?:account\s+)?([A-Z]{2}\d{2}[A-Z0-9]{10,30})",
    re.I,
)
_RE_ANY_IBAN = re.compile(r"\b([A-Z]{2}\d{2}[A-Z0-9]{12,30})\b")
_RE_DATE_DMY = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
_RE_PROFORMA_ORDER = re.compile(r"Order total\s+([0-9., ]+)\s+([A-Z]{3})|Importe total del pedido\s+([0-9., ]+)\s+([A-Z]{3})", re.I)
_RE_TOTAL_LINE = re.compile(r"(?:TOTAL|GESAMT|TOTALE|SUMA|IMPORTE TOTAL)[^0-9]*([0-9., ]+)\s+([A-Z]{3})", re.I)


def _parse_pdf_chunk(args: Tuple[str, List[Tuple[str, str, str, str, str, str]]]) -> List[Tuple]:
    pdf_root, rows = args
    out = []
    for rel_file, doc_type, doc_num, entity, party_id, doc_date in rows:
        path = os.path.join(pdf_root, rel_file)
        try:
            raw = open(path, "rb").read()
            pages = extract_pdf_pages(raw)
        except Exception:
            out.append((rel_file, doc_type, doc_num, norm_alnum(doc_num), entity, party_id, doc_date,
                        "", "", "", "", None, None, "", None, "", None, None, "", "", "", "", "", None, None, "", 0))
            continue

        # Join left-side narrative lines smoothly to survive line wrapping, AND keep full text
        full_lines = []
        left_lines = []
        for page in pages:
            for _y, spans in page:
                joined = " ".join(t for _, t in spans)
                if "Documento sintético" in joined or "Synthetic test" in joined:
                    continue
                full_lines.append(joined)
                # Keep left-column description/note spans (x < 300) for clean wrapped-clause stitching
                left_part = " ".join(t for x, t in spans if x < 310)
                if left_part:
                    left_lines.append(left_part)

        full_text = " ".join(full_lines)
        left_text = " ".join(left_lines)
        text = left_text + " || " + full_text

        replaces_doc = ""
        cancels_doc = ""
        service_month = ""
        instalments_json = ""
        ret_pct = None
        ret_cents = None
        ret_date = ""
        ret_due_cents = None
        adv_pf = ""
        adv_cents = None
        net_due_cents = None
        cn_disp = ""
        factor_name = ""
        new_iban = ""
        old_iban = ""
        iban_eff = ""
        pf_adv_cents = None
        pf_ord_cents = None
        pf_ccy = ""

        # 1. Replaces / Cancels
        m = _RE_REPLACES.search(text)
        if m:
            replaces_doc = norm_alnum(m.group(1))
        m = _RE_CANCELS.search(text)
        if m:
            cancels_doc = norm_alnum(m.group(1))
            cn_disp = "CANCEL"

        # 2. Instalments
        m = _RE_INSTAL.search(left_text) or _RE_INSTAL.search(full_text)
        if m:
            days_list = [int(d) for d in m.group(3).split("/") if d.isdigit()]
            amt_part = re.sub(r"[A-Z]{3}\s*$", "", m.group(4).strip()).strip()
            amts = [parse_cents(a) for a in amt_part.split("/")]
            if days_list and amts and all(a is not None for a in amts):
                sched = [[days_list[i] if i < len(days_list) else 0, amts[i]] for i in range(len(amts))]
                instalments_json = json.dumps(sched)

        # 3. Guarantee retention
        m = _RE_RETENTION_EN.search(left_text) or _RE_RETENTION_ES.search(left_text) or _RE_RETENTION_EN.search(full_text) or _RE_RETENTION_ES.search(full_text)
        if m:
            ret_pct = float(m.group(1).replace(",", "."))
            ret_cents = parse_cents(m.group(2))
            ret_date = parse_date_iso(m.group(4))
            ret_due_cents = parse_cents(m.group(5))

        # 4. Advance deduction (proforma)
        m = _RE_ADVANCE_EN.search(left_text) or _RE_ADVANCE_ES.search(left_text) or _RE_ADVANCE_EN.search(full_text) or _RE_ADVANCE_ES.search(full_text)
        if m:
            adv_pf = norm_alnum(m.group(1))
            adv_cents = parse_cents(m.group(2))
            net_due_cents = parse_cents(m.group(4))

        # 5. Service month
        m = _RE_SVC_MONTH.search(left_text) or _RE_SVC_MONTH.search(full_text)
        if m:
            mo_key = strip_accents(m.group(1)).upper()
            mo_num = MONTH_MAP.get(mo_key)
            if mo_num:
                service_month = f"{int(m.group(2)):04d}-{mo_num:02d}"

        # 6. Credit note disposition
        low = text.lower()
        if doc_type in ("credit_note", "supplier_credit_note") and not cn_disp:
            if any(k in low for k in ["to be offset", "deducted from your next payment", "se compensar", "compensará"]):
                cn_disp = "OFFSET"
            elif any(k in low for k in ["will be paid to your bank", "se abonar", "abonará por transferencia"]):
                cn_disp = "PAYOUT"
            elif any(k in low for k in ["will be refunded", "reembolsado mediante transferencia"]):
                cn_disp = "REFUND"

        # 7. Factoring / confirming assignment
        if doc_type == "supplier_invoice":
            m = _RE_FACTOR.search(left_text) or _RE_FACTOR.search(full_text)
            if m:
                factor_name = m.group(1).strip()

        # 8. Bank account change / New IBAN
        if doc_type == "bank_account_notice":
            m = _RE_NOTICE_IBAN.search(left_text) or _RE_NOTICE_IBAN.search(full_text)
            if m:
                iban_eff = parse_date_iso(m.group(1))
                new_iban = m.group(2).upper()
                old_iban = m.group(3).upper()
            else:
                ibans = _RE_ANY_IBAN.findall(full_text)
                if len(ibans) >= 2:
                    new_iban, old_iban = ibans[0].upper(), ibans[1].upper()
                elif len(ibans) == 1:
                    new_iban = ibans[0].upper()
                dm = _RE_DATE_DMY.findall(full_text)
                if len(dm) >= 2:
                    iban_eff = parse_date_iso(dm[1])
        elif doc_type == "supplier_invoice":
            m = _RE_NEW_IBAN_SUP.search(left_text) or _RE_NEW_IBAN_SUP.search(full_text)
            if m:
                iban_eff = parse_date_iso(m.group(1))
                new_iban = m.group(2).upper()

        # 9. Proforma amounts
        if doc_type == "proforma":
            m = _RE_PROFORMA_ORDER.search(full_text)
            if m:
                pf_ord_cents = parse_cents(m.group(1) or m.group(3))
                pf_ccy = (m.group(2) or m.group(4) or "").upper()
            # Advance amount is the document total line (GESAMT / TOTAL / TOTAL TTC)
            for line in reversed(full_lines):
                tm = _RE_TOTAL_LINE.search(line)
                if tm and "Order total" not in line and "total del pedido" not in line.lower():
                    pf_adv_cents = parse_cents(tm.group(1))
                    if not pf_ccy:
                        pf_ccy = tm.group(2).upper()
                    break

        out.append((
            rel_file, doc_type, doc_num, norm_alnum(doc_num), entity, party_id, doc_date,
            replaces_doc, cancels_doc, service_month, instalments_json,
            ret_pct, ret_cents, ret_date, ret_due_cents,
            adv_pf, adv_cents, net_due_cents, cn_disp, factor_name,
            new_iban, old_iban, iban_eff, pf_adv_cents, pf_ord_cents, pf_ccy, 1
        ))
    return out


# ---------------------------------------------------------------------------
# Remittance advice extraction worker (CSV, TXT, PDF, XLSX)
# ---------------------------------------------------------------------------

_RE_TXT_SUBJ = re.compile(r"Subject:\s*(?:Payment advice|Aviso de pago)\s+(\S+)", re.I)
_RE_TXT_EN = re.compile(r"payment of\s+([0-9., ]+)\s+([A-Z]{3})\s+on\s+(\d{2}/\d{2}/\d{4})", re.I)
_RE_TXT_ES = re.compile(r"importe de\s+([0-9., ]+)\s+([A-Z]{3})\s+con fecha\s+(\d{2}/\d{2}/\d{4})", re.I)
_RE_TXT_LINE = re.compile(
    r"^\s+([A-Z0-9][A-Z0-9/\-]{2,})\s+(\d{2}/\d{2}/\d{2,4})\s+([-+]?[0-9.,]+)(?:\s+([-+]?[0-9.,]+)\s*(.*?))?\s*$",
    re.I,
)
_RE_PDF_RA_AMT = re.compile(r"^([0-9., ]+)\s+([A-Z]{3})$")
_RE_PDF_RA_DED = re.compile(r"^([-+]?[0-9.,]+)(?:\s+(.+))?$")


def _parse_ra_chunk(args: Tuple[str, List[Tuple[int, str, str, str, str, str]]]) -> Tuple[List[Tuple], List[Tuple]]:
    ra_root, rows = args
    headers_out = []
    lines_out = []

    for ra_id, rel_file, entity, payer_name, recv_date, fmt in rows:
        path = os.path.join(ra_root, rel_file)
        pay_ref = ""
        pay_date = ""
        ccy = ""
        hdr_total = None
        parsed_lines: List[Tuple[str, str, Optional[int], int, str, int, str]] = []
        ok = 1

        try:
            if fmt == "csv":
                raw_lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
                if raw_lines:
                    delim = ";" if raw_lines[0].count(";") > raw_lines[0].count(",") else ","
                    meta = next(csv.reader([raw_lines[0]], delimiter=delim))
                    # payment_ref,<ref>,payment_date,<date>,currency,<ccy>
                    for j in range(0, len(meta) - 1, 2):
                        k = meta[j].strip().lower()
                        v = meta[j + 1].strip()
                        if "ref" in k:
                            pay_ref = v
                        elif "date" in k or "fecha" in k:
                            pay_date = parse_date_iso(v)
                        elif "cur" in k or "div" in k or "mon" in k:
                            ccy = v.upper()
                    for row in csv.reader(raw_lines[2:], delimiter=delim):
                        if not row or len(row) < 6:
                            continue
                        doc = row[0].strip()
                        if not doc or doc.upper() == "TOTAL":
                            if doc.upper() == "TOTAL":
                                hdr_total = parse_cents(row[5])
                            continue
                        ddate = parse_date_iso(row[1])
                        gross = parse_cents(row[2])
                        ded = parse_cents(row[3]) or 0
                        reason = row[4].strip()
                        paid = parse_cents(row[5])
                        order = norm_alnum(row[6]) if len(row) > 6 else ""
                        if paid is None and gross is not None:
                            paid = gross + ded
                        if paid is not None:
                            parsed_lines.append((doc, ddate, gross, ded, reason, paid, order))

            elif fmt == "txt":
                txt = open(path, encoding="utf-8", errors="replace").read()
                m = _RE_TXT_SUBJ.search(txt)
                if m:
                    pay_ref = m.group(1).strip()
                m_en = _RE_TXT_EN.search(txt)
                m_es = _RE_TXT_ES.search(txt)
                if m_en:
                    hdr_total = parse_cents(m_en.group(1))
                    ccy = m_en.group(2).upper()
                    pay_date = parse_date_iso(m_en.group(3), prefer_mdy=True)
                elif m_es:
                    hdr_total = parse_cents(m_es.group(1))
                    ccy = m_es.group(2).upper()
                    pay_date = parse_date_iso(m_es.group(3), prefer_mdy=False)
                for line in txt.splitlines():
                    ml = _RE_TXT_LINE.match(line)
                    if not ml:
                        continue
                    doc = ml.group(1).strip()
                    ddate = parse_date_iso(ml.group(2), prefer_mdy=False)
                    gross = parse_cents(ml.group(3))
                    ded = parse_cents(ml.group(4)) if ml.group(4) else 0
                    reason = (ml.group(5) or "").strip()
                    if gross is not None:
                        paid = gross + (ded or 0)
                        parsed_lines.append((doc, ddate, gross, ded or 0, reason, paid, ""))

            elif fmt == "xlsx":
                with zipfile.ZipFile(path) as zf:
                    ss: List[str] = []
                    if "xl/sharedStrings.xml" in zf.namelist():
                        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                        for si in root:
                            ss.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
                    sn = [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet")][0]
                    root = ET.fromstring(zf.read(sn))
                    xrows = []
                    for row in root.iter():
                        if row.tag.endswith("}row"):
                            vals = []
                            for c in row:
                                ct = c.attrib.get("t")
                                v = None
                                for ch in c:
                                    if ch.tag.endswith("}v"):
                                        v = ch.text
                                    elif ch.tag.endswith("}is"):
                                        v = "".join(x.text or "" for x in ch.iter() if x.tag.endswith("}t"))
                                if ct == "s" and v is not None:
                                    v = ss[int(v)]
                                vals.append((v or "").strip())
                            xrows.append(vals)
                if len(xrows) >= 2 and len(xrows[1]) >= 3:
                    pay_ref = xrows[1][1]
                    pay_date = parse_date_iso(xrows[1][2])
                    if len(xrows[1]) >= 4 and len(xrows[1][3]) == 3:
                        ccy = xrows[1][3].upper()
                for row in xrows[3:]:
                    if not row:
                        continue
                    doc = row[0]
                    if not doc:
                        continue
                    if doc.upper() == "TOTAL":
                        if len(row) >= 6:
                            hdr_total = parse_cents(row[5])
                        continue
                    if len(row) < 6:
                        continue
                    ddate = parse_date_iso(row[1])
                    gross = parse_cents(row[2])
                    ded = parse_cents(row[3]) or 0
                    reason = row[4]
                    paid = parse_cents(row[5])
                    if paid is None and gross is not None:
                        paid = gross + ded
                    if paid is not None:
                        parsed_lines.append((doc, ddate, gross, ded, reason, paid, ""))

            elif fmt == "pdf":
                raw = open(path, "rb").read()
                pages = extract_pdf_pages(raw)
                in_table = False
                for pi, page in enumerate(pages):
                    for _y, spans in page:
                        joined = " ".join(t for _, t in spans)
                        if "Documento sintético" in joined or "Synthetic test" in joined:
                            continue
                        if pi == 0 and not in_table:
                            if len(spans) >= 2:
                                k = spans[0][1].strip().lower()
                                v = spans[1][1].strip()
                                if k.startswith("payment ref") or k.startswith("ref."):
                                    pay_ref = v
                                elif k in ("date", "fecha"):
                                    pay_date = parse_date_iso(v)
                                elif k in ("amount", "importe"):
                                    ma = _RE_PDF_RA_AMT.match(v)
                                    if ma:
                                        hdr_total = parse_cents(ma.group(1))
                                        ccy = ma.group(2).upper()
                            if any(w in joined for w in ("Document", "Documento")) and any(w in joined for w in ("Paid", "Pagado")):
                                in_table = True
                            continue
                        # Inside table (including continuation pages!)
                        if any(w in joined for w in ("Document", "Documento")) and any(w in joined for w in ("Paid", "Pagado")):
                            continue
                        if spans[0][1].strip().upper() == "TOTAL":
                            if len(spans) >= 2:
                                t_amt = parse_cents(spans[-1][1])
                                if t_amt is not None and hdr_total is None:
                                    hdr_total = t_amt
                            continue
                        # Map columns by x coordinate: doc (<120), date (120..220), gross (220..335), ded (335..480), paid (>=480)
                        doc = ""
                        ddate = ""
                        gross = None
                        ded = 0
                        reason = ""
                        paid = None
                        for x, t in spans:
                            t = t.strip()
                            if x < 120:
                                doc = t
                            elif x < 220:
                                ddate = parse_date_iso(t)
                            elif x < 335:
                                gross = parse_cents(t)
                            elif x < 480:
                                md = _RE_PDF_RA_DED.match(t)
                                if md:
                                    ded = parse_cents(md.group(1)) or 0
                                    reason = (md.group(2) or "").strip()
                                else:
                                    reason = t
                            else:
                                paid = parse_cents(t)
                        if doc and paid is not None:
                            parsed_lines.append((doc, ddate, gross, ded, reason, paid, ""))
        except Exception:
            ok = 0

        sum_paid = sum(x[5] for x in parsed_lines)
        if hdr_total is None and parsed_lines:
            hdr_total = sum_paid
        headers_out.append((
            ra_id, rel_file, entity, payer_name, norm_name(payer_name), recv_date, fmt,
            pay_ref, norm_alnum(pay_ref), pay_date, ccy, hdr_total, len(parsed_lines), sum_paid, ok
        ))
        for doc, ddate, gross, ded, reason, paid, order in parsed_lines:
            lines_out.append((ra_id, doc, norm_alnum(doc), ddate, gross, ded, reason, paid, order))

    return headers_out, lines_out


# ---------------------------------------------------------------------------
# Raw CAMT.053 XML enrichment worker (extracts Chrgs, RtrInf, CcyXchg, UltmtDbtr, Btch)
# ---------------------------------------------------------------------------

def _parse_camt_xml(xml_path: str) -> List[Tuple]:
    out = []
    # Extract account_id from filename: <account_id>_<YYYYMM>.xml
    bn = os.path.basename(xml_path)
    account_id = bn.rsplit("_", 1)[0]
    try:
        # Fast iterparse stripping namespaces
        for event, elem in ET.iterparse(xml_path, events=("end",)):
            if not elem.tag.endswith("}Ntry"):
                continue
            ntry_ref = ""
            chrgs_cents = None
            chrgs_ccy = ""
            chrgs_br = ""
            rtr_rsn = ""
            xchg_rate = None
            ultmt_dbtr = ""
            btch_cnt = None

            for ch in elem:
                tag = ch.tag.split("}")[-1]
                if tag == "NtryRef" and ch.text:
                    ntry_ref = ch.text.strip()
                elif tag == "NtryDtls":
                    for nd in ch:
                        ntag = nd.tag.split("}")[-1]
                        if ntag == "Btch":
                            for bch in nd:
                                if bch.tag.endswith("}NbOfTxs") and bch.text:
                                    btch_cnt = int(bch.text.strip())
                        elif ntag == "TxDtls":
                            for td in nd:
                                ttag = td.tag.split("}")[-1]
                                if ttag == "Chrgs":
                                    for rcrd in td:
                                        if rcrd.tag.endswith("}Rcrd"):
                                            for rc in rcrd:
                                                rtag = rc.tag.split("}")[-1]
                                                if rtag == "Amt" and rc.text:
                                                    chrgs_cents = parse_cents(rc.text)
                                                    chrgs_ccy = rc.attrib.get("Ccy", "")
                                                elif rtag == "Br" and rc.text:
                                                    chrgs_br = rc.text.strip()
                                elif ttag == "RtrInf":
                                    for rch in td:
                                        if rch.tag.endswith("}Rsn"):
                                            for rc in rch:
                                                if rc.tag.endswith("}Cd") and rc.text:
                                                    rtr_rsn = rc.text.strip()
                                elif ttag == "AmtDtls":
                                    for ad in td:
                                        if ad.tag.endswith("}TxAmt"):
                                            for ta in ad:
                                                if ta.tag.endswith("}CcyXchg"):
                                                    for cx in ta:
                                                        if cx.tag.endswith("}XchgRate") and cx.text:
                                                            try:
                                                                xchg_rate = float(cx.text.strip())
                                                            except ValueError:
                                                                pass
                                elif ttag == "RltdPties":
                                    for rp in td:
                                        if rp.tag.endswith("}UltmtDbtr"):
                                            for ud in rp:
                                                if ud.tag.endswith("}Nm") and ud.text:
                                                    ultmt_dbtr = ud.text.strip()
            if ntry_ref and (chrgs_cents is not None or rtr_rsn or xchg_rate is not None or ultmt_dbtr or btch_cnt is not None):
                out.append((account_id, ntry_ref, chrgs_cents, chrgs_ccy, chrgs_br, rtr_rsn, xchg_rate, ultmt_dbtr, btch_cnt))
            elem.clear()
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Database schema & build pipeline
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE entities (
    entity TEXT PRIMARY KEY,
    legal_name TEXT,
    country TEXT,
    functional_currency TEXT,
    role TEXT
);

CREATE TABLE bank_accounts (
    account_id TEXT PRIMARY KEY,
    entity TEXT,
    bank TEXT,
    bank_name TEXT,
    bic TEXT,
    currency TEXT,
    iban TEXT,
    account_number TEXT,
    purpose TEXT,
    statement_format TEXT
);

CREATE TABLE payment_terms (
    code TEXT PRIMARY KEY,
    days INTEGER,
    early_payment_discount_pct REAL,
    discount_days INTEGER,
    description TEXT
);

CREATE TABLE fx_rates (
    date TEXT,
    currency TEXT,
    units_per_eur REAL,
    source TEXT,
    PRIMARY KEY (currency, date)
);

CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    entity TEXT,
    name TEXT,
    name_norm TEXT,
    trade_name TEXT,
    trade_name_norm TEXT,
    customer_type TEXT,
    country TEXT,
    tax_id TEXT,
    iban TEXT,
    sepa_mandate_id TEXT,
    payment_terms TEXT,
    invoice_currency TEXT,
    group_id TEXT,
    parent_customer_id TEXT
);

CREATE TABLE suppliers (
    supplier_id TEXT PRIMARY KEY,
    entity TEXT,
    name TEXT,
    name_norm TEXT,
    country TEXT,
    tax_id TEXT,
    supplier_type TEXT,
    iban TEXT,
    account_number TEXT,
    payment_method TEXT,
    payment_terms TEXT,
    invoice_currency TEXT
);

CREATE TABLE bank_txns (
    bank_txn_id TEXT PRIMARY KEY,
    account_id TEXT,
    entity TEXT,
    bank TEXT,
    statement_format TEXT,
    booking_date TEXT,
    value_date TEXT,
    amount_cents INTEGER,
    currency TEXT,
    bank_code TEXT,
    bank_subcode TEXT,
    ref1 TEXT,
    ref2 TEXT,
    text TEXT,
    text_stitched TEXT,
    counterparty_name TEXT,
    counterparty_account TEXT,
    end_to_end_id TEXT,
    remittance_info TEXT,
    orig_amount_cents INTEGER,
    orig_currency TEXT,
    xml_chrgs_cents INTEGER,
    xml_chrgs_ccy TEXT,
    xml_chrgs_br TEXT,
    xml_rtr_rsn TEXT,
    xml_xchg_rate REAL,
    xml_ultmt_dbtr TEXT,
    xml_btch_cnt INTEGER
);

CREATE TABLE items (
    item_id TEXT PRIMARY KEY,
    item_type TEXT,
    side TEXT,
    entity TEXT,
    party_id TEXT,
    party_name TEXT,
    doc_num TEXT,
    doc_num_norm TEXT,
    doc_num_digits TEXT,
    issue_date TEXT,
    due_date TEXT,
    currency TEXT,
    net_cents INTEGER,
    tax_cents INTEGER,
    total_cents INTEGER,
    payment_terms TEXT,
    po_num TEXT,
    po_num_norm TEXT,
    payment_method TEXT,
    related_doc TEXT,
    related_doc_norm TEXT,
    reason TEXT
);

CREATE TABLE pdf_facts (
    file TEXT PRIMARY KEY,
    document_type TEXT,
    document_number TEXT,
    doc_num_norm TEXT,
    entity TEXT,
    party_id TEXT,
    document_date TEXT,
    replaces_doc_norm TEXT,
    cancels_doc_norm TEXT,
    service_month TEXT,
    instalments_json TEXT,
    retention_pct REAL,
    retention_cents INTEGER,
    retention_date TEXT,
    retention_due_cents INTEGER,
    advance_pf_doc TEXT,
    advance_cents INTEGER,
    net_due_cents INTEGER,
    cn_disposition TEXT,
    factor_name TEXT,
    new_iban TEXT,
    old_iban TEXT,
    iban_eff_date TEXT,
    proforma_advance_cents INTEGER,
    proforma_order_cents INTEGER,
    proforma_ccy TEXT,
    parse_ok INTEGER
);

CREATE TABLE ra_headers (
    ra_id INTEGER PRIMARY KEY,
    file TEXT,
    entity TEXT,
    payer_name TEXT,
    payer_norm TEXT,
    received_date TEXT,
    format TEXT,
    payment_ref TEXT,
    payment_ref_norm TEXT,
    payment_date TEXT,
    currency TEXT,
    header_total_cents INTEGER,
    line_count INTEGER,
    sum_paid_cents INTEGER,
    parse_ok INTEGER
);

CREATE TABLE ra_lines (
    ra_id INTEGER,
    doc_num TEXT,
    doc_num_norm TEXT,
    doc_date TEXT,
    gross_cents INTEGER,
    deduction_cents INTEGER,
    reason TEXT,
    paid_cents INTEGER,
    your_order_norm TEXT
);

CREATE TABLE dd_batches (
    batch_id TEXT,
    scheme TEXT,
    collection_date TEXT,
    account_id TEXT,
    currency TEXT,
    batch_total_cents INTEGER,
    end_to_end_id TEXT,
    mandate_id TEXT,
    debtor_name TEXT,
    debtor_iban TEXT,
    amount_cents INTEGER,
    remittance_info TEXT,
    remit_norm TEXT,
    re_presentation TEXT
);

CREATE TABLE card_settlements (
    settlement_id TEXT,
    acquirer TEXT,
    merchant_id TEXT,
    settlement_date TEXT,
    account_id TEXT,
    currency TEXT,
    order_number TEXT,
    order_norm TEXT,
    card TEXT,
    auth_code TEXT,
    operation_date TEXT,
    gross_cents INTEGER,
    fee_cents INTEGER,
    net_cents INTEGER
);

CREATE TABLE cheque_deposits (
    deposit_id TEXT,
    deposit_date TEXT,
    account_id TEXT,
    currency TEXT,
    deposit_total_cents INTEGER,
    cheque_number TEXT,
    drawer TEXT,
    amount_cents INTEGER,
    stub_reference TEXT,
    stub_norm TEXT
);

CREATE TABLE payment_runs (
    run_id TEXT,
    run_type TEXT,
    execution_date TEXT,
    debtor_account_id TEXT,
    end_to_end_id TEXT,
    beneficiary TEXT,
    beneficiary_iban TEXT,
    currency TEXT,
    transfer_amount_cents INTEGER,
    document_number TEXT,
    doc_num_norm TEXT,
    document_type TEXT,
    document_amount_cents INTEGER,
    remittance_info TEXT
);

CREATE TABLE party_ibans (
    iban TEXT,
    party_id TEXT,
    entity TEXT,
    side TEXT,
    source TEXT
);
"""

INDEX_SQL = [
    "CREATE INDEX idx_cust_ent ON customers(entity);",
    "CREATE INDEX idx_cust_iban ON customers(iban);",
    "CREATE INDEX idx_cust_mandate ON customers(sepa_mandate_id);",
    "CREATE INDEX idx_cust_grp ON customers(group_id);",
    "CREATE INDEX idx_sup_ent ON suppliers(entity);",
    "CREATE INDEX idx_sup_iban ON suppliers(iban);",
    "CREATE INDEX idx_bt_date ON bank_txns(booking_date, bank_txn_id);",
    "CREATE INDEX idx_bt_acct_date ON bank_txns(account_id, booking_date);",
    "CREATE INDEX idx_items_ent_party ON items(entity, party_id, side);",
    "CREATE INDEX idx_items_doc_norm ON items(entity, doc_num_norm);",
    "CREATE INDEX idx_items_po_norm ON items(entity, po_num_norm);",
    "CREATE INDEX idx_pdf_doc ON pdf_facts(entity, doc_num_norm);",
    "CREATE INDEX idx_pdf_type ON pdf_facts(document_type);",
    "CREATE INDEX idx_ra_ref ON ra_headers(entity, payment_ref_norm);",
    "CREATE INDEX idx_ra_date ON ra_headers(entity, payment_date);",
    "CREATE INDEX idx_ral_id ON ra_lines(ra_id);",
    "CREATE INDEX idx_dd_batch ON dd_batches(batch_id);",
    "CREATE INDEX idx_dd_mandate ON dd_batches(mandate_id);",
    "CREATE INDEX idx_card_acct_dt ON card_settlements(account_id, settlement_date);",
    "CREATE INDEX idx_card_sid ON card_settlements(settlement_id);",
    "CREATE INDEX idx_chq_dep ON cheque_deposits(deposit_id);",
    "CREATE INDEX idx_chq_num ON cheque_deposits(cheque_number);",
    "CREATE INDEX idx_pr_run ON payment_runs(run_id);",
    "CREATE INDEX idx_pr_e2e ON payment_runs(end_to_end_id);",
    "CREATE INDEX idx_piban ON party_ibans(iban);",
]


def _batched_insert(cur: sqlite3.Cursor, sql: str, rows_iter, batch_size: int = 50000) -> int:
    buf = []
    total = 0
    for r in rows_iter:
        buf.append(r)
        if len(buf) >= batch_size:
            cur.executemany(sql, buf)
            total += len(buf)
            buf.clear()
    if buf:
        cur.executemany(sql, buf)
        total += len(buf)
    return total


def build_database(phase: str, data_dir: str, masters_dir: str, db_path: str, workers: int) -> Dict[str, Any]:
    t_start = time.time()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA journal_mode = MEMORY;")
    cur.execute("PRAGMA temp_store = MEMORY;")
    cur.execute("PRAGMA cache_size = -200000;")  # ~200 MB page cache
    cur.executescript(SCHEMA_SQL)
    conn.commit()

    report: Dict[str, Any] = {"phase": phase, "workers": workers, "stages": {}, "counts": {}}

    # ---- Stage A: Masters ----
    t0 = time.time()
    with open(os.path.join(masters_dir, "entities.csv"), encoding="utf-8") as f:
        cur.executemany(
            "INSERT INTO entities VALUES (?,?,?,?,?)",
            [(r["entity"], r["legal_name"], r["country"], r["functional_currency"], r["role"]) for r in csv.DictReader(f)],
        )
    with open(os.path.join(masters_dir, "bank_accounts.csv"), encoding="utf-8") as f:
        cur.executemany(
            "INSERT INTO bank_accounts VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(r["account_id"], r["entity"], r["bank"], r["bank_name"], r["bic"], r["currency"],
              norm_alnum(r["iban"]), norm_alnum(r["account_number"]), r["purpose"], r["statement_format"])
             for r in csv.DictReader(f)],
        )
    with open(os.path.join(masters_dir, "payment_terms.csv"), encoding="utf-8") as f:
        cur.executemany(
            "INSERT INTO payment_terms VALUES (?,?,?,?,?)",
            [(r["code"], int(r["days"]) if r["days"] else 0,
              float(r["early_payment_discount_pct"]) if r["early_payment_discount_pct"] else 0.0,
              int(r["discount_days"]) if r["discount_days"] else 0,
              r["description"]) for r in csv.DictReader(f)],
        )
    with open(os.path.join(masters_dir, "fx_rates.csv"), encoding="utf-8") as f:
        cur.executemany(
            "INSERT INTO fx_rates VALUES (?,?,?,?)",
            [(r["date"], r["currency"], float(r["units_per_eur"]), r["source"]) for r in csv.DictReader(f)],
        )

    iban_rows: List[Tuple[str, str, str, str, str]] = []
    with open(os.path.join(masters_dir, "customers.csv"), encoding="utf-8") as f:
        crows = []
        for r in csv.DictReader(f):
            ib = norm_alnum(r["iban"])
            crows.append((
                r["customer_id"], r["entity"], r["name"], norm_name(r["name"]),
                r["trade_name"], norm_name(r["trade_name"]), r["customer_type"],
                r["country"], r["tax_id"], ib, r["sepa_mandate_id"],
                r["payment_terms"], r["invoice_currency"], r["group_id"], r["parent_customer_id"]
            ))
            if ib:
                iban_rows.append((ib, r["customer_id"], r["entity"], "AR", "master"))
        cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", crows)

    with open(os.path.join(masters_dir, "suppliers.csv"), encoding="utf-8") as f:
        srows = []
        for r in csv.DictReader(f):
            ib = norm_alnum(r["iban"])
            ac = norm_alnum(r["account_number"])
            srows.append((
                r["supplier_id"], r["entity"], r["name"], norm_name(r["name"]),
                r["country"], r["tax_id"], r["supplier_type"], ib, ac,
                r["payment_method"], r["payment_terms"], r["invoice_currency"]
            ))
            if ib:
                iban_rows.append((ib, r["supplier_id"], r["entity"], "AP", "master"))
            if ac:
                iban_rows.append((ac, r["supplier_id"], r["entity"], "AP", "master_acct"))
        cur.executemany("INSERT INTO suppliers VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", srows)
    conn.commit()
    report["stages"]["masters_s"] = round(time.time() - t0, 2)
    print(f"[build_db] Masters loaded in {report['stages']['masters_s']}s", flush=True)

    # ---- Stage B: Raw CAMT.053 XML enrichment ----
    t0 = time.time()
    xml_files = sorted(
        p for p in glob.glob(os.path.join(data_dir, "bank_statements", "*", "*.xml"))
        if not os.path.basename(p).startswith("._")
    )
    xml_meta: Dict[Tuple[str, str], Tuple] = {}
    if xml_files:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for chunk in ex.map(_parse_camt_xml, xml_files, chunksize=8):
                for rec in chunk:
                    xml_meta[(rec[0], rec[1])] = rec[2:]
    report["stages"]["camt_xml_s"] = round(time.time() - t0, 2)
    report["counts"]["camt_xml_files"] = len(xml_files)
    report["counts"]["camt_xml_enriched_txns"] = len(xml_meta)
    print(f"[build_db] CAMT.053 XMLs ({len(xml_files)} files, {len(xml_meta):,} enriched txns) in {report['stages']['camt_xml_s']}s", flush=True)

    # ---- Stage C: Bank transactions ----
    t0 = time.time()
    def _bt_gen():
        with gzip.open(os.path.join(data_dir, "bank_transactions.csv.gz"), "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                xm = xml_meta.get((r["account_id"], r["ref1"]))
                if xm is None:
                    xm = (None, "", "", "", None, "", None)
                txt = r["text"]
                yield (
                    r["bank_txn_id"], r["account_id"], r["entity"], r["bank"], r["statement_format"],
                    r["booking_date"], r["value_date"], parse_cents(r["amount"]) or 0, r["currency"],
                    r["bank_code"], r["bank_subcode"], r["ref1"], r["ref2"], txt, stitch_n43(txt),
                    r["counterparty_name"], norm_alnum(r["counterparty_account"]),
                    r["end_to_end_id"], r["remittance_info"],
                    parse_cents(r["orig_amount"]), r["orig_currency"],
                    xm[0], xm[1], xm[2], xm[3], xm[4], xm[5], xm[6],
                )
    n_bt = _batched_insert(cur, "INSERT INTO bank_txns VALUES (" + ",".join(["?"] * 28) + ")", _bt_gen())
    conn.commit()
    xml_meta.clear()
    report["stages"]["bank_txns_s"] = round(time.time() - t0, 2)
    report["counts"]["bank_txns"] = n_bt
    print(f"[build_db] Bank txns ({n_bt:,}) in {report['stages']['bank_txns_s']}s", flush=True)

    # ---- Stage D: Open items (AR, AP, Credit Notes) ----
    t0 = time.time()
    def _items_gen():
        with gzip.open(os.path.join(data_dir, "ar_invoices.csv.gz"), "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dn = r["document_number"]
                yield (
                    r["item_id"], "ARI", "AR", r["entity"], r["customer_id"], r["customer_name"],
                    dn, norm_alnum(dn), digits_only(dn), r["issue_date"], r["due_date"], r["currency"],
                    parse_cents(r["net_amount"]) or 0, parse_cents(r["tax_amount"]) or 0,
                    parse_cents(r["total_amount"]) or 0, r["payment_terms"],
                    r["customer_po"], norm_alnum(r["customer_po"]), r["payment_method"], "", "", ""
                )
        with gzip.open(os.path.join(data_dir, "ap_invoices.csv.gz"), "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dn = r["supplier_invoice_number"]
                yield (
                    r["item_id"], "API", "AP", r["entity"], r["supplier_id"], r["supplier_name"],
                    dn, norm_alnum(dn), digits_only(dn), r["issue_date"], r["due_date"], r["currency"],
                    parse_cents(r["net_amount"]) or 0, parse_cents(r["tax_amount"]) or 0,
                    parse_cents(r["total_amount"]) or 0, r["payment_terms"],
                    r["our_po"], norm_alnum(r["our_po"]), r["payment_method"], "", "", ""
                )
        with gzip.open(os.path.join(data_dir, "credit_notes.csv.gz"), "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dn = r["document_number"]
                side = r["side"].upper()
                itype = "ARC" if side == "AR" else "APC"
                rel = r["related_document"]
                yield (
                    r["item_id"], itype, side, r["entity"], r["party_id"], r["party_name"],
                    dn, norm_alnum(dn), digits_only(dn), r["issue_date"], "", r["currency"],
                    parse_cents(r["net_amount"]) or 0, parse_cents(r["tax_amount"]) or 0,
                    parse_cents(r["total_amount"]) or 0, "", "", "", "",
                    rel, norm_alnum(rel), r["reason"]
                )
    n_items = _batched_insert(cur, "INSERT INTO items VALUES (" + ",".join(["?"] * 22) + ")", _items_gen())
    conn.commit()
    report["stages"]["items_s"] = round(time.time() - t0, 2)
    report["counts"]["items"] = n_items
    print(f"[build_db] Open items ({n_items:,}) in {report['stages']['items_s']}s", flush=True)

    # ---- Stage E: Bulk PDF extraction (parallel) ----
    t0 = time.time()
    pdf_root = os.path.join(data_dir, "pdfs")
    with open(os.path.join(pdf_root, "index.csv"), encoding="utf-8") as f:
        pdf_meta = [
            (r["file"], r["document_type"], r["document_number"], r["entity"], r["party_id"], r["document_date"])
            for r in csv.DictReader(f)
        ]
    chunk_sz = max(200, len(pdf_meta) // (workers * 8) + 1)
    pdf_chunks = [(pdf_root, pdf_meta[i:i + chunk_sz]) for i in range(0, len(pdf_meta), chunk_sz)]
    pdf_clause_stats = Counter()
    n_pdf = 0
    n_pdf_ok = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res_chunk in ex.map(_parse_pdf_chunk, pdf_chunks):
            cur.executemany("INSERT INTO pdf_facts VALUES (" + ",".join(["?"] * 27) + ")", res_chunk)
            for row in res_chunk:
                n_pdf += 1
                n_pdf_ok += row[26]
                if row[7]: pdf_clause_stats["replaces_doc"] += 1
                if row[8]: pdf_clause_stats["cancels_doc"] += 1
                if row[9]: pdf_clause_stats["service_month"] += 1
                if row[10]: pdf_clause_stats["instalments"] += 1
                if row[12] is not None: pdf_clause_stats["retention"] += 1
                if row[15]: pdf_clause_stats["advance_deduction"] += 1
                if row[18]: pdf_clause_stats[f"cn_{row[18]}"] += 1
                if row[19]: pdf_clause_stats["factoring"] += 1
                if row[20]:
                    pdf_clause_stats["new_iban"] += 1
                    side = "AR" if row[1] == "bank_account_notice" else "AP"
                    iban_rows.append((row[20], row[5], row[4], side, f"pdf_{row[1]}"))
                if row[21]:
                    side = "AR" if row[1] == "bank_account_notice" else "AP"
                    iban_rows.append((row[21], row[5], row[4], side, f"pdf_{row[1]}_old"))
                if row[23] is not None: pdf_clause_stats["proforma_parsed"] += 1
    conn.commit()
    report["stages"]["pdfs_s"] = round(time.time() - t0, 2)
    report["counts"]["pdfs_total"] = n_pdf
    report["counts"]["pdfs_ok"] = n_pdf_ok
    report["counts"]["pdf_clauses"] = dict(pdf_clause_stats)
    print(f"[build_db] PDFs ({n_pdf_ok:,}/{n_pdf:,}) in {report['stages']['pdfs_s']}s | clauses={dict(pdf_clause_stats)}", flush=True)

    # ---- Stage F: Bulk Remittance Advice extraction (parallel) ----
    t0 = time.time()
    ra_root = os.path.join(data_dir, "remittance_advices")
    with open(os.path.join(ra_root, "index.csv"), encoding="utf-8") as f:
        ra_meta = [
            (idx + 1, r["file"], r["entity"], r["payer_name"], r["received_date"], r["format"])
            for idx, r in enumerate(csv.DictReader(f))
        ]
    ra_chunk_sz = max(100, len(ra_meta) // (workers * 8) + 1)
    ra_chunks = [(ra_root, ra_meta[i:i + ra_chunk_sz]) for i in range(0, len(ra_meta), ra_chunk_sz)]
    n_ra = 0
    n_ra_ok = 0
    n_ra_conserved = 0
    n_ra_lines = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for hdrs, lns in ex.map(_parse_ra_chunk, ra_chunks):
            cur.executemany("INSERT INTO ra_headers VALUES (" + ",".join(["?"] * 15) + ")", hdrs)
            cur.executemany("INSERT INTO ra_lines VALUES (" + ",".join(["?"] * 9) + ")", lns)
            for h in hdrs:
                n_ra += 1
                n_ra_ok += h[14]
                if h[11] is not None and h[12] > 0 and abs(h[11] - h[13]) <= 5:
                    n_ra_conserved += 1
            n_ra_lines += len(lns)
    conn.commit()
    report["stages"]["remittance_advices_s"] = round(time.time() - t0, 2)
    report["counts"]["ra_headers"] = n_ra
    report["counts"]["ra_ok"] = n_ra_ok
    report["counts"]["ra_conserved"] = n_ra_conserved
    report["counts"]["ra_lines"] = n_ra_lines
    print(f"[build_db] RAs ({n_ra_ok:,}/{n_ra:,}, conserved={n_ra_conserved:,}, lines={n_ra_lines:,}) in {report['stages']['remittance_advices_s']}s", flush=True)

    # ---- Stage G: Batch / channel CSVs ----
    t0 = time.time()
    def _csv_dir_gen(subdir: str, row_fn):
        files = sorted(
            p for p in glob.glob(os.path.join(data_dir, subdir, "*.csv"))
            if not os.path.basename(p).startswith("._")
        )
        for p in files:
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    yield row_fn(r)

    n_dd = _batched_insert(
        cur,
        "INSERT INTO dd_batches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        _csv_dir_gen(
            "direct_debit_batches",
            lambda r: (
                r["batch_id"], r["scheme"], r["collection_date"], r["account_id"], r["currency"],
                parse_cents(r["batch_total"]) or 0, r["end_to_end_id"], r["mandate_id"],
                r["debtor_name"], norm_alnum(r["debtor_iban"]), parse_cents(r["amount"]) or 0,
                r["remittance_info"], norm_alnum(r["remittance_info"]), r["re_presentation"],
            ),
        ),
    )
    n_card = _batched_insert(
        cur,
        "INSERT INTO card_settlements VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        _csv_dir_gen(
            "card_settlements",
            lambda r: (
                r["settlement_id"], r["acquirer"], r["merchant_id"], r["settlement_date"],
                r["account_id"], r["currency"], r["order_number"], norm_alnum(r["order_number"]),
                r["card"], r["auth_code"], r["operation_date"],
                parse_cents(r["gross"]) or 0, parse_cents(r["fee"]) or 0, parse_cents(r["net"]) or 0,
            ),
        ),
    )
    n_chq = _batched_insert(
        cur,
        "INSERT INTO cheque_deposits VALUES (?,?,?,?,?,?,?,?,?,?)",
        _csv_dir_gen(
            "cheque_deposits",
            lambda r: (
                r["deposit_id"], r["deposit_date"], r["account_id"], r["currency"],
                parse_cents(r["deposit_total"]) or 0, r["cheque_number"], r["drawer"],
                parse_cents(r["amount"]) or 0, r["stub_reference"], norm_alnum(r["stub_reference"]),
            ),
        ),
    )
    n_pr = _batched_insert(
        cur,
        "INSERT INTO payment_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        _csv_dir_gen(
            "payment_runs",
            lambda r: (
                r["run_id"], r["run_type"], r["execution_date"], r["debtor_account_id"],
                r["end_to_end_id"], r["beneficiary"], norm_alnum(r["beneficiary_iban"]),
                r["currency"], parse_cents(r["transfer_amount"]) or 0,
                r["document_number"], norm_alnum(r["document_number"]),
                r["document_type"], parse_cents(r["document_amount"]) or 0, r["remittance_info"],
            ),
        ),
    )
    # Deduplicate party_ibans
    cur.executemany("INSERT INTO party_ibans VALUES (?,?,?,?,?)", list(set(iban_rows)))
    conn.commit()
    report["stages"]["batches_s"] = round(time.time() - t0, 2)
    report["counts"]["dd_batches"] = n_dd
    report["counts"]["card_settlements"] = n_card
    report["counts"]["cheque_deposits"] = n_chq
    report["counts"]["payment_runs"] = n_pr
    report["counts"]["party_ibans"] = len(set(iban_rows))
    print(f"[build_db] Batches (DD={n_dd:,}, Card={n_card:,}, Chq={n_chq:,}, PR={n_pr:,}) in {report['stages']['batches_s']}s", flush=True)

    # ---- Stage H: Build Indexes ----
    t0 = time.time()
    for sql in INDEX_SQL:
        cur.execute(sql)
    cur.execute("ANALYZE;")
    conn.commit()
    conn.close()
    report["stages"]["indexes_s"] = round(time.time() - t0, 2)
    report["total_s"] = round(time.time() - t_start, 2)
    report["db_size_mb"] = round(os.path.getsize(db_path) / (1024 * 1024), 2)
    # macOS ru_maxrss is in bytes
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    print(f"[build_db] Indexes built in {report['stages']['indexes_s']}s | TOTAL={report['total_s']}s | DB={report['db_size_mb']} MB | PeakRSS={report['peak_rss_mb']} MB", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sample", "train"], required=True)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    masters_dir = os.path.join(root, "bankrec-docs-and-masters", "masters")
    data_dir = os.path.join(root, "bankrec-docs-and-masters", "sample") if a.phase == "sample" else os.path.join(root, "train")
    db_path = os.path.join(root, "work", f"bankrec_{a.phase}.sqlite")
    rep_path = os.path.join(root, "work", f"build_report_{a.phase}.json")

    rep = build_database(a.phase, data_dir, masters_dir, db_path, a.workers)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[build_db] Report saved to {rep_path}")


if __name__ == "__main__":
    main()

