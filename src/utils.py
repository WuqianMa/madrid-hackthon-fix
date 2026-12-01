"""Shared deterministic parsing utilities for the Madrid Bank Reconciliation experiment.

Pure Python standard library only. Never reads ground-truth allocations.
"""
from __future__ import annotations

import base64
import re
import unicodedata
import zlib
from typing import Dict, List, Optional, Tuple

# Precompiled regexes
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^A-Z0-9 ]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)endstream", re.S)
_TEXT_RE = re.compile(rb"1 0 0 1 ([\d.-]+) ([\d.-]+) Tm \(((?:[^()\\]|\\.)*)\) Tj", re.S)
_DIGITS_RE = re.compile(r"\d+")

LEGAL_SUFFIXES = {
    "SL", "SLU", "SA", "SAU", "SCOOP", "COOP", "SRL", "SPA", "SNC", "SAS", "SARL",
    "EURL", "GMBH", "CO", "KG", "AG", "EK", "BV", "NV", "LTD", "LIMITED", "LLP",
    "PLC", "INC", "LLC", "CORP", "PTY", "SP", "ZOO", "SPZOO", "LTDA", "EIRELI",
    "SDE", "RL", "CV", "SADECV", "SDERL", "LDA", "EHIJOS", "HIJOS", "GROUP", "EFC",
    "DE", "DEL", "LA", "LAS", "LOS", "EL", "Y", "ET", "UND", "AND", "THE", "OF",
    "DU", "DES", "DA", "DO", "DOS", "DAS", "VAN", "VON", "DER", "DIE", "DEN",
}

MONTH_MAP = {
    # English
    "JANUARY": 1, "JAN": 1, "FEBRUARY": 2, "FEB": 2, "MARCH": 3, "MAR": 3,
    "APRIL": 4, "APR": 4, "MAY": 5, "JUNE": 6, "JUN": 6, "JULY": 7, "JUL": 7,
    "AUGUST": 8, "AUG": 8, "SEPTEMBER": 9, "SEP": 9, "SEPT": 9,
    "OCTOBER": 10, "OCT": 10, "NOVEMBER": 11, "NOV": 11, "DECEMBER": 12, "DEC": 12,
    # Spanish
    "ENERO": 1, "ENE": 1, "FEBRERO": 2, "MARZO": 3, "ABRIL": 4, "ABR": 4,
    "MAYO": 5, "JUNIO": 6, "JULIO": 7, "AGOSTO": 8, "AGO": 8,
    "SEPTIEMBRE": 9, "SETIEMBRE": 9, "OCTUBRE": 10, "NOVIEMBRE": 11, "DICIEMBRE": 12, "DIC": 12,
    # French
    "JANVIER": 1, "FEVRIER": 2, "MARS": 3, "AVRIL": 4, "MAI": 5, "JUIN": 6,
    "JUILLET": 7, "AOUT": 8, "SEPTEMBRE": 9, "OCTOBRE": 10, "NOVEMBRE": 11, "DECEMBRE": 12,
    # German
    "JANUAR": 1, "FEBRUAR": 2, "MARZ": 3, "MAERZ": 3, "JUNI": 6, "JULI": 7,
    "OKTOBER": 10, "DEZEMBER": 12,
    # Italian
    "GENNAIO": 1, "FEBBRAIO": 2, "APRILE": 4, "MAGGIO": 5, "GIUGNO": 6,
    "LUGLIO": 7, "SETTEMBRE": 9, "OTTOBRE": 10, "DICEMBRE": 12,
    # Portuguese
    "JANEIRO": 1, "FEVEREIRO": 2, "MARCO": 3, "MAIO": 5, "JUNHO": 6,
    "JULHO": 7, "SETEMBRO": 9, "OUTUBRO": 10, "NOVEMBRO": 11, "DEZEMBRO": 12,
    # Dutch / Polish
    "JANUARI": 1, "FEBRUARI": 2, "MAART": 3, "MEI": 5, "AUGUSTUS": 8,
    "STYCZEN": 1, "LUTY": 2, "MARZEC": 3, "KWIECIEN": 4, "CZERWIEC": 6,
    "LIPIEC": 7, "SIERPIEN": 8, "WRZESIEN": 9, "PAZDZIERNIK": 10, "LISTOPAD": 11, "GRUDZIEN": 12,
}


def strip_accents(s: str) -> str:
    if not s:
        return ""
    # Handle special letters like Ł/ł, ß
    s = s.replace("Ł", "L").replace("ł", "l").replace("ß", "SS").replace("ẞ", "SS")
    nk = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nk if not unicodedata.combining(c))


def norm_alnum(s: str) -> str:
    """Uppercase ASCII alphanumeric-only identifier (good for document numbers, IBANs, refs)."""
    if not s:
        return ""
    return _NON_ALNUM_RE.sub("", strip_accents(s).upper())


def norm_name(s: str) -> str:
    """Uppercase ASCII words separated by single spaces."""
    if not s:
        return ""
    t = _NON_ALNUM_SPACE_RE.sub(" ", strip_accents(s).upper())
    return _MULTI_SPACE_RE.sub(" ", t).strip()


def name_tokens(s: str) -> List[str]:
    """Significant tokens of a party name (dropping legal suffixes & single chars)."""
    toks = [t for t in norm_name(s).split() if len(t) >= 2 and t not in LEGAL_SUFFIXES]
    if not toks:
        toks = [t for t in norm_name(s).split() if len(t) >= 2]
    return toks


def digits_only(s: str) -> str:
    if not s:
        return ""
    return "".join(_DIGITS_RE.findall(s))


def parse_cents(s: Optional[str]) -> Optional[int]:
    """Parse EU ('1.234,56' or '1 234,56') or US ('1,234.56') or plain decimal into integer cents."""
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    # Strip currency codes or symbols if any
    t = re.sub(r"[^0-9.,\-+ ]", "", t).strip()
    if not t:
        return None
    neg = False
    if t.startswith("-"):
        neg = True
        t = t[1:].strip()
    elif t.startswith("+"):
        t = t[1:].strip()
    t = t.replace(" ", "")
    if not t:
        return None
    # Determine decimal separator
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            # EU format: 1.234,56
            t = t.replace(".", "").replace(",", ".")
        else:
            # US format: 1,234.56
            t = t.replace(",", "")
    elif "," in t:
        # Could be EU decimal (123,45) or US thousands (1,234)
        parts = t.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            t = parts[0] + "." + parts[1]
        else:
            t = t.replace(",", "")
    elif t.count(".") > 1:
        t = t.replace(".", "")
    try:
        val = int(round(float(t) * 100))
        return -val if neg else val
    except ValueError:
        return None


def parse_date_iso(s: Optional[str], prefer_mdy: bool = False) -> str:
    """Convert YYYY-MM-DD, DD/MM/YYYY, MM/DD/YYYY, DD/MM/YY into YYYY-MM-DD."""
    if not s:
        return ""
    t = s.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", t):
        return t
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$", t)
    if not m:
        return ""
    a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 100:
        y += 2000
    if prefer_mdy:
        if a <= 12 and b <= 31:
            mo, da = a, b
        else:
            da, mo = a, b
    else:
        if b <= 12 and a <= 31:
            da, mo = a, b
        else:
            mo, da = a, b
    if 1 <= mo <= 12 and 1 <= da <= 31:
        return f"{y:04d}-{mo:02d}-{da:02d}"
    return ""


def stitch_n43(text: str) -> str:
    """Stitch N43 38-char record-23 breaks (' | ') seamlessly and with space."""
    if not text or " | " not in text:
        return text or ""
    return text.replace(" | ", "")


def pdf_unescape(b: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        c = b[i]
        if c == 92 and i + 1 < n:
            nxt = b[i + 1]
            if 48 <= nxt <= 55:
                j = i + 1
                oct_digits = []
                while j < n and len(oct_digits) < 3 and 48 <= b[j] <= 55:
                    oct_digits.append(chr(b[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
                continue
            elif nxt == ord("n"):
                out.append(10)
            elif nxt == ord("r"):
                out.append(13)
            elif nxt == ord("t"):
                out.append(9)
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(c)
            i += 1
    return out.decode("cp1252", errors="replace")


def extract_pdf_pages(raw: bytes) -> List[List[Tuple[float, List[Tuple[float, str]]]]]:
    """Fast pure-Python ReportLab PDF extractor returning pages -> sorted lines (y, [(x, text), ...])."""
    pages = []
    for m in _STREAM_RE.finditer(raw):
        s = m.group(1).strip()
        if not s:
            continue
        try:
            dec = zlib.decompress(base64.a85decode(s, adobe=True))
        except Exception:
            try:
                dec = zlib.decompress(s)
            except Exception:
                dec = s
        by_y: Dict[float, List[Tuple[float, str]]] = {}
        for tm in _TEXT_RE.finditer(dec):
            x = float(tm.group(1))
            y = round(float(tm.group(2)), 1)
            txt = pdf_unescape(tm.group(3))
            by_y.setdefault(y, []).append((x, txt))
        if by_y:
            lines = [(y, sorted(v, key=lambda p: p[0])) for y, v in sorted(by_y.items(), reverse=True)]
            pages.append(lines)
    return pages


def extract_pdf_text_lines(raw: bytes) -> List[str]:
    """Flatten ReportLab PDF pages into reading-order text lines."""
    out = []
    for page in extract_pdf_pages(raw):
        for _y, spans in page:
            out.append(" ".join(t for _, t in spans))
    return out

