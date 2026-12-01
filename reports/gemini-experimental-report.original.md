# Madrid Bank Reconciliation: Independent Mathematical Formulation & 7-Stage Experimental Validation

## 1. Executive Summary & Hypothesis Verdict

This study independently tests your 7-stage hypothesis — **bulk document extraction $\rightarrow$ indexed relational database $\rightarrow$ relational retrieval $\rightarrow$ combinatorial payment/settlement search $\rightarrow$ constrained allocation without a trained candidate-ranking model** — on the original 4-year **TRAIN** dataset (`2021-07-01` to `2025-06-30`; `1,489,931` bank transactions, `5,644,153` open items, `131,637` PDFs, `50,890` remittance advices, `3,552` batch CSVs, `669` CAMT.053 XMLs) using the official deterministic scorer ([bankrec_score.py](file:///Users/q/Desktop/hackthon-try/bankrec-docs-and-masters/starter/bankrec_score.py)).

> [!IMPORTANT]
> **Headline Result (Full 4-Year TRAIN, zero ML / zero ground-truth leakage):**
> - **Official Score:** **`90.89 / 100`** (`Allocation F1 = 0.9247`, `Precision = 97.63%`, `Recall = 87.82%`, `Transaction Accuracy = 93.14%`, `Exception Macro-F1 = 0.8355`, `Amount-Weighted Accuracy = 85.56%`).
> - **Unmodified 6-Month Windows (`bankrec_score.py` verbatim):** All 8 half-year windows pass validation (`ok=True`) and score **`90.43`–`91.37`** with zero temporal drift over 4 years.
> - **Reference Baselines:** Official [starter.py](file:///Users/q/Desktop/hackthon-try/bankrec-docs-and-masters/starter/starter.py) scores **`11.28`** on `sample`; competition published baselines are **Naive $\approx 19$**, **Heuristic $\approx 61$**, **Perfect $= 100$**.

### Honest Verdict on the Hypothesis

| Question | Empirical Verdict |
| :--- | :--- |
| **Does bulk document extraction + indexed relational joins replace a trained ranker?** | **Strongly supported for ~91% of the problem.** Stripping extracted documents drops `sample` score by **`-22.13` points** (`88.91` $\rightarrow$ `66.78`). Remittance advices (`-10.20`), batch files (`-9.44`), and Stage 5 combinatorial search (`-6.02`) are the primary drivers. |
| **Does deterministic constraint solving hit a hard mathematical ceiling?** | **Yes — clearly exposed in 4 regimes:** (1) **Lagarias–Odlyzko subset-sum collision regime ($d \ge 1$)** in unreferenced multi-transfer lump sums (`ar_n_to_m` accuracy `34.26%`); (2) **unanchored excess cash** (`ar_overpayment` `51.22%`, F1 `0.569`); (3) **chronological state-drift cascades** in greedy FIFO (`ar_same_amount_fifo` `73.33%`); and (4) **abstention-induced `UNIDENTIFIED` precision dilution** (`P = 0.382`, `R = 0.956`, F1 `0.546`), which caps `Exception Macro-F1` at `0.8355`. |

---

## 2. Mathematical Formulation

### 2.1 State Space & Relational Hypergraph

Let $\mathcal{T}$ be the chronologically ordered set of bank statement lines (`1,489,931` lines) and $\mathcal{I} = \mathcal{I}_{\text{ARI}} \cup \mathcal{I}_{\text{ARC}} \cup \mathcal{I}_{\text{API}} \cup \mathcal{I}_{\text{APC}}$ the set of ERP open items (`5,644,153` items), each with integer amount $a_i \in \mathbb{Z}_{>0}$ (cents), currency $c_i$, entity $e_i$, party $p_i$, issue date $\tau_i$, due date $\delta_i$, and sign $\sigma_i \in \{+1, -1\}$ ($+1$ for invoices, $-1$ for credit notes).

Stages 1–3 materialize a relational evidence hypergraph $\mathcal{G} = (\mathcal{T} \cup \mathcal{I} \cup \mathcal{P} \cup \mathcal{D}, \mathcal{E})$ linking bank lines, items, corporate party groups $\mathcal{P}$, and extracted document hyperedges $\mathcal{D}$:
- **Double-entry bank edges** $\mathcal{E}_{\text{bank}} \subset \mathcal{T} \times \mathcal{T}$ (cash-pool sweeps, internal transfers, intercompany legs, FX deals, bank reversals).
- **Channel batch hyperedges** $\mathcal{E}_{\text{batch}}$ (SEPA direct debits, card settlements, cheque deposits, payment runs & confirming maturity groups).
- **Remittance advice hyperedges** $\mathcal{E}_{\text{RA}}$ (PDF/XLSX/CSV/TXT line-level gross/deduction/net schedules).
- **PDF contractual item annotations** (instalment schedules $\vec{s}_i$, retention $(r_i, a_i - r_i)$, advance deductions, cancellation/replacement redirects $i \rightarrow i'$, service months, factoring notices, new IBANs).
- **CAMT.053 XML enrichments** (intermediary charges `<Chrgs>`, SEPA return reason `<RtrInf>`, instructed FX `<CcyXchg>`, ultimate debtor `<UltmtDbtr>`).

### 2.2 Exact Graph-Component Decomposition

Because no valid item allocation crosses unrelated legal entities except the Spanish/Portuguese shared-treasury cluster (`ES00` holding paying AP for `ES01`/`ES02`/`PT01`), after a global $O(|\mathcal{T}|)$ double-entry pass over $\mathcal{E}_{\text{bank}}$, the remaining problem decomposes with **zero approximation loss** into **14 independent connected components**:
$$\mathcal{C} = \{\{\text{ES00, ES01, ES02, PT01}\},\; \{\text{US01}\},\; \{\text{AU01}\},\; \{\text{FR01}\},\; \{\text{CN01}\},\; \{\text{DE01}\},\; \{\text{IT01}\},\; \{\text{BR01}\},\; \{\text{MX01}\},\; \{\text{NL01}\},\; \{\text{PL01}\},\; \{\text{UK01}\},\; \{\text{CH01}\},\; \{\text{MA01}\}\}$$

### 2.3 Dynamic Ledger Constraints & Objective

Maintain dynamic open balances $b_i(t) \in [0, a_i]$ with $b_i(0) = a_i$ (and $b_i(0) = 0$ for cancelled items). For each bank transaction $t \in \mathcal{T}$ with cash magnitude $y_t = |m_t|$ (in currency $c_t$), choose either a non-item category $\gamma_t \in \Gamma$ or an allocation set $\{(i, x_{t,i}, \varepsilon_{t,i})\}_{i \in S_t}$ satisfying:

1. **Non-Over-Clearing Balance Invariant** (excluding `DUPLICATE_PAYMENT` and `RETURNED`):
   $$0 < x_{t,i} \le b_i(t^-) \quad \text{and} \quad b_i(t^+) = b_i(t^-) - x_{t,i} \ge 0$$
2. **Exact Cash Conservation (Clean Same-Currency Settlements):**
   $$\left| \sum_{i \in S_t} \sigma_i x_{t,i} - y_t \right| \le \tau_{\text{round}} \quad (\tau_{\text{round}} \le 2\text{ cents})$$
3. **Policy-Constrained Exception Equations (`POLICIES.md`):**
   - `SHORT_DISCOUNT`: $x_{t,i} = b_i(t^-)$ (full clearance) iff $y_t = a_i - \lfloor d_i a_i \rceil$ and $\text{date}_t \le \tau_i + \text{disc\_days}_i + 2$; late discounts revert to `PARTIAL` with $x_{t,i} = y_t$.
   - `SHORT_WITHHOLDING`: $x_{t,i} = b_i(t^-)$ iff party/entity is in $\{ \text{MX}, \text{BR}, \text{MA} \}$ and $y_t = a_i - \lfloor w a_i \rceil$ for statutory $w \in \{2\%, 3\%, 4\%, 5\%, 6\%, 7\%, 10\%, 15\%\}$.
   - `SHORT_BANK_CHARGES`: $x_{t,i} = b_i(t^-)$ iff cross-border transfer with charge $\Delta = a_i - y_t$ matching XML `<Chrgs>` or within policy cap (€5–€40 equivalent).
   - `FX_DIFFERENCE`: $x_{t,i} = b_i(t^-)$ in **item currency** $c_i$ when $c_t \ne c_i$ and converted cash lies within the FX band (`POLICIES §4`).
   - `UNIDENTIFIED`: Strict abstention ($\gamma_t = \text{UNIDENTIFIED}, \varepsilon_t = \text{UNIDENTIFIED}$) whenever no feasible evidence-backed solution exists (`POLICIES §3`).

### 2.4 Subset-Sum Identifiability Limit (Lagarias–Odlyzko Density)

When a transaction $t$ carries no batch, RA, or invoice reference, Stage 5 must solve a signed subset-sum problem over the $n$ open items of party group $P_t$:
$$\sum_{i \in S} \sigma_i b_i(t^-) = y_t, \qquad S \subseteq \text{Open}(P_t, t)$$
By the **Lagarias–Odlyzko density theorem**, the density $d = n / \log_2(\max_i b_i)$ governs solution uniqueness: for $d \ll 1$, an exact hit is exponentially likely to be unique; once $d \ge 1$ (since $2^n \ge \sum b_i$), the pigeonhole principle guarantees multiple spurious subsets summing to the exact same penny.

Empirical density measurements across all 4 years of TRAIN ([density_analysis_train.json](file:///Users/q/Desktop/hackthon-try/work/density_analysis_train.json), produced by [analyze_density.py](file:///Users/q/Desktop/hackthon-try/src/analyze_density.py)):

| Customer Segment | Active Customers | Total AR Invoices | Peak Monthly Invs (p50 / p90 / max) | Customers Crossing $d \ge 1$ | Why / Resolution Mechanism |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `KEY_ACCOUNT` | 186 | 1,337,083 | 158 / 524 / 931 | **100.00%** | Impossible by subset-sum; collapsed to $O(1)$ exact joins via Remittance Advices (`50,890` RAs, up to `912` lines). |
| `WEB_CARD` | 5 | 160,764 | 478 / 2,396 / 2,396 | **100.00%** | Impossible by subset-sum; collapsed to $O(1)$ exact joins via Card Settlement CSVs (`10,051` batches). |
| `DISTRIBUTOR` | 4,749 | 1,160,108 | 11 / 21 / 71 | **30.76%** | **Fundamental failure zone** when unreferenced transfers split open balances (`ar_n_to_m`!). |
| `PROJECT` | 1,196 | 55,905 | 4 / 6 / 15 | **0.00%** | Uniquely identifiable regime. |
| `INSTALLER_DD` | 25,088 | 761,558 | 2 / 4 / 12 | **0.00%** | Uniquely identifiable + DD batch CSVs (`12,505` batches). |
| `INSTALLER` | 22,240 | 488,317 | 2 / 4 / 12 | **0.00%** | Uniquely identifiable regime. |

---

## 3. Implementation Architecture

All code is pure Python stdlib (zero external ML libraries, zero paid APIs, strict isolation of ground truth):
- [utils.py](file:///Users/q/Desktop/hackthon-try/src/utils.py): Deterministic normalization, EU/US amount parsing, N43 multi-line stitching, and pure-Python ReportLab `ASCII85Decode + FlateDecode` PDF stream parser returning exact `(x, y, text)` spans.
- [build_db.py](file:///Users/q/Desktop/hackthon-try/src/build_db.py) (**Stages 1–3**): Bulk parses masters, CAMT.053 XMLs, bank statements, ERP items, all PDFs, all RAs, and all batch CSVs into an indexed SQLite database (25 B-tree indexes). Never touches `golden_allocations.csv.gz`.
- [solver.py](file:///Users/q/Desktop/hackthon-try/src/solver.py) (**Stages 4–6**): Global double-entry pre-pass (`T0`), then parallel 14-component LPT execution implementing tiered retrieval (`T1` batches/categories $\rightarrow$ `T1.5` remittance advices $\rightarrow$ `T2` reference-anchored exact/partial/discount/withholding/tranche/completion $\rightarrow$ `T3` party-partitioned service-month, Meet-in-the-Middle & FIFO-biased Branch-and-Bound subset-sum $\rightarrow$ `T4` principled abstention). Never touches `golden_allocations.csv.gz`.
- [audit_metrics.py](file:///Users/q/Desktop/hackthon-try/src/audit_metrics.py): Input-only accounting consistency, search complexity, and runtime auditor. Never touches `golden_allocations.csv.gz`.
- [evaluate.py](file:///Users/q/Desktop/hackthon-try/src/evaluate.py) (**Stage 7**): Independent evaluator calling official [bankrec_score.py](file:///Users/q/Desktop/hackthon-try/bankrec-docs-and-masters/starter/bankrec_score.py). Because the full 4-year TRAIN file (`4.93M` rows) exceeds the 6-month competition upload guardrail (`60 MB` / `3M` rows), `evaluate.py` reports **both** the full 4-year aggregate (exact official scoring math, only the row-cap lifted in memory) **and** all 8 individual 6-month windows validated with **100% unmodified** `bankrec_score.py`.
- [ablation_sample.py](file:///Users/q/Desktop/hackthon-try/src/ablation_sample.py): Causal component ablation harness on `sample`.

---

## 4. Quantitative Experimental Results

### 4.1 Overall Performance Progression & Baselines

| System / Experiment | Dataset | Official Score | Alloc F1 | Precision | Recall | Txn Acc | Exc Macro-F1 | Amt-Wtd Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official `starter.py` ([eval_starter_sample.json](file:///Users/q/Desktop/hackthon-try/work/eval_starter_sample.json)) | `sample` (8,499 txns) | **11.28** | 0.0735 | 0.9993 | 0.0381 | 0.2480 | 0.0085 | 0.0583 |
| Published Naive baseline | Competition | ~19.0 | — | — | — | — | — | — |
| Published Heuristic baseline | Competition | ~61.0 | — | — | — | — | — | — |
| Our 7-stage `v1` ([eval_sample_v1.json](file:///Users/q/Desktop/hackthon-try/work/eval_sample_v1.json)) | `sample` | 76.81 | 0.8700 | 0.9465 | 0.8049 | 0.8439 | 0.3999 | 0.6778 |
| Our 7-stage `v3` ([eval_sample_v3.json](file:///Users/q/Desktop/hackthon-try/work/eval_sample_v3.json)) | `sample` | 88.91 | 0.8963 | 0.9912 | 0.8180 | 0.9285 | 0.8122 | 0.7746 |
| Our 7-stage `v4` ([eval_sample_v4b.json](file:///Users/q/Desktop/hackthon-try/work/eval_sample_v4b.json)) | `sample` | **89.27** | 0.8993 | 0.9929 | 0.8218 | 0.9341 | 0.8143 | 0.7785 |
| Our 7-stage `v3` ([eval_train_v3.json](file:///Users/q/Desktop/hackthon-try/work/eval_train_v3.json)) | **Full 4-yr TRAIN** (1.49M txns) | 89.30 | 0.9142 | 0.9628 | 0.8704 | 0.9082 | 0.8172 | 0.8324 |
| **Our 7-stage `v4`** ([eval_train_v4.json](file:///Users/q/Desktop/hackthon-try/work/eval_train_v4.json)) | **Full 4-yr TRAIN** (1.49M txns) | **90.89** | **0.9247** | **0.9763** | **0.8782** | **0.9314** | **0.8355** | **0.8556** |

*Note on `v3` $\rightarrow$ `v4` (`+1.59` pts on full TRAIN):* Adding historical M&A aliases from `items.party_name`, `POLICIES §5.6` service-month inference (`31,083` txns), DD `RECIBO <suffix>` resolution (`ar_dd_batch`: `99.98%`), per-group Tier-3 partitioning, and active `open_by_party` indexing improved both accuracy (`+2.32` pp) and wall-clock speed (`-18.8%`).

### 4.2 Temporal Stability: All 8 Unmodified 6-Month Windows (`bankrec_score.py` Verbatim)

| 6-Month Window | Official Validator | Official Score | Allocation F1 | Txn Accuracy | Exception Macro-F1 | Submitted Rows |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `2021H2` | `ok=True` | **90.46** | 0.9276 | 0.9085 | 0.8412 | 544,387 |
| `2022H1` | `ok=True` | **90.98** | 0.9254 | 0.9309 | 0.8390 | 564,215 |
| `2022H2` | `ok=True` | **91.37** | 0.9283 | 0.9345 | 0.8462 | 581,200 |
| `2023H1` | `ok=True` | **91.06** | 0.9275 | 0.9362 | 0.8297 | 631,923 |
| `2023H2` | `ok=True` | **91.11** | 0.9275 | 0.9375 | 0.8303 | 613,453 |
| `2024H1` | `ok=True` | **91.13** | 0.9264 | 0.9355 | 0.8374 | 648,892 |
| `2024H2` | `ok=True` | **90.64** | 0.9194 | 0.9338 | 0.8331 | 663,567 |
| `2025H1` | `ok=True` | **90.43** | 0.9171 | 0.9325 | 0.8299 | 680,122 |

The score stays within a **`0.94`-point band** (`90.43`–`91.37`) across 4 full years despite M&A customer renames, volume growth (`544k` $\rightarrow$ `680k` rows/half-year), and evolving multi-currency mixes — validating the temporal drift resistance of an evidence-first relational solver.

### 4.3 Causal Component Ablations (`sample`, `v3` baseline = `88.91`)

From [ablation_sample.json](file:///Users/q/Desktop/hackthon-try/work/ablation_sample.json) plus Stage 5 (`no_subset_k_ge_2`) ablation:

| Ablated Component | Official Score | $\Delta$ vs Full | Alloc F1 | Txn Acc | Exc Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full 7-stage pipeline** | **88.91** | `0.00` | 0.8963 | 0.9285 | 0.8122 |
| Drop CAMT.053 XML `<Chrgs>` (`no_xml_chrgs`) | 88.91 | `0.00` | 0.8963 | 0.9285 | 0.8122 |
| Drop all PDF clause extractions (`no_pdfs`) | 88.36 | `-0.55` | 0.8954 | 0.9190 | 0.8010 |
| Drop Stage 5 subset-sum search $k \ge 2$ (`no_subset_k_ge_2`) | 82.89 | **`-6.02`** | — | — | — |
| Drop all batch CSVs (`no_batches`) | 79.47 | **`-9.44`** | 0.7464 | 0.8873 | 0.7767 |
| Drop all Remittance Advices (`no_remittance_advices`) | 78.71 | **`-10.20`** | 0.7667 | 0.9116 | 0.6512 |
| **CSV-only, zero documents (`csv_only_no_docs`)** | **66.78** | **`-22.13`** | 0.5763 | 0.8607 | 0.6072 |

*Key insight:* Without document extraction (Stages 1–3), the relational solver falls to `66.78` — right near the published heuristic baseline (`~61`). Bulk document extraction accounts for `+22.13` points, and Stage 5 multi-item combinatorial search adds another `+6.02` points on top of exact joins.

### 4.4 Exception Macro-F1 Breakdown (Full 4-Year TRAIN `v4`)

| Exception Class | Gold Rows | TP | FP | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SHORT_DISCOUNT` | 100,174 | 93,178 | 2 | **1.000** | 0.930 | **0.964** |
| `RETURNED` | 30,358 | 28,881 | 1,155 | 0.962 | 0.951 | **0.956** |
| `SHORT_WITHHOLDING` | 33,818 | 29,469 | 87 | **0.997** | 0.871 | **0.930** |
| `SHORT_DISPUTE` | 20,238 | 17,306 | 0 | **1.000** | 0.855 | **0.922** |
| `FX_DIFFERENCE` | 113,508 | 98,516 | 2,440 | 0.976 | 0.868 | **0.919** |
| `DUPLICATE_PAYMENT` | 4,927 | 4,637 | 959 | 0.829 | 0.941 | **0.881** |
| `PARTIAL` | 91,664 | 78,575 | 10,182 | 0.885 | 0.857 | **0.871** |
| `SHORT_BANK_CHARGES` | 1,130 | 967 | 327 | 0.747 | 0.856 | **0.798** |
| `OVERPAYMENT` | 2,838 | 1,464 | 847 | 0.633 | 0.516 | **0.569** |
| `UNIDENTIFIED` | 34,653 | 33,141 | 53,697 | **0.382** | 0.956 | **0.546** |
| **Macro Average (10 classes)** | **433,308** | — | — | — | — | **0.8355** |

### 4.5 Segment Accuracy: Near-Solved Regimes vs. Hard Failure Regimes (Full TRAIN `v4`)

| Strong Deterministic Wins (`n` txns) | Accuracy | Persistent Failure / Ceiling Regimes (`n` txns) | Accuracy | Root Cause |
| :--- | ---: | :--- | ---: | :--- |
| `ar_card_settlement` (10,051) & 14 non-item categories (100k+) | **100.00%** | `ar_n_to_m` (13,904) | **34.26%** | Lagarias–Odlyzko $d \ge 1$ subset collision + multi-transfer splits |
| `ar_dd_batch` (12,505) | **99.98%** | `ar_overpayment` (2,817) | **51.22%** | Unanchored excess cash indistinguishable from multi-invoice sums |
| `ap_payment_single` (139,376) / `ap_paid_by_holding` (33,363) | **99.87% / 99.80%** | `ar_1toN_credit_note` (23,466) | **61.20%** | Unreferenced invoice+CN netting across dense accounts |
| `ap_direct_debit` (41,335) / `ar_1to1` (141,038) | **99.70% / 99.59%** | `ap_duplicate_refund` (483) / `ar_discount_late` (5,837) | **66.05% / 67.12%** | Ambiguous partial vs late-discount / unreferenced refund |
| `ap_payment_multi` (174,406) / `ap_credit_note_netted` (18,475) | **99.53% / 99.31%** | `ar_same_amount_fifo` (49,049) | **73.33%** | Greedy online FIFO state-drift cascade after one missed txn |
| `ar_dispute_settlement` (7,784) / `ar_1toN_remittance` (9,423) | **98.83% / 98.32%** | `ar_partial` (27,750) | **74.79%** | Unreferenced partial with multiple open invoices |
| `ar_same_amount_month` (33,429) | **97.33%** | `ar_fx` (6,146) / `ar_short_dispute` (7,553) | **79.03% / 80.21%** | Multi-item FX band ambiguity / unstated dispute deductions |
| `unidentified_lookalike` (10,354) / `unidentified` (24,299) | **96.56% / 95.24%** | `ar_ref_noise` (312,717) | **89.20%** | Corrupted / truncated refs + noisy payer strings |

---

## 5. Candidate Coverage, Search Complexity, Runtime, Memory & Accounting Consistency

### 5.1 Stage 4 Candidate Coverage vs. Stage 5–6 Search Gap (Full 4-Year TRAIN)

Independently evaluated across all `1,347,301` golden item-bearing bank transactions (`5,260,781` golden pairs):
- **Stage 4 Candidate Coverage (pairs):** **`4,997,528 / 5,260,781 = 95.00%`**
- **Stage 4 Candidate Coverage (full-transaction, all golden items in retrieved pool):** **`1,306,943 / 1,347,301 = 97.00%`**
- **Solved Pair Recall (item-ID hit):** **`4,627,071 / 5,260,781 = 87.95%`** (`87.82%` within official amount tolerance; only `0.13%` matched the right item with a wrong amount).
- **Exact Recall Gap Decomposition (`12.05%` missed pairs):**
  - **Stage 4 Retrieval Miss:** `263,253` pairs (**`5.00%`**; `40,358` txns = `3.00%`) — top segments: `ar_ref_noise` (`13,914`), `ar_same_amount_fifo` (`5,804`), `ar_1toN_credit_note` (`3,867`), `ar_1toN_text` (`3,354`), `ar_partial` (`2,880`), `ar_n_to_m` (`2,880`).
  - **Stage 5–6 Search / Disambiguation Miss** *(golden items WERE in the candidate pool, yet combinatorial search / solver missed them)*: `370,457` pairs (**`7.04%`**; `50,930` txns = `3.78%`) — top segments: `ar_ref_noise` (`19,290`), `ar_same_amount_fifo` (`7,275`), `ar_1toN_credit_note` (`5,110`), `ar_n_to_m` (`4,573`), `ar_short_discount` (`3,174`), `ar_partial` (`3,148`).

### 5.2 Tier Resolution Distribution & Search Complexity (Full TRAIN `v4`)

From [audit_report_train.json](file:///Users/q/Desktop/hackthon-try/work/audit_report_train.json) and [solver_report_train.json](file:///Users/q/Desktop/hackthon-try/work/solver_report_train.json):

| Tier | Resolution Mechanism | Transactions | Share |
| :--- | :--- | ---: | ---: |
| `T0` | Global double-entry bank graph | 21,740 | 1.46% |
| `T1` | Non-item deterministic categories | 88,413 | 5.93% |
| `T1` | Batch channels (PR, DD, Card, Cheque) & returns | 466,146 | 31.29% |
| `T1.5` | Remittance advices (PDF/XLSX/CSV/TXT) | 50,881 | 3.41% |
| `T2` | Reference-anchored exact / partial / discount / tranche / completion | 401,048 | 26.92% |
| `T3` | Party-partitioned combinatorial subset search & service-month | 376,429 | 25.26% |
| `T4` | Principled abstention (`UNIDENTIFIED` / fallback) | 85,274 | 5.72% |
| **Total** | **All TRAIN bank transactions** | **1,489,931** | **100.00%** |

- **Total search nodes expanded:** `353,649,082` (**`237.36`** nodes/txn average across 1.49M txns).
- **Per-component candidate pool size:** `avg_pool` ranges from `16.5` (`CH01`) to `66.0` (`UK01`), with `US01 = 43.8` (`max_pool = 8,589`, `146.9M` nodes) and `ES_PT = 43.8` (`max_pool = 5,215`, `62.7M` nodes).

### 5.3 Runtime, Storage & Memory Consumption

| Phase | Wall-Clock Runtime | Throughput | Disk / Output Size | Memory (RSS) | Report |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Stages 1–3 DB Build (`sample`)** | `2.28s` | — | `43.11 MB` SQLite | `153.84 MB` peak | [build_report_sample.json](file:///Users/q/Desktop/hackthon-try/work/build_report_sample.json) |
| **Stages 1–3 DB Build (Full TRAIN)** | **`156.03s`** (2.6 min) | `131,637` PDFs in `15.42s` (`100%`), `50,890` RAs in `5.20s` (`100%`) | `2,698.62 MB` (2.70 GB SQLite, 25 indexes) | **`528.81 MB`** peak | [build_report_train.json](file:///Users/q/Desktop/hackthon-try/work/build_report_train.json) |
| **Stages 4–6 Solve (`sample`, 4 workers)** | `1.64s` | `5,182 txns/s` | `30,707` rows | `36.86 MB` main | [solver_report_sample.json](file:///Users/q/Desktop/hackthon-try/work/solver_report_sample.json) |
| **Stages 4–6 Solve (Full TRAIN, 6 workers)** | **`716.16s`** (11.9 min; `US01` critical path `692.24s`) | **`2,080.4 txns/s`** | `4,927,759` rows (`.csv.gz`, write `9.63s`) | `1,402.8 MB` main; **`5,163.6 MB`** (`5.04 GB`) combined peak across all 6 workers (`4.86 GB` max single worker) | [solver_report_train.json](file:///Users/q/Desktop/hackthon-try/work/solver_report_train.json) |
| **Stage 7 Official Evaluation (Full TRAIN + 8 windows)** | `55.64s` | — | — | — | [eval_train_v4.json](file:///Users/q/Desktop/hackthon-try/work/eval_train_v4.json) |

### 5.4 Accounting Consistency Audit (Input-Only, Zero Golden Access)

From [audit_report_train.json](file:///Users/q/Desktop/hackthon-try/work/audit_report_train.json):
- **Internal dynamic ledger invariants:** **`0`** negative open-balance violations (`b_i < 0`), **`0`** exceeds-total violations (`b_i > a_i`) across all `5,644,153` items.
- **Exact cash conservation on clean same-currency settlements:** **`1,099,356 / 1,109,996 = 99.04%`**; excluding the `10,051` contractually gross-settled card settlements (where net bank cash equals gross invoice sum minus merchant fee), cash conservation is **`99.95%`** (`589` minor multi-cent rounding edge cases across `1.10M` clean transactions).
- **Item lifecycle balance audit (`4,597,649` distinct items touched):** `4,551,648` (`99.00%`) fully cleared, `34,788` (`0.76%`) partially cleared, `3,577` (`0.078%`) over-cleared (mainly re-presented / duplicate-edge items where a non-flagged second payment occurred), and `47` (`0.001%`) under-zero credit-note reversals.

---

## 6. Conclusions & Next Scientific Directions

1. **The relational-database + constraint-solving backbone is decisively validated:** Reaching **`90.89`** on 4 full years (`1.49M` bank lines, `97.63%` pair precision, `93.14%` exact transaction accuracy, `90.43`–`91.37` across all 8 half-years) with **zero trained models** confirms that bank reconciliation is fundamentally an **evidence-integration and constrained-accounting problem**, not primarily a black-box ranking problem.
2. **Where a targeted non-greedy / statistical layer would genuinely add value (the remaining ~9 points):**
   - **Global / Windowed Joint Assignment (ILP / Min-Cost Flow per Customer Window):** Fixes greedy chronological error cascades (`ar_same_amount_fifo`, `ar_n_to_m` multi-transfer splits where $y_1 + y_2 = \sum_{i \in S} a_i$ jointly has a unique solution even though $y_1$ alone hits $d \ge 1$ collisions).
   - **Joint Credit-Note Netting & Noisy-Reference Fuzzy Retrieval:** Recovers the `5.00%` Stage-4 retrieval miss (`ar_ref_noise`, `ar_1toN_credit_note`) without hurting precision.
   - **Calibrated Residual Disambiguation (optional lightweight ML ONLY on the `5.7%` abstained/ambiguous tail):** Separating true `UNIDENTIFIED` (`34,653`) from unreferenced `PARTIAL` / `OVERPAYMENT` / `ar_ref_noise` (`53,697` FP abstentions) is the single highest-leverage path to lift `Exception Macro-F1` from `0.8355` toward `> 0.92`.
