# Madrid Bank Reconciliation: Independent Mathematical Formulation & 7-Stage Experimental Validation

> Adapted directly from Gemini’s mathematical experiment report. The [original report](reports/gemini-experimental-report.original.md) is archived verbatim. This publication preserves its structure and mathematical treatment while correcting policy constants, recorded metrics, and unsupported claims against the linked sources. The [reproduction guide](reports/reproduction-and-score-analysis.md#7-reproduction) contains runnable commands.
>
> **Evaluation scope:** full TRAIN and half-year results below are archived development measurements; they are not blind LIVE/FINAL scores. The current source was independently rerun on the sample and reproduced **89.27/100** ([fresh evaluation](work/eval_sample_verified.json), [provenance](work/verification_sample_manifest.json)).

**Previous work:** [WuqianMa/hackthon](https://github.com/WuqianMa/hackthon/blob/2ed90329045becf403be78a763411f2f974eddc5/README.md) reported 81.39 on LIVE with a hybrid pipeline. The different evaluation populations prevent a direct score-gain comparison.

## 1. Executive Summary & Hypothesis Verdict

This study tests the 7-stage hypothesis — **bulk document extraction $`\rightarrow`$ indexed relational database $`\rightarrow`$ relational retrieval $`\rightarrow`$ combinatorial payment/settlement search $`\rightarrow`$ constrained allocation without a trained candidate-ranking model** — on the original 4-year **TRAIN** dataset (`2021-07-01` to `2025-06-30`; `1,489,931` bank transactions, `5,644,153` open items, `131,637` PDFs, `50,890` remittance advices, `669` CAMT.053 XMLs) using the official deterministic scorer ([bankrec_score.py](bankrec-docs-and-masters/starter/bankrec_score.py)).

> [!IMPORTANT]
> **Recorded result (full four-year TRAIN, no trained ranking model):**
>
> - **Official Score:** **`90.89 / 100`** (`Allocation F1 = 0.9247`, `Precision = 97.63%`, `Recall = 87.82%`, `Transaction Accuracy = 93.14%`, `Exception Macro-F1 = 0.8355`, `Amount-Weighted Accuracy = 85.56%`).
> - **Unmodified 6-Month Windows (`bankrec_score.py` verbatim):** All 8 half-year windows pass validation (`ok=True`) and score **`90.43`–`91.37`** within a 0.94-point score range. These retrospective windows do not prove absence of drift.
> - **Reference baseline:** the official [starter.py](bankrec-docs-and-masters/starter/starter.py) has a recorded **11.28** sample score ([evaluation](work/eval_starter_sample.json)). The [starter README](bankrec-docs-and-masters/starter/README.md) separately mentions an approximately 19-point naive LIVE baseline; that is a different population.

### Honest Verdict on the Hypothesis

| Question | Empirical Verdict |
| :--- | :--- |
| **Does bulk document extraction + indexed relational retrieval support strong reconciliation without a trained ranker?** | **Supported on the inspected development data.** Removing document sources drops the recorded v3 sample score from **88.91 to 66.78**. Removing remittances, batch channels, and multi-item subset search separately reduces that baseline by **10.20**, **9.44**, and **6.02** points. Effects overlap and are not additive. |
| **Has this experiment established a mathematical ceiling for deterministic methods?** | **No.** It exposes weaknesses of the present candidate generation and chronological greedy search: N:M payments (**34.26%** accuracy), overpayments (**51.22%**), same-amount FIFO (**73.33%**), and false `UNIDENTIFIED` decisions (**F1 0.546**). Better deterministic evidence or joint optimization may improve them. |

---

## 2. Mathematical Formulation

### 2.1 State Space & Relational Hypergraph

Let $`\mathcal{T}`$ be the chronologically ordered set of bank statement lines (`1,489,931` lines) and $`\mathcal{I} = \mathcal{I}_{\text{ARI}} \cup \mathcal{I}_{\text{ARC}} \cup \mathcal{I}_{\text{API}} \cup \mathcal{I}_{\text{APC}}`$ the set of ERP open items (`5,644,153` items), each with integer amount $`a_i \in \mathbb{Z}_{>0}`$ (cents), currency $`c_i`$, entity $`e_i`$, party $`p_i`$, issue date $`\tau_i`$, due date $`\delta_i`$, and accounting sign $`\sigma_i \in \{+1, -1\}`$ ($`+1`$ for invoices and $`-1`$ for netted credit notes in ordinary invoice-paying flows; refund directions require the corresponding signed treatment).

Stages 1–3 materialize a relational evidence hypergraph $`\mathcal{G} = (\mathcal{T} \cup \mathcal{I} \cup \mathcal{P} \cup \mathcal{D}, \mathcal{E})`$ linking bank lines, items, corporate party groups $`\mathcal{P}`$, and extracted document hyperedges $`\mathcal{D}`$:

- **Double-entry bank edges** $`\mathcal{E}_{\text{bank}} \subset \mathcal{T} \times \mathcal{T}`$ (cash-pool sweeps, internal transfers, intercompany legs, FX deals, bank reversals).
- **Channel batch hyperedges** $`\mathcal{E}_{\text{batch}}`$ (SEPA direct debits, card settlements, cheque deposits, payment runs & confirming maturity groups).
- **Remittance advice hyperedges** $`\mathcal{E}_{\text{RA}}`$ (PDF/XLSX/CSV/TXT line-level gross/deduction/net schedules).
- **PDF contractual item annotations** (instalment schedules $`\vec{s}_i`$, retention $`(r_i, a_i - r_i)`$, advance deductions, cancellation/replacement redirects $`i \rightarrow i'`$, service months, factoring notices, new IBANs).
- **CAMT.053 XML enrichments** (intermediary charges `<Chrgs>`, SEPA return reason `<RtrInf>`, instructed FX `<CcyXchg>`, ultimate debtor `<UltmtDbtr>`).

### 2.2 Exact Graph-Component Decomposition

Because no valid item allocation crosses unrelated legal entities except the Spanish/Portuguese shared-treasury cluster (`ES00` holding paying AP for `ES01`/`ES02`/`PT01`), the implementation first performs a global double-entry pass over $`\mathcal{E}_{\text{bank}}`$ and then schedules **14 legal-entity components**. Independence assumes that all permitted cross-entity item/resource links are contained in the shared-treasury cluster; this is a policy-based decomposition, not a proof of global optimality:

```math
\begin{aligned}
\mathcal{C}=\{\,&\{\text{ES00, ES01, ES02, PT01}\},\{\text{US01}\},\{\text{AU01}\},\{\text{FR01}\},\\
&\{\text{CN01}\},\{\text{DE01}\},\{\text{IT01}\},\{\text{BR01}\},\{\text{MX01}\},\\
&\{\text{NL01}\},\{\text{PL01}\},\{\text{UK01}\},\{\text{CH01}\},\{\text{MA01}\}\}.
\end{aligned}
```

### 2.3 Dynamic Ledger Constraints & Policy Equations

The intended accounting model maintains dynamic open balances $`b_i(t) \in [0, a_i]`$ with $`b_i(0) = a_i`$ (and $`b_i(0) = 0`$ for cancelled items). For each bank transaction $`t \in \mathcal{T}`$ with cash magnitude $`y_t = |m_t|`$ (in currency $`c_t`$), choose either a non-item category $`\gamma_t \in \Gamma`$ or an allocation set $`\{(i, x_{t,i}, \varepsilon_{t,i})\}_{i \in S_t}`$ satisfying the following intended constraints. Section 5.4 distinguishes these invariants from the independent audit’s observed violations.

**1. Non-Over-Clearing Balance Invariant** (excluding `DUPLICATE_PAYMENT` and `RETURNED`):

```math
0 < x_{t,i} \le b_i(t^-) \quad \text{and} \quad b_i(t^+) = b_i(t^-) - x_{t,i} \ge 0
```

**2. Exact Cash Conservation (Clean Same-Currency Settlements):**

```math
\left| \sum_{i \in S_t} \sigma_i x_{t,i} - y_t \right| \le \tau_{\text{round}} \quad (\tau_{\text{round}} \le 2\text{ cents})
```

**3. Policy-Constrained Exception Equations:** the following examples assume an initially fully open single invoice, $`b_i(t^-)=a_i`$. [POLICIES §3](bankrec-docs-and-masters/POLICIES.md) specifies eligibility and exception precedence.

- `SHORT_DISCOUNT`: $`x_{t,i} = b_i(t^-)`$ (full clearance) when the documented discount applies, $`y_t = a_i - \operatorname{round}(d_i a_i)`$, and $`\text{date}_t \le \tau_i + D_i + 3`$, where $`D_i`$ is the discount period in days. Late discounts revert to `PARTIAL` with $`x_{t,i} = y_t`$.
- `SHORT_WITHHOLDING`: $`x_{t,i} = b_i(t^-)`$ when eligible counterparties in $`\{\text{MX},\text{BR},\text{MA}\}`$ withhold at a policy-specified rate $`w\in\{1.25\%,1.5\%,10\%\}`$ and $`y_t = a_i - \operatorname{round}(w a_i)`$.
- `SHORT_BANK_CHARGES`: $`x_{t,i}=b_i(t^-)`$ for an eligible non-SEPA cross-border transfer when the supported shortfall $`\Delta=a_i-y_t`$ satisfies **both** $`\Delta_{\mathrm{EUR}}\le60\ \mathrm{EUR}`$ and $`\Delta\le0.02a_i`$. CAMT XML charges provide supporting evidence.
- `FX_DIFFERENCE`: $`x_{t,i} = b_i(t^-)`$ in **item currency** $`c_i`$ when $`c_t \ne c_i`$ and converted cash lies within the FX band (`POLICIES §3`; 3% tolerance).
- `UNIDENTIFIED`: the policy label means **no open item exists** for the receipt ($`\gamma_t = \text{UNIDENTIFIED}, \varepsilon_t = \text{UNIDENTIFIED}`$). The solver also uses it as a fallback after unsuccessful supported search; that operational fallback can be wrong and explains the false positives in Section 4.4.

### 2.4 Subset-Sum Search and Density (Lagarias–Odlyzko)

When a transaction $`t`$ carries no batch, RA, or invoice reference, Stage 5 must solve a signed subset-sum problem over the $`n`$ open items of party group $`P_t`$:

```math
\sum_{i \in S} \sigma_i b_i(t^-) = y_t, \qquad S \subseteq \text{Open}(P_t, t)
```

The density statistic is

```math
d = \frac{n}{\log_2(\max_i b_i)}.
```

Lagarias and Odlyzko analyze low-density subset-sum algorithms under specific assumptions; **density alone does not determine uniqueness for a given payment target**. See their primary paper, [*Solving Low-Density Subset Sum Problems* (1985)](https://web.stevens.edu/algebraic/Files/SubsetSum/p229-lagarias.pdf).

For fixed integer signed weights, let $`R`$ be the number of possible integer sum values between the smallest and largest subset sum:

```math
R = 1 + \sum_{i=1}^{n} |\sigma_i b_i|.
```

There are $`2^n`$ subsets. The pigeonhole principle implies that **some** subsets collide if $`2^n > R`$; it does not imply a collision at the observed target $`y_t`$. As an illustration, weights $`\{1,2,3\}`$ have $`d=3/\log_2 3>1`$, but target $`1`$ has a unique subset while target $`3`$ has two. Small $`d`$ also does not by itself prove uniqueness.

The archived profiling code uses a proxy, not the actual open pool at each transaction:

```math
\widehat n_p = \max\!\left(1,\operatorname{round}(1.5 M_p)\right),
\qquad
\widehat d_p = \frac{\widehat n_p}{\log_2(\max(2,A_p))},
```

where $`M_p`$ is the party’s peak monthly AR invoice count and $`A_p`$ its largest AR invoice amount in cents. These descriptive statistics help prioritize richer evidence; they do not prove that particular transactions are unsolvable.

Empirical density measurements across all 4 years of TRAIN ([density_analysis_train.json](work/density_analysis_train.json), produced by [analyze_density.py](src/analyze_density.py)):

| Customer Segment | Active Customers | Total AR Invoices | Peak Monthly Invs (p50 / p90 / max) | Customers with proxy $`\widehat d \ge 1`$ | Why / Resolution Mechanism |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `KEY_ACCOUNT` | 186 | 1,337,083 | 158 / 524 / 931 | **100.00%** | Dense candidate pools; source-linked retrieval via Remittance Advices (`50,890` RAs, up to `912` lines). |
| `WEB_CARD` | 5 | 160,764 | 478 / 2,396 / 2,396 | **100.00%** | Dense candidate pools; source-linked retrieval via Card Settlement CSVs (`10,051` batches). |
| `DISTRIBUTOR` | 4,749 | 1,160,108 | 11 / 21 / 71 | **30.76%** | **Observed weak segment** when unreferenced transfers split open balances (`ar_n_to_m`!). |
| `PROJECT` | 1,196 | 55,905 | 4 / 6 / 15 | **0.00%** | Small typical candidate pools; uniqueness still requires evidence. |
| `INSTALLER_DD` | 25,088 | 761,558 | 2 / 4 / 12 | **0.00%** | Small typical pools plus DD batch CSVs (`12,505` batches). |
| `INSTALLER` | 22,240 | 488,317 | 2 / 4 / 12 | **0.00%** | Small typical candidate pools; uniqueness still requires evidence. |


### 2.5 Reformulating the Question Around the Scoring Contract

Replace “Which invoice has the closest amount/name?” with:

> Which evidence-supported allocation of invoices, credit notes, and prior payment state explains the bank cash, clearing amounts, and exceptions?

For an incoming payment with an invoice and a netted credit note:

```math
1{,}000 - 100 = 900\ \mathrm{EUR}.
```

The 900 EUR bank receipt requires **two** allocation rows, with positive output amounts 1,000 and 100. A valid 2% discount on an open 1,000 EUR invoice instead gives 980 EUR cash, but 1,000 EUR cleared with `SHORT_DISCOUNT`, subject to the deadline. The [accounting policies](bankrec-docs-and-masters/POLICIES.md) define these semantics.

The official objective is

```math
\mathrm{Score}=100\left(0.50F_{\mathrm{alloc}}+0.30A_{\mathrm{txn}}+0.20F_{\mathrm{exc,macro}}\right).
```

Hence, with other metrics fixed,

```math
\Delta\mathrm{Score}=50\Delta F_{\mathrm{alloc}}+30\Delta A_{\mathrm{txn}}+20\Delta F_{\mathrm{exc,macro}}.
```

Recovering complete groups targets allocation recall and whole-transaction correctness; explaining deductions targets exception macro-F1 as well. A one-percentage-point improvement in the three metrics contributes **0.50**, **0.30**, or **0.20** score points respectively. Sources: [FORMAT.md](bankrec-docs-and-masters/FORMAT.md) and [the official scorer](bankrec-docs-and-masters/starter/bankrec_score.py).

This is an implementation-level reformulation: the present solver makes no runtime LLM calls. The experiments measure evidence/search components, not a prompt-wording-only intervention.

---

## 3. Implementation Architecture

All code is pure Python stdlib (zero external ML libraries, zero paid APIs, direct ground-truth access confined to evaluation):

- [utils.py](src/utils.py): Deterministic normalization, EU/US amount parsing, N43 multi-line stitching, and pure-Python ReportLab `ASCII85Decode + FlateDecode` PDF stream parser returning exact `(x, y, text)` spans.
- [build_db.py](src/build_db.py) (**Stages 1–3**): Bulk parses masters, CAMT.053 XMLs, bank statements, ERP items, all PDFs, all RAs, and all batch CSVs into an indexed SQLite database (25 B-tree indexes). Never touches `golden_allocations.csv.gz`.
- [solver.py](src/solver.py) (**Stages 4–6**): Global double-entry pre-pass (`T0`), then parallel 14-component LPT execution implementing tiered retrieval (`T1` batches/categories $`\rightarrow`$ `T1.5` remittance advices $`\rightarrow`$ `T2` reference-anchored exact/partial/discount/withholding/tranche/completion $`\rightarrow`$ `T3` party-partitioned service-month, Meet-in-the-Middle & FIFO-biased Branch-and-Bound subset-sum $`\rightarrow`$ `T4` principled abstention). Never touches `golden_allocations.csv.gz`.
- [audit_metrics.py](src/audit_metrics.py): Input-only accounting consistency, search complexity, and runtime auditor. Never touches `golden_allocations.csv.gz`.
- [evaluate.py](src/evaluate.py) (**Stage 7**): Independent evaluator calling official [bankrec_score.py](bankrec-docs-and-masters/starter/bankrec_score.py). Because the full 4-year TRAIN file (`4.93M` rows) exceeds the 6-month competition upload guardrail (`60 MB` / `3M` rows), `evaluate.py` reports **both** the full 4-year aggregate (exact official scoring math, uncompressed/decompression byte caps and the row cap relaxed in memory) **and** all 8 individual 6-month windows validated with **100% unmodified** `bankrec_score.py`.
- [ablation_sample.py](src/ablation_sample.py): Component-removal harness on `sample`. The separate archived no-subset variant is not implemented in the current harness.

---

## 4. Quantitative Experimental Results

### 4.1 Overall Performance Progression & Baselines

| System / Experiment | Dataset | Score | Alloc F1 | Precision | Recall | Txn Acc | Exc Macro-F1 | Amt-Wtd Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Official starter](work/eval_starter_sample.json) | sample | **11.28** | 0.0735 | 0.9993 | 0.0381 | 0.2480 | 0.0085 | 0.0583 |
| [7-stage v1](work/eval_sample_v1.json) | sample | **76.81** | 0.7828 | 0.7920 | 0.7738 | 0.8536 | 0.6032 | 0.7125 |
| [7-stage v3](work/eval_sample_v3.json) | sample | **88.91** | 0.8963 | 0.9880 | 0.8202 | 0.9285 | 0.8122 | 0.7677 |
| [7-stage v4b](work/eval_sample_v4b.json) | sample | **89.27** | 0.8993 | 0.9929 | 0.8218 | 0.9341 | 0.8143 | 0.7784 |
| [7-stage v3](work/eval_train_v3.json) | Full TRAIN | **89.30** | 0.9142 | 0.9628 | 0.8704 | 0.9082 | 0.8172 | 0.8324 |
| [7-stage v4](work/eval_train_v4.json) | Full TRAIN | **90.89** | 0.9247 | 0.9763 | 0.8782 | 0.9314 | 0.8355 | 0.8556 |
| [Current source, freshly verified](work/eval_sample_verified.json) | sample | **89.27** | 0.8993 | 0.9929 | 0.8218 | 0.9341 | 0.8143 | 0.7784 |

*Note on `v3` $`\rightarrow`$ `v4` (`+1.59` pts on full TRAIN):* Adding historical M&A aliases from `items.party_name`, `POLICIES §5.6` service-month inference (`31,083` txns), DD `RECIBO <suffix>` resolution (`ar_dd_batch`: `99.98%`), per-group Tier-3 partitioning, and active `open_by_party` indexing improved both accuracy (`+2.32` pp) and the measured v4 runtime. The archived reports do not isolate each individual v4 change’s contribution.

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

The score stays within a **`0.94`-point band** (`90.43`–`91.37`) across 4 full years despite M&A customer renames, volume growth (`544k` $`\rightarrow`$ `680k` rows/half-year), and evolving multi-currency mixes on these inspected TRAIN periods. This is retrospective stability, not a blind test of future drift.

### 4.3 Archived Component-Removal Experiments (`sample`, `v3` baseline = `88.91`)

From [ablation_sample.json](work/ablation_sample.json), the [full v3 evaluation](work/eval_sample_v3.json), and the [separate no-subset evaluation](work/eval_ablation_no_subset.json). These are archived runs, not fresh reruns for publication:

| Ablated Component | Official Score | $`\Delta`$ vs Full | Alloc F1 | Txn Acc | Exc Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full 7-stage pipeline** | **88.91** | `0.00` | 0.8963 | 0.9285 | 0.8122 |
| Drop CAMT.053 XML `<Chrgs>` (`no_xml_chrgs`) | 88.91 | `0.00` | 0.8963 | 0.9285 | 0.8122 |
| Drop all PDF clause extractions (`no_pdfs`) | 88.36 | `-0.55` | 0.8954 | 0.9190 | 0.8010 |
| Drop Stage 5 subset-sum search $`k \ge 2`$ (`no_subset_k_ge_2`) | 82.89 | **`-6.02`** | — | — | — |
| Drop all batch CSVs (`no_batches`) | 79.47 | **`-9.44`** | 0.7464 | 0.8873 | 0.7767 |
| Drop all Remittance Advices (`no_remittance_advices`) | 78.71 | **`-10.20`** | 0.7667 | 0.9116 | 0.6512 |
| **CSV-only, zero documents (`csv_only_no_docs`)** | **66.78** | **`-22.13`** | 0.5763 | 0.8607 | 0.6072 |

*Key insight:* Without document extraction (Stages 1–3), the relational solver falls to `66.78` on this sample. The separate removal effects are **22.13** points for the document-source bundle and **6.02** points for subset search, each relative to the full v3 baseline. **These effects overlap and must not be added together.**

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

| Strong Deterministic Wins (`n` txns) | Accuracy | Persistent Weak Segments (`n` txns) | Accuracy | Possible Mechanism |
| :--- | ---: | :--- | ---: | :--- |
| `ar_card_settlement` (10,051) | **100.00%** | `ar_n_to_m` (13,904) | **34.26%** | Candidate ambiguity and multi-transfer splits; density is descriptive, not a diagnosis for each target |
| `ar_dd_batch` (12,505) | **99.98%** | `ar_overpayment` (2,817) | **51.22%** | Unanchored excess cash indistinguishable from multi-invoice sums |
| `ap_payment_single` (139,376) / `ap_paid_by_holding` (33,363) | **99.87% / 99.80%** | `ar_1toN_credit_note` (23,466) | **61.20%** | Unreferenced invoice+CN netting across dense accounts |
| `ap_direct_debit` (41,335) / `ar_1to1` (141,038) | **99.70% / 99.59%** | `ap_duplicate_refund` (483) / `ar_discount_late` (5,837) | **66.05% / 67.12%** | Ambiguous partial vs late-discount / unreferenced refund |
| `ap_payment_multi` (174,406) / `ap_credit_note_netted` (18,475) | **99.53% / 99.31%** | `ar_same_amount_fifo` (49,049) | **73.33%** | Greedy online FIFO state-drift cascade after one missed txn |
| `ar_dispute_settlement` (7,784) / `ar_1toN_remittance` (9,423) | **98.83% / 98.32%** | `ar_partial` (27,750) | **74.79%** | Unreferenced partial with multiple open invoices |
| `ar_same_amount_month` (33,429) | **97.33%** | `ar_fx` (6,146) / `ar_short_dispute` (7,553) | **79.03% / 80.21%** | Multi-item FX band ambiguity / unstated dispute deductions |
| `unidentified_lookalike` (10,354) / `unidentified` (24,299) | **96.56% / 95.24%** | `ar_ref_noise` (312,717) | **89.20%** | Corrupted / truncated refs + noisy payer strings |

---

## 5. Candidate Coverage, Search Complexity, Runtime, Memory & Accounting Consistency

### 5.1 Candidate Coverage vs. Search Gap: Definitions and Missing Evidence

The original report lists **95.00% pair candidate coverage**, **97.00% full-transaction coverage**, and an exact retrieval/search miss decomposition. No corresponding candidate-pool dump, evaluator implementation, or measured coverage artifact is present in the published source or JSON reports. Those counts are therefore **unverified and are not established experimental results** here.

For a future independently evaluated candidate log, let $`G`$ be the golden item-pair set and $`C`$ the retrieved candidate-pair set:

```math
\mathrm{CandidateRecall}=\frac{|G\cap C|}{|G|}.
```

Let $`P_{\mathrm{id}}`$ be the predicted item-pair set before amount tolerance. If $`P_{\mathrm{id}}\subseteq C`$, the missed-pair count decomposes as

```math
|G\setminus P_{\mathrm{id}}|
=
|G\setminus C|
+
|(G\cap C)\setminus P_{\mathrm{id}}|.
```

The first term measures retrieval misses; the second measures downstream selection misses. A separate amount-error term is needed to recover the official amount-aware recall. The archived TRAIN v4 scorer establishes **87.8214% official allocation recall**; it does not establish the draft’s candidate-coverage decomposition. Golden labels belong only in this independent evaluation step.

### 5.2 Tier Resolution Distribution & Search Complexity (Full TRAIN `v4`)

From [audit_report_train.json](work/audit_report_train.json) and [solver_report_train.json](work/solver_report_train.json):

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
| **Stages 1–3 DB Build (`sample`)** | `2.28s` | — | `43.11 MB` SQLite | `153.84 MB` peak | [build_report_sample.json](work/build_report_sample.json) |
| **Stages 1–3 DB Build (Full TRAIN)** | **`156.03s`** (2.6 min) | `131,637` PDFs in `15.42s` (`100%`), `50,890` RAs in `5.20s` (`100%`) | `2,698.62 MB` (2.70 GB SQLite, 25 indexes) | **`528.81 MB`** peak | [build_report_train.json](work/build_report_train.json) |
| **Stages 4–6 Solve (`sample`, 4 workers)** | `1.64s` | `5,182 txns/s` | `30,707` rows | `36.86 MB` main | [solver_report_sample.json](work/solver_report_sample.json) |
| **Stages 4–6 Solve (Full TRAIN, 6 workers)** | **`716.16s`** (11.9 min; `US01` critical path `692.24s`) | **`2,080.4 txns/s`** | `4,927,759` rows (`.csv.gz`, write `9.63s`) | `1,402.8 MB` main; worker RSS / simultaneous combined peak not recorded in the supplied report | [solver_report_train.json](work/solver_report_train.json) |
| **Stage 7 Official Evaluation (Full TRAIN + 8 windows)** | `55.64s` | — | — | — | [eval_train_v4.json](work/eval_train_v4.json) |

### 5.4 Accounting Consistency Audit (Input-Only, Zero Golden Access)

From [audit_report_train.json](work/audit_report_train.json):

- **Solver-internal counters:** the [solver report](work/solver_report_train.json) records **0** negative-open and **0** exceeds-total violations. These counters do not establish full ledger consistency: the separate lifecycle audit below finds actual aggregate conflicts.
- **Exact cash conservation on clean same-currency settlements:** **`1,099,356 / 1,109,996 = 99.04%`**. The audit records **10,640** non-conserved clean transactions including card-fee effects. It does not publish an exact fee-adjusted residual count, so the draft’s 99.95% adjustment is not independently established.
- **Item lifecycle balance audit (`4,597,649` distinct items touched):** `4,551,648` (`99.00%`) fully cleared, `34,788` (`0.76%`) partially cleared, `3,577` (`0.078%`) over-cleared, and `47` (`0.001%`) under-zero net-cleared items. The report counts these conflicts without establishing their individual causes.

---

## 6. Conclusions & Next Scientific Directions

### 6.1 Evidence Integration and Constrained Accounting

The recorded full TRAIN score is **90.89**, with **97.63%** pair precision and **93.14%** transaction accuracy. This supports the implemented deterministic approach under the supplied policies; it does not establish that trained ranking is unnecessary on all future data.

### 6.2 Controlled Comparisons for Unresolved Mechanisms

**Windowed joint assignment:** generate competing supported hypotheses before committing balances. For split settlements, a necessary same-currency aggregate condition is

```math
\sum_{j=1}^{K} y_{t_j}=\sum_{i\in S}\sigma_i b_i.
```

That equality alone does not prove a unique partition. Compare a chronological greedy selector with a joint selector using the same hypothesis pool and evidence weights.

**Credit-note and noisy-reference retrieval:** log candidate coverage before claiming a retrieval/search decomposition, then measure whether new candidates repair the weak segments without increasing accounting conflicts.

**Residual disambiguation:** investigate the **53,697 false-positive `UNIDENTIFIED` rows** reported by the scorer. Better supported retrieval, joint decisions, or a separately tested model are hypotheses, not guaranteed score gains.

### 6.3 Freeze the Baseline and Report Limitations

Preserve source hashes, predictions, and input evidence; reserve a later evaluation population before further tuning. Report score, per-segment regressions, candidate recall, accounting conflicts, runtime, and optimization status. Full TRAIN has already been inspected and cannot serve as a fresh blind test.

## 7. Reproduction, Sources, and Publication Notes

The full commands and previous implementation-oriented explanation are preserved in [the reproduction guide](reports/reproduction-and-score-analysis.md#7-reproduction). The bundled synthetic sample is sufficient to rebuild and score the sample run using Python 3.12; full TRAIN input archives remain outside Git.

- **Original report:** [Gemini’s verbatim `experimental_report.md`](reports/gemini-experimental-report.original.md).
- **Policy authority:** [POLICIES.md](bankrec-docs-and-masters/POLICIES.md), [FORMAT.md](bankrec-docs-and-masters/FORMAT.md), and [official scorer](bankrec-docs-and-masters/starter/bankrec_score.py).
- **Recorded measurements:** [TRAIN v4 evaluation](work/eval_train_v4.json), [ablation summary](work/ablation_sample.json), [density profile](work/density_analysis_train.json), and [independent lifecycle audit](work/audit_report_train.json).
- **Fresh sample verification:** [evaluation](work/eval_sample_verified.json), [build](work/build_report_sample_verified.json), [solver](work/solver_report_sample_verified.json), [audit](work/audit_report_sample_verified.json), and [source provenance](work/verification_sample_manifest.json).
- **Mathematical source:** J. C. Lagarias and A. M. Odlyzko, [*Solving Low-Density Subset Sum Problems*](https://web.stevens.edu/algebraic/Files/SubsetSum/p229-lagarias.pdf), Journal of the ACM 32(1), 229–246 (1985), [DOI](https://doi.org/10.1145/2455.2461).

Publication corrections: the discount grace is **3 days**; withholding rates are **1.25%, 1.5%, or 10%**; eligible bank-charge shortfalls must satisfy **both 60 EUR equivalent and 2% caps**. Numeric progression tables were regenerated from the linked JSON files. Density statements now distinguish descriptive statistics from target-specific uniqueness proofs. Unsupported candidate-coverage, worker-memory, and fee-adjusted conservation claims are identified explicitly. TRAIN, LIVE, retrospective windows, archived ablations, and the fresh sample run remain separate evaluation populations.

Prepared for publication on **1 December 2026**. Original-report SHA-256: `5a57f5e0622ca2cf356020f0c93e2387ef41e67b2362e3e921bdffd86330d492`.
