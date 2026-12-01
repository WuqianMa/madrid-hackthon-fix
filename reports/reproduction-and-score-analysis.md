# Madrid bank reconciliation — experiment report

**Team:** Jiahua Tang and Wuqian Ma

**Experiment:** deterministic evidence retrieval, constrained allocation, and chronological balance replay

**Verified sample score:** **89.27 / 100**, covering **8,499 / 8,499 transactions**

**Recorded full TRAIN score:** **90.89 / 100**; this is a development result, not a LIVE or FINAL score.

This repository continues the bank-reconciliation research in [WuqianMa/hackthon](https://github.com/WuqianMa/hackthon). The earlier project combined deterministic accounting rules with learned candidate ranking and reported **81.39 on LIVE**. This experiment builds a separate, standard-library Python solver around an indexed evidence database, without a trained ranking model. The two scores use different evaluation populations and **do not establish a 9.50-point improvement**. The previous result and architecture are documented in the [earlier project report](https://github.com/WuqianMa/hackthon/blob/2ed90329045becf403be78a763411f2f974eddc5/README.md).

## 1. Research question and reformulation

The initial question is easy to under-specify:

> Which invoice has the closest name, reference, and amount to this bank transaction?

The more useful formulation is:

> Which supported allocation of open invoices and credit notes explains this payment or connected payment episode, its cash movements, and its accounting exceptions, given the source documents and prior balance state?

This changes what the implementation searches for:

| Aspect | Simple matching question | Reformulated question |
| --- | --- | --- |
| Unit of reasoning | One transaction and one invoice | One or more transactions, invoices, and credit notes |
| Candidate retrieval | Similar amount or bank memo | Entity, debtor, group, IBAN, mandate, reference, service period, and source links |
| Evidence | Flattened transaction text | Indexed facts from remittances, payment batches, invoice PDFs, and bank XML |
| Accounting | Cash equals invoice total | Distinguish cash received, amount cleared, credits, deductions, FX, and residual balances |
| Time | Independent decisions | Previous allocations, later returns, duplicate payments, and remaining balances |
| Uncertainty | Pick a plausible invoice | Search supported alternatives; retain `UNIDENTIFIED` when the evidence warrants it |

For example, a **900 EUR** receipt can clear a **1,000 EUR invoice** and a **100 EUR credit note**. Searching only for a 900 EUR invoice misses both correct allocation rows. The CSV still records both item amounts as positive numbers; the accounting equation uses the credit note with a negative sign. Likewise, a valid 2% early-payment discount on an open 1,000 EUR invoice can mean **980 EUR cash but 1,000 EUR cleared**, with `SHORT_DISCOUNT`, subject to the policy deadline. Sources: [POLICIES §§1–3](../bankrec-docs-and-masters/POLICIES.md) and [output contract](../bankrec-docs-and-masters/FORMAT.md).

The executable implementation currently resolves transactions with shared chronological state and selected cross-transaction links. General joint optimization of every N:M payment episode remains future work; the reformulated question is broader than the implemented search.

## 2. Why this can improve the score

The official objective is:

```text
Score = 100 × (0.50 × allocation F1
             + 0.30 × whole-transaction accuracy
             + 0.20 × exception macro-F1)
```

The exact implementation is [starter/bankrec_score.py](../bankrec-docs-and-masters/starter/bankrec_score.py); the metric definitions are in [FORMAT.md](../bankrec-docs-and-masters/FORMAT.md).

- **Recover complete groups.** Allocation F1 carries half the score. A remittance or batch can expose many correct item links that a single-invoice question never proposes. Correct amounts must also be within `max(0.01, 0.5% of the golden amount)`.
- **Make the whole transaction correct.** Transaction accuracy requires the complete item set, amounts, and exceptions, or the correct no-item category and exception. One missing credit note can invalidate an otherwise mostly correct payment.
- **Explain differences explicitly.** Discount, withholding, dispute, bank charge, partial payment, and FX are different accounting mechanisms. Treating every short payment as `PARTIAL` damages exception macro-F1 and transaction accuracy.
- **Narrow the search using evidence.** Naive subset enumeration has up to `2^n` combinations. Entity, party, currency, dates, and source links reduce the candidate pool before bounded search. Equal amounts alone are weak evidence.
- **Reuse balance state.** An invoice paid twice is not two normal clearings. A return reopens the original allocation. Temporal state helps distinguish these cases.

A one-percentage-point improvement in allocation F1 contributes **0.50 score points** if the other metrics stay fixed; the corresponding contributions are **0.30** for transaction accuracy and **0.20** for exception macro-F1. With ten represented exception classes, raising one class's F1 by 0.10 contributes approximately **0.20 score points**, all else equal.

**Interpretation:** reformulating the question is useful when it leads to better evidence extraction, candidate coverage, group hypotheses, and accounting decisions. This code has no runtime LLM prompt. No prompt-only A/B experiment was performed, so wording alone has no measured score gain here.

## 3. Experimental method

The organizer supplies synthetic financial data, master records, accounting policies, and labeled TRAIN allocations. The sample contains one TRAIN month. Full TRAIN spans **2021-07-01 through 2025-06-30**. The phase definitions and known distribution shifts are described in [the organizer's README](../bankrec-docs-and-masters/README_EN.md).

```mermaid
flowchart LR
    A[Bank records and accounting items] --> C[Indexed SQLite evidence]
    B[PDFs, remittances, XML, and batches] --> C
    C --> D[Resolve parties and retrieve candidates]
    D --> E[Evidence rules and bounded subset search]
    E --> F[Chronological allocation and balances]
    F --> G[Five-column submission]
    G --> H[Independent official scoring and audit]
```

| Stage | Implementation and evidence |
| --- | --- |
| Normalize identifiers, names, dates, and integer-cent amounts | [src/utils.py](../src/utils.py) |
| Parse inputs and build indexed relational tables | [src/build_db.py](../src/build_db.py): items, PDF facts, remittance headers/lines, batches, payment runs, and party IBANs |
| Pair supported bank movements and classify non-item activity | [src/solver.py](../src/solver.py): global double-entry pass and category rules |
| Resolve batches and documentary payment groups | [src/solver.py](../src/solver.py): direct debits, cards, cheques, payment runs, and remittances |
| Resolve references, service months, and residual candidate subsets | [src/solver.py](../src/solver.py): reference retrieval, party-scoped search, and balance updates |
| Evaluate independently against golden labels | [src/evaluate.py](../src/evaluate.py), calling the bundled official scorer |
| Audit accounting consistency and runtime | [src/audit_metrics.py](../src/audit_metrics.py) |
| Remove evidence sources for archived sample comparisons | [src/ablation_sample.py](../src/ablation_sample.py) and [saved ablation summary](../work/ablation_sample.json) |

The builder, solver, and input audit do not load `golden_allocations.csv.gz`. Labels are loaded by the evaluator. This separation prevents direct label access during inference; repeatedly examining development scores still means these are development experiments, not blind generalization tests.

## 4. Results

### Sample progression

| Run | Score | Allocation F1 | Transaction accuracy | Exception macro-F1 | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Official starter, recorded | 11.28 | 7.35% | 24.80% | 0.85% | [starter evaluation](../work/eval_starter_sample.json) |
| Deterministic v1, recorded | 76.81 | 78.28% | 85.36% | 60.32% | [v1 evaluation](../work/eval_sample_v1.json) |
| v2, recorded | 88.82 | 89.60% | 92.59% | 81.21% | [v2 evaluation](../work/eval_sample_v2.json) |
| v3, recorded | 88.91 | 89.63% | 92.85% | 81.22% | [v3 evaluation](../work/eval_sample_v3.json) |
| v4b, recorded | 89.27 | 89.93% | 93.41% | 81.43% | [v4b evaluation](../work/eval_sample_v4b.json) |
| Current source, freshly verified | **89.27** | **89.93%** | **93.41%** | **81.43%** | [fresh evaluation](../work/eval_sample_verified.json) |

The fresh verification rebuilt the database from the bundled sample in a separate temporary directory, ran the solver, scored the predictions, and ran the input audit. It produced **30,707 rows**, covered all **8,499 transactions**, and passed scorer validation with **zero validation errors**. Allocation precision was **99.29%** and recall **82.18%**: recovering missing supported groups remains valuable. Supporting records: [build report](../work/build_report_sample_verified.json), [solver report](../work/solver_report_sample_verified.json), [audit](../work/audit_report_sample_verified.json), and [verification provenance](../work/verification_sample_manifest.json).

The recorded starter-to-v4b difference is **+77.99 points on the same sample**. It combines implementation changes across versions and is not an isolated measurement of question wording. Only the current source was rerun for this publication; historical source snapshots for v1–v3 are not supplied here.

### Recorded full TRAIN results

| Run | Score | Allocation F1 | Transaction accuracy | Exception macro-F1 | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| v3 | 89.30 | 91.42% | 90.82% | 81.72% | [TRAIN v3](../work/eval_train_v3.json) |
| v4 | **90.89** | **92.47%** | **93.14%** | **83.55%** | [TRAIN v4](../work/eval_train_v4.json) |

The recorded full TRAIN run covers **1,489,931 transactions** in **4,927,759 output rows**. The **+1.59-point** difference is a recorded development comparison. Full TRAIN was not rerun for this publication.

The four-year aggregate exceeds the official single-upload size/row caps, so `evaluate.py` temporarily relaxes those caps for that local aggregate. It also records eight half-year scores using the **unmodified official limits**, ranging from **90.43 to 91.37**, all valid. Those windows are retrospective slices, not untouched holdouts. See [`half_year_unmodified_scores`](../work/eval_train_v4.json) and [the evaluation implementation](../src/evaluate.py).

### Archived component-removal experiments

All differences below use the **recorded v3 sample baseline of 88.91**, not the current 89.27 result.

| Evidence/search removed | Score | Difference from v3 | Source |
| --- | ---: | ---: | --- |
| None: full v3 baseline | 88.91 | 0.00 | [baseline](../work/eval_sample_v3.json) |
| Bank XML enrichment | 88.91 | 0.00 | [no XML](../work/eval_ablation_no_xml_chrgs.json) |
| PDF facts and PDF-derived IBANs | 88.36 | -0.55 | [no PDFs](../work/eval_ablation_no_pdfs.json) |
| Remittance advices | 78.71 | **-10.20** | [no remittances](../work/eval_ablation_no_remittance_advices.json) |
| Batch/payment-run channels | 79.47 | **-9.44** | [no batches](../work/eval_ablation_no_batches.json) |
| Subset search, separate recorded run | 82.89 | -6.02 | [no subset search](../work/eval_ablation_no_subset.json) |
| XML, PDFs, remittances, and batches together | 66.78 | **-22.13** | [CSV-only comparison](../work/eval_ablation_csv_only_no_docs.json) |

These observations support prioritizing document-linked group retrieval over amount-only matching. The effects overlap and **must not be added together**. These experiments were not rerun for publication. The archived no-subset result exists as a report, but the current `ablation_sample.py` does not implement that variant. A zero XML effect on this sample does not show that XML is useless on other periods or bank formats.

## 5. Remaining errors and next experiments

The recorded TRAIN v4 report identifies the following weaknesses:

| Segment or exception | Recorded performance | Next experiment |
| --- | ---: | --- |
| AR N:M payments | 34.26% transaction accuracy | Generate connected multi-payment hypotheses and reconcile shared residuals jointly |
| AR invoice + credit-note groups | 61.20% transaction accuracy | Expand parent-invoice/credit links and signed group hypotheses |
| AR same-amount FIFO | 73.33% transaction accuracy | Improve party resolution and policy-grounded ordering |
| `UNIDENTIFIED` | F1 0.5456; 53,697 false positives | Recover supported candidates currently missed before changing abstention thresholds |
| `OVERPAYMENT` | F1 0.5687 | Distinguish genuine excess cash from incomplete candidate groups |

Source: [TRAIN v4 segment and exception breakdown](../work/eval_train_v4.json). These are proposed experiments, not completed improvements.

The [recorded TRAIN audit](../work/audit_report_train.json) also reports **3,577 over-cleared items** and **47 negative net-cleared items**. A high competition score does not establish a fully consistent ledger. The PDF extractor and text rules target the supplied synthetic document templates, and the CLI currently supports only `sample` and `train`; LIVE/FINAL adaptation has not been validated in this repository.

For the next comparison, freeze a baseline, reserve a later time window before further tuning, change one component at a time, and measure official score, candidate recall, affected-segment accuracy, accounting conflicts, and runtime on the same evaluation population. Retain the output/provenance for both runs.

## 6. A practical reformulated task prompt

Use the following as an engineering brief for a follow-up experiment:

> Improve the official bank-reconciliation score by finding evidence-supported allocations, including groups of invoices and credit notes. Read POLICIES.md and FORMAT.md first. Resolve the legal entity and actual debtor using source references, aliases, IBANs, mandates, and allowed group relationships. Extract facts from remittances, payment batches, invoice PDFs, and bank XML into indexed tables. Generate candidate groups before ranking them. Use integer-cent arithmetic, item-currency clearing amounts, documented exception rules, and chronological open balances. Link returns to their original allocations and distinguish duplicates from normal payments. Use UNIDENTIFIED only when supported candidate search is exhausted; do not force equal-amount matches. Keep golden labels outside inference. Compare one change against a frozen baseline on a reserved temporal window, reporting allocation F1, whole-transaction accuracy, exception macro-F1, candidate coverage, accounting conflicts, and runtime. Emit the official five-column CSV and a reproducible experiment report.

The effective change is the explicit objective, evidence, constraints, and evaluation contract. The archived results above support several of those implementation choices; they do not prove that this prompt itself improves a model's score.

## 7. Reproduction

Use **Python 3.12** on macOS or Linux. The solver uses only the Python standard library. The included organizer package contains policies, masters, the synthetic sample, and the reference scorer. Full TRAIN data, generated SQLite databases, prediction files, and virtual environments stay outside Git.

```bash
git clone https://github.com/WuqianMa/madrid-hackthon-fix.git
cd madrid-hackthon-fix
git remote add upstream https://github.com/WuqianMa/hackthon.git

python3.12 src/build_db.py --phase sample --workers 4
python3.12 src/solver.py --phase sample --workers 4
python3.12 src/evaluate.py --phase sample \
  --sub work/predictions_sample.csv.gz \
  --out-json work/eval_sample_reproduced.json
python3.12 src/audit_metrics.py --phase sample
```

To reproduce the larger TRAIN experiment, obtain the organizer's TRAIN archive from [the original data source](https://hackathon.usetalky.com/datos), extract it as `train/` alongside `src/`, then run:

```bash
python3.12 src/build_db.py --phase train --workers 8
python3.12 src/solver.py --phase train --workers 6
python3.12 src/evaluate.py --phase train \
  --sub work/predictions_train.csv.gz \
  --out-json work/eval_train_reproduced.json --half-years
python3.12 src/audit_metrics.py --phase train
```

Historical JSON reports remain under [work/](../work/). Paths and runtimes inside historical reports refer to the original experiment machine. The [historical baseline manifest](../joint/results/baseline_v4_manifest.json) predates the repository portability edits; use the [fresh verification manifest](../work/verification_sample_manifest.json) for the published source hashes.

## 8. References

- [Earlier project and reported LIVE experiments](https://github.com/WuqianMa/hackthon/blob/2ed90329045becf403be78a763411f2f974eddc5/README.md): project continuity, V3–V6 history, and the 81.39 LIVE result.
- [Organizer overview](../bankrec-docs-and-masters/README_EN.md): task, synthetic data, phase dates, and drift.
- [Data dictionary](../bankrec-docs-and-masters/DATA_DICTIONARY.md): available input tables and document fields.
- [Accounting policies](../bankrec-docs-and-masters/POLICIES.md): clearing amounts, exceptions, party relationships, and document semantics.
- [Submission and scoring specification](../bankrec-docs-and-masters/FORMAT.md) and [official scorer](../bankrec-docs-and-masters/starter/bankrec_score.py): exact evaluation contract.
- [Current sample verification](../work/eval_sample_verified.json), [archived TRAIN evaluation](../work/eval_train_v4.json), and [archived ablations](../work/ablation_sample.json): quantitative evidence for this report.

Report prepared for publication on **1 December 2026**. Archived results are identified separately from the fresh sample verification throughout.
