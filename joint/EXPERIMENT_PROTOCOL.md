# Controlled Experiment Protocol: Greedy vs. Windowed & Graph-Based Joint Assignment

## 1. Frozen Baseline Preservation

Before writing any joint solver code, the V4 baseline (`Score = 90.89` on full 4-year TRAIN; `89.27` on `sample`) is frozen in [baseline_v4_manifest.json](file:///Users/q/Desktop/hackthon-try/joint/results/baseline_v4_manifest.json) with exact file sizes, timestamps, and SHA-256 checksums.

- **Read-only reuse:** All joint experiments read `work/bankrec_sample.sqlite` and `work/bankrec_train.sqlite` strictly via SQLite URI `mode=ro`. Original source documents are not reprocessed.
- **Isolated workspace:** All new code, unit/regression tests, documentation, predictions, and JSON telemetry live strictly inside `/Users/q/Desktop/hackthon-try/joint/`.
- **Strict Ground-Truth Isolation:** `golden_allocations.csv.gz` is **never opened, read, or referenced** by any hypothesis generator, conflict-graph builder, solver, or accounting auditor. Only the independent evaluator ([eval_joint.py](file:///Users/q/Desktop/hackthon-try/joint/src/eval_joint.py), invoking unmodified [bankrec_score.py](file:///Users/q/Desktop/hackthon-try/bankrec-docs-and-masters/starter/bankrec_score.py)) reads golden allocations.

---

## 2. Experimental Conditions

Every condition is evaluated on **identical transaction populations** and produces an official-format submission `.csv.gz` covering 100% of bank transactions.

| ID | Condition Name | Candidate Hypotheses | Allocation Engine | Lookahead Horizon $L$ | Reconciliation Regime |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **A** | `V4_frozen` | Frozen V4 inline | Frozen V4 chronological greedy | `0 days` | Strictly online |
| **A'** | `Greedy_SharedHyp` | Shared $\mathcal{H}_1$ (identical to B–E single-txn) | Chronological greedy over shared $w(h)$ | `0 days` | Strictly online |
| **B0** | `Joint_7d_SingleOnly` | Shared $\mathcal{H}_1$ only (identical to A') | Min-Cost Flow + CP-SAT in 7-day non-overlapping windows | $\le 7\text{ days}$ | Retrospective batch |
| **B** | `Joint_7d` | Full $\mathcal{H}_1 \cup \mathcal{H}_M$ | Min-Cost Flow + CP-SAT in 7-day non-overlapping windows | $\le 7\text{ days}$ | Retrospective batch |
| **C** | `Joint_30d` | Full $\mathcal{H}_1 \cup \mathcal{H}_M$ | Min-Cost Flow + CP-SAT in 30-day non-overlapping windows | $\le 30\text{ days}$ | Retrospective batch |
| **D** | `Joint_90d` | Full $\mathcal{H}_1 \cup \mathcal{H}_M$ | Min-Cost Flow + CP-SAT in 90-day non-overlapping windows | $\le 90\text{ days}$ | Retrospective batch |
| **E0** | `Joint_AdaptiveGraph_SingleOnly` | Shared $\mathcal{H}_1$ only (identical to A') | Min-Cost Flow + CP-SAT on relationship/conflict components | Component span (reported) | Retrospective graph |
| **E** | `Joint_AdaptiveGraph` | Full $\mathcal{H}_1 \cup \mathcal{H}_M$ | Min-Cost Flow + CP-SAT on relationship/conflict components | Component span (reported) | Retrospective graph |

### Causal Isolation Strategy
1. **`A'` vs. `A`**: Isolates the effect of **explicit multi-alternative candidate generation + unified objective weights** under strictly chronological greedy selection.
2. **`B0` / `E0` vs. `A'`**: Isolates the **pure causal effect of joint optimization** when the greedy and joint solvers receive **100% identical candidate hypotheses ($\mathcal{H}_1$) and objective weights ($w$)**!
3. **`B`, `C`, `D`, `E` vs. `E0` / `A'`**: Measures the additional gain from **multi-transaction joint settlement hypotheses ($\mathcal{H}_M$: split partials & N-to-M partitions)** and directly compares fixed temporal windows (`7d`, `30d`, `90d`) against relationship-based adaptive conflict components (`E`).

---

## 3. Window Boundary & Lookahead Semantics

### Non-Overlapping Window Partition (Conditions B, C, D)
Let $t_{\min}$ be the earliest booking date in the phase. For window width $W \in \{7, 30, 90\}$ days, assign every bank transaction $t$ to the unique window index:
$$k(t) = \left\lfloor \frac{\text{ord}(\text{booking\_date}_t) - \text{ord}(t_{\min})}{W} \right\rfloor$$
- **No transaction duplication:** Each transaction belongs to **exactly one** window $W_k$.
- **Exact balance handoff across boundaries:** Windows are processed sequentially $k = 0, 1, 2, \dots$. Before solving $W_k$, item consumed balances $c_i^{(k)}$ and consumed external resources $r_q^{(k)}$ equal the exact committed state after $W_{k-1}$. Therefore an invoice cleared in $W_{k-1}$ cannot be double-consumed in $W_k$, while a partial payment in $W_{k-1}$ leaves exact open balance $b_i = a_i - c_i^{(k)}$ available for settlement in $W_k$!
- **Explicit lookahead documentation:** Within window $W_k$, a transaction at the start of $W_k$ can observe bank transactions up to $W - 1$ days later inside $W_k$ (retrospective batch reconciliation). Strictly online reconciliation (`A`, `A'`) has lookahead $L = 0$.

### Adaptive Conflict-Graph Components (Condition E)
Within each of the 14 exact legal-entity components, we construct the transaction–item–resource–episode conflict graph across the full phase timeline (or, for scalability inside Condition E, linking transactions sharing candidate items, external resources, or multi-txn payment episodes within a generous episode horizon $\Delta_{\text{ep}} = 90$ days).
- Components with $|V_T| \le M_{\max}$ (`M_max = 80`) are solved **exactly** as a single optimization problem (zero heuristic boundary cuts).
- Components with $|V_T| > M_{\max}$ are recursively split at the **minimum-cut temporal boundary** (date minimizing cross-cut active candidate edges) and solved sequentially with exact state handoff. Both the number of heuristic splits and the exact number of omitted cross-cut edges are logged and reported.

---

## 4. Staged Execution, Development/Freeze Discipline & Limitations

1. **Stage 1 — Synthetic Counterexamples & Unit Regression Suite (`joint/tests/test_joint_solver.py`):**
   - 6 deterministic synthetic ledgers proving where greedy fails and joint succeeds:
     1. *Item Stealing (FIFO vs. Referenced)*: unreferenced `t1` steals invoice referenced by `t2`.
     2. *Service-Month Competition*: unreferenced `t1` steals monthly fee named by `t2` (`SERVICIOS MAYO`).
     3. *2-to-1 Split-Invoice Partial+Remainder*: $y_1 + y_2 = a_i$ among multiple open invoices.
     4. *3-way N-to-M Multi-Transfer Partition*: 3 transfers jointly partitioning an open invoice+CN prefix.
     5. *Coupled Partial-Boundary Flow (`CFR01000043` pattern)*: $t_1$ clears one invoice + partial of a second; $t_2$ cites the second + third.
     6. *Chronological Return & Duplicate Lifecycle*: settle $\rightarrow$ `RETURNED` $\rightarrow$ re-settle (valid) vs. `DUPLICATE_PAYMENT` before settlement (forbidden!).
   - Regression tests asserting zero balance violations, zero cross-window duplication, Min-Cost Flow vs. CP-SAT objective equivalence on TU components, and timeout fallback preservation.

2. **Stage 2 — Official `sample` Dataset (`2025-06`, `8,499` txns):**
   - Run all conditions (`A`, `A'`, `B0`, `B`, `C`, `D`, `E0`, `E`) on `sample` to validate end-to-end mechanics, verify `B`/`C`/`D` boundary handling (note `sample` spans 29 days, so `30d` and `90d` coincide on `sample` while `7d` tests 5 weekly boundaries!), and check runtime/memory scaling.

3. **Stage 3 — Input-Only Selected Ambiguous Development Population (`TRAIN` subset):**
   - Select **2 representative legal-entity components** (`DE01` and `FR01`, totaling `187,440` transactions over 4 years — ~12.6% of TRAIN) using **strictly input-only ambiguity criteria** (high multi-txn customer ratio, high identical-amount invoice incidence, substantial credit-note presence, diverse statement formats — NEVER using golden scores or V4 error rates!).
   - Measure runtime, memory, timeout rates, component sizes, and performance of `A`, `A'`, `B`, `C`, `D`, `E` on this dev slice.
   - Calibrate ONLY solver operational bounds (`M_max`, `cp_sat_time_limit_s`, hypothesis caps) and evidence weights on `sample` + `dev`.
   - **Freeze configuration** into `joint/results/frozen_config.json` (with SHA-256 hash) BEFORE running full 4-year TRAIN!

4. **Stage 4 — Full 4-Year TRAIN Evaluation (`1,489,931` txns):**
   - Execute the frozen configuration across all 14 legal-entity components for:
     - `A` (`V4_frozen` — preserved untouched),
     - `A'` (`Greedy_SharedHyp` — controlled same-hypothesis greedy),
     - `B` (`Joint_7d`), `C` (`Joint_30d`), `D` (`Joint_90d`), `E` (`Joint_AdaptiveGraph`), plus `E0` (`Joint_AdaptiveGraph_SingleOnly` for exact same-hypothesis isolation at full 4-year scale!).
   - Score every condition using the official scorer on the full 4-year dataset AND on all **8 individual 6-month windows** (`2021H2`..`2025H1`) with **100% unmodified** `bankrec_score.py`.
   - Compute exact transaction-level diff (`newly_corrected` vs. `regressions` relative to frozen V4 `A`, AND relative to `A'`), candidate/hypothesis coverage, component size histograms, solver optimality status/bounds/gaps, timeout rates, runtime, peak RSS, and full accounting consistency audit.

### Explicit Scientific Caveat (No Blind Test)
> [!WARNING]
> The 4-year TRAIN dataset (`2021-07` to `2025-06`) was previously inspected during the development of the frozen V4 baseline. Therefore, **full TRAIN is NOT a genuinely independent blind test**; it serves as a controlled benchmark comparing greedy vs. joint allocation algorithms under shared evidence and frozen policies, while true out-of-sample generalization to unseen future drift (`LIVE`/`FINAL`) cannot be claimed from TRAIN alone.

