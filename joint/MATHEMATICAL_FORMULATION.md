# Mathematical Formulation: Windowed & Graph-Based Joint Assignment for Bank Reconciliation

## 1. Boundary Between Candidate Generation and Allocation Decisions in Frozen V4

Inspection of the frozen baseline ([solver.py](file:///Users/q/Desktop/hackthon-try/src/solver.py)) reveals that Stages 4–6 currently entangle **evidence/candidate retrieval** with **irreversible chronological state mutation**:

1. **Non-item bank graph (`T0`, lines 264–380) & deterministic categories (`T1A`, lines 1885–1942):** Touch zero accounting items; exact singleton decisions independent of open-item balances.
2. **External-schedule channels (`T1B`, lines 1948–2350) & Remittance Advices (`T1.5`, lines 2354–2431):** Resolve batches (DD, Card, Cheque, Payment Run, Confirming), returns, and RAs, immediately mutating `item.open_cents` and `used_*` resource sets.
3. **Reference-anchored (`T2`, lines 2538–2728) & Party-partitioned subset search (`T3`, lines 2730–2957):** For each transaction $t$ in `(booking_date, bank_txn_id)` order, V4 queries `open_by_party` (already mutated by earlier decisions), runs `search_subset_exact()` returning **only the first** matching subset/item (FIFO bias), and immediately commits `open_cents -= alloc` before seeing any future transaction $t' > t$.

### Four Structural Failure Modes of Chronological Greedy Allocation

1. **Item Stealing (Unreferenced vs. Referenced / Service-Month Conflict):** An earlier unreferenced transaction $t_1$ chooses oldest open invoice $i_1$ (FIFO) from identical-amount or subset-sum candidates. A later transaction $t_2 > t_1$ explicitly references $i_1$ (via document number, service-month label, remittance advice, or batch), finds $b_{i_1}(t_2^-) = 0$, and fails (false `DUPLICATE_PAYMENT`, wrong fallback, or false `UNIDENTIFIED`).
2. **Chronological Error Cascade (Same-Amount FIFO & Subset Drift):** Once one transaction takes the wrong invoice or abstains, all subsequent identical-amount invoices shift out of phase.
3. **Coupled Partial / Split-Invoice Blindness (`2-to-1` and `N-to-M` Partial-Boundary Episodes):** An earlier unreferenced transfer $t_1$ pays part of an open invoice (or clears some invoices plus part of a boundary invoice, as observed in input account `CFR01000043` where $t_1 = 1838.79$ and $t_2 = 712.72$ citing two invoices sum exactly to three open invoices $2551.51$). Viewed in isolation, $t_1$ matches no full invoice or subset, so greedy V4 abstains on $t_1$ and misclassifies $t_2$.
4. **Multi-Transfer Joint Partitioning (`N-to-M`):** $K \in \{2, 3, 4\}$ unreferenced transfers $t_1, \dots, t_K$ jointly clear a chronological open-item episode $S$ ($\sum_{j=1}^K y_{t_j} = \sum_{i \in S} \sigma_i a_i$), where individual transfers exceed single-txn subset cardinality/search limits or suffer spurious collisions against the full open ledger $N > |S|$.

---

## 2. Explicit Settlement Hypothesis Representation

We strictly decouple **Hypothesis Generation** from **Allocation Optimization**.

Let $\mathcal{T}$ be the bank transactions in a legal-entity connected component (preserving the exact 14 legal-entity components from V4 after the global `T0` bank-to-bank double-entry pass) and $\mathcal{I}$ the accounting items (`ARI`, `ARC`, `API`, `APC`), each with integer total $a_i \in \mathbb{Z}_{>0}$ (cents), sign $\sigma_i \in \{+1, -1\}$ ($+1$ for invoices, $-1$ for credit notes), issue date $\tau_i$, due date $\delta_i$, currency $c_i$, entity $e_i$, and party $p_i$.

A **settlement hypothesis** $h \in \mathcal{H}$ is an immutable, policy-valid atomic decision covering one or more bank transactions:
$$h = \bigl(\, T(h),\; \mathcal{A}(h),\; \mathcal{R}(h),\; \Gamma(h),\; \text{tier}(h),\; w(h) \,\bigr)$$
where:
- $T(h) \subseteq \mathcal{T}$ ($|T(h)| \ge 1$) is the non-empty set of bank transactions resolved by $h$.
  - Single-transaction hypotheses $\mathcal{H}_1$: $|T(h)| = 1$.
  - Multi-transaction hypotheses $\mathcal{H}_M$: $|T(h)| \ge 2$ (split-invoice `K-to-1` partials, `K`-way exact `N-to-M` partitions, and partial-boundary joint episodes).
- $\mathcal{A}(h) = \{(t, i, x_{h,t,i}, \varepsilon_{h,t,i}, \delta_{h,t,i}, \pi_{h,t,i})\}$ is the list of item allocations produced if $h$ is selected:
  - $x_{h,t,i} \in \mathbb{Z}_{>0}$: reported allocation amount in **item currency** $c_i$ (`POLICIES.md §2`).
  - $\varepsilon_{h,t,i} \in \mathcal{E}_{\text{closed}}$: official exception code (`""`, `PARTIAL`, `OVERPAYMENT`, `SHORT_DISCOUNT`, `SHORT_BANK_CHARGES`, `SHORT_WITHHOLDING`, `SHORT_DISPUTE`, `DUPLICATE_PAYMENT`, `RETURNED`, `FX_DIFFERENCE`).
  - $\delta_{h,t,i} \in \mathbb{Z}$: **signed ledger consumption delta** applied to item $i$'s consumed balance at transaction $t$:
    - Full-clearing settlement (`""`, `SHORT_DISCOUNT`, `SHORT_WITHHOLDING`, `SHORT_BANK_CHARGES`, `FX_DIFFERENCE`, `OVERPAYMENT`, credit notes): $\delta_{h,t,i} = +x_{h,t,i}$ (clears remaining balance to $a_i$).
    - Partial / dispute settlement (`PARTIAL`, `SHORT_DISPUTE`): $\delta_{h,t,i} = +x_{h,t,i} < a_i$.
    - Return / reversal (`RETURNED`): $\delta_{h,t,i} = -x_{h,t,i}$ (re-opens item balance by $x_{h,t,i}$).
    - Duplicate payment (`DUPLICATE_PAYMENT`): $\delta_{h,t,i} = 0$ (does not alter ledger balance).
  - $\pi_{h,t,i} \in \{\text{NONE}, \text{REQUIRE\_FULL}, \text{REQUIRE\_CLEARED\_GE}(x), \text{REQUIRE\_REMAINDER}(a_i - x)\}$: chronological precondition at $t^-$.
- $\mathcal{R}(h)$ is the set of external unique schedule resources consumed by $h$ (e.g., `("RA", ra_id)`, `("DD", batch_id)`, `("CARD", acct, sid)`, `("CHQ", dep_id)`, `("PR_E2E", e2e)`, `("PR_RUN", run_id)`).
- $\Gamma(h)$ is the non-item category if $\mathcal{A}(h) = \emptyset$ (including the explicit abstention hypothesis $h_\emptyset(t)$ with `UNIDENTIFIED`/`UNIDENTIFIED` for AR receipts or fallback for AP).
- $w(h) \in \mathbb{Z}$ is the deterministic integer evidence-and-consistency score.

### Key Expansion Over V4 Within $\mathcal{H}_1(t)$

Instead of stopping at the first FIFO match, $\mathcal{H}_1(t)$ explicitly enumerates bounded competing alternatives:
- **All open same-amount exact matches** (up to $K_{\text{same}} = 12$ oldest eligible items, differentiated by a small deterministic FIFO tie-breaker decay), enabling a later referenced or service-month transaction to claim its specific invoice while earlier unreferenced transactions take the remaining oldest invoices.
- **Multiple distinct exact subset-sum solutions** (up to $K_{\text{sub}} = 6$ distinct subsets per transaction across $k=1,2,3,\dots$, including invoice-minus-credit-note combinations), enabling conflict-free joint selection when two transfers share candidate items.
- **Alternative reference interpretations** (exact vs. invoice-minus-CN vs. discount vs. withholding vs. bank charges vs. PDF tranche vs. partial vs. truncated-ref completion vs. overpayment vs. duplicate).
- **Explicit abstention $h_\emptyset(t)$** with $w(h_\emptyset(t)) = 0$.

---

## 3. Discrete & Integer Optimization Formulation

Let $G = (V_T, V_I, V_R, \mathcal{H}(G))$ be a conflict component inside a window or adaptive graph partition, with initial carried-in consumed item balances $c_i^{(0)} \in [0, a_i]$ (so initial open balance is $b_i^{(0)} = a_i - c_i^{(0)}$) and initial consumed resource flags $r_q^{(0)} \in \{0, 1\}$.

### 3.1 Decision Variables

- **Hypothesis selection:** $z_h \in \{0, 1\}$ for every $h \in \mathcal{H}(G)$.
- **Auxiliary integer allocation variables (inside multi-transaction subproblem synthesis):** For a candidate multi-transaction episode $(t_1, \dots, t_K)$ and candidate open item set $S$:
  - **Discrete $K$-way partition submodel (`M2a`):** Binary $x_{i,j} \in \{0, 1\}$ assigning item $i \in S$ to transfer $t_j$.
  - **Coupled partial-boundary flow submodel (`M2b`):** Integer monetary flows $f_{i,j} \in \{0, \dots, b_i^{(0)}\}$ with binary activity $u_{i,j} \in \{0, 1\}$ and split-boundary indicator $s_i \in \{0, 1\}$, constrained to at most one split invoice per transition ($\sum_i s_i \le K - 1$) and honoring any explicit document references on $t_j$.

### 3.2 Hard Accounting & Chronological Constraints (Global Component Model)

1. **Exact Transaction Coverage & Mutual Exclusion:**
   $$\sum_{h \in \mathcal{H}(G) : t \in T(h)} z_h = 1 \qquad \forall t \in V_T$$
   Since every $t \in V_T$ has $h_\emptyset(t) \in \mathcal{H}(G)$, the feasible set is always non-empty.

2. **External Resource Uniqueness:**
   $$\sum_{h \in \mathcal{H}(G) : q \in \mathcal{R}(h)} z_h \le 1 - r_q^{(0)} \qquad \forall q \in V_R$$

3. **Chronological Ledger Consistency at Every Event:**
   For each item $i \in V_I$, order all transactions touching $i$ chronologically as $t_{i,1} < t_{i,2} < \dots < t_{i,L_i}$ (by `(booking_date, bank_txn_id)`). Define the cumulative consumed balance of item $i$ after event $r$:
   $$C_{i,r}(z) = c_i^{(0)} + \sum_{k=1}^{r} \sum_{h \in \mathcal{H}(G) : (t_{i,k}, i) \in \mathcal{A}(h)} \delta_{h, t_{i,k}, i}\, z_h$$
   Enforce at **every** chronological event $r \in \{1, \dots, L_i\}$:
   $$0 \le C_{i,r}(z) \le a_i$$
   This prevents over-clearing at any intermediate date, prohibits returning an unsettled item, and permits legitimate settle $\rightarrow$ return (`-x`) $\rightarrow$ re-settle (`+x`) lifecycles.

4. **Chronological Preconditions (`DUPLICATE_PAYMENT`, `RETURNED`, `PARTIAL` Remainder):**
   Let $C_{i,r-1}(z)$ denote the consumed balance strictly before event $r$ ($C_{i,0}(z) = c_i^{(0)}$):
   - If $h$ emits `DUPLICATE_PAYMENT` on item $i$ at event $r$:
     $$C_{i,r-1}(z) \ge a_i \cdot z_h \qquad (\text{item } i \text{ must already be fully cleared before } t_{i,r})$$
   - If $h$ emits `RETURNED` reopening amount $x$ on item $i$ at event $r$:
     $$C_{i,r-1}(z) \ge x \cdot z_h$$
   - If $h$ clears a partial remainder ($x < a_i$ with $\varepsilon = \text{""}$, e.g. remainder after a partial or dispute deduction):
     $$z_h = 1 \implies C_{i,r-1}(z) + x \in [a_i - 2,\; a_i]$$
     (linearized cleanly in CP-SAT via `only_enforce_if(z_h)`!).

5. **Currency, Legal Entity, Issue-Date & Cash Conservation Constraints:**
   Enforced by construction inside hypothesis generation and subproblem CP-SAT constraints:
   - Same legal entity (or `ES00` holding AP for `{ES01, ES02, PT01}`).
   - `issue_ord(i) <= booking_ord(t) + grace` (preventing paying unissued future invoices).
   - Clean same-currency settlements satisfy $\left|\sum_i \sigma_i x_{h,t,i} - y_t\right| \le 2$ cents; FX, discount, withholding, and bank-charge hypotheses obey `POLICIES.md §3` thresholds verbatim.

### 3.3 Evidence-Based Inference Objective (Zero Ground-Truth Leakage)

$$\max_{z \in \{0,1\}^{|\mathcal{H}(G)|}} \sum_{h \in \mathcal{H}(G)} w(h)\, z_h$$

The integer weight $w(h)$ reflects strictly observable evidence strength, accounting consistency, and ambiguity penalties — **never** the official competition evaluation metric (since golden labels are unavailable at inference):

| Evidence Tier / Hypothesis Class | Base Score $w_0$ | Tie-Breaks & Ambiguity Penalties |
| :--- | ---: | :--- |
| `T0` Double-entry bank graph / `T1A` Bank categories | `+100,000` | Deterministic non-item |
| `T1B` Exact Batch / Payment Run / DD / Card / Cheque / Return | `+90,000` | `+500` per matched schedule line |
| `T1.5` Remittance Advice (exact ref or exact amt+party) | `+85,000` | `+500` per resolved RA line |
| `T2` Explicit Document Reference (exact / tranche / discount / WH / bank chg) | `+60,000` | `-20` per fuzzy edit; `+2,000` for PDF clause exact match |
| `T2` Explicit Reference + CN netting / truncated completion | `+52,000` | `-300 * (k - 1)` parsimony |
| `T2` Explicit Reference partial / overpayment / duplicate | `+40,000` | `-5,000` if plural hint contradicts overpayment |
| `T3` Service-month exact (PDF or `POLICIES §5.6` month+1) | `+48,000` | Strongly beats unreferenced FIFO (`+35,000`)! |
| `T3` Exact 1:1 Party-Amount match | `+35,000` | `-50 * fifo_rank` (prefers oldest open item when uncontested, yields to later referenced/service-month txn!) |
| `T3` Exact PDF tranche / discount / withholding / XML bank charges / FX | `+32,000` | `-50 * fifo_rank` |
| `T3` Exact 1:N Subset / Invoice-minus-CN ($k \ge 2$) | `+28,000` | `-600 * (k - 1) - 1,500 * log2(n_alt_subsets) - 50 * avg_fifo_rank` |
| `M1` Joint 2-to-1 Split-Invoice Partial + Remainder ($y_1 + y_2 = a_i$) | `+42,000` (covers 2 txns!) | `-200 * date_gap_days - 3,000 * (n_matching_invs - 1)` |
| `M2a` Joint $K$-way Exact N-to-M Partition ($K$ txns clear exact prefix $S$) | `+24,000 * K` | `+8,000` if proven unique; `-6,000` if multiple partitions exist; only emitted if $K^m / Y^{K-1}$ or uniqueness check passes! |
| `M2b` Joint Coupled Partial-Boundary Episode ($K$ txns, 1 split item) | `+22,000 * K` | Requires exact joint sum to $\le 2$ cents + explicit ref or clean prefix anchor |
| `T3` Single-open-invoice Partial / Overpayment / Duplicate | `+20,000` | Guarded by `party_conf >= 0.85` |
| `T4` Explicit Abstention (`UNIDENTIFIED` / fallback) | **`0`** | Baseline floor: any hypothesis with net score $\le 0$ is rejected in favor of abstention! |

Notice the key structural property: **an unreferenced FIFO match (`+35,000 - 50*rank`) yields cleanly to a referenced (`+60,000`) or service-month (`+48,000`) transaction competing for the same invoice**, because sacrificing `50` points on `t_1` (taking the second-oldest identical invoice) unlocks `+48,000` or `+60,000` on `t_2` (which would otherwise abstain at `0`)!

---

## 4. Solver Methods: Structure, Exactness, and Limitations

### 4.1 Exact Singleton Elimination ($O(1)$)
A transaction $t$ whose candidate items appear in **no other transaction's hypotheses** (and which participates in no multi-txn episode or shared external resource) forms an exact size-1 connected component. Selecting $\arg\max_{h \in \mathcal{H}(t)} w(h)$ is **provably globally optimal** in $O(|\mathcal{H}(t)|)$ time.

### 4.2 Minimum-Cost Flow (`ortools.graph.python.min_cost_flow.SimpleMinCostFlow`)
- **Compatible Subproblem Class:** Any conflict component $G$ where every hypothesis $h \in \mathcal{H}(G)$ is either:
  - Abstention / non-item category ($\mathcal{A}(h) = \emptyset$), OR
  - A **single-item full settlement** ($|\mathcal{A}(h)| = 1$, $\delta_{h,t,i} = a_i$, $c_i^{(0)} = 0$, no `RETURNED` / `DUPLICATE_PAYMENT` / `PARTIAL` precondition, no shared external resource $V_R = \emptyset$, and $|T(h)| = 1$).
- **Mathematical Structure:** The constraint matrix of 1-to-1 bipartite matching with optional abstention is **Totally Unimodular (TU)**: every node corresponds to a transaction (supply `+1`) or an item (capacity `1` to sink), with a bypass arc of cost `0` for abstention and arc cost `-w(h)` for matching $(t, i)$. By Hoffman–Kruskal's theorem, every basic feasible solution is integral, and `SimpleMinCostFlow` finds a **proven global optimum** in polynomial time $O(|V| |E| \log |V|)$ with zero branching.
- **Limitations:** Cannot model multi-item set-packing hyperedges ($|\mathcal{A}(h)| \ge 2$, which breaks total unimodularity and makes the problem NP-hard), multi-transaction hypotheses ($|T(h)| \ge 2$), partial monetary balance conservation across multiple events, or conditional `DUPLICATE_PAYMENT` / `RETURNED` preconditions.

### 4.3 OR-Tools CP-SAT (`ortools.sat.python.cp_model.CpModel`)
- **Subproblem Class:** All non-TU conflict hypergraphs (multi-item subsets, signed credit notes, partial settlements, returns, duplicates, shared schedule resources, and multi-transaction `M1`/`M2a`/`M2b` hypotheses) as well as the inner `M2a`/`M2b` partition subproblems.
- **Mathematical Structure:** Exact 64-bit integer linear programming combined with SAT/Lazy Clause Generation. Enforces all chronological prefix-balance inequalities and conditional implications (`only_enforce_if`) with **zero floating-point rounding drift**.
- **Optimality Telemetry & Limitations:** Every CP-SAT solve runs with an explicit wall-clock cap (`max_time_in_seconds`), a warm-start hint from the chronological greedy solution (guaranteeing a feasible fallback solution even on timeout!), and records exact solver status (`OPTIMAL`, `FEASIBLE`, `UNKNOWN`), incumbent objective, dual `best_objective_bound`, and optimality gap. Worst-case search complexity is exponential in component size; therefore large components require bounded partitioning.

---

## 5. Conflict Graph, Exact vs. Heuristic Decomposition & Subset-Sum Identifiability

### 5.1 Exact Decomposition vs. Heuristic Partitioning
- **Exact Level 1 (Legal-Entity Components):** After the global `T0` bank-to-bank double-entry pass, the 14 legal-entity clusters (`{ES00,ES01,ES02,PT01}` + 13 standalone entities) have **zero cross-component item or resource edges** (100% exact).
- **Exact Level 2 (Bipartite Conflict Components within Scope):** Within a temporal window (Conditions B, C, D) or across the full timeline (Condition E), build the bipartite graph connecting every transaction $t$ to (a) every candidate item $i$ touched by any $h \in \mathcal{H}_1(t)$, (b) every shared external resource $q \in \mathcal{R}(h)$, and (c) every peer transaction $t'$ sharing a multi-transaction episode $h \in \mathcal{H}_M$. Connected components of this graph are **mathematically independent** — solving them separately is **100% exact**.
- **Heuristic Level 3 (Bounded Partitioning of Oversized Components):** When a connected component in Condition E (or a large window) exceeds $|V_T| > M_{\max}$ transactions (e.g., $M_{\max} = 80$ for long-lived high-activity distributors), exact joint solving across 4 years is computationally prohibitive. We apply an **adaptive minimum-cut temporal split**: choose a cut date $\tau^*$ near the midpoint of the oversized component minimizing the number of active candidate item edges crossing $\tau^*$, solve the left sub-component, commit its ledger state $c_i$, and pass that exact balance forward to the right sub-component. **Every heuristic split is logged**, reporting the exact count of oversized components split and the exact number of cross-cut conflict edges omitted.

### 5.2 Joint Identifiability vs. Single-Transaction Subset-Sum Density
For a single unreferenced transaction $t$ against $N$ open items with sum scale $S$, the Lagarias–Odlyzko density $d = N / \log_2(\max_i a_i)$ provides a *statistical* phase-transition indicator: when $d > 1$, the average collision count $2^N / S$ exceeds $1$, **though density $d > 1$ does NOT prove that every specific target amount has multiple solutions** (some specific targets remain uniquely realizable even at $d > 1$).

Joint multi-transaction optimization improves identifiability through two distinct algebraic mechanisms:
1. **Pool Shrinkage ($N \rightarrow m$):** When $K$ transfers jointly equal a chronological prefix of $m < N$ open items, items outside the cleared prefix are eliminated, reducing single-transfer collision volume by $2^{N - m}$.
2. **Multi-Dimensional Constraint Tightening ($K \ge 3$):** Partitioning $m$ items into $K$ disjoint transfers summing to $(y_1, \dots, y_K)$ with $\sum y_j = \sum_{i=1}^m \sigma_i a_i$ imposes $K - 1$ independent linear equations over $K^m$ partitions, giving expected collision density $O(K^m / S^{K-1})$. For example, on real input account `CDE01000041` ($m = 22$, $K = 3$, $S = 9.49 \times 10^6$ cents), $3^{22} / S^2 \approx 3.5 \times 10^{-4} \ll 1$, and exhaustive CP-SAT enumeration confirms the 3-way partition is **provably unique** despite $d = 22 / \log_2(1.92 \times 10^6) \approx 1.05 > 1$.

