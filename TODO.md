# TODO — pretty_fly_analytics

Reviewed 2026-12-20. Ranked, best first. Previous review (2026-12-01) landed item 1 of 5
(`39d1348`, merged 2026-12-03 — the five missing `GROUP_MAP` keys). **Items 2–5 were again
never touched** and are re-verified and carried forward. For the third cycle running,
exactly one of five proposed tasks shipped.

The new finding is that `resolved_by` and `resolution_time_minutes` — the two targets
`REPORT.md` §3.5/§3.6 explicitly mark `PENDING RE-RUN` — would **still come back leaked**
if you re-ran them today. `LEAKAGE_MAP` dropped three columns of a seven-column family.

No code was modified in this review. No ML deps on the review box (no `pandas`, no `torch`,
no `pip`), so every number below was recounted from the raw CSV/JSON with the stdlib.

---

## 1. `[DONE 2026-12-20]` The pending `resolved_by` re-run is still leaked — `avg_customer_msg_length` is a precision-1.000 lookup

`REPORT.md:285-289` correctly identified that `resolution_time_minutes`, `msg_count` and
`customer_msg_count` are one-column lookups for `resolved_by`, and
`LEAKAGE_MAP["resolved_by"]` (`nn/data_builder.py:476`) now drops all three. But the root
cause was never named: **every per-ticket message feature is an aggregate whose denominator
is the class label.** `data/support_messages.json` has exactly two transcript shapes —

- `customer|bot|customer` → 504 tickets, all `resolved_by == "bot"`
- `customer|bot|customer|agent|customer` → 700 tickets, all `resolved_by == "human"`

— so `customer_msg_count` is 2 ⟺ bot and 3 ⟺ human, with zero exceptions. Dropping that
column does not remove the tell; it only hides it one derivation deep. Four columns that
`LEAKAGE_MAP` keeps are still means or fractions over those same 2-vs-3 messages:

**`avg_customer_msg_length`** (`nn/data_builder.py:235-237`, `round(mean(len(body)), 1)`).
Message bodies are integers, so for 2 messages the mean is exactly `x.0` or `x.5`; for 3
messages it is `x.0`, `x.3` or `x.7` — **`x.5` is arithmetically unreachable and `x.3`/`x.7`
are unreachable for bot tickets.** Measured over all 1,204 tickets, the zero-model rule
"tenths digit ∈ {3,7} ⟹ human":

| | value |
|---|---|
| accuracy | **0.7865** |
| precision | **1.0000** (443 TP, **0 FP**) |
| recall | 0.6329 |
| majority baseline | 0.5814 |

**`pct_negative_msgs`** (`:298`) is `k/n` rounded to 4dp. `0.3333` and `0.6667` require
n=3 ⟹ human; `0.5` requires n=2 ⟹ bot. Only `0.0` and `1.0` are shared.
**`avg_sentiment`** / **`min_sentiment`** (`:296-297`) carry a weaker form of the same tell
(mean of 2 vs 3 four-decimal VADER compounds; `min` of 2 vs 3 draws).

This is not fixed by `76fdd4e`/`39d1348`: the leak is *within* a row, so
`GroupShuffleSplit` on `order_id` (`GROUP_MAP:496-497`) cannot touch it. It affects
`resolved_by` (`KEY_TARGETS[4]`, published Accuracy **1.000**) and
`resolution_time_minutes` (`KEY_TARGETS[5]`, RMSE **315 min**) — the latter because
`resolved_by` splits the target into non-overlapping ranges (verified: bot `[5, 29]` min,
human `[60, 1439]` min, zero overlap).

**Do** — fix the cause, not the symptom. In `_load_support_message_features` (`:216-272`)
and `_load_support_sentiment_features` (`:275-303`), compute every aggregate over a **fixed
window of the first 2 customer messages** of each ticket, so the denominator is 2 for all
1,204 tickets and the count tell disappears. This keeps the tone signal `REPORT.md:370`
cares about (`avg_sentiment` at rank 5 of `resolution_time_minutes`) instead of deleting it.
Add a comment recording that the denominator *was* the label.

Cheaper containment if you want it landed today: append
`avg_customer_msg_length`, `pct_negative_msgs`, `avg_sentiment`, `min_sentiment` to both
`LEAKAGE_MAP["resolved_by"]` (`:476`) and `LEAKAGE_MAP["resolution_time_minutes"]` (`:477`).
That makes the numbers honest but leaves §3.6 with nothing to report.

Residual risk either way: the *content* of the first 2 customer messages may still differ
between the two shapes. Note it; don't chase it this sitting.

_~40 min. Verifiable here with `python3 -m py_compile` plus the stdlib recount._

---

## 2. [BUG] Every reported metric still comes from weights the run threw away

_Carried forward from 2026-10-19, 2026-11-10 and 2026-12-01 — never touched. Unchanged in
the source._

`nn/model.py:219` restores `best_weights`, but `all_preds` / `all_targets` are reassigned at
the top of every epoch's validation block (`nn/model.py:181`) and still hold the **final**
epoch's predictions. The metric computed at `nn/model.py:222-233` therefore describes the
final-epoch model, not the restored best one. With `patience=5` that is a model five epochs
past its best checkpoint.

This contaminates everything downstream: `nn/evaluate.py:392-407` feeds the same stale
`preds`/`targets` into `eval_binary` / `eval_regression` / `eval_classification`, so all of
`REPORT.md` §3 measures a discarded model — while `permutation_importance`
(`nn/estimator.py:515`) and `--save_model` (`nn/estimator.py:528`) both use the *restored*
one. The printed number, the importance ranking and the shipped artefact do not describe the
same weights.

Same function, second issue: if `val_loss` is NaN on epoch 1, `inf - nan > min_delta` is
False, so `best_weights` stays `None` and `model.load_state_dict(None)` (`:219`) crashes
with a bare `AttributeError` five epochs later.

**Do:** after `model.load_state_dict(best_weights)`, run one more no-grad pass over
`val_loader` to rebuild `all_preds`/`all_targets` before computing the metric. Guard
`best_weights is None` with a clear error.

_~30 min. Affects all 11 published numbers, so it should land before any re-run — including
the re-run item 1 unblocks._

---

## 3. [BUG] Refund labels are applied at order grain to a line-item table

_Carried forward from 2026-10-19 onward — never touched. Re-verified this run._

`_load_refunds` parses `refund_line_items` into `refund_variant_ids` at
`nn/data_builder.py:68` — the exact column needed to label correctly — and discards it on
the very next line (`:69`). The merge is on `order_id` (`:356`), so every line item in a
partially-refunded order is marked refunded. `_engineer_features` even lists
`refund_variant_ids` in `drop_cols` (`:429`), a defensive entry for a column that never
survives that far.

Re-counted from the raw CSVs this run:

- 5,843 refunds, 5,843 distinct `order_id` (no order refunded twice), and **every**
  `refund_line_items` array has length exactly 1 — `Counter({1: 5843})`. Each holds one
  variant id (`["var_000129"]`).
- those 5,843 orders contain **10,025** of the 69,956 line items
- so **4,182 rows — 41.7% of the positive class — are mislabelled**

`REPORT.md:174` reports "Positive rate (actual) 14.33%" = 10,025/69,956. The true line-item
rate is **8.36%**. The inflation flows into `damaged_in_transit` and `size_issue`, which
`FILTER_MAP` (`:516-517`) restricts to exactly those 10,025 rows — 42% of which were never
refunded but still carry the order's `refund_reason` (`:423-424`).

The fix lands: **every** refund's variant is present in its order's line items (0 misses in
5,843). 5,836 match exactly one row and 7 match two (a repeated variant within one order),
so the correct positive count is **5,850**, not 5,843.

**Do:** keep `refund_variant_ids` through the merge and set
`has_refund = variant_id in refund_variant_ids` in `_build_joined`, where `variant_id` is
still present (and never dropped at all now — `GROUP_COLS` at `:438` keeps it). Blank
`refund_reason` / `refund_amount` on rows that fail the test. Note in a comment that the 7
duplicate-variant orders double-count `refund_amount`. Withdraw the positive-rate figures
in `REPORT.md` §3.1.

_~45 min._

---

## 4. [BUG] `--all` still dies on target 9 of 11 — and there is a fourth dead column

_Carried forward from 2026-11-10 — never touched. Re-verified: all 21 rows of
`data/purchase_orders.csv` have `actual_delivery == expected_delivery`, zero nulls._

`delivery_delay_days` is **identically 0 on every row**, so all 645 `po_line_items` variants
get 0 and all 69,956 rows get 0. It is `KEY_TARGETS[8]` (`nn/evaluate.py:359`). `get_X_y`
types it **binary** at `nn/data_builder.py:583` — `{0.0}.issubset({0, 1, True, False})` is
satisfied by a one-element set — not the "regression" `REPORT.md:518` claims. So `--all`
builds the table, trains eight full models, then `roc_auc_score` (`nn/model.py:226`) raises a
bare `ValueError: Only one class present in y_true` and the run dies before reaching
`variant_return_rate` or `city`. The corroboration is `REPORT.md:506-519`: figures for the
first eight targets, `—` for exactly rows 9, 10 and 11. The command documented in four
places (`REPORT.md:158`, `:495`, `README_nn.md:45`, `HOW_TO_USE.md:395-407`) has never run
to the end.

This is now the **fourth** instance of the same single-value bug, and the fourth is new:

- **`quantity`** — all 69,956 line items are `1` (verified: `Counter({'1': 69956})`).
  `_business_line` (`nn/estimator.py:122`) still advertises it as a headline target.
- **`n_escalations`** — identically 0 on all 1,204 tickets. The rule at `:241-244` counts a
  `bot` message immediately followed by a `human` one, but the senders are `customer`
  (3,108), `bot` (1,204) and **`agent`** (700) — no `human` sender exists. Renaming does not
  help: `bot` is never adjacent to `agent` in either transcript shape (see item 1).
- **`response_time_first_seconds` — NEW this review: identically `120.0` on all 1,204
  tickets.** `:247-258` measures first-customer-message → first `bot`-or-`human` message,
  and the generator put every bot reply exactly 120 s after the opener. Distinct values: 1.
  After `fillna(0)` (`:374`) the column becomes exactly `120 × has_ticket` — a perfect
  `has_ticket` indicator, which is why it is (correctly) in `LEAKAGE_MAP["has_ticket"]`
  (`:463`); for every other target it is a constant or a `has_ticket` restatement. It
  occupies a `num_cols` slot and a permutation-importance iteration on all 11 targets and
  carries zero information. `SESSION_BRIEF.md:86` still lists it as a real feature.
- Also dead: `agent_msgs` (`:231`) is assigned and never read, and it is the line that
  encodes the wrong sender name in the first place.

**Do:** two edits.

1. `prepare_for_target` (`nn/data_builder.py:648-682`) — after the filter and leakage
   steps, raise a clear `ValueError` when `df_clean[target_col].nunique() < 2`, naming the
   column and its single value.
2. `nn/evaluate.py:429-431` — wrap the `--all` loop body in `try/except ValueError`, print
   `SKIPPED: <target> — <reason>`, and continue, so `--all` reaches all 11 targets and the
   summary table shows which are unrunnable. The summary printer at `:439-440` assumes every
   entry has a float `val_metric`, so skipped targets need a placeholder row.

Also drop the `quantity` line from `_business_line` (`nn/estimator.py:122`) and delete the
dead `agent_msgs` binding. Verifiable here with `python3 -m py_compile` plus the stdlib
recount — no deps needed.

_~25 min._

---

## 5. `[QUICK WIN ~15min]` `REPORT.md` still publishes two leaked numbers with no banner, and one self-contradicting paragraph

`39d1348` fixed the code and the training-config line (`REPORT.md:132-133` now mentions
`GroupShuffleSplit`) but never withdrew the numbers that fix invalidated. Two defects are
still sitting in the published report:

1. **`REPORT.md:516-517`** — `damaged_in_transit` (AUC **0.829**) and `size_issue`
   (AUC **~0.75**) are the only rows in the summary table with **no `⚠️ STALE` marker**,
   and they are precisely the two targets `39d1348` moved onto the group split. Every
   number in those two rows predates the fix. Add the banner and the `see §3.x` pointer the
   other stale rows carry.
2. **`REPORT.md:195`** — "**Interpretation:** Leakage-safe …" sits directly under the
   `⚠️ Not leakage-free` banner at `:166`, and `:193` still lists `size_issue` (Δ=0.794) and
   `damaged_in_transit` (Δ=0.278) as the top two features — the exact columns the banner
   says were wrongly present. A reader skimming to the interpretation gets the pre-fix
   story. Delete the paragraph or prefix it the way §3.5/§3.6 are prefixed.

Pure markdown, no deps, no run needed, and it makes the report internally consistent for the
first time in three cycles.

_~15 min._

---

## Runners-up — verified, not in the top 5

- **The `--all` summary table and §3 will disagree until item 2 lands.** Worth doing items
  2 → 4 → 1 in one sitting and re-running once, rather than three partial re-runs.
- **Losing `stratify` has a tail risk on the sparse targets.** `satisfaction_rating` is 539
  rows / 373 rated tickets over 5 classes (22/49/75/116/111 — re-verified from
  `support_tickets.csv`, 831 blanks), split 70/30 by `order_id` with no stratification.
  `eval_classification` survives a class missing from val, but `make_plots`' classification
  branch does not: `n` comes from the classes present in `targets` (`nn/evaluate.py:78`)
  while `counts_pred` is `np.bincount(preds, minlength=n)` (`:321`), so `ax4.bar` raises on
  a shape mismatch. Latent, and `--plot` is the documented flag.
- **`satisfaction_rating` is typed regression only by accident.** It is a 1–5 ordinal, but
  the 831 NaNs force float64, so `get_X_y:577` skips the integer-classification branch and
  `:583`'s binary test fails, landing it in regression (`REPORT.md:511`, RMSE 1.213 vs naive
  1.175). Fill the NaNs upstream and the same column silently becomes 5-class
  classification. Worth an explicit `TASK_TYPE_OVERRIDE` rather than relying on a dtype.
- **`--predict` defaults missing numerics to raw `0.0`, not "no information."**
  `nn/estimator.py:270` builds the row with `row.get(col, 0.0)` and then scales it, so an
  unspecified feature lands well below the mean rather than at it. The documented example
  (`REFERENCE.md`, `HOW_TO_USE.md`) supplies 3 of ~56 numeric features. Fix: default to
  `scaler.mean_[i]`, which scales to exactly 0.
- **Unseen categoricals at `--predict` time fall back to index 0 silently**
  (`nn/estimator.py:261-264`) — the alphabetically first *real* class, with no warning.
  `nn/model.py:40` already allocates `vocab_size + 1` embedding rows; the reserved OOV slot
  is never used.
- **Encoders and the scaler are still fit on the full table before the split**
  (`nn/data_builder.py:542`, `:550` → `nn/model.py:124`), so val rows inform the scaling and
  the category vocabulary. `76fdd4e` fixed where the split *cuts*, not when it *happens*.
- **`order_id` / `customer_id` / `variant_id` are listed as predictable targets.**
  `--list_targets` (`nn/estimator.py:466`) iterates `sorted(df.columns)`, and `GROUP_COLS`
  now survives `_engineer_features`, so the three primary keys show up as "100.0% non-null"
  valid targets. Cosmetic, one-line filter against `GROUP_COLS`.
- **`BatchNorm1d` is the first layer and `DataLoader` has `drop_last=False`**
  (`nn/model.py:48`, `:137`). A train split whose size is ≡ 1 mod `batch_size` crashes epoch
  1 with "Expected more than 1 value per channel when training". `GroupShuffleSplit` makes
  the split size data-dependent, so this is roughly a 1-in-512 dice roll per target rather
  than something you can rule out by arithmetic. One-line `drop_last=True` on the train
  loader.
- **No `tests/` dir and no CI.** `validate.py` (1,123 lines) is the hackathon's vendor-CSV
  reconciler and asserts nothing about `nn/`. The guard that matters most is still the
  five-line coverage assert — `set(t for t, _ in KEY_TARGETS) <= set(GROUP_MAP)`, which
  needs no data and would have failed `76fdd4e` on the day it merged — plus a degeneracy
  assert (`nunique() >= 2` for every `num_cols` entry and every `KEY_TARGET`) that catches
  all four dead columns in item 4 at once. Dropped out of the top 5 only because three
  cycles of evidence say a test nobody can execute here does not get written; write the
  coverage assert as a 5-line `if __name__ == "__main__"` block inside `data_builder.py` if
  that is what it takes to get it to exist.
- **Dependencies are entirely unpinned** (`requirements_nn.txt`, 8 bare names; `torch` is
  CPU/CUDA-ambiguous) while `save_model` pickles live sklearn `LabelEncoder` /
  `StandardScaler` objects (`nn/estimator.py:189-190`). A minor sklearn bump silently
  invalidates every saved model. Can't be done here — pinning needs a resolver.
- **Stale comment:** `nn/data_builder.py:143` says "Multiple POs per variant — keep most
  recent." `data/po_line_items.csv` has 645 rows, 645 distinct variants and 21 distinct
  `po_id`s — exactly one PO line per variant, so the `sort_values`/`drop_duplicates` is a
  no-op.
- **Latent row-explosion in the join chain.** `_load_support_tickets` (`:76-88`) and
  `_load_address_features` (`:201-207`) do not `drop_duplicates`. Re-verified safe today —
  1,204 tickets over 1,204 distinct orders, 22,440 addresses over 22,440 distinct
  customers — but one duplicate row in a refreshed CSV silently multiplies line items.
