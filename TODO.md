# TODO — pretty_fly_analytics

Reviewed 2026-12-01. Ranked, best first. Previous review (2026-11-10) landed item 1 of 5
(`76fdd4e`, merged 2026-11-20 — `GroupShuffleSplit` + `GROUP_MAP`); **items 2–5 were never
touched** and are carried forward below. The new finding is that the fix that *did* land is
**half-applied**, and the targets it skipped are the worst ones.

No code was modified in this review. No ML deps on the review box (no `pip`, no working
`ensurepip`), so every number below was recounted from the raw CSV/JSON with the stdlib.

---

## 1. `[DONE 2026-12-01]` The group split landed on 9 of 11 key targets — the 2 it skipped are the 2 with the *worst* entity duplication

`76fdd4e` did the hard part: `GROUP_COLS` (`nn/data_builder.py:438`), `groups` threaded
through `get_X_y` (`:567`), `GroupShuffleSplit` in `train_model` (`nn/model.py:124-128`).
It works. The problem is the lookup table: `GROUP_MAP` (`nn/data_builder.py:492-502`) has
**9 entries**, `KEY_TARGETS` (`nn/evaluate.py:348-362`) has **11**. The two missing are
`damaged_in_transit` and `size_issue` — so `train_model` silently takes the
`else` branch at `nn/model.py:129` and row-splits them exactly as before.

Both are pure functions of `refund_reason` (`nn/data_builder.py:423-424`), which arrives on
an `order_id` merge (`:356`), so the label is an **order-level constant** — and `FILTER_MAP`
restricts them to refund rows, which makes the duplication *worse*, not better:

- 5,843 refunded orders → **10,025 rows**. Items per order: 3,016×1, 1,714×2, 871×3, 242×4.
  **69.92% of the training rows have a sibling row from the same order** (vs 49.88% on the
  full table — the number that motivated the fix in the first place).
- I rebuilt the order-level feature vector these two targets actually see — the five money
  columns, `utm_source`/`utm_medium`, `discount_code`, month/dow/hour, the six
  `customers.csv` columns, `city`, `postcode_district`, the five ticket columns — with
  `refund_reason`, `refund_amount`, `has_refund`, `financial_status` and the sibling flag
  dropped per `LEAKAGE_MAP`. Result: **5,843 of 5,843 refunded orders have a globally
  unique fingerprint.** The order key is fully reconstructable from surviving features.
- Measured (stdlib, seed 0, the same 80/20 proportion `train_model` uses): **62.84% of val
  rows (1,260/2,005) have their order's fingerprint in train**, and the train label matches
  in **1,260/1,260 = 100%** of cases.
- A pure lookup — no model, no training — scores:
  - `damaged_in_transit`: **accuracy 0.9531, precision 1.000, recall 0.6357** vs an
    all-zero baseline of 0.8713.
  - `size_issue`: **accuracy 0.8489, precision 1.000, recall 0.6393** vs 0.5810.

The sting is in the summary table. `REPORT.md:509-519` carries a `⚠️ STALE` / leakage note
on nearly every row — but `:515` (`damaged_in_transit`, AUC **0.829**) and `:516`
(`size_issue`, AUC **~0.75**) are flagged with nothing at all. **The two numbers that look
clean are the two that still have the channel wide open.**

**Do:** add the missing keys to `GROUP_MAP` (`nn/data_builder.py:492-502`). Five lines, not
two — the same audit catches three non-`KEY_TARGET` entries in `LEAKAGE_MAP` that are also
ungrouped:

```python
"damaged_in_transit":       "order_id",   # KEY_TARGETS[6] — order-grain label
"size_issue":               "order_id",   # KEY_TARGETS[7] — order-grain label
"has_ticket":               "order_id",   # 1,705 rows from 1,204 ticketed orders
"variant_price":            "variant_id", # per-variant constant
"landed_cost_per_unit_gbp": "variant_id", # per-variant constant
```

The last two are `variant_return_rate`'s situation exactly: 645 variants over 69,956 rows,
**100% of val rows (13,992/13,992) have their variant in train**, and both targets are
per-variant constants, so a per-variant train lookup gives **RMSE 0.0** against naive-mean
RMSE 62.66 (`variant_price`) and 22.23 (`landed_cost_per_unit_gbp`).

Verifiable here with `python3 -m py_compile` plus the stdlib recount. Then run the
2-line doc correction below (`REPORT.md:133`) in the same sitting.

---

## 2. [BUG] Every reported metric still comes from weights the run threw away

_Carried forward from 2026-10-19 and 2026-11-10 — never touched. Unchanged in the source._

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

_~30 min. Affects all 11 published numbers, so it should land before any re-run — alongside
item 1._

---

## 3. [BUG] Refund labels are applied at order grain to a line-item table

_Carried forward from 2026-10-19 and 2026-11-10 — never touched. Re-verified this run._

`_load_refunds` parses `refund_line_items` into `refund_variant_ids` at
`nn/data_builder.py:68` — the exact column needed to label correctly — and discards it on
the very next line (`:69`). The merge is on `order_id` (`:356`), so every line item in a
partially-refunded order is marked refunded. `_engineer_features` even lists
`refund_variant_ids` in `drop_cols` (`:429`), a defensive entry for a column that never
survives that far.

- 5,843 refunds, no order refunded twice, and **every** `refund_line_items` array has
  length exactly 1
- those 5,843 orders contain **10,025** line items (3,016 have 1, 1,714 have 2, 871 have 3,
  242 have 4)
- so **4,182 rows — 41.7% of the positive class — are mislabelled**

`REPORT.md:174` reports "Positive rate (actual) 14.33%" = 10,025/69,956. The true line-item
rate is **8.36%**. The inflation flows straight into item 1: `damaged_in_transit` (1,290
positive rows of 10,025) and `size_issue` (4,133 of 10,025) train on "refund rows only",
42% of which were never refunded but still carry the order's `refund_reason`.

The fix lands: **every** refund's variant is present in its order's line items (0 misses in
5,843). 5,836 match exactly one row and 7 match two (a repeated variant within one order),
so the correct positive count is **5,850**, not 5,843.

**Do:** keep `refund_variant_ids` through the merge and set
`has_refund = variant_id in refund_variant_ids` in `_build_joined`, where `variant_id` is
still present (and now never dropped at all — `GROUP_COLS` keeps it). Blank
`refund_reason` / `refund_amount` on rows that fail the test. Note in a comment that the 7
duplicate-variant orders double-count `refund_amount`. Withdraw the positive-rate figures
in `REPORT.md` §3.1.

_~45 min._

---

## 4. [BUG] `nn/evaluate.py --all` has still never completed — it dies on target 9 of 11

_Carried forward from 2026-11-10 — never touched. Re-verified: `data/purchase_orders.csv`
still has 21 POs with `actual_delivery == expected_delivery` on all 21, zero nulls._

`delivery_delay_days` is **identically 0 on every row**, so all 645 `po_line_items` variants
get 0 and all 69,956 rows get 0. It is `KEY_TARGETS[8]` (`nn/evaluate.py:359`). `get_X_y`
(`nn/data_builder.py:578`) types it **binary** — `{0.0}.issubset({0, 1, True, False})` is
satisfied by a one-element set — not the "regression" `REPORT.md:517` claims. So `--all`
builds the table, trains eight full models, then `roc_auc_score` (`nn/model.py:226`) raises
a bare `ValueError: Only one class present in y_true` and the run dies before it reaches
`variant_return_rate` or `city`. The corroboration is in `REPORT.md:505-519`: figures for
the first eight targets, `—` for exactly rows 9, 10 and 11. The command documented in four
places (`REPORT.md:158`, `:495`, `README_nn.md:45`, `:127`, `HOW_TO_USE.md:395-407`) has
never run to the end.

This is the third instance of the same single-value bug:

- **`quantity`** — all 69,956 line items are `1`. `_business_line`
  (`nn/estimator.py:122`) still advertises it as a headline target.
- **`n_escalations`** — identically 0 on all 1,204 tickets. The rule at
  `nn/data_builder.py:241-244` counts a `bot` message immediately followed by a `human`
  one, but the senders in `data/support_messages.json` are `customer` (3,108), `bot` (1,204)
  and **`agent`** (700) — no `human` sender exists (same stale name at `:231` and `:252`,
  where it also makes `response_time_first_seconds` measure time-to-*bot*, not
  time-to-agent). Renaming to `agent` does not help: the transcripts have only two shapes,
  `customer|bot|customer|agent|customer` (700) and `customer|bot|customer` (504), so `bot`
  is never *adjacent* to `agent`. And redefining it as "an agent replied at all" is exactly
  `resolved_by == "human"` (504 bot / 700 human tickets), i.e. a fresh perfect leak. Leave
  the feature dead; just stop it crashing.

**Do:** two edits.

1. `prepare_for_target` (`nn/data_builder.py:643-677`) — after the filter and leakage
   steps, raise a clear `ValueError` when `df_clean[target_col].nunique() < 2`, naming the
   column and its single value.
2. `nn/evaluate.py:429-431` — wrap the `--all` loop body in `try/except ValueError`, print
   `SKIPPED: <target> — <reason>`, and continue, so `--all` reaches all 11 targets and the
   summary table shows which three are unrunnable. Note the summary printer at `:439-440`
   assumes every entry has a `val_metric`, so skipped targets need a placeholder row.

Also drop the `quantity` line from `_business_line` (`nn/estimator.py:122`). Verifiable here
with `python3 -m py_compile` plus the stdlib recount — no deps needed.

_~25 min._

---

## 5. [TEST] The structural guard that would have caught item 1 on the day it merged

_Carried forward from 2026-10-19 — never touched. There is still no `tests/` dir and no CI;
`validate.py` (1,123 lines) is the hackathon's vendor-CSV reconciler and asserts nothing
about `nn/`._

Item 1 is the proof this is the right test: a careful, correct, well-verified fix shipped
with a 9-of-11 lookup table and nothing caught it. The guard is three asserts:

1. **Coverage guard** (would have failed `76fdd4e` immediately, and costs no training):
   assert `set(t for t, _ in KEY_TARGETS) <= set(GROUP_MAP)`, with the diff in the message.
   Extend to `set(LEAKAGE_MAP) <= set(GROUP_MAP)` as a warning — that catches
   `variant_price` / `landed_cost_per_unit_gbp` / `has_ticket` too.
2. **Group guard:** for every `KEY_TARGET`, run `prepare_for_target`, do the split
   `train_model` would do, and assert the train and val group sets are disjoint. Fails today
   at 62.84% order overlap on `damaged_in_transit`/`size_issue` and 100% variant overlap on
   `variant_price`/`landed_cost_per_unit_gbp`.
3. **Degeneracy guard:** assert every column in `num_cols` and every `KEY_TARGET` has
   `nunique() >= 2`. Catches `delivery_delay_days`, `quantity` and `n_escalations`, all of
   which currently occupy an input slot and a permutation-importance iteration while
   carrying zero information.
4. **Grain guard** (item 3's regression test): `build_feature_table()` → assert
   `df["has_refund"].sum() == 5850`, not 10,025.

Assert 1 needs no data at all — write it first, it is five lines and it is the one that
actually fires. Cache `build_feature_table()` in a module-scoped fixture for the rest; it is
a ~20 s build.

_~45 min to write. Cannot be **executed** here (no pytest, no pandas); needs a run on a
machine with the deps._

---

## Runners-up — verified, not in the top 5

- **`REPORT.md:133` is now factually wrong.** It says "Train/val split: 80/20 stratified
  (70/30 for sparse targets < 1,000 rows)". Since `76fdd4e`, 9 of 11 targets go through
  `GroupShuffleSplit` (`nn/model.py:127`), which takes no `stratify` argument at all — the
  `stratify` variable computed at `:113-116` is simply unused on that path. Nothing in any
  doc mentions the group split except one line of `REFERENCE.md`. Fold this into item 1.
- **`REPORT.md:194` still says "Interpretation: Leakage-safe"** directly under the
  `⚠️ Not leakage-free` banner at `:166`, and `:192` still lists `size_issue` (Δ=0.794) and
  `damaged_in_transit` (Δ=0.278) as the top features — the two columns the banner says were
  wrongly present. A reader skimming to the interpretation gets the pre-fix story.
  One-paragraph delete.
- **Losing `stratify` has a tail risk on the sparse targets.** `satisfaction_rating` is 539
  rows / 373 rated tickets over 5 classes (22/49/75/116/111), split 70/30 by `order_id` with
  no stratification. `eval_classification` survives a class missing from val, but
  `make_plots`' classification branch does not: `n` comes from the classes present in
  `targets` (`nn/evaluate.py:78`) while `counts_pred` is `np.bincount(preds, minlength=n)`
  (`:321`), so `ax4.bar` raises on a shape mismatch. Latent, and `--plot` is the documented
  flag.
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
  (`nn/data_builder.py:537`, `:545` → `nn/model.py:124`), so val rows inform the scaling and
  the category vocabulary. `76fdd4e` fixed where the split *cuts*, not when it *happens*.
- **`order_id` / `customer_id` / `variant_id` are now listed as predictable targets.**
  `76fdd4e` correctly stopped dropping them in `_engineer_features` (`:426-431`) and
  correctly excludes them from features (`:527-528`), but `--list_targets`
  (`nn/estimator.py:466`) iterates `sorted(df.columns)`, so the three primary keys now show
  up as "100.0% non-null" valid targets. Cosmetic, one-line filter against `GROUP_COLS`.
- **Latent row-explosion in the join chain.** `_load_refunds` and `_load_po_line_items`
  call `drop_duplicates`, but the `support_tickets` (`:362`), `addresses` (`:351`) and
  `support_message_features` (`:371`) merges do not. Safe *today* — all five merge keys are
  unique — but one duplicate row in a refreshed CSV silently multiplies line items.
- **Dependencies are entirely unpinned** (`requirements_nn.txt`, 8 bare names; `torch` is
  CPU/CUDA-ambiguous) while `save_model` pickles live sklearn `LabelEncoder` /
  `StandardScaler` objects (`nn/estimator.py:189-190`). A minor sklearn bump silently
  invalidates every saved model. Can't be done here — pinning needs a resolver.
- **Stale comment:** `nn/data_builder.py:143` says "Multiple POs per variant — keep most
  recent." `data/po_line_items.csv` has 645 rows and 645 distinct variants — exactly one PO
  line each, so the `sort_values`/`drop_duplicates` is a no-op.
