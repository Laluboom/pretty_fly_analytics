# Daily brief — pretty_fly_analytics (2026-12-01)

## What I looked at

Full read of all four `nn/` modules (1,903 lines), the git history since the last review,
and `REPORT.md`'s claims about the split and the key targets. The interesting thing since
2026-11-10 is that `76fdd4e` merged on 2026-11-20 — the group-split fix that was item 1 of
the last review. So this review was mostly about whether that fix actually closed what it
claimed to close. Not a web project, so no browser check. No ML deps on this box (no `pip`,
no working `ensurepip`), so every number below was recounted from the raw CSV/JSON with the
stdlib — `/tmp` scratch scripts, nothing written into the repo.

## What I found

**The fix is good but half-applied, and the half it skipped is the worse half.** `76fdd4e`
did the hard plumbing correctly: `GROUP_COLS`, `groups` threaded through `get_X_y`,
`GroupShuffleSplit` in `train_model` (`nn/model.py:124-128`), all four call sites updated.
What it got wrong is the lookup table. `GROUP_MAP` (`nn/data_builder.py:492-502`) has nine
entries; `KEY_TARGETS` has eleven. The two missing are `damaged_in_transit` and
`size_issue`, so `train_model` silently falls through to the `else` branch at `:129` and
row-splits them exactly as before.

Those two are the worst possible ones to miss. Both are pure functions of `refund_reason`,
which arrives on an `order_id` merge, so the label is an order-level constant — and
`FILTER_MAP` restricts them to refund rows, which *concentrates* the duplication rather than
diluting it. 5,843 refunded orders produce 10,025 rows, and only 3,016 of those orders are
single-item, so **69.92% of the training rows have a sibling from the same order** — against
the 49.88% on the full table that motivated the fix in the first place. I rebuilt the
order-level feature vector these targets actually see after `LEAKAGE_MAP` drops its five
columns: **all 5,843 refunded orders have a globally unique fingerprint**, 62.84% of val
rows have their order in train, and the train label matches in 1,260/1,260 = 100% of cases.
A pure lookup with no model and no training scores accuracy **0.9531**, precision **1.000**,
recall 0.6357 on `damaged_in_transit` (all-zero baseline 0.8713), and 0.8489 / 1.000 /
0.6393 on `size_issue` (baseline 0.5810).

The part that makes this worth leading with: `REPORT.md:509-519` hangs a `⚠️ STALE` or
leakage note on nearly every row of the summary table — and `:515` (`damaged_in_transit`,
AUC 0.829) and `:516` (`size_issue`, ~0.75) carry nothing at all. The two numbers a reader
would take as clean are the two with the channel still wide open. The same audit turns up
three more ungrouped entries: `variant_price` and `landed_cost_per_unit_gbp` are per-variant
constants with 100% variant overlap (13,992/13,992 val rows) and a lookup RMSE of exactly
zero, and `has_ticket` is order-grain too.

Secondary: `REPORT.md:133` still says "80/20 stratified", which the merge made false —
`GroupShuffleSplit` takes no `stratify` argument, and the `stratify` variable at
`nn/model.py:113-116` is now dead on that path. That also quietly arms a latent crash:
`make_plots`' classification branch mixes a class count derived from val targets
(`nn/evaluate.py:78`) with `np.bincount(preds, minlength=n)` (`:321`), and
`satisfaction_rating` is 539 rows over 5 classes (smallest = 22 tickets) split 70/30 with no
stratification.

Everything carried forward from 2026-10-19 is still untouched and still verified: the
final-epoch metric bug (`nn/model.py:181` vs `:219-233`) remains, so all 11 published
numbers describe weights the run discarded; refund labels are still order-grain (41.7% of
positives wrong); `--all` still dies at target 9 of 11 on the all-zero
`delivery_delay_days`; `n_escalations` is still identically zero because the rule hunts a
`human` sender that the JSON doesn't have (senders are customer/bot/**agent**).

## What I'm proposing

The quick win is rank 1 for once, because it is both the cheapest and the most valuable
thing available: **five lines added to `GROUP_MAP`**, plus the two-line `REPORT.md:133`
correction. That closes a verified 100%-precision lookup on two published numbers for about
fifteen minutes of work and one `py_compile`.

Then the three carried bugs in value order — restore-the-best-weights metric (~30 min),
line-item refund labels (~45 min), and the `--all` single-value guard (~25 min).

Rank 5 is the test, and item 1 is the argument for it. A careful, well-verified, correctly
plumbed fix shipped with a nine-of-eleven lookup table and nothing caught it. The first
assert is five lines, needs no data and no training — `set(KEY_TARGETS) <= set(GROUP_MAP)` —
and it would have failed `76fdd4e` on the day it was written. Write that one first even if
the rest of the file never happens.

**Read on the repo:** honest and well-audited, and the audit trail here is genuinely better
than most working repos get. The problem is throughput, not quality: one of five proposed
tasks lands per cycle, items 2–5 have now been carried twice, and the one fix that did land
left the two worst numbers in the report untouched. The dataset is static and the deadline
is six months past, so there is no urgency — but if the goal is a report whose numbers can
be quoted, the group-split completion plus the metric fix are the two that have to land
before any re-run is worth the GPU time.
