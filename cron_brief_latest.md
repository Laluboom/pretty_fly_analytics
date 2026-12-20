# Daily brief — pretty_fly_analytics (2026-12-20)

## What I looked at

Full reads of all four modules in `nn/` (1,908 lines), the previous `TODO.md`, and the
sections of `REPORT.md` that publish numbers. No ML deps on this box — no `pandas`, no
`torch`, no `pip` — so every figure below was recounted from the raw CSV/JSON with the
stdlib. Not a web project, so no browser check.

Since the last review (2026-12-01), one commit of substance: `39d1348` / PR #7, merged
2026-12-03, which added the five missing `GROUP_MAP` keys. That was proposed item 1 of 5.
**Items 2 through 5 were again never touched.** Third cycle running where exactly one of five
proposed tasks ships. That pattern is now the most important thing about this repo, and it
shaped how I ranked this round: the quick win is a pure-markdown edit, and the test task
dropped out of the top five entirely because three cycles of evidence say a test nobody can
execute here does not get written.

## The finding

`REPORT.md` §3.5 and §3.6 both carry a `⚠️ PENDING RE-RUN` banner on `resolved_by`
(published Accuracy 1.000) and `resolution_time_minutes` (RMSE 315 min). The banners say the
leak has been fixed in `LEAKAGE_MAP` and only a re-run with the deps installed is needed.
**That re-run would still come back leaked.**

`data/support_messages.json` has exactly two transcript shapes — `customer|bot|customer`
(504 tickets, every one `resolved_by == "bot"`) and `customer|bot|customer|agent|customer`
(700, every one `"human"`). So `customer_msg_count` is 2 ⟺ bot and 3 ⟺ human with zero
exceptions, which `LEAKAGE_MAP` (`nn/data_builder.py:476-477`) correctly drops. But the real
problem is one level up: **every per-ticket feature is an aggregate whose denominator is the
class label**, and four of them are still in the feature set.

The sharpest is `avg_customer_msg_length` (`:235-237`), `round(mean(len(body)), 1)`. Message
lengths are integers, so a mean over 2 messages is exactly `x.0` or `x.5`, and a mean over 3
is `x.0`, `x.3` or `x.7`. `x.5` is arithmetically unreachable for human tickets; `x.3` and
`x.7` are unreachable for bot ones. Measured over all 1,204 tickets, the rule "tenths digit
is 3 or 7 ⟹ human" — no model, no training, one column — scores accuracy **0.7865**,
precision **1.0000** with 443 true positives and **zero** false positives, recall 0.6329,
against a 0.5814 majority baseline. `pct_negative_msgs` has the same tell exactly (0.3333
and 0.6667 need three messages, 0.5 needs two), and `avg_sentiment` / `min_sentiment` carry
a weaker version. The leak lives inside a single row, so `GroupShuffleSplit` — the thing two
cycles of work went into — cannot touch it. And it reaches `resolution_time_minutes` because
`resolved_by` splits that target into non-overlapping ranges: bot `[5, 29]` minutes, human
`[60, 1439]`, verified, no overlap.

The fix I am proposing is not to drop the columns. `REPORT.md:370` notes `avg_sentiment` at
rank 5 of `resolution_time_minutes` — "angrier tickets take longer to resolve" — which is
the one plausibly real signal in §3.6, and deleting the column deletes it. Instead, compute
every aggregate over a **fixed window of the first 2 customer messages** of each ticket, so
the denominator is 2 for all 1,204 and the count tell disappears while the tone signal
survives. ~40 minutes in two functions.

## Also new, smaller

`response_time_first_seconds` (`:247-258`) is identically **120.0** on all 1,204 tickets —
one distinct value, both classes. The generator put every bot reply exactly 120 seconds after
the opener. After `fillna(0)` it is literally `120 × has_ticket`. That makes it the fourth
single-valued column, after `quantity` (all `1`), `n_escalations` (the rule looks for a
`human` sender; the senders are customer/bot/**agent**) and `delivery_delay_days` (all 21 POs
have `actual_delivery == expected_delivery`, which is what kills `--all` at target 9 of 11).
Four dead columns, each occupying a feature slot and a permutation-importance iteration on
every target, and one `nunique() >= 2` assert would catch all four. `SESSION_BRIEF.md:86`
still lists `response_time_first_seconds` as a real feature.

The quick win is documentation debt from the fix that *did* land. `39d1348` changed the code
and updated the training-config line but never withdrew the numbers it invalidated:
`REPORT.md:516-517` still publishes `damaged_in_transit` AUC 0.829 and `size_issue` ~0.75 as
the **only** summary-table rows without a `⚠️ STALE` marker — and those are precisely the two
targets that commit moved onto the group split. Separately, `REPORT.md:195` still opens with
"**Interpretation:** Leakage-safe" directly beneath the `⚠️ Not leakage-free` banner at
`:166`, with the two offending columns still listed as the top features two lines above.
Fifteen minutes of markdown makes the report internally consistent for the first time in
three cycles.

## Carried forward, re-verified, still untouched

The metric bug is the one that should land first, because it taints the output of any re-run
the other fixes unblock: `nn/model.py:219` restores `best_weights`, but `all_preds` /
`all_targets` were last written at the top of the final epoch's validation block (`:181`), so
the metric at `:222-233` describes the model that was discarded. Meanwhile
`permutation_importance` and `--save_model` both use the restored weights. The printed
number, the importance ranking and the shipped artefact describe three different models.
Carried since 2026-10-19.

Also still open and re-confirmed from the raw data: refund labels applied at order grain to a
line-item table (5,843 refunds, every `refund_line_items` array of length exactly 1, 10,025
line items marked refunded where only 5,850 were — 41.7% of positives wrong), and `--all`
dying on `delivery_delay_days`.

## Verdict

Rigorously audited and unusually honest about its own defects — the `⚠️ STALE` banners
throughout `REPORT.md` are the work of someone who wanted the record straight. But the audit
has outrun the fixes for three cycles, and this round's finding is that the fix *queue* has a
hole in it: `LEAKAGE_MAP` treated three symptoms of a seven-column denominator leak, so the
two re-runs the report is waiting on would have produced new wrong numbers with a clean
banner on top. Nothing here is unsalvageable; it needs one sitting with the deps installed
that lands items 1, 2 and 4 together and re-runs once.
