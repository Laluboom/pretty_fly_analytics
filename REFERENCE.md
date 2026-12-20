# REFERENCE — pretty_fly_analytics

## What this is

A universal tabular neural estimator over the **Pretty Fly** hackathon dataset
(Wayflyer × Fin AI, London, 3–5 June 2026). Point it at any column in a ~76-column joined
feature table and it trains a PyTorch MLP to predict that column from all the others, then
reports permutation importance and — optionally — an LLM-written business recommendation.
Last *feature* commit 5 June 2026; since then only review notes and four leakage fixes
(`43f7423`, `f31404b`, `76fdd4e`, `39d1348`). A finished demo being audited, not an evolving
system.

## Layout

```
data/                 21 vendor CSVs + support_messages.json (~25 MB, committed)
validate.py           vendor reconciliation validator, 20 rules — not a test of nn/
nn/data_builder.py    21 files → one flat 69,956-row table (682 lines)
nn/model.py           PrettyFlyNet: cat embeddings + 3-layer MLP; train loop (236)
nn/estimator.py       CLI entry point; permutation importance; save/predict/LLM (539)
nn/evaluate.py        full metric suites + 5-panel charts; 11 key targets (451)
```

`data_builder` joins line_items ← orders ← variants ← products ← customers, plus suppliers,
inventory, email, addresses, discount codes, tickets, message stats and VADER sentiment.
Grain is the **line item** (49,793 orders → 645 variants → 69,956 rows). That grain
mismatch is the project's central defect — see below.

## Running it

```bash
pip install -r requirements_nn.txt    # torch, pandas, numpy, sklearn, tqdm,
                                      # matplotlib, vaderSentiment, openai
python nn/estimator.py --list_targets
python nn/estimator.py --target has_refund --epochs 30 --plot
python nn/estimator.py --target total_price --save_model models/total_price
python nn/estimator.py --load_model models/total_price \
       --predict '{"subtotal": 120, "total_shipping": 4.99, "total_tax": 24}'
python nn/evaluate.py --all --epochs 20     # crashes at target 9/11 — see below
```

Flags: `--subset col=value`, `--batch_size`, `--data_dir`, `--recommend` (needs
`OPENROUTER_API_KEY`; see `.env.example`), `--llm <openrouter-model>`. Full walkthrough in
`HOW_TO_USE.md`. **The review box has no `pip`, no `pandas` and no `torch`**, so nothing
here can be trained or re-measured there — re-runs need a machine with the deps.

## Current state — do not trust any published number

`REPORT.md` covers 11 targets. Five verified defects mean most are wrong, all optimistic.
The group-split fix is now complete (`39d1348`, merged 2026-12-03: `GROUP_MAP`
`nn/data_builder.py:492-507` covers all 11 `KEY_TARGETS`), but the re-run it enables has
never happened, and two newer defects would spoil it.

- **The `resolved_by` / `resolution_time_minutes` re-run is still leaked.** Every per-ticket
  message feature is an aggregate over exactly 2 customer messages (bot-resolved, 504) or 3
  (human-resolved, 700) — the denominator *is* the label. `LEAKAGE_MAP:476-477` drops
  `msg_count`/`customer_msg_count`/`resolution_time_minutes` but keeps
  `avg_customer_msg_length` (`:235`), whose tenths digit alone gives accuracy **0.7865**,
  precision **1.000** (0 false positives in 1,204) vs a 0.5814 baseline — plus
  `pct_negative_msgs`, `avg_sentiment`, `min_sentiment`. Within-row, so `GroupShuffleSplit`
  cannot help.
- **Metrics come from the final epoch, not the restored best checkpoint**
  (`nn/model.py:219` vs `222-233`), so printed scores, the importance ranking and the
  `--save_model` artefact describe three different sets of weights. Carried untouched since
  2026-10-19.
- **Refund labels are order-grain on a line-item table** (`:68-69`, `:356`): 10,025 rows
  marked refunded, only 5,850 line items were — 41.7% of positives wrong.
- **`nn/evaluate.py --all` has never finished.** `delivery_delay_days` is identically 0
  (all 21 POs have `actual_delivery == expected_delivery`), gets typed binary at
  `nn/data_builder.py:583`, trains fully, then `roc_auc_score` raises. `REPORT.md:506`
  shows `—` for exactly targets 9, 10 and 11. Three other columns are also single-valued:
  `quantity` (all `1`), `n_escalations` (the rule looks for a `human` sender; the senders
  are customer/bot/**agent**) and, new this review, `response_time_first_seconds`
  (identically `120.0` — after `fillna(0)` it is just `120 × has_ticket`).
- **Encoders and the scaler are still fit before the split** (`:542`, `:550`). `76fdd4e`
  fixed where the split cuts, not when it happens.

Evidence and fixes in `TODO.md`. `REPORT.md:516-517` still publishes `damaged_in_transit`
0.829 and `size_issue` ~0.75 with no stale banner, and `:195` says "Leakage-safe" directly
under the `⚠️ Not leakage-free` banner at `:166`. `SESSION_BRIEF.md` and `README_nn.md`
pre-date all of this and still quote the affected figures.

No test suite, no CI. Dependencies unpinned, which matters because saved models pickle live
sklearn `LabelEncoder` / `StandardScaler` objects (`nn/estimator.py:189`). `models/`,
generated `*.png`, `.env`, `baby_guide.md` and `pretty_fly_master.csv` are gitignored.
