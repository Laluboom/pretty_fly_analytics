# REFERENCE — pretty_fly_analytics

## What this is

A universal tabular neural estimator over the **Pretty Fly** hackathon dataset
(Wayflyer × Fin AI, London, 3–5 June 2026). Point it at any column in a ~76-column joined
feature table and it trains a PyTorch MLP to predict that column from all the others, then
reports permutation importance and — optionally — an LLM-written business recommendation.
Last *feature* commit 5 June 2026; since then only review notes and three leakage fixes
(`43f7423`, `f31404b`, `76fdd4e`). A finished demo being audited, not an evolving system.

## Layout

```
data/                 21 vendor CSVs + support_messages.json (~25 MB, committed)
validate.py           vendor reconciliation validator, 20 rules — not a test of nn/
nn/data_builder.py    21 files → one flat 69,956-row table (677 lines)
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
`HOW_TO_USE.md`. **The review box has no `pip` and no working `ensurepip`**, so nothing here
can be trained or re-measured there — re-runs need a machine with the deps.

## Current state — do not trust any published number

`REPORT.md` covers 11 targets. Five verified defects mean most are wrong, all optimistic.

- **The grain-leak fix is half-applied.** `76fdd4e` (merged 2026-11-20) added `GROUP_COLS`,
  threaded `groups` through `get_X_y`, and switched `train_model` to `GroupShuffleSplit`
  (`nn/model.py:124-128`) — but `GROUP_MAP` (`nn/data_builder.py:492`) covers only 9 of the
  11 `KEY_TARGETS`. `damaged_in_transit` and `size_issue` still row-split. Both are
  order-level constants, 69.92% of their 10,025 filtered rows have a same-order sibling, and
  all 5,843 refunded orders are uniquely identified by surviving features — so a pure
  lookup, no model, gets accuracy 0.9531 / precision 1.000 on `damaged_in_transit` (baseline
  0.8713). `REPORT.md:515-516` publishes 0.829 and ~0.75 for exactly these two, with no
  leakage banner. `variant_price`, `landed_cost_per_unit_gbp` and `has_ticket` are also
  ungrouped.
- **Metrics come from the final epoch, not the restored best checkpoint**
  (`nn/model.py:219` vs `222-233`), so printed scores, the importance ranking and the
  `--save_model` artefact describe three different sets of weights. Carried untouched since
  2026-10-19.
- **Refund labels are order-grain on a line-item table** (`:69`, `:356`): 10,025 rows
  marked refunded, only 5,850 line items were — 41.7% of positives wrong.
- **`nn/evaluate.py --all` has never finished.** `delivery_delay_days` is identically 0
  (all 21 POs have `actual_delivery == expected_delivery`), gets typed binary by `get_X_y`
  (`nn/data_builder.py:578`), trains fully, then `roc_auc_score` raises. `REPORT.md:505`
  shows `—` for exactly targets 9, 10 and 11. Same bug kills `quantity` (all `1`) and
  `n_escalations` (the rule looks for a `human` sender; the senders are
  customer/bot/**agent**).
- **Encoders and the scaler are still fit before the split** (`:537`, `:545`). `76fdd4e`
  fixed where the split cuts, not when it happens.

Evidence and fixes in `TODO.md`. `REPORT.md:133` ("80/20 stratified") predates the group
split and is now wrong; `SESSION_BRIEF.md` and `README_nn.md` also pre-date this review and
still quote the affected figures.

No test suite, no CI. Dependencies unpinned, which matters because saved models pickle live
sklearn `LabelEncoder` / `StandardScaler` objects (`nn/estimator.py:189`). `models/`,
generated `*.png`, `.env`, `baby_guide.md` and `pretty_fly_master.csv` are gitignored.
