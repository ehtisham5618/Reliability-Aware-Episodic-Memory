# Results: Reliability-Aware Episodic Memory for LLM Agents

The tables below come from `results/tables/*.md`, which `scripts/analyze.py` builds from the raw JSONL logs in `results/raw/`. To regenerate everything from the LLM response cache, run `python scripts/run_all.py --cache-only`. This file is generated from `docs/RESULTS.template.md`; every table is inserted verbatim from the analysis output, and no number was estimated or typed in by hand.

## 1. Setup

| Item | Value |
|---|---|
| Backbone LLM | `openai/gpt-oss-20b`, temperature 0, `reasoning_effort=low`, max 1,200 output tokens, native tool calling |
| Serving | vLLM 0.11.0 on one Modal H100 (main grid). Groq free tier for the smoke test and the partial cross-check. |
| Agent loop | LangGraph: retrieve (k=4), score, policy, [verify], act (ReAct, up to 8 turns), self-check, [1 Reflexion-style retry], reflect, write |
| Environment | Deterministic office-operations world with 6 tools (`kb_lookup`, `calc`, `fx_convert`, `book_room`, `config`, `log_expense`) plus `help` and `submit_answer`. API v1 changes to v2 at day 100. v2 renames arguments and keys, renumbers about 20% of rooms, changes about 20% of capacities and moves fx rates. There are silent traps (DD/MM date order, `timeout_ms` units, department code instead of name) that the tools accept but the checker rejects. |
| Tasks | 4 families: booking, config, expense, aggregate. Splits are disjoint: build 150 (days 0 to 180), val 60, test 60 (day 200, API v2). A test checks for leakage. |
| Clean memory bank | 150 episodes from the LLM agent on the build split, using privileged API docs and evaluator feedback for lessons. Build success was 95.3%. 82 episodes are from v1 and 68 from v2. With the environment as ground truth, only 71 of 150 are reliable under v2, because most v1 memories are stale. |
| Corruption | 0, 10, 20, 30 and 50% of the bank, using five types: wrong fact, wrong action, false success label, context mismatch, stale version. Corrupted sets are nested per seed, and all conditions use the same bank files (`results/banks/`). Type counts across the 3 test seeds at 50%: wrong fact 62, wrong action 43, false success 63, context mismatch 41, stale version 16. |
| Ground truth | A memory is reliable if every claim it makes holds under the current API and facts, and its stored outcome label matches what happened. Claims are extracted from its actions, observations and lesson text (date formats, config keys). Labels come from the environment, never from the agent's scorer. |
| Conditions | no memory, plain retrieval, Reflexion-style (lessons only), outcome-only filter, Xiong-style quality-aware add/delete, ours (hand-weighted), ours (trained) |
| Modes | Fixed bank (no writes). Growing bank (every task writes an episode, and ours also saves reject flags and revisions). |
| Grid | Main: 7 conditions x 5 rates x 2 modes x 3 seeds x 60 test tasks = 12,600 task-runs. Ablations: 7 variants x {20, 50}% x fixed x 3 seeds x 60 = 2,520 task-runs. |
| Statistics | 95% bootstrap CIs (10,000 resamples) over (seed, task) units. Paired bootstrap for differences (same seed, task, mode and rate). All failures are kept. |
| Compute | 15,120 grid task-runs and 127,423 logged LLM calls (136.6M prompt and 7.0M completion tokens, counted per call before vLLM prefix caching). Modal spend was $5.99 (measured from app lifetimes in `results/modal_spend.json`, an upper bound), under the $10 cap. Groq cost $0. |

## 2. Training

"Training" here means fitting the reliability scorer, not the LLM. The scorer is fitted on the validation split and then frozen. The course instructor confirmed this definition.

* Data: 3,600 (memory, val-task) pairs, from 60 val tasks x 3 val seeds (100 to 102) x 5 corruption rates x top-4 retrieved memories. With verification states included this gives 4,930 rows. 56.1% of rows are reliable.
* Signal weights: L2 logistic regression. Grouped 5-fold CV ROC-AUC is 0.838 (folds 0.826 to 0.858). The fitted weights are: version match +2.12, confidence +1.40, verification pass +0.94, verification fail -4.75, outcome -0.97, recency +0.23, context similarity +0.11, bias -0.89. Contradiction is a hard gate and has no weight.
* Confidence calibration: Platt scaling on 1,784 val memories. The Brier score drops from 0.646 (raw self-reported confidence) to 0.228 (isotonic: 0.234). The Platt slope is negative. Corrupted memories keep the confident self-reports of the episodes they came from, so on this data high self-reported confidence predicts lower reliability.
* Thresholds: a grid search maximises val utility (+1 for using a reliable memory, -2 for an unreliable one, -0.05 per probe), with the limit that no more than 10% of safe memories may be wrongly rejected. The top 3 settings were re-checked with real LLM runs on val (30% corruption). The setting `use >= 0.65, reject < 0.60` gave the best val success (81.7%, against 78.3% for the simulation-optimal `use >= 0.90`) with fewer tool calls, so it was frozen.
* Freezing: `artifacts/FROZEN.json` stores sha256 hashes of all 9 scorers (trained, hand-weighted, 6 signal ablations, no-hard-gate). `run_experiments.py` refuses to run on the test split if any hash changes.

## 3. Main result: task success

![success](results/plots/success_vs_corruption.png)

Fixed bank. Success in %, with 95% CI, over 3 seeds x 60 test tasks.

{{table:success_fixed}}

Growing bank.

{{table:success_growing}}

Paired differences, ours (trained) minus each condition, in percentage points. "significant" means the 95% paired-bootstrap CI excludes 0.

{{table:paired_diff_ours_trained}}

Secondary analysis, pooled over corruption rates. Each (seed, task) unit is averaged over the 5 rates, so the units are independent.

{{table:paired_diff_pooled_rates}}

What the results say:

* Memory helps a lot. Every memory condition beats no-memory (63.9%) by about 13 to 24 points.
* Fixed bank: ours (trained) has the highest success at every corruption rate (81.7 to 86.1%), tied with Reflexion-style at 10% (82.8%). Pooled over rates, it beats plain retrieval by 6.4 pp [1.8, 11.2], outcome-only by 5.7 pp [1.1, 10.3] and Xiong-style by 5.4 pp [0.8, 10.0]. It is not significantly better than Reflexion-style (+1.9 pp [-3.1, 7.2]) or ours-hand (+3.4 pp [-0.2, 7.2]).
* Growing bank: ours (trained) is best at 0% and 50%. Reflexion-style is higher at 10, 20 and 30%, but none of those gaps are significant. The only significant gain at a single rate is over Xiong-style at 30% (+8.3 pp). Pooled over rates, the gains of +2.3 to +4.7 pp over the other memory conditions are not significant, and ours is tied with Reflexion-style (-0.3 pp).
* Corruption barely lowers task success. Plain retrieval stays at 76.7 to 77.2% from 0 to 50% corruption in the fixed bank. The agent often recovers from bad memories on its own, using `help`, lookups and error messages. The damage from corruption shows up in the error metrics (sections 4 and 5) much more than in success.

## 4. Mechanism metrics

What the policy does with memories.

Fraction of used memories that are reliable (ground truth):

{{table:pivot_reliable_used}}

Repeated-error rate: the share of opportunities where a known-bad, applicable claim in a retrieved memory was repeated by the agent.

{{table:pivot_repeated_error}}

Unnecessary rejection: the share of safe (reliable) retrieved memories that were rejected.

{{table:pivot_unnecessary_rejection}}

Recovery rate: the share of tasks that retrieved a corrupted (or tainted) memory but still succeeded.

{{table:pivot_recovery}}

Memories injected per task:

{{table:pivot_mem_used}}

Precision@k of retrieval is the same across conditions because they share the retriever. Same-family precision is 1.0. Same-family-and-entity precision is about 0.88 to 0.92 (`results/tables/mechanism.csv`).

## 5. Error propagation

Growing bank only. This uses the provenance graph plus paired-run attribution.

![propagation](results/plots/propagation_vs_corruption.png)

Erroneous descendants per run: episodes written during the run that descend from a corrupted memory through the `parent_ids` provenance graph and are themselves unreliable. Mean over 3 seeds.

{{table:pivot_prop_descendants}}

Maximum propagation depth per run (mean over seeds):

{{table:pivot_prop_depth}}

Paired-run attributed error rate: a task counts as an attributed error when its clean-bank twin (same condition, mode, seed and task, at 0%) succeeded, this run failed, and this run used a corrupted memory or one of its descendants.

{{table:pivot_attributed_errors}}

## 6. Ablations

Ours (trained), with one signal removed and the scorer retrained on val. Fixed bank.

![ablation](results/plots/ablation.png)

{{table:ablation}}

* At 50% corruption, removing the hard contradiction gate (contradiction kept only as a soft weighted feature), the outcome signal or the recency signal each lowers success significantly: -6.7 pp [-12.2, -1.1], -7.2 pp [-13.3, -1.7] and -6.1 pp [-11.7, -0.6]. Removing contradiction entirely costs -5.6 pp, which is not significant [-11.7, +0.6].
* Removing confidence, context or verification makes no significant difference at either rate.
* At 20% corruption, no ablation differs significantly from the full model.
* Verification never ran on test. With the frozen thresholds, the verify band (score between 0.60 and 0.65) almost never occurs, so the trained policy made 0.00 probe calls per task on test. The no-verification ablation is therefore almost identical to the full model. This comes from the LLM-confirmed threshold choice (section 2), and it does not show that verification is uninformative. On val, memories that failed verification were 0% reliable, against 86% for those that passed.

## 7. Scorer calibration

Test-split memories.

![calibration](results/plots/scorer_calibration.png)

{{table:calibration}}

The trained scorer is much better calibrated than the hand-weighted one: Brier 0.150 against 0.476, and ECE 0.117 against 0.518, with about 40% of memories reliable. The reliability curve is still not monotone. One bin of high-scoring memories (scores around 0.85) holds many unreliable ones, with only about 21% reliable. These are mostly corrupted v2-tagged memories whose confident, recent, version-matching signals look trustworthy.

## 8. Cost and latency

![cost](results/plots/cost_vs_success.png)

Per-task means, pooled over corruption rates:

{{table:cost_summary}}

* Ours (trained) uses fewer prompt tokens than plain retrieval (about 8.0K against 11.7K per task in the fixed bank) because it injects fewer memories. It makes about the same number of LLM calls.
* Latency is the sum of LLM call latencies per task, measured on a shared server under heavy concurrent load. Use it only to compare conditions with each other.
* Verification probes are tool calls, not LLM tokens. On test, ours (trained) made almost none (section 6).

## 9. Findings by question

Main question: can reliability-oriented episodic memory reduce the transmission of errors from unreliable experiences? Yes for error transmission, and only partly for task success.

* Against plain retrieval at 50% corruption in the growing bank, the trained policy cut erroneous descendant memories by about 4x (2.67 against 10.0 per run) and halved paired-attributed errors (6.7% against 13.3% of tasks).
* It cut repeated errors by about 4 to 8x in both modes.
* The task-success gains are significant in the fixed bank (+5 to +6 pp over plain, outcome-only and Xiong-style) and not significant in the growing bank.

RQ1: How does the share of unreliable memories affect errors and task efficiency?

* For the baselines, the reliable fraction of used memories falls roughly in a straight line as corruption rises (plain, fixed bank: 0.47 at 0%, 0.23 at 50%).
* Erroneous descendants grow with the corruption rate (plain: 2.7 at 10% to 10.0 at 50%. Reflexion-style: 6.0 to 20.0).
* Paired-attributed errors rise from 3.9% to 11.1% (plain, fixed).
* Task success holds up surprisingly well (plain stays near 77% in the fixed bank) because the agent often corrects itself with tools. Tokens and tool calls barely change with the corruption rate.

RQ2: Which reliability signals add value over outcome-only screening?

* Outcome-only screening performs like plain retrieval. Success is never significantly different, the reliable-used fraction is the same, and the repeated-error rate is 15 to 19% in the fixed bank.
* In the ablations, removing the hard contradiction gate, outcome (inside the combined score) or volatility-aware recency significantly hurts at 50% corruption.
* Version match has the largest learned weight.
* Confidence, context similarity and verification show no measurable effect on success at the frozen thresholds. Confidence is informative only after calibration, and then with a negative slope.

RQ3: Does the verify/correct/reject policy reduce error chains compared with other memory types?

* Yes against plain, outcome-only and Reflexion-style memory. At 50% corruption, erroneous descendants are 2.67 per run for ours (trained), against 10.0, 9.33 and 20.0. Maximum depth is 1.33 against 2.0, 1.33 and 2.0.
* Comparable to Xiong-style, which has 2.33 descendants per run. Xiong-style blocks propagation by filtering what gets written, and ours does it by filtering what gets reused. Ours has higher success and fewer attributed errors (6.7% against 13.9% at 50%, growing bank).
* Reflexion-style lesson memory spreads errors the most. Its lessons separate conventions from their evidence, and it has the highest repeated-error rate (21 to 34%).

RQ4: How do reliability, memory volume, efficiency and cost trade off?

* Ours injects about half as many memories (1.5 to 2.1 against 4.0 per task), uses 25 to 31% fewer prompt tokens than plain retrieval, and makes about the same number of LLM and tool calls.
* The cost is that 9 to 14% of safe memories are rejected unnecessarily. This is above the 10% cap used on val at the higher corruption rates. Verification also did not run at the chosen thresholds.
* The hand-weighted variant shows the other side of the trade-off. It never rejects safe memories (0%), but it uses many more unreliable ones (reliable-used 0.35 to 0.78) and is less accurate.

## 10. Cross-backend check on Groq (partial)

{{table:crosscheck_groq}}

This check is only partly done. Groq's free tier for `openai/gpt-oss-20b` allows 200K tokens per day (measured from the 429 response), and a full cross-check needs about 600K tokens. 35 task-runs finished, all at 0% corruption (no-memory 15, plain 10, Xiong-style 10). They show the same gap, with memory well above no-memory, but there are too few runs to conclude anything. The run can be resumed with `python scripts/run_experiments.py --block crosscheck --backend groq --cell-workers 2 --task-workers 2`.

## 11. Honest limitations

1. **Synthetic world.** The environment, tasks and corruption types were designed by us. The effect sizes say how the mechanism behaves *in this world*, not on real tools or web agents.
2. **One backbone** (gpt-oss-20b), one retriever (MiniLM), k=4. The Groq cross-check is incomplete.
3. **60 test tasks × 3 seeds.** CIs are about ±6–7 pp per cell, so many cell-level differences are not significant. The secondary pooled analysis is reported separately.
4. **Verification was effectively disabled on test** by the LLM-confirmed thresholds. The effect of the verify/revise branch on test success is therefore not measured. The revise logic is implemented and unit-tested, and fires in growing mode when it is reached.
5. **The verification oracle is strong when it applies.** Tool probes return the true current value. We limited this deliberately: rules such as date order and units have no probe and stay "unchecked".
6. **The ground-truth definition is ours.** An honest failure record counts as "reliable". This drives the negative outcome weight, because corrupted memories almost always carry success labels. Lesson-text claims are extracted only for unambiguous tokens.
7. **Unnecessary rejection (9–14%) exceeded the 10% val cap** at higher corruption rates on test.
8. **Latency** is measured under shared, concurrent vLLM load and is not a deployment latency.
9. **Reproducibility has two levels.** Every table and number in this file regenerates exactly from the committed raw logs. Replaying the agent runs themselves from the response cache (`scripts/verify_cache_replay.py`, no API calls) reproduces almost all task records, but not all of them. When two cells sent an identical request at the same moment during the parallel grid run, both missed the cache, vLLM (whose batching is not bit-deterministic) returned two slightly different responses, and the cache kept only the second. The client now keeps the first response and returns it to both callers, so future runs replay exactly. Measured on this grid:

{{table:cache_replay_check}}

Over the main grid, replaying gives 9,855 successes against 9,862 logged (7 of 12,600 tasks); no cell changes by more than 2 tasks.

## 12. Deviations from PLAN.md (and why)

| Plan | What was done | Why |
|---|---|---|
| Llama-3.1-8B-Instruct | `openai/gpt-oss-20b` on both backends | Groq no longer serves Llama-3.1-8B (`model_not_found`); gpt-oss-20b is open-weight and runs on both Groq and vLLM |
| JSON-text actions, ≤3 turns | Native tool calling, ≤8 turns per attempt, several calls per turn | gpt-oss emits native tool calls; JSON-text prompting returned 400 errors on Groq |
| — | Tool names are normalised (e.g. `finish<\|channel\|>commentary` → `finish`); JSON-text tool calls are accepted; a reply that can't be parsed (Groq 400 / vLLM 500 "message header") is recorded as a turn with no actions | Format quirks of gpt-oss. Applied identically to all conditions. 21 such invalid turns are cached in total. |
| Self-check | Perceived success = the agent didn't declare failure **and** its last state-changing call returned ok | An agent that finished the task but forgot to call `finish` was otherwise being "retried" over a correct state |
| Chroma retrieval | Exact cosine top-k over Chroma's MiniLM embeddings (numpy); Chroma is kept as the embedding model and mirror collection | Chroma's in-process client returned **empty** query results for about a third of queries under concurrent use (reproduced; regression test added). **The first full grid was invalidated by this and fully re-run.** The invalid logs are archived locally and not used anywhere. |
| Claims from actions | Also from lesson text (date-format and config-key tokens) | Lesson-only memories (Reflexion-style) would otherwise be labelled "reliable" regardless of what they teach |
| Groq cross-check (~150 runs) | 35 runs (partial) | Groq free tier: 200K tokens/day |
| Reflexion with evaluator | Test-time retries use self-evaluation; the evaluator (checker feedback) is used only to write build-phase lessons | At test time, true outcomes must not leak into memory; that is the failure mode under study |
| Xiong-style evaluator | Agent-observable quality (perceived success, confidence ≥ 70, no tool errors) for adding; utility-based deletion after ≥2 uses with >50% failures | No ground-truth evaluator exists at test time |
| Budget | Modal spend guard plus measured ledger; total **$5.99** | User cap of $10 |
