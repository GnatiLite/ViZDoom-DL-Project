# Tam's Predict Position checkpoint audit — November 4, 2026

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

The seed-0 pair completed 102,400 decisions on CUDA. Evaluating the intermediate
50,176-decision checkpoints on the same 20 development episodes found no change
in returns or success rate between intermediate and final checkpoints. The action
traces show repetitive behavior, not evidence of effective target tracking.
This is a one-training-seed diagnostic, not the final three-seed experiment.

## Results

| Condition | Decisions | Mean return | Successes | Mean policy entropy during traced evaluation |
|---|---:|---:|---:|---:|
| Single frame | 50,176 | -0.00835 | 1/20 | 0.6343 |
| Single frame | 102,400 | -0.00835 | 1/20 | 0.0171 |
| Four-frame history | 50,176 | -0.00825 | 1/20 | 0.0595 |
| Four-frame history | 102,400 | -0.00825 | 1/20 | 0.3124 |

All new inference used CUDA and deterministic argmax with development seeds
1000–1019. Every traced episode matched its corresponding evaluation return and
tick count. Both conditions' intermediate/final returns match for all 20 paired
episodes, not merely in the aggregate. No final evaluation seeds were used.
The two conditions succeed on different seeds: single on 1000, history on 1003.

## Action and gameplay findings

Single frame has exactly the same actions at intermediate and final checkpoints
for all 20 episodes: turn right, attack, turn right four times, then attack until
the episode ends. The only variation in the two unique sequences is episode
length. Its average probability assigned to the selected action rises from
0.7064 to 0.9973. The additional training makes the same weak strategy more
confident on these states; it does not improve development returns.

Intermediate history turns right once and then attacks until the episode ends.
Final history has five unique sequences: it generally turns right, attacks early,
then mixes right turns and no-ops. Its full action sequence changes in every
paired episode, yet returns and episode lengths remain identical. Its mean
selected-action probability decreases from 0.9869 to 0.8835. Thus matching scores
do not imply that the history policy stopped changing or matches the single-frame
policy.

Contact sheets for seeds 1000, 1001 and 1003 show early firing and subsequent
camera rotation, including views toward the right wall for final history. They
support the trace evidence of limited aiming adaptation. They do not establish
why training learned these strategies or prove that history is unused internally.
GIFs show observations immediately before each selected action, sampled once per
decision (up to four simulator ticks); they omit unavailable terminal images.

## Saved evidence

All analysis artifacts are under
`results/local/tam_predict_audit_01/` (ignored by Git):

- `audit.json`: checkpoint SHA-256 hashes, evaluation summaries, action counts,
  confidence/entropy statistics and trace consistency checks.
- `eval_single_mid/`, `eval_history_mid/`: standard evaluator manifests, raw
  episode rows and summaries for the intermediate checkpoints.
- `single_mid_actions.csv`, `single_final_actions.csv`,
  `history_mid_actions.csv`, `history_final_actions.csv`: each selected action,
  complete probability vector, entropy, reward and cumulative episode ticks.
- Corresponding `*_episodes.csv`: full action sequences and episode outcomes.
- Twelve `*_seed1000.gif`, `*_seed1001.gif`, `*_seed1003.gif` gameplay previews,
  plus four `*_contact.png` sheets (rows: seeds 1000, 1001, 1003;
  columns: first, middle and last recorded decision).
- `figures/`: training plots and evaluation comparisons at the two checkpoints.
- `audit_runner.py`: the script used for this audit. To rerun, change its output
  directory to a new name and run from the repository root with `PYTHONPATH=.`.

Original training checkpoints, final evaluations and figure folders were kept
intact. Standard evaluation manifests record software/source/scenario hashes.
Training happened with uncommitted fixes, so the stored Git HEAD alone is not
an exact record of the trainer's working-tree contents. Preserve the current
code alongside results when sharing. Nothing was committed or pushed by this audit.

## Next decisions

1. Keep these results as the seed-0 pilot; do not discard the low score or select
   a preferred checkpoint using final evaluation seeds.
2. Before extending the budget, investigate the early-shot strategy with the
   training owner. A development-only comparison of sampled versus argmax
   evaluation and controlled exploration/timing pilots could distinguish policy
   uncertainty from failure to learn useful aiming. These checks have not been run.
3. Apply any chosen training change equally to both conditions and restart matched
   comparisons; do not tune history alone to win this pair.
4. Freeze the configuration/budget and record a reproducible code revision before
   distributing seeds 0, 1 and 2. These 20 episodes do not measure variability
   across independently trained models.

The earlier Windows-versus-WSL discrepancy remains unresolved. This audit verifies
repeatability of Tam's local checkpoints; it does not explain Rahul's Windows scores.
