# Report figure captions

All figures compare training seed 0 at 10,240 decisions per condition. Evaluation uses 20 shared dev episodes. This is a one-training-seed comparison.

## 01_training_progress
Training reward and success, smoothed with trailing means over up to 20 completed episodes and displayed once per rollout boundary. Logs have rollout-level timestamp precision. Training beyond the matched budget is excluded. These are training-policy metrics, not checkpoint evaluation curves.

## 02_evaluation_comparison
Dots show all episode returns and lengths; small horizontal offsets separate ties. Black diamonds indicate mean return. Success means at least one kill. Length is a diagnostic, not an independent performance objective; the length axis shows the observed range. See evaluation_summary.csv for computed means, episode sample SDs, and success rates. No across-training-seed error bars are estimated.

## 03_paired_episode_results
Episode returns and paired history-minus-single differences on shared evaluation seeds. 20/20 pairs match in all compared outcome fields. The CSVs contain no action traces or model weights; matching outcomes do not prove identical policies or explain the cause of a tie.

## 04_training_episode_length
Mean episode length for completed episodes in each rollout, restricted to the common budget. Shorter episodes can mean faster success or faster failure; interpret alongside reward and success.

These figures describe preliminary results. They do not establish convergence, a statistically reliable history advantage, or completion of H2/H3 controls.
