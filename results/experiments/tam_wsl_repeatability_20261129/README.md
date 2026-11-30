# WSL repeatability preparation — November 29, 2026

Two independent evaluation processes per condition used the original disputed
10,240-decision checkpoints. Both checkpoint SHA-256 values match the original
Windows evaluation manifests. `commands.json` records the exact CUDA commands;
`runtime.json`, `pip_freeze.txt`, and each evaluation manifest record provenance.
The source revision is a3b59e7 with local preparation changes; this is not a new
training experiment. Checkpoints remain in the original ignored weight paths.

| Condition | Runs | Episodes/run | Mean return (both runs) | Success (both runs) |
|---|---:|---:|---:|---:|
| Single | 2 | 20 | -0.00805 | 1/20 |
| History | 2 | 20 | -0.00805 | 1/20 |

`comparison.json` shows exact episode-outcome agreement between repeats (return
comparison tolerance 1e-8). Checked protocol fields agree. Timing is excluded.
Both conditions first differ from the saved Windows episode outcomes at seed
1003: Windows return 0.952 over 12 decisions, WSL return -0.059 over 15 decisions.
This is the first differing episode, not the first differing simulator decision.
Action trajectories and input equality are not established by these CSVs.

`observation_checks.json` probes all four conditions with seed 1000 and actions
[0,1,2,0,1,2], using two fresh instances with three resets each. Shape, dtype,
reset-frame copies, history shifts, and repeated-frame equality passed. Fresh
instances produce identical sequences of input hashes. However, the first reset
and second reset within one instance differ; second and third match for all four
conditions. This is an unresolved lifecycle/seeding observation, not proof of the
cause of the Windows/WSL discrepancy. The existing seed-replay test warms the
simulator through Gymnasium's checker before comparing repeated resets.

Reproduce the probe without overwriting this evidence:

```bash
python -m scripts.check_reset_repeatability --output results/local/reset_probe.json
```

The full test suite passed 56 tests in 21.45 seconds before extracting the reset
probe into its reusable script. Tests cover all four wrapper conditions, shuffle
RNG independence, reset semantics, and the new evaluation comparison helper.
Only development seeds were used; reserved final seeds 2000–2049 were untouched.

Rahul's next handoff: repeat the shared evaluation on Windows, then compare seed
1003 traces and this reset probe using the same code/checkpoint/scenario hashes.
Do not assume a matching episode seed alone establishes matching initial inputs.
No final training settings were frozen and no final models were trained here.
