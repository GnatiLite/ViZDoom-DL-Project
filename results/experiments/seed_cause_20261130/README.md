# Windows/WSL seed discrepancy: cause analysis, November 30

## Confirmed observations

Checkpoints and normalized source contents match. Windows source dictionary keys
use backslashes; the current trace comparator incorrectly treats that as a source
mismatch. Comparing normalized keys confirms all recorded source hashes match.
The packaged WAD matches; CFG hash differences are CRLF line endings.

For seeds 1000–1002, raw images, processed inputs, and actions match across OSes.
Probabilities differ slightly, without changing these selected actions. Seed 1003
starts with a different target position before the policy acts. This excludes
policy inference as the origin of that initial-state difference.

## Cause: unsigned seed passed through signed atoi conversion

ViZDoom 1.3.2's controller draws engine seeds over [0, UINT_MAX]. Its
`forceDoomSeed` sends the decimal value through `viz_set_seed`; the engine handler
uses `atoi(argv[1])`. Values above INT_MAX are outside atoi's representable range,
so this is not a portable conversion. The observed Windows behavior is equivalent
to clamping these seeds to 2147483647, while WSL retains different engine states.

Primary source, matching release:
- https://github.com/Farama-Foundation/ViZDoom/blob/1.3.2/src/lib/ViZDoomController.cpp
  (`getNextDoomSeed`, `forceDoomSeed`, initialization and `setMap`)
- https://github.com/Farama-Foundation/ViZDoom/blob/1.3.2/src/vizdoom/src/viz_main.cpp
  (`CCMD(viz_set_seed)`, assignment through atoi)

For episode 1003, the generated seed is 2567556381. Forcing engine seed
2147483647 on WSL reproduces the Windows initial image exactly. Replaying the
Windows recorded button sequences with this conversion reproduces EVERY raw
image and step reward for both models on seeds 1000–1003 (eight trajectories).
This is an action-replay verification, not fresh policy inference under emulation.
See trajectory_verification.json. No Windows binary was instrumented; the engine
conversion attribution is supported by release source and exact trajectory replay.

In the full 20-episode Windows CSVs, successful seeds for both models are exactly
1003,1005,1006,1007,1008,1009,1011,1013,1015,1016. These are exactly the ten
out-of-signed-range generated seeds. The 50% Windows score therefore cannot be
interpreted as successful generalization across ten distinct initial random seeds.
The detailed raw trajectory test covers the supplied four traced seeds only.

## Separate cause: first-reset lifecycle

Our wrapper calls set_seed before init and then calls new_episode. Initialization
consumes one generated seed and new_episode consumes the next. Later resets call
set_seed then new_episode with no init, using the first draw. For seed 1000 the
first two draws are 2807145907 and 882709079. The first fresh episode uses 882709079;
later same-seed resets use 2807145907. Both Windows and WSL reset probes exhibit
this pattern. It explains first-versus-later reset differences independently of
platform conversion. Existing tests warm the engine before comparing resets.

## Reproduce and next action

```bash
python -m scripts.verify_seed_conversion --output results/local/seed_conversion_check.json
```

Requires the supplied windows_trace_01 folder. Uses simulator actions only, no
checkpoint loading or model inference. Reads development seeds only. Does not
alter environment semantics or preserved experiments.

Before final training, choose and validate a portable engine-seeding method and
consistent initialization lifecycle. A smaller public episode seed is insufficient:
the RNG still generates full-range unsigned engine seeds. Do not introduce silent
clamping as a production fix: it collapses distinct episodes to one engine seed.
Alternatively freeze one runtime with a documented lifecycle while disclosing the
limitation. Existing Windows and WSL pilots should remain labeled separately.
Final seeds 2000–2049 remain unused. No environment change, commit, or push here.
