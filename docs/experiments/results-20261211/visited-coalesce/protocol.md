# Frozen before candidate work

Baseline: `dist/rust-l20/tlc-gpu`, Rust IR and source scheduling both enabled. L20 GPU 0, JDK as recorded, unchanged args, worker and visited identity/capacity. Run serially under the project GPU lock. All three holdouts retain original configurations.

| Role | ID | Model | Configuration |
|---|---|---|---|
| dev | mcpaxos | MCPaxos.tla | MCPaxos.cfg |
| dev | rm7 | TwoPhase.tla | TwoPhaseRM7.cfg |
| dev | rm11 | TwoPhase.tla | TwoPhase.cfg |
| dev | dijkstra | experiment/simple/Dijkstra/MC.tla | MC.cfg |
| held | slush | experiment/middle/Slush/Slush.tla | SlushMedium.cfg |
| held | byzantine | experiment/middle/Byzantine/bcastFolklore.tla | bcastFolklore.cfg |
| held | coffee | experiment/simple/CoffeeCan/CoffeeCan.tla | CoffeeCan3000Beans.cfg |

Per run: 480 s wall timeout (TERM, then KILL after 20 s), same package resources, no GPU concurrency, 30 GiB maximum aggregate experiment disk consumption before starting another run. Do not change the model/config or replace timeouts and unsupported inputs. Three interleaved repetitions per arm; at least seven if a model finishes in two seconds or repeats overlap. Full process wall median only. A win must be ≥5%, with all paired observations beating baseline, and median savings exceeding the larger arm's median absolute deviation. Default-rollout bar: all holdouts complete and pass integrity/correctness, at least 70% win, family-equal geometric mean ≥1.10x, and no reproducible >3% regression. No claim that an arbitrary model will speed up.

Candidate performance on the holdouts will not be inspected until code + package hashes are frozen. GPU activity gathering is separate from formal timing, which uses no profiler, diagnostic counters, or frequent management polling.
