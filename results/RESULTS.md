# Experimental Results

Generated from `results/*.csv`. Host: Linux-6.8.0-57-generic-x86_64-with-glibc2.39, Python 3.12.3, torch 2.7.0a0+7c8ec84dab.nv25.03, GPU NVIDIA B200 MIG 1g.23gb.

All simulation numbers come from `src/sixg/env.py` driven by real demand/latency/signal rows of the Zenodo 5G slicing trace. Capacity, power, latency-inflation and SLA targets are modelling parameters defined in this work (Table 2) — they are not measurements, and no result here is a testbed measurement.

## TABLE 0 — Defects found and fixed

| Defect                                    | Original behaviour                                                                                                                                                                | Fix                                                                                   | Measured effect                                                                    |
|:------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------|
| Forecasting split invalid                 | Chronological 70/15/15 over one blocky day gave val target variance 0.12x train; transformer R2 negative on both held-out splits and beaten by naive persistence.                 | Rotating blocked split with purge guard (scripts/prepare_data.py)                     | val R2 -0.245 -> +0.951; test R2 -1.376 -> +0.938                                  |
| No capacity constraint in the RL env      | src/rl_env.py coupled no users, so allocating ~1.0x demand was optimal by construction; a DQN "win" showed no scheduling intelligence.                                            | Added the contended formulation (src/sixg/env.py)                                     | Made resource management a real problem: 112-action slice scheduler                |
| Degenerate MDP                            | Unbounded inter-slice spillover made all 28 slice-weight actions return byte-identical reward 0.6755.                                                                             | Slice isolation with bounded overbooking (overbook=1.5)                               | Reward spread across actions 0.0000 -> 0.5367                                      |
| DQN trained on a 100-row prefix           | ResourceEnv.reset() always returned to row 0 while evaluation swept all 15,760 rows -- a train/evaluate mismatch.                                                                 | random_start + horizon in src/rl_env.py                                               | Original DQN reward +20.6%, mean latency -49.5% (Table 1b)                         |
| "Temporal" transformer ignored time order | No positional encoding: permuting the context changed the prediction by ~2e-7, so lag 1 and lag 11 were indistinguishable.                                                        | Sinusoidal PositionalEncoding (non-persistent buffer, old checkpoints still load)     | Model now order-sensitive; accuracy unchanged on this trace (Table 7c)             |
| Multi-agent orchestrator degraded service | Scaled every allocation by mean(demand)/max(demand)*0.9 -- unrelated to any objective: served -36.5%, unmet +172.6%, latency +71% -- while the demo printed "SUCCESS".            | Demand-proportional allocation of the same budget; demo now reports per-metric deltas | served +21.2%, unmet -100%, latency -41.1% (energy +9.1%, reported as a trade-off) |
| Silent fallback to synthetic data         | load_primary() fell back to files[0], which can be the synthetic extension -- "real dataset" results from synthetic rows.                                                         | Explicit refusal unless SIXG_ALLOW_SYNTHETIC=1                                        | Impossible to report synthetic data as real by accident                            |
| Efficiency metric clamped its denominator | scripts/evaluate.py scored any user demanding <1 Mbps against 1 Mbps instead of its real demand.                                                                                  | Divide by the real demand with an epsilon guard                                       | Efficiency corrected (e.g. DQN 0.9502 -> 0.9947)                                   |
| cwd-dependent paths                       | Every script used relative paths, so they only worked from the project root; experiments/run_all.py crashed with IndexError when launched from experiments/.                      | Scripts anchor to the project root; src/data.py resolves the dataset from ROOT        | Scripts run from any directory                                                     |
| Dead configuration                        | configs/config.yaml and configs/full_6g.yaml were shipped but read by nothing, so editing them had no effect.                                                                     | src/config.py; wired into the forecaster, DQN, framework demo and experiment seeds    | Config now controls the runs                                                       |
| Portability / hygiene                     | scripts/run_all.py invoked "python" (absent on python3-only hosts); DQN action selection built an autograd graph every step; results/*.png was gitignored, dropping every figure. | sys.executable; torch.no_grad(); .gitignore corrected                                 | Runs on python3-only hosts; no wasted graph; figures tracked                       |

Each defect has a regression test in `tests/test_bugfixes.py` whose docstring records the original wrong behaviour.

## TABLE 1 — Baseline system performance (original, unmodified project)

| method    | throughput   |   latency | energy_efficiency   | resource_utilization   | qos   |   reward |   efficiency |
|:----------|:-------------|----------:|:--------------------|:-----------------------|:------|---------:|-------------:|
| Static    | N/A          |  425.439  | N/A                 | N/A                    | N/A   |  -1.6009 |       0.8003 |
| Heuristic | N/A          |  134.65   | N/A                 | N/A                    | N/A   |   0.3223 |       0.9501 |
| DQN       | N/A          |   38.0295 | N/A                 | N/A                    | N/A   |   0.4713 |       0.998  |

Produced by the original `scripts/evaluate.py` on the original `src/rl_env.py`. That env has **no capacity constraint**, so throughput/utilisation/energy/QoS are not defined there (N/A); `efficiency` is its own served/required ratio. The original forecasting protocol is reproduced separately in Table 7b.

### TABLE 1b — Effect of fixing the episode-start bug on the ORIGINAL system

| method    |   reward_prefix_bug |   latency_prefix_bug |   efficiency_prefix_bug |   reward_fixed |   latency_fixed |   efficiency_fixed |   reward_change_pct |   latency_change_pct |
|:----------|--------------------:|---------------------:|------------------------:|---------------:|----------------:|-------------------:|--------------------:|---------------------:|
| Static    |             -1.6009 |             425.439  |                  0.7931 |        -1.6009 |        425.439  |             0.8002 |              0      |               0      |
| Heuristic |              0.3223 |             134.65   |                  0.942  |         0.3223 |        134.65   |             0.9502 |              0      |               0      |
| DQN       |              0.3908 |              76.0135 |                  0.9502 |         0.4712 |         38.4025 |             0.9947 |             20.5592 |             -49.4794 |

Static and Heuristic do not learn, so only the DQN row moves on reward/latency; the small efficiency shift on all rows is the corrected efficiency denominator.

## TABLE 2 — Network / simulation configuration

| Parameter                   | Value                                                                                                       | Source                                               |
|:----------------------------|:------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------|
| Dataset                     | Zenodo DOI 10.5281/zenodo.21625252, `augmented_dataset_ready.csv`                                           | real dataset                                         |
| Records                     | 15,760                                                                                                      | dataset                                              |
| Trace span                  | 2025-01-01 00:00:00 → 21:53:15 (single day)                                                                 | dataset                                              |
| Median inter-record gap     | 5 s                                                                                                         | dataset                                              |
| Application types           | 11 integer classes                                                                                          | dataset                                              |
| Slice classes               | 3 (eMBB / URLLC / mMTC)                                                                                     | derived from per-app statistics (src/sixg/slices.py) |
| Per-user demand             | mean 2,423 Mbps, max 14,501 Mbps                                                                            | dataset                                              |
| Per-user latency            | mean 37.7 ms, max 111.3 ms                                                                                  | dataset                                              |
| Signal strength             | mean -81.6 dBm, range -124.7..-37.4                                                                         | dataset                                              |
| Concurrent users K          | 20                                                                                                          | defined in this work                                 |
| Decision epochs per episode | 64                                                                                                          | defined in this work                                 |
| Cell capacity C             | 29,079 Mbps (0.6 x K x mean demand)                                                                         | defined in this work                                 |
| Slice overbooking limit     | 1.5                                                                                                         | defined in this work                                 |
| Noise floor                 | -110 dBm                                                                                                    | defined in this work                                 |
| SNR clip / reference        | 30 dB / 15 dB                                                                                               | defined in this work                                 |
| Latency inflation ALPHA     | 2.0                                                                                                         | defined in this work                                 |
| Static site power           | 200.0 W                                                                                                     | defined in this work                                 |
| Power per allocated Mbps    | 0.02 W/Mbps                                                                                                 | defined in this work                                 |
| Action space                | 112 = 28 slice-weight vectors x 4 intra-slice disciplines                                                   | defined in this work                                 |
| Observation                 | 15 dims (per-slice demand share, spectral efficiency, user share, prior unmet; load; utilisation; fairness) | defined in this work                                 |
| SLA target eMBB             | latency <= 50 ms, rate >= 80% of demand                                                                     | design target defined in this work                   |
| SLA target URLLC            | latency <= 10 ms, rate >= 95% of demand                                                                     | design target defined in this work                   |
| SLA target mMTC             | latency <= 200 ms, rate >= 50% of demand                                                                    | design target defined in this work                   |

Simulator: custom Python/NumPy (no ns-3, OMNeT++, OAI or MATLAB). There is **no mobility model, no packet-level queueing, no coding/HARQ and no multi-cell interference** — see Limitations.

### Slice mapping (data-driven)

|   app |   users |   demand_mbps |   latency_ms |   signal_dbm | slice   |
|------:|--------:|--------------:|-------------:|-------------:|:--------|
|     0 |    1454 |        544.24 |        57.36 |      -104.42 | mMTC    |
|     1 |    1454 |        668.01 |         5.49 |       -53.47 | URLLC   |
|     2 |    1454 |       2000.01 |        44.97 |       -75.02 | eMBB    |
|     3 |    1349 |          4.17 |       102.35 |       -99.99 | mMTC    |
|     4 |    1454 |       4187.84 |        29.35 |       -61.67 | eMBB    |
|     5 |    1454 |       3329.15 |        42.08 |       -89.93 | eMBB    |
|     6 |    1454 |      11964.3  |        32.9  |       -62.26 | eMBB    |
|     7 |    1454 |       2914.75 |        39.13 |       -94.16 | eMBB    |
|     8 |    1325 |         87.22 |        29.94 |       -77.14 | mMTC    |
|     9 |    1454 |        100.04 |        19.99 |       -79.99 | URLLC   |
|    10 |    1454 |        473.97 |        15.33 |      -100.02 | URLLC   |

## TABLE 3 — Baseline comparison (capacity-constrained env, mean over 5 eval seeds)

### Observability: reactive

| method                   |   reward |   reward_std |   throughput_mbps |   latency_ms |   p95_latency_ms |   energy_eff_mbps_per_w |   utilization |   fairness |   sla_violation_rate |
|:-------------------------|---------:|-------------:|------------------:|-------------:|-----------------:|------------------------:|--------------:|-----------:|---------------------:|
| Oracle(upper bound)      |   0.6347 |       0.0621 |           26405.4 |      48.1404 |          80.7943 |                 40.1859 |        0.5928 |     0.8961 |               0.3833 |
| DemandProp+SmallestFirst |   0.6296 |       0.0644 |           26238.9 |      48.1886 |          82.9748 |                 39.9766 |        0.5927 |     0.8389 |               0.3654 |
| DemandProp+MaxCI         |   0.627  |       0.0636 |           26488.4 |      48.3467 |          81.2733 |                 40.2958 |        0.5927 |     0.8301 |               0.375  |
| DQN                      |   0.6135 |       0.0101 |           24549.2 |      49.0887 |          78.2004 |                 38.7326 |        0.5658 |     0.88   |               0.4196 |
| DemandProportional       |   0.5805 |       0.0842 |           22567.1 |      49.0939 |          65.4897 |                 35.2785 |        0.5927 |     0.9972 |               0.563  |
| ChannelAwareGreedy       |   0.5804 |       0.0843 |           22565.5 |      49.0794 |          65.4411 |                 35.2747 |        0.5927 |     0.9972 |               0.5633 |
| PPO                      |   0.5546 |       0.0127 |           24235.1 |      55.3043 |          86.0826 |                 37.8864 |        0.5309 |     0.8302 |               0.4805 |
| StaticOpt(grid)          |   0.5463 |       0.0528 |           24452.9 |      55.9281 |          87.0444 |                 38.4917 |        0.523  |     0.8085 |               0.5199 |
| DemandProp+Coverage      |   0.5327 |       0.1184 |           18706.9 |      50.0728 |          71.2336 |                 30.3394 |        0.5927 |     0.7672 |               0.4824 |
| RoundRobin               |   0.4695 |       0.0659 |           13643.4 |      62.5171 |          82.879  |                 30.4142 |        0.3499 |     0.9987 |               0.6854 |
| Random                   |   0.3307 |       0.0618 |           11988.6 |      70.3499 |          97.4838 |                 23.495  |        0.2963 |     0.5948 |               0.697  |

Best deployable policy **DemandProp+SmallestFirst** = 0.6296; per-step oracle bound = 0.6347. Remaining headroom for ANY policy in this action space: **+0.81%**.

### Observability: blind

| method                   |   reward |   reward_std |   throughput_mbps |   latency_ms |   p95_latency_ms |   energy_eff_mbps_per_w |   utilization |   fairness |   sla_violation_rate |
|:-------------------------|---------:|-------------:|------------------:|-------------:|-----------------:|------------------------:|--------------:|-----------:|---------------------:|
| Oracle(upper bound)      |   0.6347 |       0.0621 |           26405.4 |      48.1404 |          80.7943 |                 40.1859 |        0.5928 |     0.8961 |               0.3833 |
| DemandProp+SmallestFirst |   0.62   |       0.0632 |           25875.1 |      48.8474 |          83.6555 |                 39.6458 |        0.584  |     0.829  |               0.3748 |
| DemandProp+MaxCI         |   0.6174 |       0.0624 |           26123   |      49.0073 |          81.9965 |                 39.9653 |        0.584  |     0.8205 |               0.3844 |
| DQN                      |   0.6122 |       0.0088 |           24801.7 |      49.0568 |          78.1875 |                 38.6074 |        0.5746 |     0.869  |               0.4118 |
| DemandProportional       |   0.572  |       0.0825 |           22255.1 |      49.7595 |          66.3834 |                 34.987  |        0.584  |     0.9893 |               0.5698 |
| ChannelAwareGreedy       |   0.5717 |       0.0832 |           22251.3 |      49.7443 |          66.3675 |                 34.9755 |        0.5841 |     0.9893 |               0.5702 |
| PPO                      |   0.547  |       0.0006 |           24220.2 |      56.0026 |          88.2494 |                 38.0099 |        0.523  |     0.8127 |               0.4971 |
| StaticOpt(grid)          |   0.5463 |       0.0528 |           24452.9 |      55.9281 |          87.0444 |                 38.4917 |        0.523  |     0.8085 |               0.5199 |
| DemandProp+Coverage      |   0.5241 |       0.1168 |           18450.6 |      50.7324 |          72.0859 |                 30.0923 |        0.584  |     0.7587 |               0.4906 |
| RoundRobin               |   0.4695 |       0.0659 |           13643.4 |      62.5171 |          82.879  |                 30.4142 |        0.3499 |     0.9987 |               0.6854 |
| Random                   |   0.3307 |       0.0618 |           11988.6 |      70.3499 |          97.4838 |                 23.495  |        0.2963 |     0.5948 |               0.697  |

Best deployable policy **DemandProp+SmallestFirst** = 0.6200; per-step oracle bound = 0.6347. Remaining headroom for ANY policy in this action space: **+2.37%**.

## TABLE 3b — Reward-function comparison (DQN, scored on the same v2 metrics)

| train_reward   |   reward |   throughput_mbps |   latency_ms |   p95_latency_ms |   energy_eff_mbps_per_w |   utilization |   fairness |   sla_violation_rate |   satisfaction |   energy_w |   reward_std |
|:---------------|---------:|------------------:|-------------:|-----------------:|------------------------:|--------------:|-----------:|---------------------:|---------------:|-----------:|-------------:|
| v1_original    |   0.62   |           25551.2 |      48.4197 |          78.2502 |                 39.3687 |        0.5842 |     0.8734 |               0.409  |         0.8254 |    539.752 |       0.0069 |
| v2_multi       |   0.6135 |           24549.2 |      49.0887 |          78.2004 |                 38.7326 |        0.5658 |     0.88   |               0.4196 |         0.8136 |    529.067 |       0.0101 |

`v1_original` reproduces the original reward structure (unnormalised `-0.006 x latency_ms`); `v2_multi` is the normalised multi-objective reward. Both agents are scored on the identical v2 metric set so the comparison is like-for-like.

## TABLE 4 — Ablation study

| configuration                           |   reward |   reward_std |   throughput_mbps |   latency_ms |   energy_eff_mbps_per_w |   sla_violation_rate |   fairness |   utilization |
|:----------------------------------------|---------:|-------------:|------------------:|-------------:|------------------------:|---------------------:|-----------:|--------------:|
| RoundRobin only (no demand, no channel) |   0.4695 |       0.0659 |           13643.4 |      62.5171 |                 30.4142 |               0.6854 |     0.9987 |        0.3499 |
| + demand-proportional weights           |   0.5805 |       0.0842 |           22567.1 |      49.0939 |                 35.2785 |               0.563  |     0.9972 |        0.5927 |
| + channel-aware discipline (MaxCI)      |   0.627  |       0.0636 |           26488.4 |      48.3467 |                 40.2958 |               0.375  |     0.8301 |        0.5927 |
| + bounded overbooking                   |   0.627  |       0.0636 |           26488.4 |      48.3467 |                 40.2958 |               0.375  |     0.8301 |        0.5927 |
| - overbooking (strict isolation)        |   0.6269 |       0.0636 |           26486.3 |      48.3542 |                 40.2974 |               0.375  |     0.83   |        0.5926 |
| - channel model (flat SNR)              |   0.5417 |       0.0712 |           17632.5 |      53.1646 |                 27.0333 |               0.487  |     0.7456 |        0.6064 |
| - disciplines (prop-fair only)          |   0.5805 |       0.0842 |           22567.1 |      49.0939 |                 35.2785 |               0.563  |     0.9972 |        0.5927 |
| proactive obs (blind)                   |   0.6174 |       0.0624 |           26123   |      49.0073 |                 39.9653 |               0.3844 |     0.8205 |        0.584  |

## TABLE 5 — Generalization across network conditions

| condition                         |   baseline_reward |   proposed_reward |   oracle_reward |   change_pct |   gap_to_oracle_pct |   proposed_thr |   proposed_lat |   proposed_sla |   proposed_fair |   proposed_util |
|:----------------------------------|------------------:|------------------:|----------------:|-------------:|--------------------:|---------------:|---------------:|---------------:|----------------:|----------------:|
| low traffic (0.5x)                |            0.5602 |            0.6958 |          0.6988 |      24.2016 |              0.4299 |        17984   |        37.7827 |         0.2903 |          0.9489 |          0.4637 |
| nominal (1.0x)                    |            0.4695 |            0.627  |          0.6347 |      33.527  |              1.2307 |        26488.4 |        48.3467 |         0.375  |          0.8301 |          0.5927 |
| high traffic (1.5x)               |            0.4113 |            0.567  |          0.5806 |      37.8653 |              2.4058 |        31140.1 |        55.0795 |         0.4543 |          0.7524 |          0.6686 |
| overload (2.0x)                   |            0.3908 |            0.5133 |          0.5258 |      31.3325 |              2.4467 |        33170.9 |        61.1405 |         0.5255 |          0.6837 |          0.699  |
| severe overload (3.0x)            |            0.3332 |            0.452  |          0.4693 |      35.664  |              3.817  |        36522.3 |        67.4874 |         0.6131 |          0.5984 |          0.7481 |
| resource shortage (capacity -50%) |            0.3852 |            0.5102 |          0.5228 |      32.4511 |              2.4613 |        16585.5 |        61.1405 |         0.5255 |          0.6837 |          0.699  |
| flat channel (no SNR variation)   |            0.466  |            0.5417 |          0.5609 |      16.239  |              3.5466 |        17632.5 |        53.1646 |         0.487  |          0.7456 |          0.6064 |

## TABLE 5b — Scalability / stress test

|   users |   capacity_mbps |   reward |   throughput_mbps |   latency_ms |   sla_violation_rate |   utilization |   fairness |   ms_per_decision |   decisions_per_s |
|--------:|----------------:|---------:|------------------:|-------------:|---------------------:|--------------:|-----------:|------------------:|------------------:|
|      10 |         14539.5 |   0.7391 |           10129.6 |      36.7586 |               0.1669 |        0.5473 |     0.9499 |            0.2802 |           3569.13 |
|      20 |         29078.9 |   0.7351 |           19822.1 |      39.3815 |               0.1711 |        0.5514 |     0.9302 |            0.2831 |           3532.28 |
|      50 |         72697.3 |   0.6855 |           66269   |      49.5903 |               0.2295 |        0.6225 |     0.8699 |            0.3178 |           3146.84 |
|     100 |        145395   |   0.6794 |          126261   |      52.3776 |               0.2469 |        0.6491 |     0.8722 |            0.3382 |           2956.49 |
|     200 |        290789   |   0.663  |          264228   |      53.6484 |               0.3139 |        0.611  |     0.8468 |            0.3978 |           2513.52 |
|     400 |        581579   |   0.6204 |          583717   |      53.9725 |               0.3914 |        0.6449 |     0.7763 |            0.4848 |           2062.81 |

## TABLE 5c — Hardware benchmark

| device   |   train_seconds |   episodes |   inference_ms_per_decision |   peak_gpu_mem_mib | gpu_name                |
|:---------|----------------:|-----------:|----------------------------:|-------------------:|:------------------------|
| cpu      |         31.4549 |        200 |                      0.0298 |             0      | nan                     |
| cuda     |        144.101  |        200 |                      0.5016 |            18.5264 | NVIDIA B200 MIG 1g.23gb |

## TABLE 6 — Software test results

_Test run skipped: this report was generated from inside a pytest session, and re-invoking the suite here would recurse. Run `python experiments/make_report.py` directly, or `python -m pytest tests -q`, for the live count._

## TABLE 7 — Demand forecaster (blocked split)

| split   | model       |    mae |   rmse |     r2 |   mae_mbps |   rmse_mbps |
|:--------|:------------|-------:|-------:|-------:|-----------:|------------:|
| val     | transformer | 0.1344 | 0.2213 | 0.9516 |    461.943 |     760.422 |
| val     | persistence | 0.1752 | 0.3051 | 0.908  |    602.205 |    1048.64  |
| test    | transformer | 0.1377 | 0.2375 | 0.9373 |    473.174 |     816.242 |
| test    | persistence | 0.1807 | 0.3304 | 0.8786 |    621.156 |    1135.62  |

The original chronological split gave val target variance 0.12x train. The rotating blocked split (`scripts/prepare_data.py`) brings the ratio to ~1.0.

## TABLE 7c — Positional-encoding ablation

| split   | positional   |    mae |   rmse |     r2 |   mae_mbps |
|:--------|:-------------|-------:|-------:|-------:|-----------:|
| val     | True         | 0.1359 | 0.2223 | 0.9512 |    466.995 |
| test    | True         | 0.1374 | 0.2359 | 0.9382 |    472.067 |
| val     | False        | 0.1334 | 0.2209 | 0.9518 |    458.428 |
| test    | False        | 0.1378 | 0.2379 | 0.9371 |    473.525 |

The missing positional encoding was a real defect -- the model provably could not use temporal order -- but fixing it does not change accuracy here, because demand is 0.95 autocorrelated at lag 1 so the most recent value dominates and context ORDER carries almost no extra information. Reported as performance-neutral rather than as a win.

## TABLE 7b — Same model under the ORIGINAL chronological protocol

| protocol               | split   | model       |    mae |   rmse |      r2 |   mae_mbps |   rmse_mbps |
|:-----------------------|:--------|:------------|-------:|-------:|--------:|-----------:|------------:|
| original_chronological | val     | transformer | 0.3047 | 0.3905 | -0.2453 |  1201.41   |   1539.6    |
| original_chronological | val     | persistence | 0.178  | 0.2779 |  0.3693 |   701.682  |   1095.64   |
| original_chronological | test    | transformer | 0.3559 | 0.3712 | -1.3756 |  1403.23   |   1463.56   |
| original_chronological | test    | persistence | 0.0097 | 0.0181 |  0.9944 |    38.0784 |     71.3393 |

Reproduced by `experiments/reproduce_original_forecast.py`. Under the original protocol the transformer R2 is negative on both held-out splits and loses to naive persistence; the exact negative value shifts with which epoch early stopping selects (the first run of the unmodified pipeline logged val R2 = -1.212), but the sign and the ordering against persistence are stable. Test-split persistence reaching R2 = 0.994 shows how little variance the final chronological block carries -- which is exactly why R2 against it was meaningless.
