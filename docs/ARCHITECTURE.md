# AI-Native 6G Full Research Framework

## Scope
This project is a research prototype rather than a claim of a standardized 6G implementation.

## Implemented modules
- Temporal demand forecasting through the existing project pipeline
- DQN resource allocation
- Network-slicing environment from the base project
- Multi-agent orchestration interface
- Digital-twin closed-loop simulation
- RIS optimization proxy
- ISAC abstraction
- Semantic communication/task-oriented compression proxy
- Federated averaging utility
- B200-aware PyTorch execution in the base training scripts

## Research extensions
PPO/SAC, large foundation models, physical-layer RIS/ISAC ray tracing, and O-RAN/5G-LENA integration are extension points. Results from those components must be generated experimentally before being reported as achieved.

## Recommended evaluation
Compare static allocation, heuristic allocation, DQN, and future PPO/SAC/MARL using latency, throughput, resource utilization, energy, unmet demand, and reward. Use multiple seeds and report mean ± standard deviation.
