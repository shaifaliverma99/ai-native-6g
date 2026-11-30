# Base paper

**Primary base paper (the claim this work tests):**
Hurtado Sánchez, J. A., Casilimas, K., Caicedo Rendon, O. M. (2022).
*Deep Reinforcement Learning for Resource Management on Network Slicing: A Survey.*
Sensors 22(8):3031. DOI: [10.3390/s22083031](https://doi.org/10.3390/s22083031)

Why it is the base: it surveys RL/DRL approaches to slice resource management, the literature our
upper-bound evaluation examines.

**Methodology base:** Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI 2018
([arXiv:1709.06560](https://arxiv.org/abs/1709.06560)): DRL results are sensitive to seeds and baselines.

**Dataset:** *Dataset for Proactive Resource Allocation in 5G Network Slicing*, Zenodo,
DOI [10.5281/zenodo.21625252](https://doi.org/10.5281/zenodo.21625252), CC-BY-4.0.

The base paper's PDF is not copied here; open it through the DOI above.
Full text checked (via Europe PMC, 2026-11-28). What the survey says, as relevant to this paper:
- It organises RL/DRL approaches by phase (admission control, allocation, scheduling, orchestration),
  objective, network focus, state/action space, algorithm and use case.
- It notes that almost all surveyed works use synthetic datasets and centralized training, and states that
  datasets with real traces are essential and that no surveyed work uses an actual deployment.
- It does NOT report quantitative gains of DRL over conventional methods, and it does NOT discuss
  baselines, upper bounds or oracle references. The paper therefore must not attribute such claims to it.
Earlier drafts of the paper did attribute "large gains over conventional methods" to this survey; that was
corrected. Still read the paper yourself before describing it in your own words.
