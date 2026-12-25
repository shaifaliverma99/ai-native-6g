# Paper: When Is Headroom Real? (IEEE format)
- `When_Is_Headroom_Real_IEEE.pdf` — current paper (compiled from `latex/main.tex`).
- `latex/` — source: `main.tex`, `refs.bib`, `make_tables.py` (tables from `data/`), `figures/`, `extra_scripts/` (jobs used for tuning, final runs, held-out and row-disjoint checks).
- `src_scripts/` — figure generators (`fig_main.py`, `figs.py`).
- `old_versions/` — superseded v1 (PDF/DOCX/HTML/TeX); its conclusions about DRL are out of date.
- Raw experiment outputs: `../extra/` and `../ai-native-6g-main/results/`.
Rebuild: `cd latex && python3 make_tables.py && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

Update: mechanism table now uses all 8 training seeds (25,600 epochs/condition). Two further generic web searches found no matching prior work; novelty still unconfirmed.

Update 2026-12-24: OpenAlex search found closest prior preprint (Purkayastha 2026, Zenodo 10.5281/zenodo.24078275, O-RAN slicing audit: constant-action collapse, oracle, tuned heuristic) and Ouattara et al. RMSA. Novelty claims toned down; paper cites both.
