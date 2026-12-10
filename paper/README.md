# Paper Draft — ACM SIGGRAPH / TOG (`acmart`, `acmtog`)

**Title:** *Spatio-Temporal Neighbor Caching for Dynamic Proximity Queries*

This directory contains the collaborative LaTeX manuscript in official ACM SIGGRAPH / TOG (`acmtog`) format. Contributors can edit individual sections under `sections/`, add citations to `references.bib`, or drop figures into `figures/` via normal pull requests.

## Building Locally

**Recommended (zero TeX Live install, auto-downloads `acmart`):**
```bash
brew install tectonic   # macOS (or cargo install tectonic / conda)
cd paper && make
```

**With TeX Live (`latexmk`):**
```bash
cd paper && latexmk -pdf main.tex
```

Every PR touching `paper/` also automatically compiles `main.pdf` in GitHub Actions (`.github/workflows/paper.yml`) and uploads it as a downloadable artifact.

## Structure
- `main.tex` — ACM `acmtog` preamble, title, teaser figure, section includes
- `references.bib` — BibTeX bibliography (see [#96](https://github.com/LuckyIYI/fast-collision-detection/issues/96))
- `sections/00_abstract.tex` through `sections/07_limitations_conclusion.tex` — modular paper sections
- `figures/` — rendered figures (`st_knn_fig1.png`, `wing_lemma_fig2.png`)

## Coordination Issues
- **RFC 1 (Closed-Loop Sims, Ablations & Baselines):** [#114](https://github.com/LuckyIYI/fast-collision-detection/issues/114)
- **RFC 2 (Non-Cloth Generalization & Limitations):** [#115](https://github.com/LuckyIYI/fast-collision-detection/issues/115)
- **RFC 3 (Venue, Authorship Metadata & Section Owners):** [#116](https://github.com/LuckyIYI/fast-collision-detection/issues/116)
