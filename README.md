# Heterogeneity-Aware Group Testing Strategies

Implementation and analysis of two-stage group testing algorithms that exploit
population heterogeneity to reduce the expected number of diagnostic tests
(e.g. for SARS-CoV-2 screening).

Based on:
> M. Attia, W. Chang, R. Tandon, *"Heterogeneity Aware Two-Stage Group Testing"*,
> IEEE Transactions on Signal Processing, Vol. 69, pp. 3977--3990, July 2021.
> [DOI: 10.1109/TSP.2021.3094772](https://doi.org/10.1109/TSP.2021.3094772)

The paper PDF is not redistributed here (IEEE copyright); access it via the DOI above
or your institution's IEEE Xplore subscription.

## Repository layout

```
.
├── src/                     Python implementation
│   ├── heterogeneity_aware_testing.py   Core algorithms (Dorfman, Bernoulli, CTS,
│   │                                    Doubly Constant) + lower bounds + plots
│   ├── new_idea.py                      Data-driven clustering (KMeans, GMM, KDE,
│   │                                    quantile, fixed-threshold) for adaptive
│   │                                    heterogeneity-aware testing
│   └── plot_prevalence_estimation_error.py
│                                        Sensitivity to mis-estimated prevalence
├── figures/                 Generated plots (PNG)
├── report/                  LaTeX writeup
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   └── compile.sh
├── docs/
│   └── slides.pdf           Project presentation slides
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing the figures

Each script in `src/` writes its plots to `../figures/` (resolved relative to
the script, so the working directory does not matter):

```bash
python src/heterogeneity_aware_testing.py        # most algorithm comparison plots
python src/plot_prevalence_estimation_error.py   # estimation-error sensitivity plots
python src/new_idea.py                           # data-driven clustering plots
```

## Building the report

```bash
cd report
./compile.sh           # uses latexmk if available, else pdflatex+bibtex+pdflatex×2
```

The compiled PDF is `report/main.pdf`.
