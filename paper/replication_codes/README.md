# Replication codes: Solving and Analyzing Integrated Assessment Models with Deep Learning

This folder contains the code for every figure and number in Sections 3 to 5 of the article

> S. Scheidegger, *Solving and Analyzing Integrated Assessment Models with Deep Learning: A Practical Guide*. Lecture notes for CEMRACS 2026, ESAIM: Proceedings and Surveys, 2026. [PDF](../manuscript/Scheidegger_2026_IAM_Deep_Learning_Practical_Guide.pdf) · [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7839698)

There are two ways to use it.

- **Notebooks** (`notebooks/`). Four Jupyter notebooks solve the models of the article step by step, reproduce its main numbers, show how to monitor the training and how to check a solution, and draw all figures of the article that are based on computations. Start here.
- **Scripts** (`code/`). The Python scripts that produced the article. They compute the remaining numbers, for example the residual tables of the appendix and Table 1, and train all networks that the notebooks load.

Everything uses only NumPy, SciPy, Matplotlib, and PyTorch, and runs on a laptop without a graphics card. All trained networks and computed results are stored, so nothing has to be trained to read the notebooks, redraw a figure, or run the checks.

## Structure of this folder

| Folder | Content |
|---|---|
| `notebooks/` | the four notebooks, stored with their outputs; `figures/` holds the figures they save, `weights/` the networks and results they load |
| `code/` | the scripts of the article (table [below](#scripts-in-code)) |
| `results/` | networks (`.pt`), their settings (`.json`), training logs (`_training.csv`), and computed results that the scripts read and write |
| `figures/` | the figures of the article as printed (`fig_*.pdf`); the scripts `code/plot_*.py` redraw them |
| `tables/` | Table 1 (`tab_ladder.tex`) and Table 6 (`tab_errors.tex`) of the article, rewritten by `code/validation_ladder.py` and `code/plot_cdice_training.py` |

## Notebooks

| Notebook | Model | Section | Run time |
|---|---|---|---|
| [`01_brock_mirman.ipynb`](notebooks/01_brock_mirman.ipynb) | Stochastic growth model with a closed-form solution | 3 | 2 to 4 minutes |
| [`02_cdice.ipynb`](notebooks/02_cdice.ipynb) | CDICE, without shocks and with TFP shocks | 4.1–4.5 | 10 to 15 minutes |
| [`03_dsice.ipynb`](notebooks/03_dsice.ipynb) | DSICE: Epstein–Zin preferences and long-run risk | 4.6 | 2 to 5 minutes |
| [`04_surrogates_uq.ipynb`](notebooks/04_surrogates_uq.ipynb) | CDICE with TFP shocks and two uncertain parameters: Gaussian-process surrogates, active learning, sensitivity analysis | 5 | 2 to 5 minutes |

The run times were measured on the laptop described in Appendix B of the article (four cores, no graphics card). The notebooks are stored with their outputs, so you can read them without running anything.

### How to read the article and the notebooks together

1. Sections 1 and 2 of the article, then Section 3 together with **notebook 01**. It explains the four ingredients of the method, the loss, and the Levenberg–Marquardt step.
2. Sections 4.1 to 4.5 together with **notebook 02**. Its closing section shows how to use the code for your own model.
3. Section 4.6 together with **notebook 03**, or Section 5 together with **notebook 04**. Both build on notebook 02 and are independent of each other.

Numbers in parentheses in the notebooks, such as (25), are the equation numbers of the article. Notebooks 02 and 03 contain a table that links each function of the code to its equations.

## Which notebook and which script produce which figure

Each notebook draws its figures in the layout of the article in a separate section near the end and saves them as PDF files in `notebooks/figures/`. The last column gives the script that draws the same figure, or computes the table, from the stored results.

| Article | Content | Notebook | File | Script |
|---|---|---|---|---|
| Figure 3 | Climate and damage building blocks | 02, Section 9.1 | `figure_03.pdf` | [`plot_building_blocks.py`](code/plot_building_blocks.py) |
| Figure 4 | Four computational challenges | 01, Section 6.1 | `figure_04.pdf` | [`plot_challenges.py`](code/plot_challenges.py) |
| Figure 6 | Brock–Mirman: loss, training states, Euler errors | 01, Section 6.2 | `figure_06.pdf` | [`plot_bm.py`](code/plot_bm.py) |
| Figure 8 | CDICE without shocks: abatement, warming, SCC, accuracy | 02, Section 9.2 | `figure_08.pdf` | [`plot_cdice.py`](code/plot_cdice.py) |
| Figure 9 | CDICE: training and residuals | 02, Section 9.3 | `figure_09.pdf` | [`plot_cdice_training.py`](code/plot_cdice_training.py) |
| Figure 10 | DSICE: distribution of the SCC, forward check, residuals | 03, Section 9 | `figure_10.pdf` | [`plot_ez.py`](code/plot_ez.py) |
| Figure 12 | Gaussian process and Bayesian active learning | 04, Section 7.1 | `figure_12.pdf` | [`plot_gp_bal.py`](code/plot_gp_bal.py) |
| Figure 13 | Uncertainty quantification of the SCC | 04, Section 7.2 | `figure_13.pdf` | [`plot_uq.py`](code/plot_uq.py) |
| Table 1 | Verification of CDICE with shocks | 02, Sections 6.5 and 7 | | [`validation_ladder.py`](code/validation_ladder.py) |
| Table 6 | Residuals of the CDICE networks | | | [`plot_cdice_training.py`](code/plot_cdice_training.py) |

Figures 1, 2, 5, 7, and 11 are diagrams without computations.

## Installation

You need Python 3.10 or newer.

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The second line installs the version of PyTorch for the processor only. Without it, `pip` downloads on Linux a much larger version with support for graphics cards, which the code does not use. [`requirements.txt`](requirements.txt) lists the versions with which everything was tested.

**Test the installation.** Start Jupyter in `notebooks/` (`cd notebooks && jupyter lab`), because notebooks 02, 03, and 04 load files from `weights/`. Open notebook 02 and run the cells of Sections 1 and 2. This takes less than a minute, and the SCC in 2020 in the last table must be 29.21.

## Running the code efficiently

### Notebooks

- Run the notebooks in the order 01, 02, then 03 or 04, from the folder `notebooks/`.
- The first code cell of each notebook sets the number of threads of PyTorch with `torch.set_num_threads` (2 in notebook 01, 4 in the others). Set it to the number of physical cores of your computer; more threads than cores make the training slower.
- Notebooks 01 and 02 train their networks while they run. Notebooks 03 and 04 load the networks of the article, so they finish in a few minutes. In notebook 03, `RETRAIN = True` in the first code cell trains all networks instead (about 80 minutes).

### Scripts

Run all scripts from this folder, `replication_codes/`, because the training commands that some scripts print refer to `code/` and `results/`. Set first

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

The first two variables stop NumPy and SciPy from starting threads of their own next to those of PyTorch, which slows down runs in parallel. The third draws figures without opening windows. The training scripts take the number of PyTorch threads as an option (`--threads`).

**Without training (a few minutes).** The stored results suffice to redraw every figure of the article:

```bash
python3 code/plot_building_blocks.py     # Figure 3
python3 code/plot_challenges.py          # Figure 4
python3 code/plot_bm.py                  # Figure 6
python3 code/plot_cdice.py               # Figure 8
python3 code/plot_cdice_training.py      # Figure 9 and Table 6
python3 code/plot_ez.py                  # Figure 10
python3 code/plot_gp_bal.py              # Figure 12
python3 code/plot_uq.py                  # Figure 13
```

The figures are written to `figures/`, Table 6 to `tables/`. Table 1 is rewritten by `python3 -u code/validation_ladder.py`, which evaluates the stored networks without training them (about 15 minutes).

**Recomputing everything.** The steps below train all networks of the article and recompute all results, in the order in which they depend on each other. Each step overwrites the stored results it recomputes. The times are those of the laptop of Appendix B. Networks trained on another computer differ slightly, because rounding errors differ between computers and numbers of threads and grow during the training (see [How closely should your numbers agree?](#how-closely-should-your-numbers-agree)).

```bash
# bm: Brock-Mirman, Section 3.3, Figure 6 (about 5 minutes)
python3 -u code/brock_mirman.py
python3 code/plot_bm.py

# blocks and challenges: Figures 3 and 4 (seconds)
python3 code/plot_building_blocks.py
python3 code/plot_challenges.py

# cdice: deterministic CDICE for a range of parameters, against the Newton benchmark, Sections 4.2-4.4, Figure 8 (about 18 minutes)
python3 -u code/deqn_cdice.py --tag det --threads 2
python3 -u code/eval_det.py det
python3 code/plot_cdice.py

# pathlength: paths of 300 against 1,500 steps, Section 4.2 (about 11 minutes, four runs in parallel)
python3 code/path_length.py train | xargs -P 4 -I CMD bash -c CMD
python3 -u code/path_length.py

# stoch: CDICE with random-walk TFP for a range of parameters, Sections 4.5 and 5, Figure 9, Table 6 (about 50 minutes)
python3 -u code/deqn_cdice.py --tag stoch_first --sigma-z 0.0125 --unit-root --threads 3
python3 -u code/deqn_cdice.py --tag stoch_lm1 --sigma-z 0.0125 --unit-root --init stoch_first --adam 0 --lm 150 \
    --lm-batch 3072 --paths 256 --threads 4
python3 -u code/deqn_cdice.py --tag stoch --sigma-z 0.0125 --unit-root --init stoch_lm1 --adam 0 --lm 200 \
    --lm-batch 4096 --paths 384 --seed 2027 --threads 6
python3 code/plot_cdice_training.py

# fixed: six networks at fixed parameters, Section 5.2 (10 to 15 minutes each, two in parallel)
python3 code/validate_stoch.py train | xargs -P 2 -I CMD bash -c CMD
python3 code/validate_stoch.py continuation | bash

# validate: parameterized against fixed-parameter networks, and the level of TFP, Sections 4.5 and 5.2
python3 -u code/validate_stoch.py stoch_first uq_pointwise_first.csv
python3 -u code/validate_stoch.py stoch_lm1 uq_pointwise_lm1.csv
python3 -u code/validate_stoch.py
python3 -u code/check_tfp_level.py stoch

# ladder: Table 1, Section 4.5; needs the networks of step fixed (training about 80 minutes, evaluation about 15 minutes)
python3 code/validation_ladder.py train | bash
python3 -u code/validation_ladder.py

# uq: surrogates, active learning, Sobol indices, variance split, Section 5.2, Figures 12 and 13 (a few minutes)
python3 -u code/uq_stochastic.py
python3 code/plot_gp_bal.py
python3 code/plot_uq.py

# checks: identities and benchmarks behind the claims of the text; writes results/checks.json
python3 -u code/checks.py
```

In the commands that end in `| xargs -P 4 -I CMD bash -c CMD` or `| bash`, the script prints the training commands and the shell runs them, with `xargs -P` several at a time; their output goes to `results/logs/`. Each of these runs uses two or three threads, so `-P 4` suits a processor with eight hardware threads, such as the laptop of Appendix B. On a smaller processor, use `-P 2`.

**DSICE (Section 4.6, Figure 10).** The networks of Section 4.6 are trained in stages, each starting from the previous one. The simplest way to train them again is notebook 03 with `RETRAIN = True` (about 80 minutes). The script `code/dsice_ez.py` contains the same model. The settings of every stored DSICE network, including the network it starts from (`init`), are saved in `results/dsice_ez_<tag>.json`, and `python3 code/dsice_ez.py --help` lists the options that set them. The final network has the tag `ez_tD3`. The remaining results of Section 4.6 follow from

```bash
python3 -u code/dsice_benchmark.py                       # deterministic benchmark (psi = 1.5; --psi 0.5 1.5 for both)
python3 -u code/eval_dsice.py det                        # deterministic network against the benchmark
python3 -u code/eval_dsice.py ez ez_tD3                  # SCC statistics and residuals of the final network
python3 -u code/eval_dsice.py fan ez_tD3                 # percentiles of the SCC across paths
python3 -u code/check_ez_forward.py --later ez_tD3       # forward check (about 20 minutes on four cores)
python3 code/plot_ez.py                                  # Figure 10
```

**Consistency of notebooks and scripts.** `python3 code/check_notebooks.py` runs the model definitions of each notebook and compares residuals, simulated paths, training states, Jacobians, and surrogates with the scripts, at random states and for the networks of the article. It also compares the files in `notebooks/figures/` with the figures of the article pixel by pixel. It trains nothing, takes a few minutes, and needs `pdftoppm` from poppler. It ends with "All comparisons passed."

## What is trained and what is loaded

- Notebooks 01 and 02 train their networks while they run, with the seeds of the article.
- Notebook 02 also loads two networks that were trained for a range of parameters, for Figures 8 and 9, and the networks of Table 1. Notebook 04 loads all its networks and computes everything else while it runs.
- Training all stages of notebook 03 takes about 80 minutes. By default, the notebook loads the networks of the article and trains only for a few steps. Set `RETRAIN = True` in its first code cell to train all networks; they are written to a new folder `my_weights/`.

### How closely should your numbers agree?

Everything that is loaded or simulated agrees with the printed numbers. Networks that are trained while the notebook runs differ slightly, because rounding errors differ between computers and numbers of threads and grow during the training. The SCC of notebook 02 should agree to about 0.2% at the reported dates. Two trainings of notebook 03 with the same seed gave an SCC of \$52.2 and \$50.2 in 2005, a difference of 4%.

**If a training run fails.** Compare the model without shocks with the benchmark first (Section 4.2 of notebook 02, Section 4 of notebook 03). If the SCC is far from the benchmark or still moves at the end, continue with more Levenberg–Marquardt steps or train again with another seed. Small residuals do not replace this comparison (Section 4.5 of the article).

### Files in `notebooks/weights/`

| File | Content |
|---|---|
| `dsice_0_no_shocks` … `dsice_5_final` | networks (`.pt`) and training logs (`.csv`) of the six training stages of notebook 03 |
| `dsice_wrong_*.pt` | four wrong solutions of DSICE with small residuals (notebook 03, Section 7) |
| `dsice_forward_check.csv` | forward check of the final DSICE network from 11 states (Figure 10) |
| `cdice_range_no_shocks`, `cdice_range_shocks` | networks (`.pt`) and training logs (`.csv`) of CDICE for a range of ρ and ψ₂ (notebooks 02 and 04) |
| `cdice_table1_*.pt` | networks of Table 1 at the baseline parameters (notebook 02, Section 6.5) |
| `cdice_fixed_rho*_psi*.pt` | networks of CDICE with shocks trained at fixed parameters (notebook 04, Section 1.2; the one at the baseline is also the base run of Table 1) |
| `cdice_corner_correct.pt`, `cdice_corner_bubble.pt` | a correct and a wrong solution of CDICE with low discounting and steep damages (notebook 02, Section 7; the correct one also in notebook 04) |
| `cdice_one_more_ton.csv` | SCC of the networks compared with the damages of one more ton of CO₂ at six parameter values (notebook 04, Section 1.2) |

These are copies of networks in `results/` under names that say what they are; `code/check_notebooks.py` lists which file corresponds to which.

## Scripts in `code/`

| Script | Purpose | Article |
|---|---|---|
| [`brock_mirman.py`](code/brock_mirman.py) | Brock–Mirman model solved with a DEQN | 3.3 |
| [`cdice_core.py`](code/cdice_core.py) | annual CDICE, its calibration, and the Newton benchmark | 4, App. A |
| [`deqn_cdice.py`](code/deqn_cdice.py) | DEQN for CDICE with and without TFP shocks, with (ρ, ψ₂) as inputs or fixed | 4.2–4.5, 5 |
| [`eval_det.py`](code/eval_det.py) | deterministic network against the Newton benchmark at 20 parameter values | 4.4 |
| [`path_length.py`](code/path_length.py) | length of the training paths | 4.2 |
| [`validate_stoch.py`](code/validate_stoch.py) | fixed-parameter networks and the pointwise check of the parameterized network | 5.2 |
| [`check_tfp_level.py`](code/check_tfp_level.py) | dependence of the solution on the level of TFP | 4.5 |
| [`validation_ladder.py`](code/validation_ladder.py) | the five verification steps and Table 1 | 4.5 |
| [`compare_residual_learning.py`](code/compare_residual_learning.py) | residual learning (18) against training from scratch, from the stored networks | 3.4 |
| [`dsice_benchmark.py`](code/dsice_benchmark.py) | deterministic DSICE solved by direct optimization | 4.6, App. B |
| [`dsice_ez.py`](code/dsice_ez.py) | DEQN for DSICE with Epstein–Zin preferences and long-run risk | 4.6 |
| [`eval_dsice.py`](code/eval_dsice.py) | DSICE networks against the benchmark and against Cai and Lontzek | 4.6 |
| [`check_ez_forward.py`](code/check_ez_forward.py) | forward check of the SCC of DSICE | 4.6 |
| [`gp_surrogate.py`](code/gp_surrogate.py) | Gaussian process with Matérn-5/2 kernel, Sobol indices | 5.1–5.2 |
| [`uq_stochastic.py`](code/uq_stochastic.py) | surrogates, active learning, Sobol indices, and variance split of the SCC | 5.2 |
| `plot_*.py` | the figures of the article (table [above](#which-notebook-and-which-script-produce-which-figure)) | |
| [`style.py`](code/style.py) | fonts, sizes, and colors of the figures | |
| [`checks.py`](code/checks.py) | identities and benchmarks behind the claims of the text | |
| [`check_notebooks.py`](code/check_notebooks.py) | notebooks against scripts and figures against the article | |

The docstring at the top of each script says what it reads and writes.

## Units of the social cost of carbon

| Model | Unit |
|---|---|
| CDICE (notebooks 02 and 04, `deqn_cdice.py`) | 2010 US dollars per ton of CO₂ |
| DSICE (notebook 03, `dsice_ez.py`) | 2005 US dollars per ton of carbon |

The numbers for CDICE and DSICE are therefore not comparable.
