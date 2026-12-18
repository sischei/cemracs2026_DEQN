# Lecture 3 — Code

Lecture 3 (*Optimal carbon taxation and deep uncertainty quantification*) uses the
published replication repository of the underlying paper rather than dedicated
course notebooks:

- **[`sischei/JPE_Macro_Using_ML_to_compute_constrained_optimal_carbon_tax_rules`](https://github.com/sischei/JPE_Macro_Using_ML_to_compute_constrained_optimal_carbon_tax_rules)** —
  replication code for Kübler, Scheidegger & Surbek (2026), *Using Machine Learning
  to Compute Constrained Optimal Carbon Tax Rules*, **Journal of Political Economy:
  Macroeconomics**. It contains the full two-surrogate pipeline covered in the
  lecture: the DEQN global solution of the stochastic OLG IAM (with tax and
  transfer parameters as pseudo-states), the Gaussian-process welfare surrogates
  with Bayesian active learning, and the constrained optimization that delivers
  the Pareto-improving tax rules.

Deep uncertainty quantification of the social cost of carbon in stochastic CDICE is worked out
step by step in notebook [`04_surrogates_uq`](../../../paper/replication_codes/notebooks/04_surrogates_uq.ipynb)
of the companion article (see [`paper/`](../../../paper/README.md)).

For the hands-on part of Practical Session 2, the DICE notebooks live in
[`lectures/lecture_2/code/`](../../lecture_2/code/) (notebooks `01`–`03`).
