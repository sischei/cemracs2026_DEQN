# Solving and Analyzing Integrated Assessment Models with Deep Learning: A Practical Guide

Lecture notes for the mini-course *Computational and AI Methods in Climate Economics* at CEMRACS 2026, ESAIM: Proceedings and Surveys, 2026. Also available on [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7839698).

The article shows how to solve and analyze dynamic stochastic integrated assessment models with deep learning. It develops a practical recipe for deep equilibrium nets along a ladder of examples, from the Brock–Mirman growth model to DICE with Epstein–Zin preferences and long-run risk, shows which checks detect wrong solutions, and uses Gaussian-process surrogates for uncertainty quantification of the social cost of carbon.

| Folder | Content |
|---|---|
| [`manuscript/`](manuscript/Scheidegger_2026_IAM_Deep_Learning_Practical_Guide.pdf) | the article (PDF) |
| [`replication_codes/`](replication_codes/README.md) | four Jupyter notebooks and the Python scripts that produce every figure and number in Sections 3 to 5, with the trained networks |

To start, read Sections 1 to 3 of the article together with notebook 01, then follow the reading guide in [`replication_codes/README.md`](replication_codes/README.md). The code uses only NumPy, SciPy, Matplotlib, and PyTorch and runs on a laptop without a graphics card.

## Citation

```bibtex
@article{scheidegger2026practical,
  title={Solving and Analyzing Integrated Assessment Models with Deep Learning: A Practical Guide},
  author={Scheidegger, Simon},
  journal={ESAIM: Proceedings and Surveys},
  year={2026},
  note={Lecture notes for CEMRACS 2026. Available at SSRN: \url{https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7839698}},
  doi={10.2139/ssrn.7839698}
}
```
