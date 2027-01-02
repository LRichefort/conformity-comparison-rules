# Replication code for "Who Sets the Norm in the Commons?"

Lionel Richefort and Pauline Pedehour. Code for the figures and numerical results of the paper.
This is a theoretical study: no external data are used.

| File | What it does |
|---|---|
| `common.py` | Networks, parameters and solvers shared by the other scripts (not run on its own). |
| `figures_norm.py` | Writes `figures/fig_core.pdf` and `fig_villages.pdf` (Figures 1 and 2). |
| `figure_fishery.py` | Writes `figures/fig_fishery.pdf` (Figure 3, the lake fishery of Example 2). |
| `text_numbers.py` | Checks the numbers quoted in the text: canal, Table 1, Examples 1 and 2, Sections 5 and 6. The values printed in Figure 1 are among them. |
| `verify_norm.py` | Checks Theorems 1 to 3, Corollary 1 and Propositions 2 to 7 on random networks. |

## Usage

```
pip install -r requirements.txt
python figures_norm.py
python figure_fishery.py
python text_numbers.py
python verify_norm.py
```

The last two scripts stop with an error if a check fails; each takes a few minutes at most.
The random networks are generated with fixed seeds. Numerical checks illustrate the results; they do not prove them.

Tested with Python 3.12.3; the package versions are pinned in `requirements.txt`.

## Versions

Version 3.1.0 matches the current version of the paper. It adds checks for Theorem 3 and for the example that follows it.
Version 3.0.0 accompanies the preceding draft. Version 2.0.0 accompanies an earlier draft, and
versions 1.x an earlier paper, "Conformity, Comparison Rules, and Congestion"; they remain available in the releases.

## License

MIT, see `LICENSE`.
