# Replication code for "Who Sets the Norm in the Commons?"

Lionel Richefort and Pauline Pedehour. Code for the figures and numerical results of the paper.
This is a theoretical study: no external data are used.

| Script | What it does |
|---|---|
| `common.py` | Networks, parameters and equilibrium solver shared by the other scripts (not run on its own). |
| `figures_norm.py` | Writes `fig_core.pdf`, `fig_villages.pdf` and `fig_weights.pdf`. The values printed in `fig_core.pdf` are typed in the script and checked by `verify_norm.py`. |
| `figure_canal.py` | Writes `design_plot.pdf` (total use and welfare on the canal). |
| `text_numbers.py` | Checks the numbers quoted in the text: canal benchmarks, Table 1, Proposition 4, two villages. |
| `verify_norm.py` | Numerical checks of Theorem 2 and Proposition 3 on random networks, canal weights, footnote example. |

The folder `figures/` holds copies of the figures of the paper.

## Usage

```
pip install -r requirements.txt
python figures_norm.py
python figure_canal.py
python text_numbers.py
python verify_norm.py
```

Run the commands from this folder. Tested with Python 3.12, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2 and networkx 3.7.

## Versions

Version 2.0.0 matches the paper "Who Sets the Norm in the Commons?". Versions 1.x accompany an earlier
paper, "Conformity, Comparison Rules, and Congestion", and remain available in the releases.

## License

MIT, see `LICENSE`.
