# Replication code for "Conformity, Comparison Rules, and Congestion"

Lionel Richefort and Pauline Pedehour. Code for the numerical results of the paper.
Each script is self-contained, runs in under a minute (except `interior_optimum_tests.py`,
a few minutes) and prints the numbers quoted in the text.

| Script | Reproduces |
|---|---|
| `example2ii_figure.py` | Figure 1 and the numbers of Example 2(ii) (six-agent star, finite non-arithmetic center). Writes `example2ii_plot.png`, `.pdf` and `.eps`. |
| `example2iii_gamma_star.py` | Example 2(iii): Lambda(0), Lambda(0.1), the sign change gamma* ~ 0.078, c and alpha-bar. |
| `illustration_B2_figure.py` | Figure B1 and the numbers of Illustration B2 (five agents, mixed min/max orientations). Writes `strong_nonmono_plot_v2.png`, `.pdf` and `.eps`. |
| `reversal_census.py` | Footnote 9: of 980 connected irregular networks with 3 to 7 agents, 49 admit no reversal under arithmetic rules (Proposition 6(iii)). |
| `text_numbers.py` | Closed forms and numbers of the text not covered above: five-agent path, Example 1, Example 2(i), Section 5.3 examples, Illustration B1, Lambda and the exact limit -4/K in Illustration B2, Example 2(ii) with an arithmetic center (assertions). |
| `interior_optimum_tests.py` | Footnote 10: 285 numerical tests (95 random networks x 3 values of theta) that the social optimum is interior. |

The folder `figures/` contains the two figures (PNG, PDF, EPS) as produced by the scripts.

## Usage

```
pip install -r requirements.txt
python example2ii_figure.py
python example2iii_gamma_star.py
python illustration_B2_figure.py
python reversal_census.py
python text_numbers.py
python interior_optimum_tests.py
```

Tested with Python 3.12, numpy 2.5, scipy 1.18, matplotlib 3.11, networkx 3.7.
`interior_optimum_tests.py` uses a fixed random seed.

## License

MIT, see `LICENSE`.
