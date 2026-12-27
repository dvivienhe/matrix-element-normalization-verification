# Verifying the normalization of optical and transfer matrix elements in envelope-function device simulation

Programs and input data for the article

> De He, Zhiyi Huang, Lianhe Li, Haibo Zhang, *Verifying the normalization of optical and transfer matrix elements in
> envelope-function device simulation*.

Running `run_all.py` regenerates every computed table and the eight figures of the article and compares them
with the expected values in `expected_outputs.json`.

## Installation

Python 3.10 with the packages of `requirements.txt` (NumPy, SciPy, Matplotlib, fontTools) and the Arial font:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip install -r requirements.txt
```

## Reproducing the results

```
python run_all.py
```

The programs in `code/` run in order and write to `results/` (2.5–4.5 min in the recorded environment). Tables and figures are compared
byte by byte, JSON results after their run-identity fields are removed; the exit code is 0 only if every program
succeeds and every output matches. Byte identity is claimed for the recorded environment (Windows 11, CPython
3.10.0, `requirements.txt`, Arial); on other platforms the last digits of a few values may differ by round-off.

| Article item | Program | Input data |
|---|---|---|
| Figs. 1-2, Tables 3 and A.1 | `controlled_validation.py` | - |
| Fig. 3 | `reference/circular_branches.py` | - |
| Fig. 4, Table 4, Tables A.2-A.3 | `reference/run_references.py` | `data/reference/` |
| Table 5 (upper half) | `evidence_rows.py` | - |
| Table S5 | `weight_probe_rows.py` | - |
| Fig. 5, Table 5 (lower half), Table S10 | `case144_analysis.py` | `data/case144/` |
| Fig. 6, Table 6 | `solcore_interface/analyse_states.py` | `data/solcore/` |
| Fig. S1, Table S7 | `mixed_error_methods.py` | - |
| Fig. S2, Tables 7 and S11 | `make_figures.py` (Fig. S2) | `data/public_solver_scan.json` |
| Table S6 | `potential_convention.py` | - |
| Section S4 (wall offset) | `wall_offset.py` | - |
| Table A.4, numbers quoted in the text | `text_values.py` | `data/solcore/identity.json` |
| Tables 8 and A.6 | `historical_readouts.py` | `data/historical/` (stored readouts; the device code is not included) |
| Figures 1-6, S1, S2 | `make_figures.py` | outputs above |

## Licence and citation

Program code: MIT. Data, tables and figures: CC BY 4.0. See `LICENSE`. Please cite the article and this
repository (`CITATION.cff`); all versions are archived on Zenodo, https://doi.org/10.5281/zenodo.24280592.
Version 1.0.0 was released under the earlier title *Normalization verification of optical and transfer matrix
elements in semiconductor heterostructures*.
The program code was developed with the assistance of AI tools; see the declaration in the article.
