"""Paired readouts of the historical device calculation before and after the normalization correction (Table 8,
Table A.6): ratios after / before at each grid step against 1/h^2, h = grid step in nm. The optical intensity is the sum
over the stored squared matrix elements; for these the largest deviation of a single element from 1/h^2 is given as well,
over the elements with at least 1e-6 of the largest one. Reads data/historical/, writes results/historical_readouts/.
Arithmetic on stored readouts; the device code itself is not part of this repository."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "historical"
OUT = ROOT / "results" / "historical_readouts"
CUT = 1.0e-6  # elements below this fraction of the largest one are left out of the element-wise comparison
FIELDS = ("quantity", "grid_step_nm", "transition_energy_meV", "before", "after", "ratio", "inverse_h_squared",
          "relative_deviation", "largest_element_deviation", "intensity_share_left_out")
# (quantity, data file, block, name of the reading without its suffix _before / _after)
QUANTITIES = (
    ("optical intensity", "optical_readouts.json", "rows", "te_intensity"),
    ("optical gain", "optical_readouts.json", "gain", "gain_at_transition"),
    ("transfer rate", "transfer_rate.json", "rows", "rate_sum"),
)


def elements(before: list, after: list, target: float) -> tuple[float, float, float, float]:
    """Sums of the squared matrix elements, largest element-wise deviation from target, share of the sum left out."""
    b, a = ([v for row in m for v in row] for m in (before, after))
    kept = [(x, y) for x, y in zip(b, a) if y >= CUT * max(a)]
    return (math.fsum(b), math.fsum(a), max(abs(y / x / target - 1.0) for x, y in kept),
            1.0 - math.fsum(y for _, y in kept) / math.fsum(a))


def ratios() -> list[dict]:
    out = []
    for quantity, name, block, key in QUANTITIES:
        for r in json.loads((DATA / name).read_text(encoding="utf-8"))[block]:
            before, after = r[f"{key}_before"], r[f"{key}_after"]
            target = round(1.0 / r["grid_step_nm"] ** 2, 9)  # 6.25, 25 and 100 exactly
            single = ("", "")
            if isinstance(before, list):
                before, after, *single = elements(before, after, target)
            ratio = after / before
            out.append(dict(zip(FIELDS, (quantity, r["grid_step_nm"], r["transition_energy_meV"], before, after, ratio,
                                         target, ratio / target - 1.0, *single))))
    return out


def main() -> None:
    rows = ratios()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "historical_ratios.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        line = (f"{r['quantity']:18} dz {r['grid_step_nm']:g} nm  after/before {r['ratio']:.7g}  1/h^2 "
                f"{r['inverse_h_squared']:.7g}  relative deviation {r['relative_deviation']:+.1e}")
        if r["largest_element_deviation"] != "":
            line += (f"  single elements up to {r['largest_element_deviation']:.1e} "
                     f"(left out: {r['intensity_share_left_out']:.1e} of the sum)")
        print(line)


if __name__ == "__main__":
    main()
