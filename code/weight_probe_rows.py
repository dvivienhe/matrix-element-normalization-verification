"""Weight-probe rows of the mixed-error set (Table S5) under four treatments (constant probe, rows removed, matched probe,
constant probe widened by the rule bound): probe mismatch on the four rungs, methods OR / CW / OW, summary counts.
Reads results/evidence_rows/, writes results/weight_probe_rows/."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evidence_rows as er             # noqa: E402
import mixed_error_set as errset       # noqa: E402
import mixed_error_methods as methods  # noqa: E402

DZ_LADDER = er.DZ_LADDER
MISMATCH_TOL = er.TAU_N                 # the treatments act on a case when max |mu_i| exceeds the probe tolerance
TREATMENTS = {
    "constant": "weight rows of evidence_rows.py: constant-integrand probe, probe tolerance",
    "removed": "weight rows removed (condition -W)",
    "matched": "matched probe: routine on the consumer integrand / trapezoid rule on the same array",
    "widened": "constant-integrand probe; level row widened by u at the finest rung, slope row by "
               "sum |x - xbar| u_i / sum (x - xbar)^2 with x = ln h and u_i = ln[n_i / (n_i - 1)]",
}
COUNTS = ("detected", "FULL", "PARTIAL", "MIS", "NONE", "undecided", "cond_correct", "cond_vacuous")
EVIDENCE = HERE.parent / "results" / "evidence_rows" / "evidence_rows.json"
OUT = HERE.parent / "results" / "weight_probe_rows"


# ---------------------------------------------------------------- probe readings --
def weight_readings(leg: str, errors) -> dict:
    """Per rung: node count n, constant-probe reading W_probe (routine on a constant / length), matched reading
    W_eff (routine on the consumer integrand / trapezoid rule on the same array) and mu = ln(W_probe / W_eff)."""
    err = set(errors)
    pair = (1, 3) if "E9" in err else (1, 2)
    nodes, w_probe, w_eff = [], [], []
    for dz in DZ_LADDER:
        swap = ("E8" in err) and abs(dz - 0.10) < 1e-12
        z, ca, cb = errset.states_for(leg, dz, pair, swap)
        pa, pb = errset._convert(ca, dz, err, "a"), errset._convert(cb, dz, err, "b")
        g = pa * z * pb
        nodes.append(len(z))
        w_probe.append(methods._quadrature(np.ones_like(z), z, dz, err) / float(z[-1] - z[0]))
        w_eff.append(methods._quadrature(g, z, dz, err) / float(np.trapezoid(g, z)))
    return {"nodes": nodes, "W_probe": w_probe, "W_eff": w_eff,
            "mu": [math.log(p / e) for p, e in zip(w_probe, w_eff)]}


def rule_bound(rd: dict) -> dict:
    """u_i = ln[n_i / (n_i - 1)] and its propagation to the least-squares slope. 0 <= mu_i <= u_i needs the end-node
    share of the integrand between 0 and its value for a constant integrand: checked on every rung, not assumed."""
    u = [math.log(n / (n - 1.0)) for n in rd["nodes"]]
    xc = np.log(np.asarray(DZ_LADDER, dtype=float))
    xc = xc - xc.mean()
    holds = [bool(0.0 <= m <= v) for m, v in zip(rd["mu"], u)]
    return {"u": u, "bound_holds": holds, "bound_holds_all": all(holds),
            "slope_mismatch": er._lsq_slope(rd["W_probe"]) - er._lsq_slope(rd["W_eff"]),
            "slope_bound": float(np.sum(np.abs(xc) * np.asarray(u)) / np.sum(xc ** 2))}


# -------------------------------------------------------------------- treatments --
def treatment_rows(rec: dict, probes: dict, q_ok: bool, rd: dict) -> dict:
    """{treatment: (probe readings, evidence rows, condition)} of one integral-form case."""
    rows = er.evidence_rows(rec, probes, q_ok)
    matched = {**probes, "X": rd["W_eff"]}
    widen = {"level": rd["u"][-1], "slope": rd["slope_bound"]}
    widened = [({**r, "eps": r["eps"] + widen[r["system"]]} if r["group"] == "X" else r) for r in rows]
    return {"constant": (probes, rows, "full"), "removed": (probes, rows, "-X"),
            "matched": (matched, er.evidence_rows(rec, matched, q_ok), "full"),
            "widened": (probes, widened, "full")}


def score_cells(rec: dict, truth: set, probes: dict, rows: list[dict], condition: str, q_ok: bool) -> dict:
    """Methods OR / CW / OW on one row set, scored as in evidence_rows.run_case_rows."""
    orr = er.method_OR(rec, probes, condition, q_ok, rows)
    results = {"OR": {**orr, "localized_block": orr["localized"], "status": "OK", "conditional": None,
                      "cf_agree": True}}
    crow = er.rows_for_condition(rows, condition)
    for world in ("CW", "OW"):
        results[world] = {**er.invert(rec, crow, world, condition), "decision": orr["decision"]}
    cells = {}
    for method in er.METHODS:
        r = results[method]
        mi = r["status"] == "MODEL_INCONSISTENT"
        cells[method] = {
            "decision": r["decision"], "status": r["status"], "localized": r["localized_block"],
            "conditional": r["conditional"],
            "score": {"detection": er.score_detection(truth, r["decision"]),
                      "localization": er.score_localization(truth, r["decision"], r["localized_block"], mi),
                      "conditional": er.score_conditional(truth, r["decision"], r["conditional"])},
            "proj": {k: list(v) if v is not None else None for k, v in r.get("proj", {}).items()},
            "ranges": {k: list(v) if v is not None else None for k, v in r.get("ranges", {}).items()},
            "cf_agree": r["cf_agree"]}
    return cells


def _same_cell(cell: dict, ref: dict) -> bool:
    """A recomputed cell against the stored evidence_rows cell (intervals within the closed-form tolerance)."""
    if any(cell[k] != ref[k] for k in ("decision", "status", "localized", "conditional", "score")):
        return False
    return all(er._iv_close(iv, [float(v) for v in ref["proj"][p]]) for p, iv in cell["proj"].items())


def summarize(cells: dict, has_error: dict) -> dict:
    """Counts per method over the 27 cases, tallied as in evidence_rows.summarize."""
    table = {}
    for method in er.METHODS:
        n = dict.fromkeys(COUNTS, 0)
        for case, c in cells.items():
            s = c[method]["score"]
            if has_error[case]:
                n["detected"] += s["detection"] == "DETECTED"
                n["undecided"] += s["detection"] == "UNDECIDED"
                for k in ("FULL", "PARTIAL", "MIS", "NONE"):
                    n[k] += s["localization"] == k
            n["cond_correct"] += s["conditional"] == "COND-CORRECT"
            n["cond_vacuous"] += s["conditional"] == "COND-VACUOUS"
        table[method] = n
    return table


# ------------------------------------------------------------------------ driver --
def run() -> dict:
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    stored = {r["case"]: r for r in ev["rows"]}
    ref12, mismatch, cases = {}, [], []
    for case, leg, consumer, errors, *_ in er.CASES:
        if consumer != "int":
            continue
        rd = weight_readings(leg, errors)
        probes = er.probe_readings(leg, consumer, errors)
        assert rd["W_probe"] == probes["X"], case
        worst = max(abs(m) for m in rd["mu"])
        mismatch.append({"case": case, "leg": leg, "errors": sorted(set(errors)), "max_abs_mu": worst,
                         "above_tol": bool(worst > MISMATCH_TOL)})
        if worst <= MISMATCH_TOL:
            continue
        rd.update(rule_bound(rd))
        if leg not in ref12:
            ref12[leg] = errset.reference(leg, consumer, (1, 2))
        rec = errset.run_case(case, leg, consumer, errors)
        q_ok, _ = er.q_rows_available(rec, ref12[leg])
        truth = er.truth_sources(errors)
        treatments = {}
        for name, (pr, rows, condition) in treatment_rows(rec, probes, q_ok, rd).items():
            treatments[name] = {
                "condition": er.condition_label(condition, consumer),
                "weight_rows": [{"name": r["name"], "y": r["y"], "eps": r["eps"]}
                                for r in er.rows_for_condition(rows, condition) if r["group"] == "X"],
                "cells": score_cells(rec, truth, pr, rows, condition, q_ok)}
        assert all(_same_cell(treatments["constant"]["cells"][m], stored[case]["cells"][f"full|{m}"])
                   for m in er.METHODS), case
        cases.append({"case": case, "leg": leg, "errors": sorted(set(errors)), "truth_sources": sorted(truth),
                      "dz": list(DZ_LADDER), **rd, "treatments": treatments})
    assert [c["case"] for c in cases] == [c[0] for c in er.CASES if "E3" in c[3]]
    has_error = {case: r["has_error"] for case, r in stored.items()}
    summary = {}
    for name in TREATMENTS:
        cells = {case: {m: r["cells"][f"full|{m}"] for m in er.METHODS} for case, r in stored.items()}
        cells.update({c["case"]: c["treatments"][name]["cells"] for c in cases})
        summary[name] = summarize(cells, has_error)
    assert all(summary["constant"][m][k] == ev["summary"][f"full|{m}"][k] for m in er.METHODS for k in COUNTS)
    return {"treatments": TREATMENTS, "mismatch": mismatch, "cases": cases,
            "cases_with_error": sum(has_error.values()), "summary": summary,
            "constants": {"mismatch_tol": MISMATCH_TOL, "eps_probe_level": er.EPS_PROBE_LEVEL,
                          "slope_tol": er.SLOPE_TOL, "closed_form_tol": er.CF_TOL}}


# ------------------------------------------------------ program: results/weight_probe_rows/
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = run()
    res["identity"] = er.identity()
    res["setup"] = ("integral-form cases of the 27-case mixed-error set; four treatments of the weight rows in the "
                    "cases whose probe mismatch exceeds the probe tolerance; methods OR, CW, OW; condition full")
    res["wall_seconds"] = time.perf_counter() - t0
    (OUT / "weight_probe_rows.json").write_text(json.dumps(er._clean(res), indent=1), encoding="utf-8")

    with (OUT / "weight_probe_rows_rungs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "leg", "errors", "dz", "nodes", "W_probe", "W_eff", "mu", "u", "bound_holds"])
        for c in res["cases"]:
            for i, dz in enumerate(DZ_LADDER):
                w.writerow([c["case"], c["leg"], "+".join(c["errors"]), dz, c["nodes"][i], c["W_probe"][i],
                            c["W_eff"][i], c["mu"][i], c["u"][i], c["bound_holds"][i]])

    with (OUT / "weight_probe_rows_cells.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "leg", "errors", "truth_sources", "treatment", "condition", "method", "decision",
                    "inversion_status", "localized", "conditional", "score_detection", "score_localization",
                    "score_conditional", "closed_form_agrees", "y_W_level", "eps_W_level", "y_W_slope",
                    "eps_W_slope", "proj_w0", "proj_k0", "proj_w1", "proj_k1", "range_R+k_level",
                    "range_R+k_slope"])
        for c in res["cases"]:
            for name, t in c["treatments"].items():
                wr = {r["name"]: r for r in t["weight_rows"]}
                for m in er.METHODS:
                    cell = t["cells"][m]
                    w.writerow([c["case"], c["leg"], "+".join(c["errors"]), "+".join(c["truth_sources"]), name,
                                t["condition"], m, cell["decision"], cell["status"],
                                "+".join(cell["localized"]) or "-",
                                ("(+)".join(cell["conditional"]) if cell["conditional"] else "-"),
                                cell["score"]["detection"], cell["score"]["localization"],
                                cell["score"]["conditional"], cell["cf_agree"],
                                *[wr[k][q] if k in wr else "" for k in ("W_level", "W_slope") for q in ("y", "eps")],
                                *[er._fmt_iv(cell["proj"][k]) if k in cell["proj"] else ""
                                  for k in ("w0", "k0", "w1", "k1")],
                                *[er._fmt_iv(cell["ranges"][k]) if k in cell["ranges"] else ""
                                  for k in ("R+k_level", "R+k_slope")]])

    with (OUT / "weight_probe_rows_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["treatment", "method", "cases_with_error", *COUNTS])
        for name, table in res["summary"].items():
            for m in er.METHODS:
                w.writerow([name, m, res["cases_with_error"], *[table[m][k] for k in COUNTS]])

    other = max(x["max_abs_mu"] for x in res["mismatch"] if not x["above_tol"])
    print(f"integral-form cases {len(res['mismatch'])}; probe mismatch above {MISMATCH_TOL:g} in "
          f"{[c['case'] for c in res['cases']]}; largest |mu| in the other cases {other:.3g}")
    for c in res["cases"]:
        print(f"{c['case']} leg {c['leg']}  nodes {c['nodes']}  mu " + " ".join(f"{v:.8f}" for v in c["mu"])
              + "  u " + " ".join(f"{v:.8f}" for v in c["u"])
              + f"  slope bound {c['slope_bound']:.6f}  0 <= mu_i <= u_i: {c['bound_holds_all']}")
        for name, t in c["treatments"].items():
            print(f"  {name:8} " + "  ".join(
                f"{m} {t['cells'][m]['score']['localization']} {'+'.join(t['cells'][m]['localized']) or '-'}"
                for m in er.METHODS) + f"  k0 {er._fmt_iv(t['cells']['OW']['proj'].get('k0'))}")
    for name, table in res["summary"].items():
        for m in er.METHODS:
            print(f"{name:8} {m:4} " + "  ".join(f"{k} {table[m][k]}" for k in COUNTS))


if __name__ == "__main__":
    main()
