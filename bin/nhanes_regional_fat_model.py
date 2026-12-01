"""
================================================================================
Script: nhanes_regional_fat_model.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 28 November 2026
Update Date: 28 November 2026

================================================================================
Description
================================================================================

Derives the regional body-fat model used by ``vaila/body_regions.py`` from the
public NHANES 2011-2018 whole-body DXA microdata (Hologic, APEX regions):

    regional %fat = a + b * whole-body %fat     (weighted least squares)

for the arms, legs, trunk, head, android and gynoid regions, by sex and age
band (18-29, 30-39, 40-49, 50-59 y; whole-body DXA was done at 8-59 y in these
cycles), with the weighted residual SD as the regional uncertainty. Weights are
the exam weights WTMEC2YR / 4 (four cycles combined). Only complete scans
(DXAEXSTS = 1 and DXXAGST = 1) are used.

Files (CDC, public): DXX_x, DXXAG_x and DEMO_x for x = G, H, I, J, from
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<file>.xpt

Usage:
    uv run --no-sync python bin/nhanes_regional_fat_model.py --data-dir DIR [--download]

It prints the ``NHANES_REGIONAL_FAT`` dictionary to paste into
``vaila/body_regions.py``.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

CYCLES = {"G": 2011, "H": 2013, "I": 2015, "J": 2017}
AGE_BANDS = ((18, 29), (30, 39), (40, 49), (50, 59))
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for suffix, year in CYCLES.items():
        for stem in ("DXX", "DXXAG", "DEMO", "BMX"):
            name = f"{stem}_{suffix}"
            target = data_dir / f"{name}.xpt"
            if not target.is_file():
                print(f"downloading {name}")
                urllib.request.urlretrieve(BASE.format(year=year, name=name), target)


def load(data_dir: Path):
    import pandas as pd

    frames = []
    for suffix in CYCLES:
        dxx = pd.DataFrame(pd.read_sas(data_dir / f"DXX_{suffix}.xpt", format="xport"))
        ag = pd.DataFrame(pd.read_sas(data_dir / f"DXXAG_{suffix}.xpt", format="xport"))
        demo = pd.DataFrame(pd.read_sas(data_dir / f"DEMO_{suffix}.xpt", format="xport"))
        bmx = pd.DataFrame(pd.read_sas(data_dir / f"BMX_{suffix}.xpt", format="xport"))
        df = (
            dxx.merge(ag, on="SEQN")
            .merge(demo[["SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]], on="SEQN")
            .merge(bmx[["SEQN", "BMXHT"]], on="SEQN", how="left")
        )
        df["cycle"] = suffix
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["DXAEXSTS"] == 1) & (df["DXXAGST"] == 1) & (df["RIDAGEYR"] >= 18)]
    df = df[df["WTMEC2YR"] > 0].copy()
    df["w"] = df["WTMEC2YR"] / len(CYCLES)
    pct = 100.0

    def pf(fat: list[str], tot: list[str]):
        # Both sides must be present; a zero total (missing limb) is not a value.
        f = df[fat].sum(axis=1, min_count=len(fat))
        t = df[tot].sum(axis=1, min_count=len(tot))
        return (pct * f / t.where(t > 0)).replace([np.inf, -np.inf], np.nan)

    df["total"] = df["DXDTOPF"]
    df["arms"] = pf(["DXXLAFAT", "DXXRAFAT"], ["DXDLATOT", "DXDRATOT"])
    df["legs"] = pf(["DXXLLFAT", "DXXRLFAT"], ["DXDLLTOT", "DXDRLTOT"])
    df["trunk"] = df["DXDTRPF"]
    df["head"] = df["DXDHEPF"]
    df["android"] = df["DXXAPFAT"]
    df["gynoid"] = df["DXXGPFAT"]
    h2 = (df["BMXHT"] / 100.0) ** 2
    df["fmi"] = df["DXDTOFAT"] / 1000.0 / h2
    df["ffmi"] = (df["DXDTOTOT"] - df["DXDTOFAT"]) / 1000.0 / h2  # lean incl. bone
    limbs_li = ["DXXLALI", "DXXRALI", "DXXLLLI", "DXXRLLI"]
    df["almi"] = df[limbs_li].sum(axis=1, min_count=4) / 1000.0 / h2  # lean incl. bone
    df["ag_ratio"] = df["android"] / df["gynoid"]  # DXXAGRAT is stored to 0.1 only
    df["trunk_legs_pf"] = df["trunk"] / df["legs"]
    return df


PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


def weighted_percentiles(x, w, qs=PERCENTILES):
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [round(float(np.interp(q / 100.0, cw, x)), 3) for q in qs]


def percentile_tables(df) -> dict:
    out: dict = {"percentiles": list(PERCENTILES)}
    for sex_code, sex in ((1, "male"), (2, "female")):
        out[sex] = {}
        for lo, hi in AGE_BANDS:
            sub = df[(df["RIAGENDR"] == sex_code) & df["RIDAGEYR"].between(lo, hi)]
            band = {}
            for col in ("total", "fmi", "ffmi", "almi", "ag_ratio", "trunk_legs_pf"):
                s = sub[[col, "w"]].replace([np.inf, -np.inf], np.nan).dropna()
                band[col] = weighted_percentiles(s[col].to_numpy(), s["w"].to_numpy())
            out[sex][f"{lo}-{hi}"] = band
    return out


def fit(df) -> dict:
    out: dict = {}
    for sex_code, sex in ((1, "male"), (2, "female")):
        out[sex] = {}
        for lo, hi in AGE_BANDS:
            sub = df[(df["RIAGENDR"] == sex_code) & df["RIDAGEYR"].between(lo, hi)]
            band: dict[str, Any] = {"n": len(sub), "n_fit": {}}
            for region in ("arms", "legs", "trunk", "head", "android", "gynoid"):
                s = sub[["total", region, "w"]].replace([np.inf, -np.inf], np.nan).dropna()
                band["n_fit"][region] = len(s)
                x, y, w = s["total"].to_numpy(), s[region].to_numpy(), s["w"].to_numpy()
                X = np.stack([np.ones_like(x), x], 1)
                W = w / w.sum()
                beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y * W))
                res = y - X @ beta
                band[region] = [
                    round(float(beta[0]), 3),
                    round(float(beta[1]), 4),
                    round(float(np.sqrt(np.sum(W * res**2))), 2),
                ]
            ok = sub["total"].notna()
            band["total_pf_mean"] = round(
                float(np.average(sub.loc[ok, "total"], weights=sub.loc[ok, "w"])), 2
            )
            out[sex][f"{lo}-{hi}"] = band
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download(args.data_dir)
    df = load(args.data_dir)
    print(f"# n = {len(df)} adults 18-59 y with complete scans, NHANES 2011-2018")
    for name, table in (
        ("NHANES_REGIONAL_FAT", fit(df)),
        ("NHANES_PERCENTILES", percentile_tables(df)),
    ):
        print(f"{name}: dict[str, Any] = {{")
        for key, value in table.items():
            if not isinstance(value, dict):
                print(f"    {json.dumps(key)}: {json.dumps(value)},")
                continue
            print(f"    {json.dumps(key)}: {{")
            for band, row in value.items():
                print(f"        {json.dumps(band)}: {json.dumps(row)},")
            print("    },")
        print("}")


if __name__ == "__main__":
    main()
