"""Kenneth French daily industry portfolios (value weighted), cached in data/."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from .config import ROOT

DL = ROOT / "data"


def _get(url: str, path):
    if not path.exists():
        DL.mkdir(exist_ok=True)
        r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def industries(cfg: dict, name: str) -> pd.DataFrame:
    """Daily returns (decimals) of the first table in the file, the value-weighted one, over the configured sample."""
    rc = cfg["real"]
    z = zipfile.ZipFile(io.BytesIO(_get(rc["universes"][name], DL / f"{name}_daily.zip").read_bytes()))
    text = z.read(z.namelist()[0]).decode("latin-1")
    rows, cols = [], None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if cols is None and len(parts) > 1 and parts[0] == "" and parts[1]:
            cols = parts[1:]
            continue
        if cols and parts[0].isdigit() and len(parts[0]) == 8:
            rows.append(parts)
        elif cols and rows and not parts[0].isdigit():
            break
    df = pd.DataFrame([r[1:len(cols) + 1] for r in rows], columns=cols).astype(float)
    df.index = pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    df = df.loc[rc["start"]:rc["end"]]
    bad = (df == rc["missing_code"]).any() | df.isna().any()
    return (df.loc[:, ~bad] / 100.0).astype(np.float64)
