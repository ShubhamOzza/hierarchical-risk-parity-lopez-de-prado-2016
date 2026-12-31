"""Write paper/targets.json from the paper's text (paper/hrp.txt, extracted from the SSRN PDF, not committed).

Every target is read from the text by pattern, with its page, so no paper number is typed into the repository.

    python tools/extract_targets.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = (ROOT / "paper" / "hrp.txt").read_text(encoding="utf-8")


def num(s: str) -> float:
    return float(s.replace(" ", "").replace("\u2212", "-"))


def block_numbers(text: str) -> list[float]:
    """Numbers in a matrix block of the PDF text, where '.3873' was extracted as '. 3873'."""
    text = re.sub(r"\.\s(\d)", r".\1", text).replace("\u2212", "-")
    return [float(v) for v in re.findall(r"-?\d*\.\d+|-?\d+", text)]


def matrix_after(marker: str, start: int = 0) -> list[list[float]]:
    """The square matrix printed between marker and the next ']'."""
    i = T.index(marker, start) + len(marker)
    vals = block_numbers(T[i:T.index("]", i)])
    k = int(round(len(vals) ** 0.5))
    assert k * k == len(vals), vals
    return [vals[r * k:(r + 1) * k] for r in range(k)]


def main() -> None:
    out: dict = {"source": "SSRN version of May 23, 2016 (abstract 2708678); pages are the PDF's page numbers"}
    i1 = T.index("Example 1")
    k0 = T.rfind("{𝜌𝑖,𝑗} = [", 0, i1)
    rho = matrix_after("{𝜌𝑖,𝑗} = [", start=k0)
    d = matrix_after("→ {𝑑𝑖,𝑗} = [", start=k0)
    out["example1"] = {"page": 5, "rho": rho, "d": d}
    i2 = T.index("Example 2")
    k2 = T.index("→ {𝑑̃𝑖,𝑗}𝑖,𝑗={1,2,3}", T.rfind("{𝑑𝑖,𝑗} = [", 0, i2))
    dt = matrix_after("= [", start=k2)
    out["example2"] = {"page": 5, "dtilde": dt}
    rows = re.findall(r"^(\d{1,2}) ([\d.]+)% ([\d.]+)% ([\d.]+)%\s*$", T, flags=re.M)
    out["exhibit7"] = {"page": 25, "columns": ["CLA", "HRP", "IVP"],
                       "weights": {r[0]: [float(r[1]) / 100, float(r[2]) / 100, float(r[3]) / 100] for r in rows}}
    m = re.search(r"𝜎𝐻𝑅𝑃 = ([\d.]+), 𝜎𝐶𝐿𝐴 = ([\d.]+)", T)
    out["sigma"] = {"page": 9, "hrp": float(m[1]), "cla": float(m[2])}
    out["condition_number"] = {"page": 9, "value": float(re.search(r"condition\s+number for the covariance matrix in this example is only ([\d.]+)", T)[1])}
    m = re.search(r"CLA\s+concentrates\s+([\d.]+)%\s+of\s+the\s+allocation\s+on\s+the\s+top\s+5\s+holdings,\s+while\s+HRP\s+concentrates\s+only\s+([\d.]+)%", T)
    z = re.search(r"CLA\s+assigns\s+zero\s+weight\s+to\s+(\d+)\s+investments", T)
    out["concentration"] = {"page": 9, "cla_top5": float(m[1]) / 100, "hrp_top5": float(m[2]) / 100, "cla_zeros": int(z[1])}
    m = re.search(r"𝜎𝐶𝐿𝐴 2 = ([\d.]+), 𝜎𝐼𝑉𝑃 2 = ([\d.]+)\s+and 𝜎𝐻𝑅𝑃 2 = (\d\.\d+)", T)
    e = re.search(r"([\d.]+)%\s+greater\s+variance\s+than\s+HRP", T)
    s = re.search(r"Sharpe\s+ratio\s+of\s+a\s+CLA\s+strategy\s+by\s+about\s+([\d.]+)%", T)
    v = re.search(r"its variance is\s+still ([\d.]+)% greater than HRP", T)
    out["monte_carlo"] = {"page": 10, "var": {"cla": float(m[1]), "ivp": float(m[2]), "hrp": float(m[3])},
                          "cla_excess": float(e[1]) / 100, "ivp_excess": float(v[1]) / 100, "sharpe_gain": float(s[1]) / 100,
                          "text_sigma": float(re.search(r"arbitrary\s+standard\s+deviation\s+of\s+(\d+)%", T)[1]) / 100}
    out["cluster_map"] = {"page": 23, "text": "9 and 10 perturb 2, 7 perturbs 1, 6 perturbs 3, 8 perturbs 5, 4 is unperturbed",
                          "parents": {"6": 3, "7": 1, "8": 5, "9": 2, "10": 2}}
    (ROOT / "paper" / "targets.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
