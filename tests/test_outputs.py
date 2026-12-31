import json
import subprocess
import sys

from hrp.config import ROOT


def _r():
    return json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))


def test_results_claims_consistent():
    r = _r()
    assert r["n_claims"] == len(r["claims"])
    assert r["n_pass"] == sum(v["pass"] for v in r["claims"].values())
    assert r["numerical"]["leaves_match_scipy"]


def test_real_outputs_consistent():
    r = _r()
    for u in ("ind10", "ind49"):
        R = r["real"][u]
        for k in ("cla", "hrp", "ivp", "ew"):
            assert 0 < R["stats"][k]["vol"] < 1
        assert R["n_oos_days"] > 8000


def test_documents_in_sync():
    for script in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / script), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
