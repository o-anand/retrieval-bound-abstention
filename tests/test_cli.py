import json
from pathlib import Path

from rba.__main__ import main

TOY = Path(__file__).resolve().parents[1] / "examples" / "toy_scores.csv"


def test_cli_on_toy_data(tmp_path, capsys):
    out = tmp_path / "res.json"
    rc = main(["evaluate", str(TOY), "--error", "error", "--cluster", "conversation", "--trap", "trap",
               "--policy", "gate:gate", "--policy", "reader:reader", "--candidate", "gate", "--B", "200",
               "--json", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    assert set(res["aurc"]) == {"gate", "reader"}
    assert res["vs"]["reader"]["verdict"] in {"WIN", "LOSE", "NO_DIFFERENCE", "INCONCLUSIVE"}
    assert "AURC" in capsys.readouterr().out
