"""Quick start-up: the page's first answer needs neither pandas nor PyTorch."""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from annz_rebuilt.webapp import light_csv
from annz_rebuilt.webapp.server import clean_json, table_json

SRC = Path(__file__).resolve().parents[1] / "src"

TABLES = {
    "mixed.csv": (
        "epoch,member,loss,ok,name,blank\n"
        "1,0,0.5,True,a,\n"
        "2,0,,False,b,\n"
        "3,1,1e-3,True,c,\n"
    ),
    "whole_and_missing.csv": "a,b\n1,2\n,3\n4,5\n",
    "infinite.csv": "x,y\ninf,1.5\n-inf,2\n",
    "headers.csv": "#z,z,,w\n1,2,3,4\n",
    "text_numbers.csv": "id,v\n007,x\n8,y\n",
}


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return math.isclose(a, b, rel_tol=1e-9)
    return a == b


@pytest.mark.parametrize("name", sorted(TABLES))
def test_light_reader_matches_pandas(tmp_path, name):
    path = tmp_path / name
    path.write_text(TABLES[name])
    expected = clean_json(table_json(pd.read_csv(path)))
    got = clean_json(light_csv.read_table(path))
    assert got["columns"] == expected["columns"]
    assert len(got["rows"]) == len(expected["rows"])
    for row_got, row_expected in zip(got["rows"], expected["rows"]):
        assert all(_same(g, e) for g, e in zip(row_got, row_expected)), (row_got, row_expected)


def test_light_reader_matches_pandas_for_correlations(tmp_path):
    path = tmp_path / "correlations.csv"
    pd.DataFrame(
        [[1.0, 0.25], [0.25, 1.0]], index=["g", "r"], columns=["g", "r"]
    ).to_csv(path)
    expected = clean_json(table_json(pd.read_csv(path, index_col=0), keep_index=True))
    assert clean_json(light_csv.read_table(path, index_first=True)) == expected


def test_light_reader_preview_limits_rows_and_reads_tabs(tmp_path):
    path = tmp_path / "catalogue.tsv"
    path.write_text("a\tb\n" + "".join(f"{i}\t{i * 0.5}\n" for i in range(30)))
    table = light_csv.read_table(path, sep="\t", nrows=10)
    assert table["columns"] == ["a", "b"]
    assert len(table["rows"]) == 10
    assert table["rows"][3] == [3, 1.5]


def test_unreadable_file_gives_none(tmp_path):
    assert light_csv.read_table(tmp_path / "missing.csv") is None
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert light_csv.read_table(empty) is None


def test_first_state_does_not_load_pandas_or_torch(tmp_path):
    """Run in a fresh Python, the way ``python -m annz_rebuilt.webapp`` starts,
    with a catalogue and a result table in the workspace."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "catalogue.csv").write_text("#g,r,z\n1.0,2.0,0.1\n1.5,2.5,0.2\n")
    (workspace / "state.json").write_text('{"catalogue_name": "galaxies.csv"}')
    (workspace / "history.csv").write_text("epoch,loss\n1,0.5\n2,0.4\n")
    script = textwrap.dedent(
        f"""
        import sys
        from annz_rebuilt.webapp import lazy_import
        lazy_import.defer("pandas")
        from annz_rebuilt.webapp.server import create_app
        from fastapi.testclient import TestClient
        state = TestClient(create_app({str(workspace)!r})).get("/api/state").json()
        assert state["preview"]["columns"] == ["g", "r", "z"], state["preview"]
        assert state["preview"]["rows"][1] == [1.5, 2.5, 0.2]
        assert state["tables"]["history"]["rows"] == [[1, 0.5], [2, 0.4]]
        assert not lazy_import.is_loaded("pandas"), "pandas was loaded"
        assert "torch" not in sys.modules, "torch was loaded"
        import pandas as pd
        assert pd.DataFrame({{"a": [1]}}).shape == (1, 1)  # loads on first use
        assert lazy_import.is_loaded("pandas")
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(SRC)},
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_package_import_is_light():
    script = (
        "import sys, annz_rebuilt, annz_rebuilt.webapp; "
        "assert 'pandas' not in sys.modules and 'numpy' not in sys.modules; "
        "from annz_rebuilt import DataPreparation; print(annz_rebuilt.__version__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(SRC)},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_early_page_serves_the_loading_screen_then_frees_the_port():
    import socket
    import urllib.error
    import urllib.request

    from annz_rebuilt.webapp.early_page import EarlyPage

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    early = EarlyPage(port)
    assert early.start()
    try:
        page = urllib.request.urlopen(early.url, timeout=5).read().decode()
        assert "loading-screen" in page
        with pytest.raises(urllib.error.HTTPError) as answer:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ready", timeout=5)
        assert answer.value.code == 503
        # A second copy of the app sees the address is taken.
        assert not EarlyPage(port).start()
    finally:
        early.stop()
    # The real app can take the address straight away.
    with socket.socket() as app:
        app.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        app.bind(("127.0.0.1", port))
