"""The optional tabs must be absent until the cache holds their data."""
import importlib
import json
import os
import sys

import pytest

pytest.importorskip("dash_bootstrap_components")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPTIONAL = {"xray": "Manager X-Ray", "drawdown_review": "What Went Wrong"}


def test_tabs_without_data_are_hidden(tmp_path, monkeypatch):
    with open(os.path.join(ROOT, "pipeline_cache.json")) as f:
        cache = json.load(f)
    for key in OPTIONAL:
        cache.pop(key, None)
    path = tmp_path / "cache.json"
    path.write_text(json.dumps(cache))
    monkeypatch.setenv("PIPELINE_CACHE_PATH", str(path))
    sys.modules.pop("dash_app", None)
    app = importlib.import_module("dash_app")
    labels = [tab.label for tab in app.tabs.children]
    assert "Performance" in labels and "Investment Memo" in labels
    assert not set(OPTIONAL.values()) & set(labels)
    assert app.app.server.test_client().get("/_dash-layout").status_code == 200
