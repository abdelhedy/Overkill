"""SLM integration tested against a fake Ollama server (the real model is exercised in colab/slm_evaluation.ipynb)."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pytest
from overkill import slm

ANSWER = {"skills": {"coding": 3, "maths": 1, "visual": 0}, "complexity": 2, "answer_length": "short", "reason": "simple plot of a CSV"}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send({"models": [{"name": "qwen2.5:1.5b"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["messages"][0]["content"] == slm.SYSTEM and body["format"] == "json"
        self._send({"message": {"content": "Sure: " + json.dumps(ANSWER)}})


@pytest.fixture()
def fake_ollama(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(slm, "OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}")
    yield
    srv.shutdown()


def test_parse_is_robust():
    out = slm.parse('{"skills":{"Visual":3,"nonsense":2,"maths":"7"},"complexity":9,"answer_length":"huge"}')
    assert out["levels"] == {"visual": 3, "math": 3} and out["complexity"] == 5 and out["answer_length"] == "Medium"
    assert slm.parse('{"skills":["coding"]}')["levels"] == {"coding": 2}
    assert slm.parse("no json here") is None


def test_judge_and_floor(fake_ollama):
    assert slm.available()
    out = slm.judge("Plot data.csv with numpy")
    assert out["levels"] == {"coding": 3, "math": 1} and out["skills"] == ["coding", "math"] and out["complexity"] == 2
    prof = slm.to_profile(out["levels"])
    assert prof["coding"] == 0.75 and prof["math"] == 0.25 and out["answer_length"] == "Short"
    assert slm.FLOOR_BY_COMPLEXITY[out["complexity"]] == 0.85


def test_unreachable_returns_none(monkeypatch):
    monkeypatch.setattr(slm, "OLLAMA_URL", "http://127.0.0.1:9")
    assert slm.judge("x", timeout=1) is None and not slm.available(timeout=0.5)


def test_app_uses_slm_complexity(fake_ollama, tmp_path):
    from streamlit.testing.v1 import AppTest
    (tmp_path / "plot.py").write_text("import numpy as np\nimport pandas as pd\n")
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60)
    at.run()
    at.text_input(key="folder").set_value(str(tmp_path)).run()
    assert not at.exception
    assert any("complexity 2/5" in i.value and "85%" in i.value for i in at.info)
