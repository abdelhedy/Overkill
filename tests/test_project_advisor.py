import subprocess, sys
from pathlib import Path
import pandas as pd
import pytest
from overkill.profiler import profile_folder, combine, required
from overkill.prompt_model import prompt_profile
from overkill.recommend import recommend_profile

ROOT = Path(__file__).parents[1]
CAT = pd.read_csv(ROOT / "data" / "catalog.csv")


@pytest.fixture(scope="module")
def projects(tmp_path_factory):
    d = tmp_path_factory.mktemp("proj")
    subprocess.run([sys.executable, str(ROOT / "evaluation" / "make_heldout_projects.py"), str(d)], check=True)
    return d


def test_profiles_sum_to_one_and_find_coding(projects):
    needs, ev, _ = profile_folder(str(projects / "django_api"))
    assert abs(sum(needs.values()) - 1) < 1e-6
    assert required(needs) == ["coding"]
    assert ev["coding"]


def test_recommendation_keeps_floor_on_every_needed_capability(projects):
    for p in ["django_api", "stats_homework", "research_lit_review"]:
        needs, _, _ = profile_folder(str(projects / p))
        need = required(needs)
        r = recommend_profile(CAT, need, needs, "GPT-5 (high)", 0.95)
        for n in need:
            assert r["pick"][f"q_{n}"] >= 0.95 * r["baseline"][f"q_{n}"] - 1e-9
        for m in ["carbon_g", "water_ml", "energy_wh"]:
            assert r["pick"][m] <= r["baseline"][m] + 1e-9
        assert r["overprovision_x"]["carbon"] >= 1


def test_prompt_blending():
    pr, method = prompt_profile("Write a python function that parses JSON")
    assert pr["coding"] > 0 and method
    assert combine(None, pr) == pr


def test_project_app_runs(projects):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.text_input(key="folder").set_value(str(projects / "django_api")).run()
    assert not at.exception
    assert "Switch from" in at.success[0].value or "Keep" in at.success[0].value

