import pandas as pd
from pathlib import Path
from ecoroute.recommend import Request, recommend, savings, concise_factor
from ecoroute.classify import classify

CAT = pd.read_csv(Path(__file__).parents[1] / "data" / "catalog.csv")


def test_pick_respects_quality_floor_and_no_burden_shift():
    for task in ["coding", "math", "knowledge_qa", "general"]:
        r = recommend(CAT, Request(task=task, quality_floor=0.95))
        b, p = r["baseline"], r["pick"]
        assert p[f"q_{task}"] >= 0.95 * b[f"q_{task}"] - 1e-9
        for m in ["carbon_g", "water_ml", "energy_wh"]:
            assert p[m] <= b[m] + 1e-9


def test_floor_of_one_never_loses_quality():
    r = recommend(CAT, Request(task="coding", quality_floor=1.0))
    assert savings(r["baseline"], r["pick"], "coding")["quality_retained_pct"] >= 100 - 1e-9


def test_concise_factor():
    assert concise_factor(0) == 1 and 0.7 < concise_factor(0.3) < 0.75


def test_classifier():
    assert classify("Fix the bug in this Python function")[0] == "coding"
    assert classify("hello there")[0] == "general"


def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "pages" / "2_Single_prompt_router.py"), default_timeout=60).run()
    assert not at.exception
    at.text_area[0].input("Write a short email to my team about the meeting").run()
    assert not at.exception


def test_catalog_is_rebuilt_from_the_clean_csv():
    """Single source of truth: data/catalog.csv must be exactly what catalog.py builds from the clean CSV."""
    import numpy as np
    from ecoroute.catalog import load_clean, build_catalog
    root = Path(__file__).parents[1]
    new = build_catalog(load_clean(str(root / "data" / "llm_env_clean_all_rows.csv"))).sort_values(["Model", "length"]).reset_index(drop=True)
    old = CAT.sort_values(["Model", "length"]).reset_index(drop=True)
    num = [c for c in old.select_dtypes("number").columns if c in new]
    assert list(new["Model"]) == list(old["Model"])
    assert np.allclose(new[num].astype(float), old[num].astype(float), equal_nan=True)

