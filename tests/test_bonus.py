import os

from src.pipeline import run_single_query

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def test_run_single_query_structure():
    result = run_single_query(DATA_DIR, "What services do you offer?")
    assert isinstance(result, dict)
    assert "answer" in result
    assert "sources" in result
    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)
