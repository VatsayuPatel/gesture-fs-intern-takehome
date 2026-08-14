import os
import tempfile
import pytest

from src.pipeline import run_single_query

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def test_run_single_query_missing_dir_raises():
    with pytest.raises(FileNotFoundError):
        run_single_query("/path/that/does/not/exist", "What services do you offer?")


def test_run_single_query_no_txt_files(tmp_path):
    # Create an empty temporary directory (no .txt files)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        run_single_query(str(empty_dir), "Is there any data?")


def test_run_single_query_with_empty_question_returns_structure():
    # Empty question should still return a result structure (may be short)
    result = run_single_query(DATA_DIR, "")
    assert isinstance(result, dict)
    assert "answer" in result and "sources" in result
    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)
