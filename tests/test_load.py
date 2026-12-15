import pytest

from mlops_projet.data.load import DATA_PATH, load_bank_data

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="pas de data/ sur GitHub")


def test_shape():
    df = load_bank_data()
    assert df.shape == (45211, 17)


def test_target_column():
    df = load_bank_data()
    assert "y" in df.columns
