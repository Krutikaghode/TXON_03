import sys

import pytest
from PIL import Image

from image_reader.providers import LocalProvider, ProviderError
from image_reader.providers.local import download_hint


def test_missing_packages_give_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ProviderError, match=r"pip install -e \"\.\[local\]\""):
        LocalProvider().ask(Image.new("RGB", (8, 8)), "Describe")


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")
    assert LocalProvider.from_env().model == "HuggingFaceTB/SmolVLM-256M-Instruct"


def test_local_folder_is_used_without_download(tmp_path):
    assert LocalProvider(model=str(tmp_path))._download() == str(tmp_path)


class RepositoryNotFoundError(Exception):
    pass


class GatedRepoError(Exception):
    pass


@pytest.mark.parametrize(
    "exc, expected",
    [
        (RepositoryNotFoundError("nope"), "does not exist"),
        (GatedRepoError("locked"), "gated"),
        (TimeoutError("read timed out"), "Run the same command again"),
    ],
)
def test_download_hints(exc, expected):
    assert expected in download_hint(exc)
