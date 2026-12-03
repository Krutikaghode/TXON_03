from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from image_reader.providers import (
    DEFAULT_PROVIDER,
    PROVIDERS,
    HuggingFaceProvider,
    LocalProvider,
    OpenAIProvider,
    ProviderError,
    get_provider,
)
from image_reader.providers.huggingface import _hint_for

IMAGE = Image.new("RGB", (64, 32), "white")


def _chat_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _check_image_message(messages, prompt):
    (message,) = messages
    assert message["role"] == "user"
    text, image = message["content"]
    assert text == {"type": "text", "text": prompt}
    assert image["type"] == "image_url"
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


def test_default_provider_is_huggingface():
    assert DEFAULT_PROVIDER == "huggingface"
    assert list(PROVIDERS) == ["huggingface", "openai", "local"]


def test_unknown_provider():
    with pytest.raises(ProviderError, match="Unknown provider"):
        get_provider("nope")


@pytest.mark.parametrize("name, env", [("huggingface", "HF_TOKEN"), ("openai", "OPENAI_API_KEY")])
def test_missing_api_key(name, env):
    with pytest.raises(ProviderError, match=env):
        get_provider(name)
    assert not PROVIDERS[name].has_key()


def test_local_needs_no_key():
    provider = get_provider("local")
    assert isinstance(provider, LocalProvider)
    assert provider.model == "HuggingFaceTB/SmolVLM-500M-Instruct"
    assert LocalProvider.has_key()


@patch("openai.OpenAI")
def test_openai_ask(mock_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = mock_openai.return_value
    client.chat.completions.create.return_value = _chat_response("A white rectangle.")

    provider = get_provider("openai")
    assert isinstance(provider, OpenAIProvider)
    assert provider.ask(IMAGE, "Describe it") == "A white rectangle."
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o-mini"
    _check_image_message(kwargs["messages"], "Describe it")


@patch("openai.OpenAI")
def test_openai_model_from_env_and_flag(mock_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    assert get_provider("openai").model == "env-model"
    assert get_provider("openai", model="flag-model").model == "flag-model"


@patch("openai.OpenAI")
def test_openai_errors(mock_openai):
    from openai import OpenAIError

    client = mock_openai.return_value
    client.chat.completions.create.side_effect = OpenAIError("boom")
    with pytest.raises(ProviderError, match="OpenAI request failed"):
        OpenAIProvider(api_key="sk-test").ask(IMAGE, "x")
    client.chat.completions.create.side_effect = None
    client.chat.completions.create.return_value = _chat_response("")
    with pytest.raises(ProviderError, match="empty"):
        OpenAIProvider(api_key="sk-test").ask(IMAGE, "x")


@patch("huggingface_hub.InferenceClient")
def test_huggingface_ask(mock_client_cls, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    client = mock_client_cls.return_value
    client.chat_completion.return_value = _chat_response("A white rectangle.")

    provider = get_provider("huggingface")
    assert isinstance(provider, HuggingFaceProvider)
    assert provider.ask(IMAGE, "Describe it") == "A white rectangle."
    assert mock_client_cls.call_args.kwargs["model"] == HuggingFaceProvider.default_model
    assert mock_client_cls.call_args.kwargs["token"] == "hf_test"
    _check_image_message(client.chat_completion.call_args.kwargs["messages"], "Describe it")


@patch("huggingface_hub.InferenceClient")
def test_huggingface_error_has_hint(mock_client_cls):
    mock_client_cls.return_value.chat_completion.side_effect = RuntimeError("402 Payment Required")
    with pytest.raises(ProviderError, match="--provider local"):
        HuggingFaceProvider(api_key="hf_test").ask(IMAGE, "x")


@patch("huggingface_hub.InferenceClient")
def test_huggingface_empty_reply(mock_client_cls):
    mock_client_cls.return_value.chat_completion.return_value = _chat_response(None)
    with pytest.raises(ProviderError, match="empty response"):
        HuggingFaceProvider(api_key="hf_test").ask(IMAGE, "x")


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Bad request: model_not_supported", "no inference provider you have enabled"),
        ("This model does not support image input", "may not accept images"),
        ("403 Forbidden: does not have sufficient permissions", "Read' token is not enough"),
        ("401 Unauthorized", "invalid or expired"),
        ("You have exceeded your monthly included credits", "credit for this month"),
        ("something else", ""),
    ],
)
def test_huggingface_hints(message, expected):
    hint = _hint_for(RuntimeError(message), "some/model")
    assert (expected in hint) if expected else hint == ""
