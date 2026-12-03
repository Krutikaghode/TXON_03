"""Run a small vision-language model on your own machine.

No token, no account and no cost. The model is downloaded once into the Hugging Face
cache (about 1 GB for HuggingFaceTB/SmolVLM-500M-Instruct) and then works offline.
It uses the Apple Silicon GPU (mps) or CUDA when available, otherwise the CPU.

Other models that work: HuggingFaceTB/SmolVLM-256M-Instruct (smaller and faster),
HuggingFaceTB/SmolVLM-Instruct (2B, better but slower).
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any

from PIL import Image

from image_reader.images import fit_within
from image_reader.providers.base import Provider, ProviderError

INSTALL_HINT = 'Local mode needs extra packages. Install them with: pip install -e ".[local]"'
# Only what is needed to run the model: configs, tokenizer, chat template and safetensors weights.
MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"]
# Small models get slow with big inputs and gain little from them.
LOCAL_MAX_SIDE = 1536


class LocalProvider(Provider):
    name = "local"
    label = "Local model (free)"
    model_env = "LOCAL_MODEL"
    default_model = "HuggingFaceTB/SmolVLM-500M-Instruct"
    requires_api_key = False

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 90.0) -> None:
        super().__init__(api_key, model, timeout)
        self._processor: Any = None
        self._model: Any = None
        self._device = "cpu"

    def ask(self, image: Image.Image, prompt: str, max_tokens: int = 700) -> str:
        self._load()
        import torch

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        try:
            text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self._processor(
                text=text, images=[fit_within(image, LOCAL_MAX_SIDE)], return_tensors="pt"
            ).to(self._device)
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,  # greedy: the same image gives the same answer
                    repetition_penalty=1.1,
                )
        except Exception as exc:
            raise ProviderError(f"Local model failed to answer: {exc}") from exc
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._processor.decode(new_tokens, skip_special_tokens=True).strip()

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise ProviderError(INSTALL_HINT) from exc
        try:
            from transformers import AutoModelForImageTextToText as AutoVisionModel
        except ImportError:  # transformers older than 4.50
            from transformers import AutoModelForVision2Seq as AutoVisionModel

        # transformers and huggingface_hub print warnings about generation settings and
        # unauthenticated downloads that do not matter here. Only show them with --verbose.
        if not logging.getLogger("image_reader").isEnabledFor(logging.DEBUG):
            hf_logging.set_verbosity_error()
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        if torch.cuda.is_available():
            self._device = "cuda"
            dtype = torch.bfloat16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"  # Apple Silicon GPU
            dtype = torch.float32  # half precision gives empty or garbled output on mps for some models
        else:
            dtype = torch.float32
        # transformers 4.56 renamed torch_dtype to dtype.
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"

        print(f"Loading local model {self.model} on {self._device}.", file=sys.stderr)
        path = self._download()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._processor = AutoProcessor.from_pretrained(path)
                model = AutoVisionModel.from_pretrained(path, **{dtype_arg: dtype})
        except Exception as exc:
            raise ProviderError(
                f"Could not load local model '{self.model}': {exc}\n\n"
                "Hint: use a vision-language model such as HuggingFaceTB/SmolVLM-500M-Instruct "
                "(set LOCAL_MODEL or pass -m)."
            ) from exc

        # Sampling settings shipped with the model trigger warnings when decoding greedily.
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
        self._model = model.to(self._device)
        self._model.eval()

    def _download(self) -> str:
        """Download the model files (or reuse the cache) and return the local folder.

        Downloading separately from loading gives a clear error when the download
        fails. Files that finished downloading stay in the cache, so running again resumes.
        """
        if os.path.isdir(self.model):
            return self.model
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # default 10 s gives up on slow networks
        from huggingface_hub import snapshot_download, try_to_load_from_cache

        cached = isinstance(try_to_load_from_cache(self.model, "config.json"), str)
        if not cached:
            print("The first run downloads the model, which can take a few minutes.", file=sys.stderr)
            if not os.getenv("HF_TOKEN"):
                print("Tip: set HF_TOKEN in .env for faster downloads.", file=sys.stderr)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return snapshot_download(self.model, allow_patterns=MODEL_FILES)
        except Exception as exc:
            message = f"Could not download local model '{self.model}': {exc}"
            raise ProviderError(message + download_hint(exc)) from exc


def download_hint(exc: Exception) -> str:
    """Return a short, actionable hint for a failed model download."""
    name = type(exc).__name__
    message = str(exc).lower()
    if name in ("RepositoryNotFoundError", "RevisionNotFoundError") or "404" in message:
        return (
            "\n\nHint: this model does not exist on Hugging Face. Check the name, "
            "for example HuggingFaceTB/SmolVLM-500M-Instruct."
        )
    if name == "GatedRepoError" or "gated" in message:
        return (
            "\n\nHint: this model is gated. Accept its license on the model page on huggingface.co "
            "and set HF_TOKEN in .env."
        )
    return (
        "\n\nHint: the download did not finish, usually because the connection was slow or dropped.\n"
        "  - Run the same command again. Finished files are kept, so it picks up where it stopped.\n"
        "  - Or use the smaller model (about 500 MB): -m HuggingFaceTB/SmolVLM-256M-Instruct\n"
        "  - Setting HF_TOKEN in .env gives faster downloads. Any token works, a Read token is enough."
    )
