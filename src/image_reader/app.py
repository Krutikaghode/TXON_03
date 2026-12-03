"""Streamlit web app: upload images, preview them, extract text and get descriptions.

Start it with ``imgread-app`` or ``streamlit run src/image_reader/app.py``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from image_reader.images import SUPPORTED_EXTENSIONS, format_size, load_image, preview
from image_reader.models import ReadResult
from image_reader.ocr import ENGINE_LABELS
from image_reader.output import render
from image_reader.prompts import DETAIL_LEVELS
from image_reader.providers import DEFAULT_PROVIDER, PROVIDERS
from image_reader.reader import TASK_LABELS, ImageReader, Settings

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "images"
LANGUAGES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "hi": "Hindi",
    "mr": "Marathi",
}


def _load_env() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    load_dotenv(find_dotenv(usecwd=True))  # .env in the folder the app was started from
    load_dotenv()  # or next to the project, for an editable install


@st.cache_resource(show_spinner=False)
def get_reader(task, engine, languages, provider, model, detail, enhance) -> ImageReader:
    """One reader per combination of settings, so OCR engines and local models load only once."""
    settings = Settings(
        task=task,
        engine=engine,
        languages=list(languages),
        provider=provider,
        model=model or None,
        detail=detail,
        enhance=enhance,
    )
    return ImageReader(settings)


def sidebar() -> dict:
    st.sidebar.header("Settings")
    task = st.sidebar.radio("What to do", list(TASK_LABELS), index=2, format_func=TASK_LABELS.get)
    options: dict = {"task": task, "engine": "easyocr", "languages": ("en",), "enhance": False}

    if task in ("ocr", "both"):
        st.sidebar.subheader("Text extraction")
        options["engine"] = st.sidebar.selectbox(
            "OCR engine", list(ENGINE_LABELS), format_func=ENGINE_LABELS.get
        )
        if options["engine"] != "vision":
            langs = st.sidebar.multiselect(
                "Languages in the image", list(LANGUAGES), default=["en"], format_func=LANGUAGES.get
            )
            options["languages"] = tuple(langs or ["en"])
            options["enhance"] = st.sidebar.checkbox(
                "Enhance for OCR",
                help="Grayscale, auto-contrast and sharpen. Helps with faint or photographed text.",
            )

    needs_model = task in ("describe", "both") or options["engine"] == "vision"
    options["provider"] = DEFAULT_PROVIDER
    options["model"] = ""
    options["detail"] = "detailed"
    if needs_model:
        st.sidebar.subheader("Vision model")
        names = list(PROVIDERS)
        options["provider"] = st.sidebar.selectbox(
            "Provider", names, index=names.index(DEFAULT_PROVIDER), format_func=lambda n: PROVIDERS[n].label
        )
        provider_cls = PROVIDERS[options["provider"]]
        if provider_cls.requires_api_key:
            if provider_cls.has_key():
                st.sidebar.caption(f"✅ {provider_cls.api_key_env} found")
            else:
                st.sidebar.warning(
                    f"{provider_cls.api_key_env} is not set. Add it to .env and restart, "
                    "or choose the local model."
                )
        else:
            st.sidebar.caption("Runs on this computer. The first use downloads the model (about 1 GB).")
        options["model"] = st.sidebar.text_input(
            "Model (optional)", placeholder=provider_cls.default_model, help="Leave empty for the default."
        ).strip()
        if task in ("describe", "both"):
            options["detail"] = st.sidebar.radio(
                "Description", DETAIL_LEVELS, index=1, format_func=str.capitalize, horizontal=True
            )
    return options


def collect_uploads() -> list[tuple[str, bytes]]:
    uploads = st.file_uploader(
        "Upload images",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    files = [(upload.name, upload.getvalue()) for upload in uploads or []]
    if EXAMPLES_DIR.is_dir() and st.checkbox("Use the example images", value=not files):
        files += [
            (path.name, path.read_bytes())
            for path in sorted(EXAMPLES_DIR.iterdir())
            if path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    return files


def show_result(result: ReadResult) -> None:
    if result.ocr is not None:
        st.markdown("**Extracted text**")
        if result.ocr.found:
            st.code(result.ocr.text, language=None, wrap_lines=True)
            caption = f"Engine: {result.ocr.engine}"
            if result.ocr.mean_confidence is not None:
                caption += f" · mean confidence {result.ocr.mean_confidence:.0%}"
            st.caption(caption)
        else:
            st.info("No text found in this image.")
    if result.description is not None:
        st.markdown("**Description**")
        with st.container(border=True):
            st.write(result.description.text)
        st.caption(f"{result.description.provider} · {result.description.model}")
    for error in result.errors:
        st.error(error)
    if result.ocr is not None or result.description is not None:
        st.caption(f"Took {result.seconds:.1f} s")


def main() -> None:
    st.set_page_config(page_title="Image Reader", page_icon="🖼️", layout="wide")
    _load_env()
    options = sidebar()

    st.title("Image Description & OCR Reader")
    st.caption("Upload images to extract their text, get a plain-text description, or both.")

    files = collect_uploads()
    if not files:
        st.info("Upload one or more images to start. Supported: " + ", ".join(SUPPORTED_EXTENSIONS))
        return

    results: dict[str, ReadResult] = st.session_state.setdefault("results", {})
    settings_key = repr(sorted(options.items()))
    run = st.button(f"Read {len(files)} image(s)", type="primary")
    reader = get_reader(**options) if run else None

    shown: list[ReadResult] = []
    for name, data in files:
        key = hashlib.sha256(data).hexdigest() + settings_key
        st.divider()
        left, right = st.columns([2, 3], gap="large")
        try:
            image, info = load_image(data, name=name)
        except ValueError as exc:
            right.error(str(exc))
            continue
        with left:
            st.image(preview(image), caption=name, width="stretch")
            size = format_size(info.size_bytes)
            st.caption(f"{info.format} · {info.width} × {info.height} px · {info.mode} · {size}")
        with right:
            if reader is not None:
                spinner = "Reading text and describing" if options["task"] == "both" else "Working"
                with st.spinner(f"{spinner}: {name} ..."):
                    results[key] = reader.read(image, info)
            if key in results:
                shown.append(results[key])
                show_result(results[key])
            else:
                st.caption("Press the button above to read this image.")

    if shown:
        st.divider()
        st.subheader("Download results")
        cols = st.columns(3)
        for col, (suffix, mime) in zip(
            cols,
            [(".txt", "text/plain"), (".md", "text/markdown"), (".json", "application/json")],
            strict=True,
        ):
            col.download_button(
                f"Download {suffix}",
                render(shown, suffix),
                file_name=f"image_reader_results{suffix}",
                mime=mime,
            )


main()
