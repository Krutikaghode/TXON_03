# TXON_03 – Image Description & OCR Reader

A small Python app that takes image uploads and either **extracts the visible text** (OCR) or **describes what the image shows** in plain text, or both. It has a **Streamlit** web interface for uploading and previewing images, and an `imgread` command line tool for the same work from the terminal. Images are loaded and prepared with **Pillow**.

![The web app reading the example images](docs/screenshot.png)

Text extraction can use three engines:

| Engine | Flag | Runs where | Needs |
|---|---|---|---|
| EasyOCR (default) | `--engine easyocr` | your computer, free | `pip install -e ".[local]"` |
| Tesseract | `--engine tesseract` | your computer, free | `brew install tesseract` |
| Vision model | `--engine vision` | the selected provider below | that provider's key (none for local) |

Descriptions come from a vision model, through one of three providers:

| Provider | Flag | Key | Default model |
|---|---|---|---|
| Hugging Face Inference Providers (free monthly credit, default) | `--provider huggingface` | `HF_TOKEN` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| OpenAI | `--provider openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Local model on your machine (no token, no cost) | `--provider local` | none | `HuggingFaceTB/SmolVLM-500M-Instruct` |

## Example

```text
$ imgread examples/images/wet_floor_sign.png
wet_floor_sign.png
==================
wet_floor_sign.png: PNG, 900 x 500 px (0.45 MP), RGB, 18.7 KB

TEXT
----
CAUTION
Wet floor
Please use the side entrance
(engine: easyocr, mean confidence 72%)
```

With a description as well:

```text
$ imgread examples/images/mountain_scene.jpg -t describe -d short
mountain_scene.jpg
==================
mountain_scene.jpg: JPEG, 960 x 640 px (0.61 MP), RGB, 26.2 KB

DESCRIPTION
-----------
A simple drawing of a red house with a brown roof in a green meadow, with two snow-capped
mountains, two round trees and a yellow sun in a blue sky behind it.
(provider: huggingface, model: Qwen/Qwen2.5-VL-7B-Instruct)
```

_Illustrative output: the exact wording varies between models and runs._

## Setup

Requires Python 3.10 or newer. CI tests 3.10 to 3.13. If `pip` later can't find a `torch` build for your Python version (needed for EasyOCR and the local model), create the virtual environment with Python 3.12 instead, for example `python3.12 -m venv .venv`.

```bash
git clone https://github.com/Krutikaghode/TXON_03.git
cd TXON_03
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,local]"    # the app, EasyOCR, the local model and the test tools
# or only the app (Tesseract OCR and the hosted providers): pip install -e .
cp .env.example .env
```

The virtual environment is only active in the terminal where you activated it. In every new terminal, `cd` into the project folder and run `source .venv/bin/activate` again before using `imgread` or `imgread-app`.

Check that the install works. This needs no key and downloads nothing:

```bash
imgread examples/images --info
```

It prints the format, size and resolution of the three example images. Then try OCR, which is free and needs no key (the first run downloads about 100 MB of EasyOCR models):

```bash
imgread examples/images/receipt.png
```

### API keys

You only need a key for the provider you use. Text extraction with EasyOCR or Tesseract, and the local model, need no key and no `.env` at all.

Put the key for your provider in `.env`:

- **Hugging Face:** go to <https://huggingface.co/settings/tokens>, click **Create new token**, choose **Fine-grained**, tick **Make calls to Inference Providers**, and set the token as `HF_TOKEN`. A plain **Read** token is not enough and fails with `403 Forbidden`.
- **OpenAI:** create a key at <https://platform.openai.com/api-keys> and set `OPENAI_API_KEY`.

`.env` is in `.gitignore`, so your keys stay on your machine. After changing `.env`, restart the web app.

### Tesseract (optional)

Tesseract is a fast classic OCR engine, good for clean scans and screenshots. `pip` cannot install it, so install the program once:

```bash
brew install tesseract           # macOS
brew install tesseract-lang      # macOS, optional: languages other than English
sudo apt install tesseract-ocr   # Ubuntu / Debian
```

### Local mode (no token)

If you don't want to use a token, or your free Hugging Face credit is used up, run a small vision model on your own computer:

```bash
pip install -e ".[local]"        # adds EasyOCR, transformers and torch
imgread examples/images/mountain_scene.jpg -t describe -p local
```

- The first run downloads `HuggingFaceTB/SmolVLM-500M-Instruct` (about 1 GB) into the Hugging Face cache. After that it works offline.
- If the download stops (slow or dropped connection), run the same command again: finished files are kept and it continues where it stopped. Setting `HF_TOKEN` in `.env` gives faster downloads; any token works, a Read token is enough.
- On Apple Silicon Macs it uses the GPU (`mps`) automatically. Otherwise it uses the CPU, or CUDA if you have it.
- For a smaller, faster model use `-m HuggingFaceTB/SmolVLM-256M-Instruct` (about 500 MB). For better descriptions try `-m HuggingFaceTB/SmolVLM-Instruct` (2B, slower). You can also set `LOCAL_MODEL` in `.env`.
- Small local models describe the main subjects well but miss details and read text poorly. For text, use EasyOCR or Tesseract; for rich descriptions, a hosted provider.

## Usage

### Web app

```bash
imgread-app
```

This opens <http://localhost:8501> in your browser. (Without the installed command: `streamlit run src/image_reader/app.py`.)

1. Pick what to do in the sidebar: **Extract text**, **Describe image**, or both.
2. Choose the OCR engine and the languages in the image, and the provider for descriptions. The sidebar shows whether the needed key was found.
3. Upload one or more images, or tick **Use the example images**. Each image is shown with its format, size and resolution.
4. Press **Read**. The extracted text appears in a box with a copy button, with the engine's confidence; the description appears below it.
5. Download all results as `.txt`, `.md` or `.json`.

Use another port with `imgread-app --server.port 8502`. Engines and local models are loaded once and reused while the app runs.

### Command line

```bash
# Extract text (default task, EasyOCR)
imgread photo.jpg

# Several images or whole folders
imgread scans/ receipt.png

# Use Tesseract, or a vision model, for the text
imgread receipt.png -e tesseract
imgread handwritten_note.jpg -e vision -p openai

# Text in other languages (repeat -l); improve faint or photographed text
imgread menu.jpg -l en -l de --enhance

# Describe the image (Hugging Face by default), short or detailed
imgread holiday.jpg -t describe
imgread holiday.jpg -t describe -d short -p openai
imgread holiday.jpg -t describe -p local

# Both at once, saved to a file (.txt, .md or .json)
imgread examples/images -t both -o output/results.json

# Only show image details: no OCR, no model, no key
imgread examples/images --info

# Pick another Hugging Face model or routing (or set HF_MODEL in .env)
imgread photo.jpg -t describe -m Qwen/Qwen2.5-VL-32B-Instruct
```

If you installed the dependencies with `pip install -r requirements.txt` instead of `pip install -e .`, the `imgread` command is not available. Run it as a module from the project folder instead: `PYTHONPATH=src python -m image_reader photo.jpg`.

### Options

| Option | Description |
|---|---|
| `IMAGES` | One or more image files or folders (searched recursively). PNG, JPG, WEBP, BMP, GIF and TIFF |
| `-t, --task` | `ocr` (default), `describe` or `both` |
| `-e, --engine` | OCR engine: `easyocr` (default), `tesseract` or `vision` |
| `-l, --lang CODE` | Language of the text, such as `en`, `de`, `fr`, `hi`. Repeat for several (default `en`) |
| `--enhance` | Grayscale, auto-contrast and sharpen the image before OCR |
| `-p, --provider` | `huggingface` (default), `openai` or `local`. Used for descriptions and `--engine vision` |
| `-m, --model` | Override the model (also `HF_MODEL` / `OPENAI_MODEL` / `LOCAL_MODEL` in `.env`) |
| `-d, --detail` | Description length: `short` or `detailed` (default) |
| `-i, --info` | Only show image details, no OCR and no model |
| `-o, --output PATH` | Save the results to `.txt`, `.md` or `.json` |
| `-v, --verbose` | Show debug logging |

## How it works

1. **Load** (`images.py`): Pillow opens the image from a path or an upload, rotates it according to its EXIF orientation (phone photos are often stored sideways), and converts it to RGB, putting transparent areas on white. Its format, size and resolution are kept for display.
2. **Prepare** (`images.py`): for OCR, small images are upscaled to at least 1000 px on the long side, because both engines miss text that is only a few pixels high. `--enhance` adds grayscale, auto-contrast and sharpening. For the vision APIs, images are scaled down to at most 2048 px and sent as a base64 data URL (PNG for small images so text stays sharp, JPEG for large photos).
3. **Extract text** (`ocr/`):
   - **EasyOCR** finds text boxes with a neural network. Its word boxes are grouped back into lines in reading order, using their vertical position.
   - **Tesseract** (through `pytesseract`) returns words with block, paragraph and line numbers, which are joined into lines.
   - Both report a confidence per line; the app shows the mean.
   - The **vision** engine asks the model to transcribe the text exactly and to reply with a fixed marker when there is none. It handles handwriting and busy photos better, but gives no confidence and can occasionally "correct" words.
4. **Describe** (`prompts.py`, `providers/`): the image is sent with a prompt asking for a plain-text description for someone who cannot see it, without guessing at things that aren't visible. `short` asks for one or two sentences. Markdown fences and reasoning blocks that some models add are removed.
5. **Combine** (`reader.py`): each step runs on its own, so a missing key for descriptions still gives you the extracted text, with the error shown next to it.
6. **Providers** (`providers/`): all providers share one small interface (`ask(image, prompt) -> str`), so adding another backend means adding one class.

## Project structure

```text
.
├── src/image_reader/
│   ├── app.py               # Streamlit web app
│   ├── launcher.py          # imgread-app command
│   ├── cli.py               # imgread command
│   ├── images.py            # Pillow: loading, EXIF rotation, resizing, OCR preparation
│   ├── reader.py            # runs OCR and description for one image
│   ├── prompts.py           # vision model prompts and reply cleanup
│   ├── output.py            # terminal formatting and .txt/.md/.json output
│   ├── models.py            # ImageInfo, OCRResult, Description and ReadResult
│   ├── ocr/                 # EasyOCR, Tesseract and vision-model OCR
│   └── providers/           # Hugging Face, OpenAI and local model
├── tests/                   # unit tests, APIs and models mocked
├── examples/images/         # a receipt, a sign and a drawn landscape
├── scripts/make_examples.py # recreates the example images
├── docs/screenshot.png
├── .github/workflows/ci.yml
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Development

```bash
pip install -e ".[dev]"
pytest --cov=image_reader        # tests never call a real API or download a model
ruff check . && ruff format --check .
```

Tests that run Tesseract for real are skipped when it is not installed. CI installs Tesseract and runs lint and tests on Python 3.10 to 3.13 for every push to `main` and every pull request. The web app is tested with Streamlit's `AppTest`.

## Hugging Face models and providers

Hugging Face does not run most models itself. Requests go through its router to an inference provider (Nebius, Hyperbolic, Together, Fireworks and others), and a model only works if one of the providers you have enabled serves it. For this app the model must also accept images.

- Find vision models that have a provider at <https://huggingface.co/models?pipeline_tag=image-text-to-text&inference_provider=all>.
- Choose which providers you allow, and their order, at <https://huggingface.co/settings/inference-providers>.
- Add a suffix to the model name to control routing: `:fastest` (default), `:cheapest`, or a provider name such as `:nebius`.
- Some models (for example Llama and Gemma) are gated: accept the license on the model page before using them.

## Troubleshooting

The app prints a hint under the error for the common problems.

| Error | Cause | Fix |
|---|---|---|
| `imgread: command not found` | The virtual environment is not active in this terminal, or the package was not installed | `cd` into the project, run `source .venv/bin/activate`, and if needed `pip install -e .` |
| `python: command not found` (macOS) | macOS only ships `python3` | Use `python3 -m venv .venv`; inside the activated venv `python` works |
| `No matching distribution found for torch` | No torch build for your Python version yet | Create the venv with Python 3.12: `python3.12 -m venv .venv` |
| `EasyOCR is not installed` | The `local` extra was not installed | `pip install -e ".[local]"`, or use `-e tesseract` |
| `Tesseract is not installed or not on your PATH` | The tesseract program is missing | `brew install tesseract`, or use EasyOCR |
| `Tesseract has no language data for ...` | That language pack is missing | `brew install tesseract-lang` |
| `No API key for huggingface` | `HF_TOKEN` not set | Add it to `.env`, or use `-p local` (no token) |
| `403 Forbidden ... does not have sufficient permissions to call Inference Providers` | Token is a "Read" token | Create a fine-grained token with **Make calls to Inference Providers** |
| `401 Unauthorized` | Token is wrong or revoked | Create a new token |
| `model_not_supported ...` | None of your enabled providers serve that vision model | Pick another model with `-m` / `HF_MODEL`, or enable more providers |
| `402 Payment Required` | Free monthly credit used up | Wait for the reset, or use `-p local` or `-p openai` |
| `Local mode needs extra packages` | transformers/torch not installed | `pip install -e ".[local]"` |
| `Could not download local model ...` | Download timed out or the connection dropped | Run the command again to resume, use `-m HuggingFaceTB/SmolVLM-256M-Instruct`, or set `HF_TOKEN` |
| `... is not an image Pillow can read` | Unsupported or damaged file (HEIC photos from iPhones, for example) | Export the photo as JPEG or PNG first |
| Text is garbled or missing | Small, faint or photographed text | Try `--enhance`, the other engine, or `-e vision` |
| A new `.env` key is ignored by the web app | The app reads `.env` when it starts | Stop the app with Ctrl+C and run `imgread-app` again |
