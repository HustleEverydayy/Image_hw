# Image Translation Service

Translates text inside images (magazine covers, paper figures, etc.) into a target language, rendering the translated text back onto the image at the original position.

## Tech Stack

| Concern | Choice |
|---|---|
| Web framework | FastAPI + Uvicorn |
| OCR | PaddleOCR 3.x (GPU) |
| Translation | Qwen2.5-7B-Instruct via Ollama (HF transformers fallback) |
| Text removal | OpenCV `cv2.inpaint` (INPAINT_TELEA) |
| Rendering | Pillow (PIL) with NotoSansTC font |

## Setup

### 1. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install PaddlePaddle GPU (CUDA 12.6)

```bash
pip install paddlepaddle-gpu==3.1.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install setuptools
```

### 3. Install PyTorch GPU (CUDA 12.4)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Get the font

```bash
wget "https://github.com/google/fonts/raw/refs/heads/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf" \
     -O assets/fonts/NotoSansTC-Regular.otf
```

### 6. Translation backend

**Option A — Ollama (recommended, local, fast):**

```bash
# Install Ollama: https://ollama.com
ollama pull qwen2.5:7b-instruct
# Start Ollama (runs at http://localhost:11434 by default)
ollama serve
```

**Option B — HuggingFace Transformers fallback:**

If Ollama is not available, the service automatically falls back to HF Transformers with the same Qwen2.5-7B model. It will be downloaded on first use (~4 GB). Install extras:

```bash
pip install transformers accelerate
```

**Option C — ArgosTranslate (offline, no GPU needed for translation):**

If neither Ollama nor Transformers is available, the service uses ArgosTranslate:

```bash
pip install argostranslate
```

### 7. Start the service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

With auto-reload during development:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Usage

### Web UI

Open http://localhost:8000/ in your browser — upload an image, select target language, click Translate.

### API

```bash
curl -X POST http://localhost:8000/translate \
  -F "image=@samples/psychologies_fr.jpg" \
  -F "target_language=zh-TW" \
  --output out.png
```

Optional source language (blank = auto-detect):

```bash
curl -X POST http://localhost:8000/translate \
  -F "image=@samples/psychologies_fr.jpg" \
  -F "target_language=zh-TW" \
  -F "source_language=fr" \
  --output out.png
```

### CLI Demo Script

```bash
python scripts/run_demo.py samples/psychologies_fr.jpg zh-TW samples/out_demo.png
```

### Swagger UI

http://localhost:8000/docs

## GPU Check

```bash
python scripts/check_gpu.py
```

## Tests

```bash
pytest tests/ -v
```

## API Reference

### `POST /translate`

| Field | Type | Required | Notes |
|---|---|---|---|
| `image` | UploadFile | ✅ | JPG or PNG |
| `target_language` | str | ✅ | `zh-TW`, `zh`, `en`, `ja`, etc. |
| `source_language` | str | ❌ | Empty = auto-detect |

**Response:** `image/png` — translated image

### `GET /health`

Returns `{"status": "ok"}`

### `GET /docs`

Swagger UI

## Pipeline

```
Image
  ↓
[1] PaddleOCR  (text + bbox per line, GPU)
  ↓
[2] Block Merger  (merge multi-line titles into one logical block)
  ↓
[3] Formula Filter  (skip math-heavy blocks, e.g. E = mc²)
  ↓
[4] Translator  (Ollama Qwen2.5-7B → target language)
  ↓
[5] Inpainter  (cv2.inpaint to erase source text, with mask dilation)
  ↓
[6] Renderer  (place translated text at bbox center, auto-fit font, match color)
  ↓
Translated PNG
```

## Demo 1: Magazine Cover (French → zh-TW)

```bash
python scripts/run_demo.py samples/psychologies_fr.jpg zh-TW samples/out_demo.png
```

Input: `samples/psychologies_fr.jpg` — French *PSYCHOLOGIES* magazine cover with titles like `SORTIR DE LA DÉPENDANCE AFFECTIVE`.

Output: `samples/out_demo.png` — same cover with French text replaced by Traditional Chinese (e.g. `脫離情感依賴`) rendered at the original position, matching the original text color and auto-shrunk to fit the bounding box.

Key behaviors demonstrated:
- Multi-line title blocks (`SORTIR DE / LA DÉPENDANCE / AFFECTIVE`) merged before translation so the LLM sees the full phrase, not 3 isolated fragments.
- Block merger post-filter rejects over-merges (e.g. 8 unrelated left-column blocks) by member count (>5) and font-size CV (>0.25).
- Color sampling from the original region reproduces white/red titles correctly.

## Demo 2: Paper Figure with Formulas

```bash
python scripts/run_demo.py samples/paper_figure.png zh-TW samples/out_paper.png
```

Input: `samples/paper_figure.png` — synthetic paper figure containing English prose and embedded math formulas in blue (`∑_{i=1}^{n}i = n(n+1)/2` and `E = mc^2 + ∑ F_i * dt`).

Output: `samples/out_paper.png` — prose translated to Traditional Chinese; formula lines left completely untouched (no inpainting, no overwrite).

Key behaviors demonstrated:
- `formula_filter.is_formula()` flags any block where (math-symbol + digit) ratio > 25%.
- Formula blocks are excluded from both the inpainter and the renderer — pixels are never modified.
- Prose blocks ("Theorem 1: For any positive integer n,", captions, etc.) are translated normally.

## Environment Variables

| Variable | Default | Notes |
|---|---|---|
| `OCR_LANG` | `french` | PaddleOCR language model |
