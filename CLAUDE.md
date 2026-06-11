# Image Translation Service (Image_hw)

## 1. Project Overview

Build a **FastAPI** service that translates the text inside an image (magazine cover, paper figure, etc.) into a target language **while keeping the translated text rendered back onto the image at the same position as the original text**.

Reference target effect:
- Input: a French magazine cover (e.g. *PSYCHOLOGIES*, with "SORTIR DE LA DÉPENDANCE AFFECTIVE")
- Output: the same cover but with the French text replaced by Traditional Chinese (e.g. "擺脫情感依賴") rendered in the same location, similar font size feel, and similar color.

The **hard part is NOT translation** — it is:
1. **Removing the original text cleanly** from the image.
2. **Rendering the translated text back** with:
   - Position aligned to the original text block (bbox center)
   - Font size auto-shrunk if Chinese is longer/wider than the box
   - Auto line-wrap if needed
   - Color matched to the original text color
3. **Skipping math formulas** in paper figures (do not translate `E = mc²`).

## 2. Functional Requirements

### API

`POST /translate`

| Field            | Type              | Required | Notes                                                  |
|------------------|-------------------|----------|--------------------------------------------------------|
| `image`          | UploadFile        | ✅       | The input image (jpg/png).                             |
| `target_language`| str (form field)  | ✅       | e.g. `zh-TW`, `zh`, `en`, `ja`.                        |
| `source_language`| str (form field)  | ❌       | Empty / omitted → auto-detect.                         |

Response: `image/png` — the translated image, streamed back directly.

Also provide:
- `GET /health` → `{"status": "ok"}`
- `GET /docs` (FastAPI auto Swagger UI)

### Constraints

- **Response time:** no limit (this is an offline-style demo).
- **Model:** any or none. Prefer local / free (no paid API).
- **Test case:** must be able to demo `French → zh-TW` on a magazine cover.
- **Must also handle** paper / journal figures that contain formulas (skip math).

## 3. Tech Stack

| Concern           | Choice                                 | Reason                                                              |
|-------------------|----------------------------------------|---------------------------------------------------------------------|
| Web framework     | FastAPI + Uvicorn                      | Required by the spec.                                               |
| OCR               | **PaddleOCR** (multilingual)           | Returns text + 4-point bbox in one call; supports French + many.    |
| Translation       | **Qwen2.5-7B-Instruct** via Ollama     | Free, local, good at zh-TW. (Fallback: any HF model / `argostranslate`.) |
| Text removal      | OpenCV `cv2.inpaint` (INPAINT_TELEA)   | Simple, fast, good enough for solid-color regions.                  |
| Rendering         | Pillow (PIL) `ImageDraw` + TTF font    | Full control over font size, wrap, color.                           |
| Chinese font      | **Noto Sans TC** (bundled in `assets/fonts/`) | Wide glyph coverage, free.                                  |

If Ollama is not available at runtime, fall back to a HuggingFace `transformers` pipeline with the same model, or to `argostranslate` (offline). Wrap the translator behind an interface so it can be swapped.

## 4. Project Structure

```
Image_hw/
├── CLAUDE.md                  # this file
├── README.md                  # how to run + demo
├── requirements.txt
├── .gitignore
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI app, /translate endpoint
│   ├── pipeline.py            # orchestrates OCR → merge → translate → inpaint → render
│   ├── ocr.py                 # PaddleOCR wrapper
│   ├── block_merger.py        # merge adjacent OCR boxes into logical lines/titles
│   ├── translator.py          # Qwen via Ollama (with HF fallback)
│   ├── inpainter.py           # cv2.inpaint based text removal
│   ├── renderer.py            # ★ core: adaptive font sizing, wrapping, centering, color
│   ├── formula_filter.py      # detect math-heavy blocks, skip translation
│   └── schemas.py             # pydantic models
├── assets/
│   └── fonts/
│       └── NotoSansTC-Regular.otf
├── samples/
│   ├── psychologies_fr.jpg    # demo magazine cover
│   └── paper_figure.png       # demo paper with a formula
├── tests/
│   ├── test_pipeline.py
│   └── test_renderer.py
└── scripts/
    └── run_demo.py            # CLI: python scripts/run_demo.py samples/psychologies_fr.jpg zh-TW
```

## 5. Pipeline

```
Image
  ↓
[1] OCR  (text + bbox per line)
  ↓
[2] Block Merger  (merge multi-line titles like "SORTIR DE / LA DÉPENDANCE / AFFECTIVE")
  ↓
[3] Formula Filter  (skip blocks where math-symbol ratio > 30%)
  ↓
[4] Translator  (per merged block → target language)
  ↓
[5] Inpainter  (build mask from original bboxes → cv2.inpaint to erase source text)
  ↓
[6] Renderer  (place translated text back at the SAME center, auto-fit font, auto-wrap, match color)
  ↓
Translated Image (PNG)
```

## 6. Component Specs

### 6.1 `ocr.py`

- Use `PaddleOCR(use_angle_cls=True, lang='french')` for the demo. For general use, allow `lang` to be set via env var; default to `'french'` because the demo is French → zh-TW.
- Output schema:
  ```python
  @dataclass
  class OcrBlock:
      text: str
      bbox: list[tuple[int, int]]  # 4 corner points, clockwise from top-left
      confidence: float
  ```
- Helper: `bbox_to_xyxy(bbox) -> (x1, y1, x2, y2)` axis-aligned bounding rect.

### 6.2 `block_merger.py`

**Goal:** OCR usually returns one box per line. A magazine title that wraps across 3 lines should be merged into one logical block before translation, otherwise the LLM translates each fragment in isolation and the Chinese makes no sense.

Merge rule (simple and works well enough):

- Two blocks `A` and `B` are merged if **all** of:
  - Horizontal overlap (after projecting onto x-axis) ≥ 50% of the narrower box.
  - Vertical gap between them ≤ 0.6 × average line height.
  - Font size (≈ box height) ratio between 0.8 and 1.25.
- Merging is transitive — use union-find.
- Merged block:
  - `text` = lines joined with a single space (preserve reading order top-to-bottom).
  - `bbox` = axis-aligned union of the member bboxes.

### 6.3 `formula_filter.py`

```python
MATH_CHARS = set("=+-*/^∫∑∏√≈≠≤≥±×÷∂∇()[]{}<>|αβγδεθλμπσφω")
def is_formula(text: str) -> bool:
    if not text.strip():
        return False
    ratio = sum(1 for c in text if c in MATH_CHARS or c.isdigit()) / len(text)
    return ratio > 0.30
```

Blocks flagged as formula are **not** translated and **not** inpainted — they stay exactly as in the source image.

### 6.4 `translator.py`

Interface:

```python
class Translator(Protocol):
    def translate(self, text: str, target: str, source: str | None = None) -> str: ...
```

Primary impl: `OllamaTranslator` calling `http://localhost:11434/api/generate` with model `qwen2.5:7b-instruct`.

Prompt template (keep it strict so the model doesn't add explanations):

```
You are a professional translator.

Translate the following text into {target_language_human_name}.

Rules:
1. Preserve the original meaning faithfully.
2. Keep it concise — output should be no longer than the source if possible (this text will be placed back into a fixed-size image region).
3. Do NOT add explanations, quotes, or any prefix/suffix.
4. Output ONLY the translated text.

Text:
{text}
```

Map `target_language` codes → human names: `zh-TW` → `Traditional Chinese (Taiwan)`, `zh` → `Simplified Chinese`, `en` → `English`, `ja` → `Japanese`.

Fallback impl: `HFTranslator` using `transformers` with the same Qwen model (or any seq2seq model present locally), same interface.

Cache: in-memory `dict[(text, source, target)] → translation` so repeated demo runs are fast.

### 6.5 `inpainter.py`

```python
def remove_text(image: np.ndarray, bboxes: list[Bbox], dilate_px: int = 4) -> np.ndarray:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for bb in bboxes:
        pts = np.array(bb, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    if dilate_px > 0:
        kernel = np.ones((dilate_px, dilate_px), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)
```

- Dilate the mask a few pixels so stroke edges don't leak through.
- Only inpaint blocks that **will be replaced** (i.e. not formula blocks).

### 6.6 `renderer.py`  ★ CORE — most of the visual quality lives here

This is what the interviewer will judge by eye. Implement carefully.

**Inputs:** the inpainted image, plus a list of `RenderItem`:
```python
@dataclass
class RenderItem:
    text: str                     # translated text
    bbox: list[tuple[int, int]]   # original 4-point bbox
    src_image_region: np.ndarray  # crop of the ORIGINAL image at this bbox (used for color)
```

**Algorithm:**

1. **Compute the target box** (axis-aligned from the 4-point bbox):
   `x1, y1, x2, y2 = aabb(bbox)`
   `box_w = x2 - x1`, `box_h = y2 - y1`
   `cx = (x1 + x2) / 2`, `cy = (y1 + y2) / 2`

2. **Estimate text color** from `src_image_region`:
   - Convert to grayscale, threshold using Otsu to separate text pixels (darker or lighter than mean) from background.
   - Take the median RGB of the text-pixel set. That's `text_color`.
   - If the region is too small / threshold fails, fall back to: pick whichever of black `(0,0,0)` or white `(255,255,255)` has higher contrast against the region's mean color.

3. **Auto-fit font size + wrapping** (binary search is overkill, linear shrink is fine):

   ```python
   font_size = int(box_h * 0.9)              # start from box height
   min_size  = max(10, int(box_h * 0.3))     # don't go absurdly small

   while font_size >= min_size:
       font = ImageFont.truetype(NOTO_TC, font_size)
       lines = wrap_cjk(text, font, box_w)   # see below
       total_h = len(lines) * font_size * 1.15
       max_w   = max(measure_width(line, font) for line in lines)
       if max_w <= box_w and total_h <= box_h:
           break
       font_size -= 2
   ```

   `wrap_cjk` — CJK has no spaces, so split character-by-character:
   ```python
   def wrap_cjk(text, font, max_w):
       lines, cur = [], ""
       for ch in text:
           if measure_width(cur + ch, font) <= max_w:
               cur += ch
           else:
               if cur: lines.append(cur)
               cur = ch
       if cur: lines.append(cur)
       return lines
   ```
   For Latin output (e.g. `zh → en` cases), prefer `textwrap.wrap` on spaces first; fall back to char-wise only if a single word is too long.

4. **Center inside the original bbox** (this is what the user asked for — keep position fixed):
   ```python
   total_h = len(lines) * font_size * 1.15
   draw_y  = cy - total_h / 2
   for line in lines:
       line_w = measure_width(line, font)
       draw_x = cx - line_w / 2          # horizontal center on bbox center
       draw.text((draw_x, draw_y), line, font=font, fill=text_color)
       draw_y += font_size * 1.15
   ```
   Do **not** use the top-left corner of the original bbox as anchor — that drifts visibly when the translated string is shorter or longer than the original. Always anchor on the bbox **center**.

5. **Optional polish** (do these if time permits):
   - Stroke / outline: if `text_color` is light and the underlying region is mixed, add a thin contrasting `stroke_width=1` so it stays legible.
   - Slight shadow for hero titles (detected by `box_h > image_h * 0.05`).

### 6.7 `pipeline.py`

```python
def translate_image(image_bytes: bytes, target: str, source: str | None) -> bytes:
    img = decode(image_bytes)               # np.ndarray BGR
    blocks = ocr.run(img)
    blocks = block_merger.merge(blocks)
    to_translate, to_keep = formula_filter.split(blocks)
    translations = [translator.translate(b.text, target, source) for b in to_translate]
    img_clean = inpainter.remove_text(img, [b.bbox for b in to_translate])
    items = [
        RenderItem(text=tr, bbox=b.bbox, src_image_region=crop(img, b.bbox))
        for b, tr in zip(to_translate, translations)
    ]
    out = renderer.render(img_clean, items)
    return encode_png(out)
```

## 7. API Implementation Sketch

```python
# app/main.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response
from app.pipeline import translate_image

app = FastAPI(title="Image Translation Service")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/translate")
async def translate(
    image: UploadFile = File(...),
    target_language: str = Form(...),
    source_language: str | None = Form(None),
):
    data = await image.read()
    out_png = translate_image(data, target_language, source_language or None)
    return Response(content=out_png, media_type="image/png")
```

## 8. Setup & Run

### `requirements.txt`

```
fastapi
uvicorn[standard]
python-multipart
paddleocr
paddlepaddle
opencv-python-headless
pillow
numpy
requests          # for Ollama
pydantic
```

### Steps in `README.md`

1. Install deps: `pip install -r requirements.txt`
2. Install Ollama and pull the model:
   `ollama pull qwen2.5:7b-instruct`
3. Download `NotoSansTC-Regular.otf` into `assets/fonts/`.
4. Start the service: `uvicorn app.main:app --host 0.0.0.0 --port 8000`
5. Demo:
   ```bash
   curl -X POST http://localhost:8000/translate \
     -F "image=@samples/psychologies_fr.jpg" \
     -F "target_language=zh-TW" \
     --output out.png
   ```
   Or via Swagger UI at `http://localhost:8000/docs`.
6. CLI alternative: `python scripts/run_demo.py samples/psychologies_fr.jpg zh-TW out.png`

## 9. Tests

- `tests/test_renderer.py`
  - Given a fixed bbox and a long Chinese string, font size shrinks and wraps into multiple lines without exceeding `box_w`/`box_h`.
  - Text center matches bbox center within 2 px.
- `tests/test_pipeline.py` (integration)
  - Mock the translator to return a fixed string; verify the full pipeline produces a PNG and that OCR regions in the output no longer match the source text via OCR re-run (sanity check).

## 10. Pitfalls — please actively avoid

1. **Don't anchor at `(x1, y1)`.** Anchor at the **bbox center**. The user explicitly wants the translated text to sit at the same place as the original.
2. **Don't translate line-by-line for multi-line titles.** Merge first, translate the merged block, then render (it can be wrapped again at render time).
3. **Don't paint all text in black.** Sample the original color from the source region. A magazine cover often has white/red/yellow titles — black would look terrible.
4. **Don't translate formulas.** Use `formula_filter.is_formula` before translation; keep those regions untouched (no inpaint, no overwrite).
5. **Don't forget to dilate the inpaint mask** by a few pixels — undilated masks leave ghost strokes around the original text.
6. **Don't hardcode font size.** Start from `box_h * 0.9` and shrink. Chinese glyphs are wider than Latin per character, so the same content usually needs ~70–85% of the source font size.
7. **Don't crash on empty OCR.** If OCR finds nothing, return the original image unchanged with a 200 response.
8. **`use_angle_cls=True`** on PaddleOCR — magazine cover text is sometimes slightly tilted; without this you'll miss boxes.

## 11. Demo Plan for the Interview

1. Show `samples/psychologies_fr.jpg` → run `/translate` with `target_language=zh-TW` → present `out.png`. Point out: `SORTIR DE LA DÉPENDANCE AFFECTIVE` is now `擺脫情感依賴` at the same location, in the same red color, and auto-shrunk to fit.
2. Show `samples/paper_figure.png` → run with `target_language=zh-TW` → point out that `E = mc²` (or whatever formula) is **untouched**, while captions like `Theorem 1` are translated.
3. Open `/docs` to show the API contract matches the spec exactly (`image`, `target_language` required; `source_language` optional).
4. Walk through `renderer.py` — emphasize it's where the visual quality comes from, not the translation model.