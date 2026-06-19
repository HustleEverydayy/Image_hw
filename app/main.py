import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from app.pipeline import translate_image
from app.inpainter import warmup_lama


@asynccontextmanager
async def lifespan(app: FastAPI):
    warmup_lama()
    yield


app = FastAPI(title="Image Translation Service", lifespan=lifespan)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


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
