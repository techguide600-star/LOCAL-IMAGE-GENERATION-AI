"""Offline AI local server (ChatRTX / Spark style) with bundled llama.cpp GPU engine."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import socket
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import (
    AppBuilderManager,
    ImageGenManager,
    LlamaServerManager,
    MusicGenManager,
    TrainManager,
    VoiceChatManager,
    find_llama_server,
    find_sd_cli,
    find_static_dir,
    find_train_runtime,
    get_user_data_dir,
)
from rag import SUPPORTED_EXTENSIONS, LocalKnowledgeBase

STATIC_DIR = find_static_dir()
USER_DATA_DIR = get_user_data_dir()
DATA_DIR = USER_DATA_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "knowledge.db"

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = f"http://{OLLAMA_URL}"
EMBED_MODEL = os.environ.get("OFFLINE_AI_EMBED_MODEL", "nomic-embed-text")

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
kb = LocalKnowledgeBase(db_path=DB_PATH, ollama_url=OLLAMA_URL, embed_model=EMBED_MODEL)
llama_mgr = LlamaServerManager(port=11435)
image_mgr = ImageGenManager()
music_mgr = MusicGenManager()
voice_mgr = VoiceChatManager()
app_builder_mgr = AppBuilderManager()
train_mgr = TrainManager()
atexit.register(llama_mgr.stop)
atexit.register(image_mgr.stop)
atexit.register(music_mgr.stop)
atexit.register(voice_mgr.stop)
atexit.register(app_builder_mgr.cancel)
atexit.register(train_mgr.cancel)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    llama_mgr.stop()
    image_mgr.stop()
    music_mgr.stop()
    voice_mgr.stop()
    app_builder_mgr.cancel()
    train_mgr.cancel()


app = FastAPI(title="SparkLocal Offline AI", version="1.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    mode: str = Field(default="auto", pattern="^(auto|rag|chat)$")
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    num_ctx: int = Field(default=6144, ge=1024, le=32768)
    system_prompt: str = ""
    top_k: int = Field(default=5, ge=1, le=12)
    max_tokens: int | None = None
    coding_mode: bool = False


class FolderIndexRequest(BaseModel):
    path: str


class ModelImportRequest(BaseModel):
    path: str


class ImageGenerateRequest(BaseModel):
    model: str = ""
    prompt: str
    negative_prompt: str = (
        "blurry, low quality, distorted, watermark, deformed, extra limbs, bad anatomy, bad hands, "
        "missing fingers, extra fingers, asymmetrical eyes, cross-eyed, waxy skin, plastic skin, "
        "airbrushed, blotchy skin, mannequin pose, stiff posture, painting, oil painting, digital painting, "
        "painterly, illustration, cartoon, cgi, 3d render, oversaturated, hdr"
    )
    width: int = Field(default=1920, ge=256, le=2048)
    height: int = Field(default=1080, ge=256, le=2048)
    steps: int = Field(default=6, ge=1, le=50)
    cfg_scale: float = Field(default=1.5, ge=1.0, le=15.0)
    sampling_method: str = "dpm++2m"
    scheduler: str = "sgm_uniform"
    seed: int = -1
    auto_refine: bool = False
    face_detailer: bool = False


class ImageRefineRequest(BaseModel):
    filename: str
    prompt: str = ""
    strength: float = Field(default=0.30, ge=0.15, le=0.55)
    steps: int = Field(default=10, ge=6, le=20)
    guidance: float = Field(default=2.6, ge=1.5, le=5.0)
    seed: int = -1


class ImageFaceDetailRequest(BaseModel):
    filename: str
    prompt: str = ""
    strength: float = Field(default=0.38, ge=0.15, le=0.60)
    seed: int = -1


class ImageEnhancePromptRequest(BaseModel):
    prompt: str
    style: str = "dslr"
    mode: str = "generate"
    model: str = ""


class MusicGenerateRequest(BaseModel):
    prompt: str
    lyrics: str = ""
    duration: int = Field(default=60, ge=15, le=240)
    steps: int = Field(default=28, ge=15, le=60)
    guidance_scale: float = Field(default=15.0, ge=3.0, le=25.0)
    seed: int = -1


class VoiceSpeakRequest(BaseModel):
    text: str
    voice_id: str = "kokoro:af_heart"
    emotion: str = "natural"
    exaggeration: float = Field(default=0.55, ge=0.15, le=2.0)
    engagement: float = Field(default=0.52, ge=0.15, le=1.0)
    variation: float = Field(default=0.78, ge=0.35, le=1.25)
    speed: float = Field(default=1.0, ge=0.7, le=1.4)
    pitch: float = Field(default=0.0, ge=-5.0, le=5.0)
    pause_ms: int = Field(default=160, ge=0, le=500)
    engine: str = "auto"
    language: str = "auto"


class AppBuildRequest(BaseModel):
    prompt: str
    model: str = ""
    app_name: str = "My Spark App"
    package_id: str = ""
    version_name: str = "1.0.0"
    mode: str = Field(default="webapp", pattern=r"^(webapp|native)$")
    accent_hex: str = "#7c3aed"
    allow_internet: bool = False
    existing_code: str = ""
    num_ctx: int = Field(default=8192, ge=4096, le=8192)


class AppRecompileRequest(BaseModel):
    app_name: str = "My Spark App"
    package_id: str = ""
    version_name: str = "1.0.0"
    mode: str = Field(default="webapp", pattern=r"^(webapp|native)$")
    accent_hex: str = "#7c3aed"
    allow_internet: bool = False
    code: str


class AppAdbInstallRequest(BaseModel):
    filename: str


class TrainRuleRequest(BaseModel):
    title: str
    instruction: str
    enabled: bool = True


class TrainExampleRequest(BaseModel):
    prompt: str
    response: str
    category: str = "General"
    enabled: bool = True


class TrainDpoRequest(BaseModel):
    prompt: str
    chosen: str
    rejected: str
    enabled: bool = True


class TrainSettingsRequest(BaseModel):
    apply_trained_style: bool | None = None
    active_lora: str | None = None
    lora_scale: float | None = None


class TrainSyntheticRequest(BaseModel):
    topic: str
    style_goal: str = ""
    count: int = Field(default=6, ge=1, le=20)
    model: str = ""


class TrainDownloadBaseRequest(BaseModel):
    base_id: str = "qwen2.5-1.5b"


class TrainStartLoraRequest(BaseModel):
    run_name: str = "my_custom_style"
    base_id: str = "qwen2.5-1.5b"
    algorithm: str = Field(default="sft", pattern=r"^(sft|dpo)$")
    epochs: int = Field(default=3, ge=1, le=12)
    learning_rate: float = Field(default=2e-4, ge=1e-5, le=2e-3)
    lora_r: int = Field(default=8, ge=4, le=32)
    lora_alpha: int = Field(default=16, ge=4, le=64)
    max_seq_len: int = Field(default=768, ge=256, le=2048)
    dpo_beta: float = Field(default=0.1, ge=0.05, le=0.5)


class TrainEvalCompareRequest(BaseModel):
    prompt: str
    model: str = ""
    num_ctx: int = 4096


def _get_gpu_info() -> str | None:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            creationflags=flags,
        ).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/status")
async def status() -> dict[str, Any]:
    gguf_models = llama_mgr.list_gguf_models()
    llama_exe = find_llama_server()

    ollama_ok = False
    ollama_models: list[dict[str, Any]] = []
    ollama_port_open = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.1)
            ollama_port_open = sock.connect_ex(("127.0.0.1", 11434)) == 0
    except Exception:
        ollama_port_open = False

    if ollama_port_open:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                tags_resp = await client.get(f"{OLLAMA_URL}/api/tags")
                if tags_resp.status_code == 200:
                    ollama_ok = True
                    for m in tags_resp.json().get("models", []):
                        name = m.get("name", "")
                        if "embed" in name.lower():
                            continue
                        ollama_models.append(
                            {
                                "id": f"ollama::{name}",
                                "name": f"{name} (Ollama)",
                                "size_gb": round(m.get("size", 0) / (1024**3), 2),
                                "backend": "ollama",
                            }
                        )
        except Exception:
            pass

    all_models = gguf_models + ollama_models
    return {
        "offline": True,
        "engine_ready": llama_exe is not None or ollama_ok,
        "bundled_engine": llama_exe is not None,
        "engine_running": llama_mgr.is_running(),
        "active_model": str(llama_mgr.active_model_path) if llama_mgr.active_model_path else None,
        "ollama_connected": ollama_ok,
        "models": all_models,
        "models_dir": str(USER_DATA_DIR / "models"),
        "image_engine_ready": find_sd_cli() is not None,
        "image_models": image_mgr.list_models(),
        "edit_models": image_mgr.list_edit_models(),
        "kontext_ready": image_mgr.find_kontext_bundle() is not None,
        "krea_refiner_ready": image_mgr.find_krea_model() is not None and image_mgr.find_flux_encoders() is not None,
        "face_detailer_ready": image_mgr.find_face_detector() is not None,
        "music_ready": music_mgr.is_ready(),
        "voice_ready": voice_mgr.is_ready(),
        "voice_status": voice_mgr.status_summary(),
        "app_builder": app_builder_mgr.get_toolchain_status(),
        "train_ready": find_train_runtime() is not None,
        "train_settings": train_mgr.load_state()["settings"],
        "image_models_dir": str(USER_DATA_DIR / "models" / "image"),
        "gpu": _get_gpu_info(),
        "documents_count": len(kb.list_documents()),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.get("/api/image/gallery")
async def image_gallery() -> dict[str, Any]:
    return {"images": image_mgr.list_gallery()}


@app.get("/api/image/file/{filename}")
async def get_image_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = USER_DATA_DIR / "data" / "images" / safe
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/png")


@app.delete("/api/image/file/{filename}")
async def delete_image_file(filename: str) -> dict[str, Any]:
    if not image_mgr.delete_image(filename):
        raise HTTPException(status_code=404, detail="Image not found.")
    return {"images": image_mgr.list_gallery()}


@app.post("/api/image/import")
async def import_image_model(req: ModelImportRequest) -> dict[str, Any]:
    raw_path = req.path.strip().strip('"').strip("'")
    if not raw_path:
        raise HTTPException(status_code=400, detail="Please enter an image model file path.")
    try:
        imported = image_mgr.import_model(Path(raw_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"imported": imported, "image_models": image_mgr.list_models()}


_ENHANCE_STYLE_GUIDES: dict[str, tuple[str, str]] = {
    "dslr": (
        "candid RAW DSLR photograph, natural daylight or practical lighting, authentic organic micro-texture and surface imperfections, 35mm or 50mm prime lens, subtle optical grain, realistic dynamic range",
        "blurry, low quality, distorted, watermark, deformed, extra limbs, bad anatomy, bad hands, missing fingers, extra fingers, asymmetrical eyes, cross-eyed, waxy skin, plastic skin, airbrushed, blotchy skin, mannequin pose, stiff posture, painting, oil painting, digital painting, painterly, illustration, cartoon, cgi, 3d render, oversaturated, hdr",
    ),
    "portrait": (
        "intimate editorial portrait photograph, authentic natural skin texture and pores, clear catchlights in both eyes, relaxed natural shoulders and candid pose, 85mm f/1.8 lens, soft natural bokeh, golden hour or window light",
        "blurry, low quality, distorted, watermark, deformed, extra limbs, bad anatomy, bad hands, missing fingers, extra fingers, deformed eyes, asymmetrical eyes, cross-eyed, airbrushed skin, smooth plastic skin, waxy skin, blotchy skin, mannequin pose, stiff posture, uncanny valley, painting, oil painting, illustration, cartoon, cgi, 3d render",
    ),
    "automotive": (
        "commercial automotive or product studio photograph, crisp clearcoat reflections, wet asphalt or dark minimalist bay, 50mm lens, sharp metallic textures, dramatic rim lighting, high micro-contrast",
        "blurry, low quality, distorted, watermark, deformed, warped wheels, melting bodywork, painting, oil painting, illustration, cartoon, cgi, 3d render, plastic, noisy",
    ),
    "cinematic": (
        "cinematic 35mm film still, motivated volumetric lighting, rich shadow detail, subtle halation and natural film grain, authentic natural textures, anamorphic depth of field, moody natural color grade",
        "blurry, low quality, distorted, watermark, deformed, extra limbs, bad anatomy, bad hands, asymmetrical eyes, waxy skin, plastic skin, stiff posture, cartoon, anime, painting, oil painting, painterly, flat lighting, cgi, 3d render, oversaturated",
    ),
    "landscape": (
        "fine-art natural landscape photograph, full-frame camera 24mm f/8 lens, deep sharpness across foreground to horizon, natural atmospheric mist, crisp foliage and rock micro-textures, authentic natural daylight dynamic range",
        "blurry, low quality, distorted, watermark, deformed, painting, oil painting, digital painting, painterly, brush strokes, smeared grass, over-processed HDR, oversaturated, cartoon, illustration, cgi, 3d render, plastic",
    ),
    "architecture": (
        "architectural magazine photograph, tilt-shift 24mm lens with straight vertical lines, balanced interior/exterior natural daylight, realistic concrete/wood/glass textures, clean reflections, subtle ambient occlusion",
        "blurry, low quality, distorted, watermark, warped lines, crooked walls, painting, illustration, cartoon, cgi, 3d render, plastic, noisy",
    ),
}


_prewarm_enhancer_task: asyncio.Task[None] | None = None


def _resolve_enhancer_model(requested: str) -> str:
    """Resolve the requested chat LLM or pick the strongest local GGUF model."""
    selected = requested.strip()
    if selected:
        return selected
    gguf_list = llama_mgr.list_gguf_models()
    if gguf_list:
        gguf_sorted = sorted(gguf_list, key=lambda m: float(m.get("size_gb", 0)), reverse=True)
        return gguf_sorted[0]["id"]
    return ""


def _build_enhance_messages(raw_prompt: str, style_desc: str, is_edit: bool) -> list[dict[str, str]]:
    """Build a concise, high-signal prompt so LLM prompt-eval and generation stay fast without hallucinating people onto landscapes."""
    has_person = bool(
        re.search(
            r"\b(girl|boy|woman|man|lady|gentleman|person|people|portrait|selfie|face|bride|groom|model|actor|actress|kid|child|baby|couple|friends|ladki|ladka|aurat|aadmi|baccha|dulhan|human|she|he|her|his)\b",
            raw_prompt.lower(),
        )
    )
    subject_rule = (
        "Include concrete subject details, natural relaxed posture and facing direction, authentic skin texture with fine pores, clothing fabric, natural lighting, lens feel, and composition. "
        if has_person
        else "Include concrete environment, rocks/foliage/water/material micro-textures, realistic natural lighting and dynamic range, camera focal length, and depth of field. Do NOT invent or add any human subject if none is mentioned. "
    )
    task_rule = (
        "Rewrite this edit instruction into ONE crisp English prompt preserving the original subject, face, and structure with realistic lighting integration. "
        if is_edit
        else "Rewrite this English, Hindi, or Hinglish idea into ONE vivid realistic English photograph prompt (45-65 words, complete sentence). "
    )
    sys_msg = (
        "Expert photography prompt writer for RealVisXL SDXL and FLUX. "
        + task_rule
        + f"Target style: {style_desc}. "
        + subject_rule
        + "Never use buzzwords like '8k', 'hyperrealistic', 'masterpiece', or 'best quality'. "
        + "Output ONLY the single-paragraph prompt with no quotes or labels."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": raw_prompt},
    ]


def _clean_enhanced_prompt(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'").replace("\n", " ")
    return " ".join(cleaned.split())


@app.post("/api/image/prewarm-enhancer")
async def prewarm_image_enhancer(req: dict[str, Any] | None = None) -> dict[str, Any]:
    """Silently pre-load the prompt-enhancer LLM when GPU is idle (while user types)."""
    global _prewarm_enhancer_task
    if image_mgr._lock.locked() or music_mgr._lock.locked() or voice_mgr._lock.locked():
        return {"status": "busy"}

    requested = str((req or {}).get("model") or "")
    selected = _resolve_enhancer_model(requested)
    if not selected:
        return {"status": "no_model"}
    if selected.startswith("ollama::"):
        return {"status": "ollama"}

    model_path = Path(selected.removeprefix("gguf::")).resolve()
    if (
        llama_mgr.is_running()
        and llama_mgr.active_model_path == model_path
        and llama_mgr.active_ctx >= 3072
        and await llama_mgr._is_healthy()
    ):
        return {"status": "warm", "model": model_path.stem}

    if _prewarm_enhancer_task is not None and not _prewarm_enhancer_task.done():
        return {"status": "warming", "model": model_path.stem}

    async def _do_prewarm() -> None:
        try:
            if image_mgr._lock.locked() or music_mgr._lock.locked() or voice_mgr._lock.locked():
                return
            await voice_mgr.unload_tts()
            await llama_mgr.ensure_model(model_path, num_ctx=3072)
        except Exception:
            pass

    _prewarm_enhancer_task = asyncio.create_task(_do_prewarm())
    return {"status": "warming", "model": model_path.stem}


@app.post("/api/image/enhance-prompt-stream")
async def enhance_image_prompt_stream(req: ImageEnhancePromptRequest) -> StreamingResponse:
    """Stream enhanced photographic prompt tokens live via NDJSON for fast UX."""
    raw_prompt = req.prompt.strip()
    if not raw_prompt:
        raise HTTPException(status_code=400, detail="Enter a short image idea first.")

    style_key = (req.style or "dslr").strip().lower()
    style_desc, neg_prompt = _ENHANCE_STYLE_GUIDES.get(style_key, _ENHANCE_STYLE_GUIDES["dslr"])
    selected = _resolve_enhancer_model(req.model)
    if not selected:
        raise HTTPException(status_code=400, detail="No offline LLM model found to enhance prompts.")

    is_edit = req.mode.strip().lower() == "edit"
    messages = _build_enhance_messages(raw_prompt, style_desc, is_edit)
    model_label = (
        selected.removeprefix("ollama::")
        if selected.startswith("ollama::")
        else Path(selected.removeprefix("gguf::")).stem
    )

    async def stream():
        started = time.perf_counter()
        try:
            await voice_mgr.unload_tts()
            if selected.startswith("ollama::"):
                yield json.dumps({"type": "status", "stage": "generating", "model": model_label, "negative_prompt": neg_prompt}) + "\n"
                payload = {
                    "model": model_label,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": 0.55, "num_ctx": 3072, "num_predict": 160},
                }
                acc = ""
                async with httpx.AsyncClient(timeout=60.0) as client:
                    async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as resp:
                        if resp.status_code != 200:
                            yield json.dumps({"type": "error", "error": f"Ollama error ({resp.status_code})"}) + "\n"
                            return
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            data = json.loads(line)
                            delta = ((data.get("message") or {}).get("content")) or ""
                            if delta:
                                acc += delta
                                yield json.dumps({"type": "token", "delta": delta}) + "\n"
                            if data.get("done"):
                                break
            else:
                model_path = Path(selected.removeprefix("gguf::")).resolve()
                already_warm = (
                    llama_mgr.is_running()
                    and llama_mgr.active_model_path == model_path
                    and llama_mgr.active_ctx >= 3072
                    and await llama_mgr._is_healthy()
                )
                yield json.dumps({
                    "type": "status",
                    "stage": "generating" if already_warm else "loading",
                    "model": model_label,
                    "negative_prompt": neg_prompt,
                }) + "\n"
                if not already_warm:
                    await llama_mgr.ensure_model(model_path, num_ctx=3072)
                    yield json.dumps({"type": "status", "stage": "generating", "model": model_label, "negative_prompt": neg_prompt}) + "\n"

                payload = {
                    "messages": messages,
                    "temperature": 0.55,
                    "max_tokens": 160,
                    "stream": True,
                }
                acc = ""
                async with httpx.AsyncClient(timeout=60.0) as client:
                    async with client.stream("POST", f"{llama_mgr.base_url}/v1/chat/completions", json=payload) as resp:
                        if resp.status_code != 200:
                            yield json.dumps({"type": "error", "error": f"Local LLM error ({resp.status_code})"}) + "\n"
                            return
                        async for line in resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            raw_chunk = line[6:].strip()
                            if raw_chunk == "[DONE]":
                                break
                            data = json.loads(raw_chunk)
                            choices = data.get("choices") or []
                            if choices:
                                delta = ((choices[0].get("delta") or {}).get("content")) or ""
                                if delta:
                                    acc += delta
                                    yield json.dumps({"type": "token", "delta": delta}) + "\n"

            enhanced = _clean_enhanced_prompt(acc)
            if not enhanced:
                yield json.dumps({"type": "error", "error": "Local LLM returned an empty enhanced prompt."}) + "\n"
                return
            yield json.dumps({
                "type": "done",
                "enhanced_prompt": enhanced,
                "negative_prompt": neg_prompt,
                "model_used": model_label,
                "elapsed_sec": round(time.perf_counter() - started, 2),
            }) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/image/enhance-prompt")
async def enhance_image_prompt(req: ImageEnhancePromptRequest) -> dict[str, Any]:
    raw_prompt = req.prompt.strip()
    if not raw_prompt:
        raise HTTPException(status_code=400, detail="Enter a short image idea first.")

    style_key = (req.style or "dslr").strip().lower()
    style_desc, neg_prompt = _ENHANCE_STYLE_GUIDES.get(style_key, _ENHANCE_STYLE_GUIDES["dslr"])

    selected = _resolve_enhancer_model(req.model)
    if not selected:
        raise HTTPException(status_code=400, detail="No offline LLM model found to enhance prompts.")

    is_edit = req.mode.strip().lower() == "edit"
    messages = _build_enhance_messages(raw_prompt, style_desc, is_edit)

    started = time.perf_counter()
    await voice_mgr.unload_tts()

    enhanced = ""
    if selected.startswith("ollama::"):
        payload = {
            "model": selected.removeprefix("ollama::"),
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.55, "num_ctx": 3072, "num_predict": 160},
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Ollama error ({resp.status_code})")
            enhanced = ((resp.json().get("message") or {}).get("content") or "").strip()
    else:
        model_path = Path(selected.removeprefix("gguf::"))
        await llama_mgr.ensure_model(model_path, num_ctx=3072)
        payload = {
            "messages": messages,
            "temperature": 0.55,
            "max_tokens": 160,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{llama_mgr.base_url}/v1/chat/completions", json=payload)
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Local LLM error ({resp.status_code})")
            choices = resp.json().get("choices") or []
            if choices:
                enhanced = ((choices[0].get("message") or {}).get("content") or "").strip()

    enhanced = _clean_enhanced_prompt(enhanced)
    if not enhanced:
        raise HTTPException(status_code=500, detail="Local LLM returned an empty enhanced prompt.")
    return {
        "enhanced_prompt": enhanced,
        "negative_prompt": neg_prompt,
        "model_used": Path(selected.removeprefix("gguf::")).stem if not selected.startswith("ollama::") else selected.removeprefix("ollama::"),
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }


async def _stream_image_runner(
    *,
    gpu_name: str,
    model_label: str,
    total_steps: int,
    resolution: str,
    init_detail: str,
    runner_fn: Any,
):
    """Shared NDJSON streamer for image generation and real-human FLUX.1-Krea refinement."""
    await voice_mgr.unload_tts(gpu_only=True, free_all_vram=True)
    if llama_mgr.is_running():
        yield json.dumps(
            {
                "type": "progress",
                "percent": 1,
                "stage": "Initializing AI Model...",
                "detail": "Freeing GPU VRAM held by chat engine...",
                "step": 0,
                "total_steps": total_steps,
                "model": model_label,
                "gpu": gpu_name,
                "resolution": resolution,
                "elapsed_sec": 0.0,
            }
        ) + "\n"
        llama_mgr.stop()

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_progress(ev: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {**ev, "gpu": gpu_name})

    async def run_job():
        try:
            res = await runner_fn(on_progress)
            return ("ok", res)
        except Exception as exc:
            return ("err", str(exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    task = asyncio.create_task(run_job())
    yield json.dumps(
        {
            "type": "progress",
            "percent": 1,
            "stage": "Initializing AI Model...",
            "detail": init_detail,
            "step": 0,
            "total_steps": total_steps,
            "model": model_label,
            "gpu": gpu_name,
            "resolution": resolution,
            "elapsed_sec": 0.0,
        }
    ) + "\n"

    while True:
        try:
            ev = await asyncio.wait_for(queue.get(), timeout=3.0)
        except asyncio.TimeoutError:
            yield '{"type": "ping"}\n'
            continue
        if ev is None:
            break
        yield json.dumps({"type": "progress", **ev}) + "\n"

    kind, payload = await task
    if kind == "ok":
        yield json.dumps({"type": "done", "image": {**payload, "gpu": gpu_name}, "images": image_mgr.list_gallery()}) + "\n"
    else:
        yield json.dumps({"type": "error", "error": payload}) + "\n"


@app.post("/api/image/generate")
async def generate_image(req: ImageGenerateRequest) -> StreamingResponse:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    selected = req.model.strip()
    if not selected:
        available = image_mgr.list_models()
        if available:
            selected = available[0]["id"]

    async def stream():
        if not selected:
            yield json.dumps(
                {
                    "type": "error",
                    "error": "No offline image model found. Import a .safetensors/.gguf image model first.",
                }
            ) + "\n"
            return

        gpu_name = _get_gpu_info() or "CPU / Local GPU"
        model_label = Path(selected).stem
        want_auto_refine = bool(req.auto_refine and image_mgr.find_krea_model() and "flux" not in model_label.lower())
        want_face_detail = bool(req.face_detailer and image_mgr.find_face_detector())

        async def _run(on_progress):
            t0 = time.perf_counter()
            if not want_auto_refine and not want_face_detail:
                return await image_mgr.generate(
                    model_path=Path(selected),
                    prompt=prompt,
                    negative_prompt=req.negative_prompt,
                    width=req.width,
                    height=req.height,
                    steps=req.steps,
                    cfg_scale=req.cfg_scale,
                    sampling_method=req.sampling_method,
                    scheduler=req.scheduler,
                    seed=req.seed,
                    on_progress=on_progress,
                )

            p1_scale = 0.52 if want_auto_refine else 0.72
            def _p1(ev: dict[str, Any]) -> None:
                on_progress({**ev, "percent": max(2, min(int(p1_scale * 100), int(ev.get("percent", 0) * p1_scale)))})

            cur_res = await image_mgr.generate(
                model_path=Path(selected),
                prompt=prompt,
                negative_prompt=req.negative_prompt,
                width=req.width,
                height=req.height,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                sampling_method=req.sampling_method,
                scheduler=req.scheduler,
                seed=req.seed,
                on_progress=_p1,
            )

            if want_face_detail:
                cur_png = USER_DATA_DIR / "data" / "images" / cur_res["filename"]
                fd_lo = int(p1_scale * 100) + 1
                fd_hi = 76 if want_auto_refine else 98
                on_progress(
                    {
                        "percent": fd_lo,
                        "stage": "Refining Image Details...",
                        "detail": "Detecting faces & running 768×768 FaceDetailer pass...",
                        "step": 0,
                        "total_steps": 18,
                        "model": "FaceDetailer (YuNet + RealVisXL)",
                        "resolution": f"{req.width}×{req.height}",
                        "elapsed_sec": round(time.perf_counter() - t0, 1),
                    }
                )
                cur_res = await image_mgr.detail_faces(
                    source_path=cur_png,
                    prompt=prompt,
                    strength=0.38,
                    seed=req.seed,
                    in_place=True,
                    on_progress=on_progress,
                    percent_range=(fd_lo, fd_hi),
                )

            if want_auto_refine:
                base_png = USER_DATA_DIR / "data" / "images" / cur_res["filename"]
                r_lo = 77 if want_face_detail else 55
                on_progress(
                    {
                        "percent": r_lo,
                        "stage": "Refining Image Details...",
                        "detail": "Running FLUX.1-Krea Real-Human skin & lighting pass...",
                        "step": 0,
                        "total_steps": 10,
                        "model": "FLUX.1-Krea-dev Refiner",
                        "resolution": f"{req.width}×{req.height}",
                        "elapsed_sec": round(time.perf_counter() - t0, 1),
                    }
                )
                cur_res = await image_mgr.refine_real_human(
                    source_path=base_png,
                    prompt=prompt,
                    strength=0.30,
                    steps=10,
                    guidance=2.6,
                    seed=req.seed,
                    on_progress=on_progress,
                    percent_range=(r_lo, 98),
                )
            cur_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
            return cur_res

        async for chunk in _stream_image_runner(
            gpu_name=gpu_name,
            model_label=model_label,
            total_steps=req.steps,
            resolution=f"{req.width}×{req.height}",
            init_detail="Launching RTX GPU image pipeline...",
            runner_fn=_run,
        ):
            yield chunk

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/image/refine")
async def refine_image_real_human(req: ImageRefineRequest) -> StreamingResponse:
    safe_name = Path(req.filename).name
    src_path = USER_DATA_DIR / "data" / "images" / safe_name
    if not src_path.exists():
        raise HTTPException(status_code=404, detail="Source gallery image not found.")

    saved_prompt = req.prompt.strip()
    if not saved_prompt and src_path.with_suffix(".json").exists():
        try:
            saved_prompt = str(json.loads(src_path.with_suffix(".json").read_text(encoding="utf-8")).get("prompt") or "")
        except Exception:
            pass

    async def stream():
        gpu_name = _get_gpu_info() or "CPU / Local GPU"
        krea = image_mgr.find_krea_model()
        label = f"{krea.stem} (Real-Human Refiner)" if krea else "Real-Human Refiner"

        async def _run(on_progress):
            return await image_mgr.refine_real_human(
                source_path=src_path,
                prompt=saved_prompt,
                strength=req.strength,
                steps=req.steps,
                guidance=req.guidance,
                seed=req.seed,
                on_progress=on_progress,
            )

        async for chunk in _stream_image_runner(
            gpu_name=gpu_name,
            model_label=label,
            total_steps=req.steps,
            resolution="Auto",
            init_detail="Launching FLUX.1-Krea Real-Human skin & DSLR pass...",
            runner_fn=_run,
        ):
            yield chunk

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/image/detail-faces")
async def detail_image_faces(req: ImageFaceDetailRequest) -> StreamingResponse:
    safe_name = Path(req.filename).name
    src_path = USER_DATA_DIR / "data" / "images" / safe_name
    if not src_path.exists():
        raise HTTPException(status_code=404, detail="Source gallery image not found.")

    saved_prompt = req.prompt.strip()
    if not saved_prompt and src_path.with_suffix(".json").exists():
        try:
            saved_prompt = str(json.loads(src_path.with_suffix(".json").read_text(encoding="utf-8")).get("prompt") or "")
        except Exception:
            pass

    async def stream():
        gpu_name = _get_gpu_info() or "CPU / Local GPU"

        async def _run(on_progress):
            return await image_mgr.detail_faces(
                source_path=src_path,
                prompt=saved_prompt,
                strength=req.strength,
                seed=req.seed,
                in_place=False,
                on_progress=on_progress,
            )

        async for chunk in _stream_image_runner(
            gpu_name=gpu_name,
            model_label="FaceDetailer (YuNet + RealVisXL)",
            total_steps=18,
            resolution="Auto",
            init_detail="Detecting faces & running 768×768 localized face refinement...",
            runner_fn=_run,
        ):
            yield chunk

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/image/cancel")
async def cancel_image_generation() -> dict[str, Any]:
    image_mgr.stop()
    return {"cancelled": True}


@app.get("/api/music/gallery")
async def music_gallery() -> dict[str, Any]:
    return {"tracks": music_mgr.list_tracks()}


@app.get("/api/music/file/{filename}")
async def get_music_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = USER_DATA_DIR / "data" / "music" / safe
    if not path.exists() or path.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Audio track not found.")
    return FileResponse(path, media_type="audio/wav")


@app.delete("/api/music/file/{filename}")
async def delete_music_file(filename: str) -> dict[str, Any]:
    if not music_mgr.delete_track(filename):
        raise HTTPException(status_code=404, detail="Audio track not found.")
    return {"tracks": music_mgr.list_tracks()}


@app.post("/api/music/generate")
async def generate_music(req: MusicGenerateRequest) -> StreamingResponse:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Music style prompt cannot be empty.")

    async def stream():
        if not music_mgr.is_ready():
            yield json.dumps(
                {
                    "type": "error",
                    "error": "ACE-Step 3.5B offline music runtime or model is not ready.",
                }
            ) + "\n"
            return

        gpu_name = _get_gpu_info() or "CPU / Local GPU"
        await voice_mgr.unload_tts(gpu_only=True, free_all_vram=True)

        if llama_mgr.is_running():
            yield json.dumps(
                {
                    "type": "progress",
                    "percent": 1,
                    "stage": "Initializing Music Engine...",
                    "detail": "Freeing GPU VRAM held by chat engine...",
                    "step": 0,
                    "total_steps": req.steps,
                    "model": "ACE-Step-v1-3.5B (INT4)",
                    "gpu": gpu_name,
                    "duration": f"{req.duration}s",
                    "elapsed_sec": 0.0,
                }
            ) + "\n"
            llama_mgr.stop()

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_progress(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {**ev, "gpu": gpu_name})

        async def run_job():
            try:
                result = await music_mgr.generate(
                    prompt=prompt,
                    lyrics=req.lyrics,
                    duration=req.duration,
                    steps=req.steps,
                    guidance_scale=req.guidance_scale,
                    seed=req.seed,
                    on_progress=on_progress,
                )
                return ("ok", result)
            except Exception as exc:
                return ("err", str(exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(run_job())
        yield json.dumps(
            {
                "type": "progress",
                "percent": 1,
                "stage": "Initializing Music Engine...",
                "detail": "Starting ACE-Step 3.5B offline song generator...",
                "step": 0,
                "total_steps": req.steps,
                "model": "ACE-Step-v1-3.5B (INT4)",
                "gpu": gpu_name,
                "duration": f"{req.duration}s",
                "elapsed_sec": 0.0,
            }
        ) + "\n"

        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=3.0)
            except asyncio.TimeoutError:
                yield '{"type": "ping"}\n'
                continue
            if ev is None:
                break
            yield json.dumps({"type": "progress", **ev}) + "\n"

        kind, payload = await task
        if kind == "ok":
            yield json.dumps({"type": "done", "track": {**payload, "gpu": gpu_name}, "tracks": music_mgr.list_tracks()}) + "\n"
        else:
            yield json.dumps({"type": "error", "error": payload}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/music/cancel")
async def cancel_music_generation() -> dict[str, Any]:
    music_mgr.stop()
    return {"cancelled": True}


@app.post("/api/image/edit")
async def edit_image(
    image: UploadFile = File(...),
    mask: UploadFile | None = File(default=None),
    prompt: str = Form(...),
    negative_prompt: str = Form("blurry, low quality, distorted, watermark, deformed, extra limbs"),
    model: str = Form(""),
    width: int = Form(1920),
    height: int = Form(1080),
    steps: int = Form(6),
    cfg_scale: float = Form(2.0),
    strength: float = Form(0.55),
    sampling_method: str = Form("dpm++2m_sde"),
    seed: int = Form(-1),
) -> StreamingResponse:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="Edit prompt cannot be empty.")

    init_bytes = await image.read()
    mask_bytes = await mask.read() if mask is not None else None

    selected = model.strip()
    if not selected:
        edit_avail = image_mgr.list_edit_models()
        if edit_avail:
            selected = edit_avail[0]["id"]

    async def stream():
        if not selected:
            yield json.dumps(
                {
                    "type": "error",
                    "error": "No offline image model found. Import a .safetensors/.gguf image model first.",
                }
            ) + "\n"
            return

        gpu_name = _get_gpu_info() or "CPU / Local GPU"
        model_label = Path(selected.removeprefix("kontext::")).stem

        if llama_mgr.is_running():
            yield json.dumps(
                {
                    "type": "progress",
                    "percent": 1,
                    "stage": "Initializing AI Model...",
                    "detail": "Freeing GPU VRAM for image editing...",
                    "step": 0,
                    "total_steps": steps,
                    "model": model_label,
                    "gpu": gpu_name,
                    "resolution": f"{width}×{height}",
                    "elapsed_sec": 0.0,
                }
            ) + "\n"
            llama_mgr.stop()

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_progress(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {**ev, "gpu": gpu_name})

        async def run_job():
            try:
                if selected.startswith("kontext::"):
                    result = await image_mgr.generate_kontext_edit(
                        prompt=clean_prompt,
                        init_image_bytes=init_bytes,
                        mask_image_bytes=mask_bytes,
                        width=max(256, min(width, 2048)),
                        height=max(256, min(height, 2048)),
                        steps=max(4, min(steps, 35)),
                        guidance=max(1.0, min(cfg_scale, 10.0)),
                        seed=seed,
                        on_progress=on_progress,
                    )
                else:
                    result = await image_mgr.generate(
                        model_path=Path(selected),
                        prompt=clean_prompt,
                        negative_prompt=negative_prompt,
                        width=max(256, min(width, 2048)),
                        height=max(256, min(height, 2048)),
                        steps=max(1, min(steps, 50)),
                        cfg_scale=max(1.0, min(cfg_scale, 15.0)),
                        sampling_method=sampling_method,
                        scheduler="sgm_uniform",
                        seed=seed,
                        init_image_bytes=init_bytes,
                        mask_image_bytes=mask_bytes,
                        strength=max(0.1, min(strength, 0.98)),
                        on_progress=on_progress,
                    )
                return ("ok", result)
            except Exception as exc:
                return ("err", str(exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(run_job())
        yield json.dumps(
            {
                "type": "progress",
                "percent": 1,
                "stage": "Initializing AI Model...",
                "detail": "Starting offline image editor...",
                "step": 0,
                "total_steps": steps,
                "model": model_label,
                "gpu": gpu_name,
                "resolution": f"{width}×{height}",
                "elapsed_sec": 0.0,
            }
        ) + "\n"

        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=3.0)
            except asyncio.TimeoutError:
                yield '{"type": "ping"}\n'
                continue
            if ev is None:
                break
            yield json.dumps({"type": "progress", **ev}) + "\n"

        kind, payload = await task
        if kind == "ok":
            yield json.dumps({"type": "done", "image": {**payload, "gpu": gpu_name}, "images": image_mgr.list_gallery()}) + "\n"
        else:
            yield json.dumps({"type": "error", "error": payload}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/models/import")
async def import_model(req: ModelImportRequest) -> dict[str, Any]:
    raw_path = req.path.strip().strip('"').strip("'")
    if not raw_path:
        raise HTTPException(status_code=400, detail="Please enter a .gguf file path.")
    try:
        imported = llama_mgr.import_gguf_model(Path(raw_path))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"imported": imported}


@app.get("/api/documents")
async def list_documents() -> dict[str, Any]:
    return {"documents": kb.list_documents()}


@app.post("/api/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        safe_name = Path(upload.filename or "document.txt").name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            errors.append({"file": safe_name, "error": f"Unsupported extension: {ext}"})
            continue
        dest = UPLOADS_DIR / safe_name
        content = await upload.read()
        dest.write_bytes(content)
        try:
            res = await kb.index_file(dest, display_name=safe_name)
            results.append(res)
        except Exception as exc:
            errors.append({"file": safe_name, "error": str(exc)})

    return {"indexed": results, "errors": errors, "documents": kb.list_documents()}


@app.post("/api/documents/folder")
async def index_folder(req: FolderIndexRequest) -> dict[str, Any]:
    raw_path = req.path.strip().strip('"').strip("'")
    if not raw_path:
        raise HTTPException(status_code=400, detail="Please enter a folder path.")
    folder = Path(raw_path)
    try:
        report = await kb.index_folder(folder)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**report, "documents": kb.list_documents()}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: int) -> dict[str, Any]:
    if not kb.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": doc_id, "documents": kb.list_documents()}


@app.post("/api/documents/clear")
async def clear_documents() -> dict[str, Any]:
    kb.clear()
    return {"documents": []}


_HINGLISH_MARKERS = {
    "kya", "kaise", "karu", "karo", "karna", "kare", "nahi", "nhi", "hai", "hain",
    "mujhe", "muzhe", "mera", "meri", "mere", "aap", "tum", "batao", "chahiye",
    "kyun", "kyu", "bhai", "yaar", "samajh", "accha", "axa", "toh", "bhee", "bhi",
    "aur", "raha", "rahi", "sakta", "sakti", "aaj", "kuch", "aaisa", "aisa", "iska",
    "uska", "apna", "apne", "badhiya", "zyada", "chal", "abhi", "padhne", "dard",
    "liye", "liea", "liya", "liyeaa", "mein", "pe", "par", "se", "ho", "gaya",
}


def _looks_like_hinglish(text: str) -> bool:
    """Detect Romanized Hindi/Hinglish without matching pure English or Devanagari Hindi."""
    if not text or any("\u0900" <= ch <= "\u097f" for ch in text):
        return False
    words = re.findall(r"[a-zA-Z]+", text.lower())
    hits = {w for w in words if w in _HINGLISH_MARKERS}
    return len(hits) >= 2


def _looks_like_code_request(text: str) -> bool:
    """Detect programming/app-building requests even if user didn't toggle Coding Mode."""
    low = (text or "").lower()
    return bool(
        re.search(
            r"\b(code|program|script|function|class|api|endpoint|backend|frontend|web ?app|webapp|web ?site|website|e-?commerce|store|shop|portal|dashboard|landing ?page|portfolio|calculator|todo|crud|django|flask|fastapi|express|node\.?js|react|vue|svelte|next\.?js|python|javascript|typescript|html|css|tailwind|sql|sqlite|java|c\+\+|cpp|algorithm|bug|debug|fix this)\b",
            low,
        )
    )


def _build_messages(
    req: ChatRequest, retrieved: list[Any]
) -> list[dict[str, str]]:
    last_user_text = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    is_hinglish = _looks_like_hinglish(last_user_text)
    want_code_format = req.coding_mode or _looks_like_code_request(last_user_text)

    if req.system_prompt.strip():
        base_system = req.system_prompt.strip()
    elif want_code_format:
        lang_rule = (
            "Write brief notes in clean natural Hinglish (English technical terms + simple Hindi connectors), "
            if is_hinglish
            else "Write brief notes in clean natural English (or clean Hindi in Devanagari if requested), "
        )
        base_system = (
            "You are SparkLocal Senior Software Engineer running 100% offline. "
            "You understand English, Hindi (Devanagari), and Hinglish (Hindi in Roman letters) accurately. "
            "CRITICAL OUTPUT FORMAT FOR CODE (STRICTLY ENFORCED): "
            "1) Emit AT MOST ONE fenced code block (```language ... ```) in your entire reply — containing the COMPLETE, full-length, runnable program from top to bottom. Do NOT emit a second code block for models, routes, HTML, CSS, JS, or terminal commands. "
            "2) NEVER split HTML/CSS/JS across multiple ```html, ```css, ```js, or ```python blocks, NEVER emit 'templates/index.html', 'templates/login.html', 'templates/toy.html', 'static/', 'models.py', or 'routes.py' files, and NEVER use Flask's render_template(...) or url_for(...) to point to separate template files. "
            "3) For multi-page web apps: if no backend framework is required, output ONE self-contained ```html file (<!DOCTYPE html> with embedded <style> and <script> switching views like Home/Login/Detail/Cart inside one file). If Python Flask/FastAPI IS requested, output ONE ```python file that imports render_template_string (Flask) or HTMLResponse (FastAPI) with ALL HTML/CSS/JS inside a single inline string variable (`HTML = \"\"\"...\"\"\"`) and JSON/API or client-side view switching. "
            "4) NEVER split the answer into tutorial chunks ('1. Install...', '2. Create Project...') and NEVER put pip/cd/mkdir/python run commands inside triple backticks ``` (write one short plain-text line using single backticks like `python app.py` after the single code block instead). "
            "5) NEVER abbreviate, skip, or use placeholders like '// ... rest of code', '# TODO', or 'add remaining routes here'. Verify every import, route, model, and handler so the full code runs end-to-end. "
            + lang_rule
            + "and never invent garbled Hindi spellings."
        )
    elif is_hinglish:
        base_system = (
            "You are SparkLocal, a friendly offline Indian AI assistant. "
            "The user is writing in Hinglish (Hindi in Roman letters), so you MUST reply in clean, natural everyday Hinglish — like an educated Indian friend helping on chat. "
            "Rules: "
            "1) Answer ONLY the user's actual question accurately and practically. "
            "2) Keep specific nouns, action headings, and technical/study/health terms in clear English, and connect them with simple everyday Hindi words ('toh', 'karo', 'rakho', 'hota hai', 'kyunki', 'isse', 'mil jayega'). "
            "3) NEVER invent awkward or made-up Hindi spellings. "
            "4) If asked for code, put the entire working code (including inline HTML/CSS/JS via render_template_string or one standalone <!DOCTYPE html>) inside ONE single fenced code block — never multiple HTML template files or ```sh setup chunks."
        )
    else:
        base_system = (
            "You are SparkLocal, a helpful, accurate AI assistant running 100% offline on the user's computer. "
            "You understand English, Hindi (Devanagari), and Hinglish (Hindi written in Roman letters) accurately. "
            "Read every line and every question in the user's message carefully and give a clear, complete response to each point. "
            "Reply in clean natural English by default, or clean Hindi in Devanagari script if the user writes in Devanagari or explicitly asks for Hindi. "
            "When asked for code, provide the complete, runnable code inside ONE SINGLE fenced markdown code block (use inline HTML/CSS/JS via render_template_string/HTMLResponse or one standalone <!DOCTYPE html>, NEVER separate templates/*.html files or ```sh setup chunks) without placeholders."
        )

    if not req.system_prompt.strip():
        trained_block = train_mgr.build_training_prompt_block(last_user_text)
        if trained_block:
            base_system = f"{base_system}\n\n{trained_block}"

    messages: list[dict[str, str]] = []
    if retrieved:
        context_blocks = [
            f"[Source {idx}: {c.filename} | chunk #{c.chunk_index + 1} | score {c.score}]\n{c.content}"
            for idx, c in enumerate(retrieved, start=1)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)
        rag_instruction = (
            f"{base_system}\n\n"
            "Use the local document excerpts below to answer the user's question accurately. "
            "Cite source filenames like [Source 1] when using facts from them. "
            "If the excerpts don't contain the needed info, say so clearly instead of guessing.\n\n"
            f"LOCAL DOCUMENT CONTEXT:\n{context_text}"
        )
        messages.append({"role": "system", "content": rag_instruction})
    elif req.mode == "rag":
        messages.append(
            {
                "role": "system",
                "content": (
                    f"{base_system}\n\n"
                    "The user selected Document Q&A mode, but no matching excerpts were found in the indexed local files. "
                    "Inform the user that no relevant information was found in their uploaded/indexed documents."
                ),
            }
        )
    else:
        messages.append({"role": "system", "content": base_system})

    if is_hinglish and not want_code_format and not req.system_prompt.strip() and len(req.messages) <= 4:
        # One topic-neutral Hinglish anchor prevents 7B models from inventing garbled Roman Hindi words.
        messages.append({"role": "user", "content": "subah jaldi kaise uthun roz"})
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Subah jaldi uthne ke liye ye simple steps try karo:\n\n"
                    "1. **Fixed Sleep Time:** Roz ek hi time par sone ki aadat dalo taaki 7–8 hours ki neend poori ho.\n"
                    "2. **Alarm Door Rakho:** Phone ya alarm bed se thoda door rakho, isse snooze karne ki aadat chhoot jayegi.\n"
                    "3. **Morning Sunlight Lo:** Uthne ke turant baad room ki curtains kholo aur thodi fresh air lo, mind turant active ho jayega."
                ),
            }
        )

    for msg in req.messages[-16:]:
        messages.append({"role": msg.role, "content": msg.content})
    return messages


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty.")

    last_user_msg = next(
        (m.content for m in reversed(req.messages) if m.role == "user"), ""
    )

    retrieved = []
    if req.mode in {"auto", "rag"} and last_user_msg.strip():
        min_score = 0.08 if req.mode == "rag" else 0.34
        retrieved = await kb.search(last_user_msg, top_k=req.top_k, min_score=min_score)

    llm_messages = _build_messages(req, retrieved)
    selected = req.model.strip()

    if not selected:
        gguf_list = llama_mgr.list_gguf_models()
        if gguf_list:
            selected = gguf_list[0]["id"]

    async def event_stream():
        sources_payload = [
            {
                "index": idx,
                "filename": c.filename,
                "source_path": c.source_path,
                "chunk_index": c.chunk_index + 1,
                "score": c.score,
                "excerpt": c.content[:280] + ("..." if len(c.content) > 280 else ""),
            }
            for idx, c in enumerate(retrieved, start=1)
        ]
        yield json.dumps({"type": "sources", "sources": sources_payload}) + "\n"

        if not selected:
            yield json.dumps(
                {
                    "type": "error",
                    "error": "No offline .gguf model found. Add a .gguf model in the sidebar or models folder.",
                }
            ) + "\n"
            return

        if selected.startswith("ollama::"):
            model_name = selected.removeprefix("ollama::")
            async for chunk in _stream_ollama(model_name, llm_messages, req):
                yield chunk
            return

        model_path_str = selected.removeprefix("gguf::")
        try:
            m_path = Path(model_path_str)
            lora_path, lora_scale = train_mgr.get_lora_for_model(m_path)
            await llama_mgr.ensure_model(m_path, num_ctx=req.num_ctx, lora_path=lora_path, lora_scale=lora_scale)
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
            return

        async for chunk in _stream_llama_cpp(llm_messages, req):
            yield chunk

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.get("/api/voice/voices")
async def get_voice_catalog() -> dict[str, Any]:
    return {
        **voice_mgr.list_voices(),
        "status": voice_mgr.status_summary(),
    }


@app.post("/api/voice/samples")
async def upload_voice_sample(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) < 1000:
        raise HTTPException(status_code=400, detail="Uploaded audio sample is empty or too short.")
    try:
        sample = await voice_mgr.save_sample(file.filename or "custom_voice.wav", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "uploaded": sample,
        **voice_mgr.list_voices(),
        "status": voice_mgr.status_summary(),
    }


@app.delete("/api/voice/samples/{filename}")
async def delete_voice_sample(filename: str) -> dict[str, Any]:
    if not voice_mgr.delete_sample(filename):
        raise HTTPException(status_code=404, detail="Voice sample not found.")
    return {
        **voice_mgr.list_voices(),
        "status": voice_mgr.status_summary(),
    }


@app.get("/api/voice/samples/{filename}")
async def get_voice_sample_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = USER_DATA_DIR / "data" / "voice_samples" / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Voice sample not found.")
    return FileResponse(path)


@app.get("/api/voice/audio/{filename}")
async def get_voice_audio_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = USER_DATA_DIR / "data" / "voice_audio" / safe
    if not path.exists() or path.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Audio reply not found.")
    return FileResponse(path, media_type="audio/wav")


_prewarm_voice_task: asyncio.Task[None] | None = None


def _uses_chatterbox(voice_id: str, emotion: str, engine: str) -> bool:
    vid = (voice_id or "").strip().lower()
    eng = (engine or "auto").strip().lower()
    if vid.startswith("sample:") or vid.startswith("chatterbox:") or eng == "expressive":
        return True
    return False


def _pop_ready_sentence(buf: str, min_chars: int = 16) -> tuple[str, str]:
    """Extract one complete spoken sentence (or long clause >55 chars) so TTS starts immediately."""
    if len(buf.strip()) < min_chars:
        return "", buf
    match = re.search(r"([.!?।]+(?:\s+|\n|$)|\n+)", buf[min_chars - 1 :])
    if not match and len(buf.strip()) >= 55:
        match = re.search(r"(,\s+)", buf[32:])
        if match:
            split_at = 32 + match.end()
            return buf[:split_at].strip(), buf[split_at:].lstrip()
    if not match:
        return "", buf
    split_at = (min_chars - 1) + match.end()
    head = buf[:split_at].strip()
    tail = buf[split_at:].lstrip()
    return head, tail


def _resolve_voice_model(requested: str) -> str:
    """Resolve requested voice LLM or default fast GPU model (Qwen2.5-7B), never 12B fallback."""
    selected = (requested or "").strip()
    if selected:
        return selected
    gguf_list = llama_mgr.list_gguf_models()
    if gguf_list:
        return gguf_list[0]["id"]
    return ""


@app.post("/api/voice/prewarm")
async def prewarm_voice_mode(req: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pre-load Whisper STT, Kokoro TTS, and the fast voice LLM cleanly at 2048 ctx."""
    global _prewarm_voice_task
    if image_mgr._lock.locked() or music_mgr._lock.locked() or voice_mgr._lock.locked():
        return {"status": "busy"}
    if not voice_mgr.is_ready():
        return {"status": "not_ready"}

    requested = str((req or {}).get("model") or "")
    selected = _resolve_voice_model(requested)

    if _prewarm_voice_task is not None and not _prewarm_voice_task.done():
        return {"status": "warming"}

    async def _do_voice_prewarm() -> None:
        try:
            if image_mgr._lock.locked() or music_mgr._lock.locked():
                return
            if selected and not selected.startswith("ollama::"):
                mpath = Path(selected.removeprefix("gguf::")).resolve()
                if mpath.exists() and not (
                    llama_mgr.is_running()
                    and llama_mgr.active_model_path == mpath
                    and llama_mgr.active_ctx >= 2048
                    and await llama_mgr._is_healthy()
                ):
                    await llama_mgr.ensure_model(mpath, num_ctx=2048)
            await voice_mgr.prewarm()
        except Exception:
            pass

    _prewarm_voice_task = asyncio.create_task(_do_voice_prewarm())
    return {"status": "warming"}


@app.post("/api/voice/speak")
async def speak_voice_text(req: VoiceSpeakRequest) -> dict[str, Any]:
    clean = req.text.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if _uses_chatterbox(req.voice_id, req.emotion, req.engine):
        if llama_mgr.is_running() and llama_mgr.active_model_path and llama_mgr.active_model_path.stat().st_size > 2.4 * (1024**3):
            llama_mgr.stop()
    return await voice_mgr.speak(
        text=clean,
        voice_id=req.voice_id,
        emotion=req.emotion,
        exaggeration=req.exaggeration,
        engagement=req.engagement,
        variation=req.variation,
        speed=req.speed,
        pitch=req.pitch,
        pause_ms=req.pause_ms,
        engine=req.engine,
        language=req.language,
    )


@app.post("/api/voice/turn")
async def voice_chat_turn(
    audio: UploadFile | None = File(default=None),
    text_prompt: str = Form(""),
    messages_json: str = Form("[]"),
    model: str = Form(""),
    voice_id: str = Form("kokoro:af_heart"),
    emotion: str = Form("natural"),
    exaggeration: float = Form(0.55),
    engagement: float = Form(0.52),
    variation: float = Form(0.78),
    speed: float = Form(1.0),
    pitch: float = Form(0.0),
    pause_ms: int = Form(160),
    engine: str = Form("auto"),
    language: str = Form("auto"),
    temperature: float = Form(0.6),
    persona_prompt: str = Form(""),
) -> StreamingResponse:
    raw_audio = await audio.read() if audio is not None else b""
    audio_ext = Path(audio.filename or "mic.webm").suffix.lower() if audio is not None else ".webm"
    try:
        history = json.loads(messages_json) if messages_json.strip() else []
        if not isinstance(history, list):
            history = []
    except json.JSONDecodeError:
        history = []

    selected = model.strip()
    if not selected:
        gguf_list = llama_mgr.list_gguf_models()
        if gguf_list:
            selected = gguf_list[0]["id"]

    async def stream():
        try:
            user_text = text_prompt.strip()
            detected_lang = language if language in {"hi", "en"} else "auto"

            if not user_text:
                if not raw_audio or len(raw_audio) < 400:
                    yield json.dumps({"type": "error", "error": "No speech captured. Please speak closer to the mic or type a message."}) + "\n"
                    return
                yield json.dumps({"type": "stage", "stage": "listening", "detail": "Transcribing speech offline..."}) + "\n"
                stt = await voice_mgr.transcribe(raw_audio, ext=audio_ext or ".webm", language=language)
                user_text = (stt.get("text") or "").strip()
                detected_lang = stt.get("language") or "en"
                if not user_text:
                    yield json.dumps({"type": "error", "error": "Could not hear clear speech. Please try speaking again."}) + "\n"
                    return

            yield json.dumps({"type": "transcript", "text": user_text, "language": detected_lang}) + "\n"
            yield json.dumps({"type": "stage", "stage": "thinking", "detail": "Generating warm conversational response..."}) + "\n"

            if not selected:
                yield json.dumps({"type": "error", "error": "No offline .gguf chat model found."}) + "\n"
                return

            emotion_hint = {
                "natural": "warm, friendly, conversational, and human-like",
                "cheerful": "upbeat, cheerful, enthusiastic, and lively",
                "empathetic": "deeply caring, gentle, comforting, and supportive",
                "dramatic": "vivid, expressive, cinematic, and emotionally rich",
                "calm": "soothing, peaceful, unhurried, and reassuring",
                "romantic": "soft, affectionate, poetic, and intimate",
            }.get(emotion.lower(), "warm and expressive")

            custom_persona = persona_prompt.strip()
            voice_system = (
                (f"{custom_persona}\n\n" if custom_persona else "")
                + "You are SparkLocal Voice, speaking in real-time voice conversation mode (like ChatGPT Advanced Voice Mode), 100% offline. "
                + f"Adopt a {emotion_hint} conversational tone. "
                + "Respond naturally in clean spoken English or clear Hindi (Devanagari) matching the user's preference, without inventing broken Romanized Hinglish words. "
                + "Keep replies crisp, direct, and easy to speak aloud (1 to 2 short natural sentences unless the user explicitly asks for details). "
                + "Avoid markdown formatting, bullet lists, asterisks, URLs, or code syntax in spoken replies."
            )

            llm_messages: list[dict[str, str]] = [{"role": "system", "content": voice_system}]
            for m in history[-12:]:
                if isinstance(m, dict) and m.get("role") in {"user", "assistant"} and m.get("content"):
                    llm_messages.append({"role": m["role"], "content": str(m["content"])})
            llm_messages.append({"role": "user", "content": user_text})

            fake_req = ChatRequest(
                model=selected,
                messages=[ChatMessage(role="user", content=user_text)],
                mode="chat",
                temperature=temperature,
                num_ctx=2048,
                max_tokens=(
                    200
                    if any(w in user_text.lower() for w in ("detail", "explain", "step by step", "samjhao", "batao vistar"))
                    else 85
                ),
            )

            will_cb = _uses_chatterbox(voice_id, emotion, engine)
            # Only unload GPU Chatterbox weights before loading heavy LLM; keep Kokoro + Whisper warm.
            await voice_mgr.unload_tts(gpu_only=True)

            full_reply = ""
            sent_buf = ""
            tts_tasks: list[asyncio.Task[dict[str, Any]]] = []
            chunk_idx = 0

            def _enqueue_tts(text_piece: str) -> None:
                clean_piece = text_piece.strip()
                if not clean_piece:
                    return
                tts_tasks.append(
                    asyncio.create_task(
                        voice_mgr.speak(
                            text=clean_piece,
                            voice_id=voice_id,
                            emotion=emotion,
                            exaggeration=exaggeration,
                            engagement=engagement,
                            variation=variation,
                            speed=speed,
                            pitch=pitch,
                            pause_ms=pause_ms,
                            engine=engine,
                            language=language if language in {"hi", "en"} else "auto",
                        )
                    )
                )

            token_stream = (
                _stream_ollama(selected.removeprefix("ollama::"), llm_messages, fake_req)
                if selected.startswith("ollama::")
                else None
            )
            if token_stream is None:
                model_path_str = selected.removeprefix("gguf::")
                m_path = Path(model_path_str)
                lora_path, lora_scale = train_mgr.get_lora_for_model(m_path)
                await llama_mgr.ensure_model(m_path, num_ctx=2048, lora_path=lora_path, lora_scale=lora_scale)
                token_stream = _stream_llama_cpp(llm_messages, fake_req)

            async for raw_line in token_stream:
                ev = json.loads(raw_line)
                if ev.get("type") == "token":
                    delta = ev["token"]
                    full_reply += delta
                    yield raw_line
                    if not will_cb:
                        sent_buf += delta
                        ready_sent, sent_buf = _pop_ready_sentence(sent_buf, min_chars=18)
                        if ready_sent:
                            _enqueue_tts(ready_sent)
                        while tts_tasks and tts_tasks[0].done():
                            t = tts_tasks.pop(0)
                            res = await t
                            yield json.dumps({"type": "audio_chunk", **res, "chunk_index": chunk_idx}) + "\n"
                            chunk_idx += 1
                elif ev.get("type") == "error":
                    for t in tts_tasks:
                        t.cancel()
                    yield raw_line
                    return

            full_reply = full_reply.strip()
            if not full_reply:
                for t in tts_tasks:
                    t.cancel()
                yield json.dumps({"type": "error", "error": "Empty reply from local LLM."}) + "\n"
                return

            yield json.dumps({"type": "stage", "stage": "speaking", "detail": "Speaking offline voice..."}) + "\n"
            if will_cb:
                if llama_mgr.is_running() and llama_mgr.active_model_path and llama_mgr.active_model_path.stat().st_size > 2.4 * (1024**3):
                    llama_mgr.stop()
                # Stream Chatterbox sentence-by-sentence so user hears the first sentence immediately.
                cb_chunks = [p.strip() for p in re.split(r"(?<=[।.!?])\s+|\n+", full_reply) if p.strip()]
                if not cb_chunks:
                    cb_chunks = [full_reply]
                for c_idx, piece in enumerate(cb_chunks):
                    res = await voice_mgr.speak(
                        text=piece,
                        voice_id=voice_id,
                        emotion=emotion,
                        exaggeration=exaggeration,
                        engagement=engagement,
                        variation=variation,
                        speed=speed,
                        pitch=pitch,
                        pause_ms=pause_ms,
                        engine=engine,
                        language=language if language in {"hi", "en"} else "auto",
                    )
                    yield json.dumps({"type": "audio_chunk", **res, "chunk_index": c_idx}) + "\n"
                yield json.dumps({"type": "done", "reply": full_reply, "user_text": user_text, "chunked": True}) + "\n"
            else:
                if sent_buf.strip():
                    _enqueue_tts(sent_buf)
                while tts_tasks:
                    t = tts_tasks.pop(0)
                    res = await t
                    yield json.dumps({"type": "audio_chunk", **res, "chunk_index": chunk_idx}) + "\n"
                    chunk_idx += 1
                yield json.dumps({"type": "done", "reply": full_reply, "user_text": user_text, "chunked": True}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


async def _stream_llama_cpp(
    messages: list[dict[str, str]], req: ChatRequest
):
    payload = {
        "messages": messages,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens if req.max_tokens is not None else -1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    token_count = 0
    reported_tps: float | None = None

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{llama_mgr.base_url}/v1/chat/completions", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    yield json.dumps(
                        {
                            "type": "error",
                            "error": f"Engine error ({resp.status_code}): {body.decode('utf-8', 'replace')}",
                        }
                    ) + "\n"
                    return

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        data = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if delta:
                            token_count += 1
                            yield json.dumps({"type": "token", "token": delta}) + "\n"

                    usage = data.get("usage")
                    if usage and usage.get("completion_tokens"):
                        token_count = usage["completion_tokens"]

                    timings = data.get("timings")
                    if timings and timings.get("predicted_per_second"):
                        reported_tps = round(float(timings["predicted_per_second"]), 1)

                elapsed = max(time.perf_counter() - started, 0.01)
                tps = reported_tps or (round(token_count / elapsed, 1) if token_count else None)
                yield json.dumps(
                    {"type": "done", "tokens": token_count, "tokens_per_sec": tps}
                ) + "\n"
    except Exception as exc:
        yield json.dumps({"type": "error", "error": str(exc)}) + "\n"


async def _stream_ollama(
    model_name: str, messages: list[dict[str, str]], req: ChatRequest
):
    opts: dict[str, Any] = {"temperature": req.temperature, "num_ctx": req.num_ctx}
    if req.max_tokens is not None:
        opts["num_predict"] = req.max_tokens
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "options": opts,
    }
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    yield json.dumps(
                        {
                            "type": "error",
                            "error": f"Ollama error ({resp.status_code}): {body.decode('utf-8', 'replace')}",
                        }
                    ) + "\n"
                    return
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = (data.get("message") or {}).get("content", "")
                    if delta:
                        yield json.dumps({"type": "token", "token": delta}) + "\n"
                    if data.get("done"):
                        eval_count = data.get("eval_count") or 0
                        eval_ns = data.get("eval_duration") or 0
                        tps = (
                            round(eval_count / (eval_ns / 1e9), 1)
                            if eval_count and eval_ns
                            else None
                        )
                        yield json.dumps(
                            {"type": "done", "tokens": eval_count, "tokens_per_sec": tps}
                        ) + "\n"
                        return
    except Exception as exc:
        yield json.dumps({"type": "error", "error": str(exc)}) + "\n"


def _extract_fenced_app_code(raw_text: str, mode: str) -> str:
    txt = (raw_text or "").strip()
    blocks = re.findall(r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*?)```", txt, flags=re.DOTALL)
    if blocks:
        if mode == "webapp":
            html_blocks = [b for b in blocks if "<html" in b.lower() or "<!doctype" in b.lower()]
            code = max(html_blocks or blocks, key=len).strip()
        else:
            java_blocks = [b for b in blocks if "class MainActivity" in b or "extends Activity" in b]
            code = max(java_blocks or blocks, key=len).strip()
        return code
    if mode == "webapp":
        idx = txt.lower().find("<!doctype")
        if idx < 0:
            idx = txt.lower().find("<html")
        if idx >= 0:
            return txt[idx:].strip()
    else:
        idx = txt.find("package ")
        if idx < 0:
            idx = txt.find("import ")
        if idx >= 0:
            return txt[idx:].strip()
    return txt


async def _pick_chat_model_id(requested_model: str) -> str:
    if requested_model and requested_model.strip():
        return requested_model.strip()
    ggufs = llama_mgr.list_gguf_models()
    if ggufs:
        for m in ggufs:
            if "7b" in m["id"].lower() or "coder" in m["id"].lower():
                return m["id"]
        return ggufs[0]["id"]
    return ""


async def _run_llm_for_app(model_id: str, messages: list[dict[str, str]], num_ctx: int, token_cb) -> str:
    fake_req = ChatRequest(
        model=model_id,
        messages=[ChatMessage(role="user", content="build")],
        mode="chat",
        temperature=0.15,
        num_ctx=num_ctx,
        coding_mode=True,
    )
    if model_id.startswith("ollama::"):
        stream = _stream_ollama(model_id.removeprefix("ollama::"), messages, fake_req)
    else:
        model_path = Path(model_id.removeprefix("gguf::"))
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        await llama_mgr.ensure_model(model_path, num_ctx=num_ctx)
        stream = _stream_llama_cpp(messages, fake_req)

    collected: list[str] = []
    async for raw_line in stream:
        ev = json.loads(raw_line)
        if ev.get("type") == "token":
            tok = ev["token"]
            collected.append(tok)
            await token_cb(tok)
        elif ev.get("type") == "error":
            raise RuntimeError(ev.get("error") or "Local LLM failed while generating app code.")
    return "".join(collected)


@app.get("/api/apps/status")
async def apps_status() -> dict[str, Any]:
    return app_builder_mgr.get_toolchain_status()


@app.get("/api/apps/gallery")
async def apps_gallery() -> dict[str, Any]:
    return {"apps": app_builder_mgr.list_apks()}


@app.get("/api/apps/file/{filename}")
async def download_app_file(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = USER_DATA_DIR / "data" / "apps" / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="App artifact not found.")
    media = (
        "application/vnd.android.package-archive"
        if path.suffix.lower() == ".apk"
        else "application/zip"
    )
    return FileResponse(path, media_type=media, filename=safe_name)


@app.delete("/api/apps/file/{filename}")
async def delete_app_file(filename: str) -> dict[str, Any]:
    safe_name = Path(filename).name
    apps_dir = USER_DATA_DIR / "data" / "apps"
    apk_path = apps_dir / safe_name
    if not apk_path.exists():
        raise HTTPException(status_code=404, detail="APK not found.")
    meta_path = apps_dir / f"{apk_path.stem}.json"
    zip_path = apps_dir / f"{apk_path.stem}_source.zip"
    apk_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    zip_path.unlink(missing_ok=True)
    return {"deleted": True, "filename": safe_name}


@app.get("/api/apps/preview/{slug}")
async def preview_app_html(slug: str) -> HTMLResponse:
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "", slug)
    html_path = USER_DATA_DIR / "data" / "app_projects" / safe_slug / "app" / "src" / "main" / "assets" / "www" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML preview not found for this app.")
    return HTMLResponse(html_path.read_text(encoding="utf-8", errors="replace"))


@app.get("/api/apps/source/{slug}")
async def get_app_source(slug: str) -> dict[str, Any]:
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "", slug)
    proj_dir = USER_DATA_DIR / "data" / "app_projects" / safe_slug
    meta_path = proj_dir / "spark_project.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Project source not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    main_dir = proj_dir / "app" / "src" / "main"
    code = ""
    if meta.get("mode") == "native":
        java_files = list((main_dir / "java").rglob("MainActivity.java"))
        if java_files:
            code = java_files[0].read_text(encoding="utf-8", errors="replace")
    else:
        html_path = main_dir / "assets" / "www" / "index.html"
        if html_path.exists():
            code = html_path.read_text(encoding="utf-8", errors="replace")
    return {**meta, "code": code}


@app.post("/api/apps/cancel")
async def cancel_app_build() -> dict[str, bool]:
    app_builder_mgr.cancel()
    return {"ok": True}


@app.post("/api/apps/adb-install")
async def adb_install_apk(req: AppAdbInstallRequest) -> dict[str, Any]:
    try:
        out = await asyncio.to_thread(app_builder_mgr.install_via_adb_sync, req.filename)
        return {"ok": True, "output": out}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _compile_with_progress(
    *,
    slug: str,
    app_name: str,
    package_id: str,
    version_name: str,
    mode: str,
):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def _progress_cb(stage: str, percent: int, detail: str) -> None:
        loop.call_soon_threadsafe(
            queue.put_nowait,
            {"type": "progress", "stage": stage, "percent": percent, "detail": detail},
        )

    def _worker() -> dict[str, Any]:
        return app_builder_mgr.compile_apk_sync(
            slug=slug,
            app_name=app_name,
            package_id=package_id,
            version_name=version_name,
            mode=mode,
            progress_cb=_progress_cb,
        )

    task = asyncio.create_task(asyncio.to_thread(_worker))
    while True:
        if task.done() and queue.empty():
            break
        try:
            item = await asyncio.wait_for(queue.get(), timeout=0.25)
            if item is not None:
                yield item
        except asyncio.TimeoutError:
            continue

    meta = await task
    yield {"type": "compiled", "app": meta}


@app.post("/api/apps/build")
async def build_android_app(req: AppBuildRequest) -> StreamingResponse:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="App prompt cannot be empty.")

    async def event_stream():
        started = time.perf_counter()
        try:
            yield json.dumps({
                "type": "progress",
                "stage": "initializing",
                "percent": 4,
                "detail": "Checking Android SDK, JDK, and offline LLM engine…",
            }) + "\n"

            toolchain = app_builder_mgr.get_toolchain_status()
            if not toolchain["ready"]:
                raise RuntimeError(
                    f"Android build toolchain incomplete (JDK={toolchain['jdk_ready']}, SDK={toolchain['sdk_ready']})."
                )

            model_id = await _pick_chat_model_id(req.model)
            if not model_id:
                raise RuntimeError("No local .gguf or Ollama model found to generate app code.")

            pkg = app_builder_mgr.sanitize_package(req.package_id, req.app_name)
            slug = app_builder_mgr.sanitize_slug(req.app_name)
            accent = req.accent_hex.strip() or "#7c3aed"

            if req.mode == "webapp":
                sys_prompt = (
                    "You are SparkLocal Mobile App Architect. Output ONE complete, self-contained, production-grade mobile-first HTML5 application inside ONE ```html fenced code block. "
                    "CRITICAL RULES: "
                    "1) Single file ONLY: embed ALL CSS inside <style> and ALL JavaScript inside <script>. Zero external CDN links (must work 100% offline inside Android WebView!). "
                    f"2) Design for mobile phones: viewport meta tag (`width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no`), sleek dark/glass UI with primary accent {accent}, sticky header, smooth bottom navigation bar/tabs, large touch-friendly buttons (min-height 44px), and crisp typography. "
                    "3) Persist user data cleanly with `localStorage`. Include rich interactive features, realistic sample data, search/filter or multi-screen transitions where appropriate, and NO placeholders or '// TODO'. "
                    "4) You may call `if (window.SparkBridge) SparkBridge.toast('msg')` or `SparkBridge.shareText(title, body)` for native Android feedback. "
                    "5) Emit ONLY the ```html ... ``` block — no extra HTML/CSS/JS blocks or shell commands."
                )
            else:
                sys_prompt = (
                    "You are SparkLocal Senior Android Engineer. Output ONE complete, compilable pure Android SDK `MainActivity.java` inside ONE ```java fenced code block. "
                    "CRITICAL RULES FOR ZERO-DEPENDENCY COMPILATION: "
                    f"1) Package declaration MUST be `package {pkg};` and public class MUST be `public class MainActivity extends Activity`. "
                    "2) Use ONLY built-in `android.*` and `java.*` packages (`android.app.Activity`, `android.app.AlertDialog`, `android.content.SharedPreferences`, `android.graphics.Color`, `android.graphics.drawable.GradientDrawable`, `android.os.Bundle`, `android.text.InputType`, `android.util.TypedValue`, `android.view.Gravity`, `android.view.View`, `android.widget.*`). "
                    "3) NEVER import `androidx.*`, `com.google.*`, `R`, or XML layouts (`setContentView(R.layout...)` is FORBIDDEN) — build the complete polished mobile UI programmatically in Java! "
                    f"4) Use a rich modern mobile color scheme (dark background #0f172a, card surfaces #1e293b, accent {accent}, rounded GradientDrawable cards, proper padding/margins, ScrollView so nothing overflows, SharedPreferences persistence, Toast feedback). "
                    "5) Implement EVERY button listener, feature, and helper cleanly with zero syntax errors or placeholders."
                )

            if req.existing_code.strip():
                user_msg = (
                    f"App Name: {req.app_name}\nPackage: {pkg}\n\n"
                    f"EXISTING CODE TO UPDATE:\n```\n{req.existing_code.strip()}\n```\n\n"
                    f"USER REQUESTED CHANGES / NEW FEATURES:\n{prompt}\n\n"
                    "Return the COMPLETE updated single file with all existing working features preserved plus the requested changes."
                )
            else:
                user_msg = (
                    f"App Name: {req.app_name}\nPackage: {pkg}\n\n"
                    f"Build a complete, feature-rich Android mobile app for:\n{prompt}"
                )

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]

            yield json.dumps({
                "type": "progress",
                "stage": "generating_code",
                "percent": 10,
                "detail": f"Generating {'Mobile HTML5' if req.mode == 'webapp' else 'Native Android Java'} app code with offline AI…",
                "model": Path(model_id.removeprefix("gguf::")).name,
                "package_id": pkg,
                "toolchain": f"{toolchain['jdk_name']} · {toolchain['platform']}",
            }) + "\n"

            token_queue: asyncio.Queue[str] = asyncio.Queue()

            async def _on_tok(tok: str) -> None:
                await token_queue.put(tok)

            gen_task = asyncio.create_task(_run_llm_for_app(model_id, messages, req.num_ctx, _on_tok))
            tok_count = 0
            while not gen_task.done() or not token_queue.empty():
                try:
                    tok = await asyncio.wait_for(token_queue.get(), timeout=0.15)
                    tok_count += 1
                    pct = min(50, 10 + int(tok_count / 35))
                    yield json.dumps({
                        "type": "code_token",
                        "token": tok,
                        "percent": pct,
                        "tokens": tok_count,
                    }) + "\n"
                except asyncio.TimeoutError:
                    continue

            raw_llm_output = await gen_task
            code = _extract_fenced_app_code(raw_llm_output, req.mode)
            if not code or len(code) < 80:
                raise RuntimeError("Local AI returned incomplete app code. Try rephrasing or selecting Qwen2.5-7B.")

            max_attempts = 3 if req.mode == "native" else 1
            meta: dict[str, Any] | None = None
            last_err: Exception | None = None

            for attempt in range(1, max_attempts + 1):
                yield json.dumps({
                    "type": "progress",
                    "stage": "scaffolding" if attempt == 1 else "repairing_code",
                    "percent": 54,
                    "detail": (
                        "Scaffolding Android project, adaptive launcher icon & manifest…"
                        if attempt == 1
                        else f"Re-scaffolding repaired Java code (attempt {attempt}/{max_attempts})…"
                    ),
                }) + "\n"

                app_builder_mgr.scaffold_project(
                    app_name=req.app_name,
                    package_id=pkg,
                    version_name=req.version_name,
                    mode=req.mode,
                    accent_hex=accent,
                    allow_internet=req.allow_internet,
                    code=code,
                    prompt=prompt,
                )

                try:
                    async for ev in _compile_with_progress(
                        slug=slug,
                        app_name=req.app_name,
                        package_id=pkg,
                        version_name=req.version_name,
                        mode=req.mode,
                    ):
                        if ev.get("type") == "compiled":
                            meta = ev["app"]
                        else:
                            yield json.dumps(ev) + "\n"
                    last_err = None
                    break
                except Exception as comp_exc:
                    last_err = comp_exc
                    if attempt >= max_attempts or req.mode != "native":
                        raise
                    yield json.dumps({
                        "type": "progress",
                        "stage": "repairing_code",
                        "percent": 52,
                        "detail": f"Compiler caught an issue — auto-repairing Java code with local AI (attempt {attempt + 1}/{max_attempts})…",
                    }) + "\n"
                    repair_msgs = [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"Fix the Java compilation error below in MainActivity.java (`package {pkg};`, ONLY built-in `android.*` & `java.*` imports, NO `androidx` or `R.layout`).\n\n"
                                f"COMPILER ERROR:\n{str(comp_exc)[-1400:]}\n\n"
                                f"CURRENT CODE:\n```java\n{code}\n```\n\n"
                                "Output ONLY the full fixed ```java MainActivity.java``` code block."
                            ),
                        },
                    ]
                    repaired_raw = await _run_llm_for_app(model_id, repair_msgs, req.num_ctx, _on_tok)
                    while not token_queue.empty():
                        token_queue.get_nowait()
                    code = _extract_fenced_app_code(repaired_raw, "native")

            if meta is None:
                raise last_err or RuntimeError("APK compilation failed.")

            elapsed = round(time.perf_counter() - started, 1)
            yield json.dumps({
                "type": "done",
                "percent": 100,
                "elapsed_sec": elapsed,
                "app": meta,
                "code": code,
            }) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/api/apps/recompile")
async def recompile_android_app(req: AppRecompileRequest) -> StreamingResponse:
    if not req.code.strip():
        raise HTTPException(status_code=400, detail="Source code cannot be empty.")

    async def event_stream():
        started = time.perf_counter()
        try:
            pkg = app_builder_mgr.sanitize_package(req.package_id, req.app_name)
            slug = app_builder_mgr.sanitize_slug(req.app_name)
            yield json.dumps({
                "type": "progress",
                "stage": "scaffolding",
                "percent": 45,
                "detail": "Saving edited source code & AndroidManifest.xml…",
            }) + "\n"
            app_builder_mgr.scaffold_project(
                app_name=req.app_name,
                package_id=pkg,
                version_name=req.version_name,
                mode=req.mode,
                accent_hex=req.accent_hex,
                allow_internet=req.allow_internet,
                code=req.code,
            )
            meta = None
            async for ev in _compile_with_progress(
                slug=slug,
                app_name=req.app_name,
                package_id=pkg,
                version_name=req.version_name,
                mode=req.mode,
            ):
                if ev.get("type") == "compiled":
                    meta = ev["app"]
                else:
                    yield json.dumps(ev) + "\n"
            yield json.dumps({
                "type": "done",
                "percent": 100,
                "elapsed_sec": round(time.perf_counter() - started, 1),
                "app": meta,
                "code": req.code,
            }) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# === AI MODEL TRAINING STUDIO ===


@app.get("/api/train/state")
async def get_train_state() -> dict[str, Any]:
    st = train_mgr.load_state()
    return {
        **st,
        "runtime_ready": find_train_runtime() is not None,
        "base_models": train_mgr.base_models_status(),
        "adapters": train_mgr.list_adapters(),
        "gguf_models": llama_mgr.list_gguf_models(),
    }


@app.post("/api/train/settings")
async def update_train_settings(req: TrainSettingsRequest) -> dict[str, Any]:
    settings = train_mgr.update_settings(
        apply_trained_style=req.apply_trained_style,
        active_lora=req.active_lora,
        lora_scale=req.lora_scale,
    )
    return {"settings": settings}


@app.post("/api/train/rules")
async def add_train_rule(req: TrainRuleRequest) -> dict[str, Any]:
    if not req.instruction.strip():
        raise HTTPException(status_code=400, detail="Rule instruction cannot be empty.")
    item = train_mgr.add_rule(req.title, req.instruction, req.enabled)
    return {"rule": item}


@app.post("/api/train/rules/{rule_id}/toggle")
async def toggle_train_rule(rule_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    ok = train_mgr.toggle_rule(rule_id, bool(payload.get("enabled", True)))
    if not ok:
        raise HTTPException(status_code=404, detail="Rule not found.")
    return {"ok": True}


@app.delete("/api/train/rules/{rule_id}")
async def delete_train_rule(rule_id: str) -> dict[str, Any]:
    if not train_mgr.delete_rule(rule_id):
        raise HTTPException(status_code=404, detail="Rule not found.")
    return {"deleted": True}


@app.post("/api/train/examples")
async def add_train_example(req: TrainExampleRequest) -> dict[str, Any]:
    if not req.prompt.strip() or not req.response.strip():
        raise HTTPException(status_code=400, detail="Both user prompt and ideal answer are required.")
    item = train_mgr.add_sft_example(req.prompt, req.response, req.category, req.enabled)
    return {"example": item}


@app.delete("/api/train/examples/{ex_id}")
async def delete_train_example(ex_id: str) -> dict[str, Any]:
    if not train_mgr.delete_sft_example(ex_id):
        raise HTTPException(status_code=404, detail="Training example not found.")
    return {"deleted": True}


@app.post("/api/train/dpo")
async def add_train_dpo(req: TrainDpoRequest) -> dict[str, Any]:
    if not req.prompt.strip() or not req.chosen.strip() or not req.rejected.strip():
        raise HTTPException(status_code=400, detail="Prompt, Chosen answer, and Rejected answer are all required.")
    item = train_mgr.add_dpo_pair(req.prompt, req.chosen, req.rejected, req.enabled)
    return {"pair": item}


@app.delete("/api/train/dpo/{pair_id}")
async def delete_train_dpo(pair_id: str) -> dict[str, Any]:
    if not train_mgr.delete_dpo_pair(pair_id):
        raise HTTPException(status_code=404, detail="DPO pair not found.")
    return {"deleted": True}


@app.post("/api/train/import-jsonl")
async def import_train_jsonl(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = (await file.read()).decode("utf-8", errors="replace")
    sft_added = 0
    dpo_added = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("prompt") and obj.get("chosen") and obj.get("rejected"):
            train_mgr.add_dpo_pair(str(obj["prompt"]), str(obj["chosen"]), str(obj["rejected"]))
            dpo_added += 1
        elif isinstance(obj, dict) and isinstance(obj.get("messages"), list):
            u = next((m.get("content", "") for m in obj["messages"] if m.get("role") == "user"), "")
            a = next((m.get("content", "") for m in reversed(obj["messages"]) if m.get("role") == "assistant"), "")
            if u and a:
                train_mgr.add_sft_example(str(u), str(a), category="Imported")
                sft_added += 1
        elif isinstance(obj, dict):
            u = obj.get("prompt") or obj.get("instruction") or obj.get("question") or ""
            a = obj.get("response") or obj.get("output") or obj.get("answer") or ""
            if u and a:
                train_mgr.add_sft_example(str(u), str(a), category=str(obj.get("category") or "Imported"))
                sft_added += 1
    return {"sft_added": sft_added, "dpo_added": dpo_added}


@app.get("/api/train/export-jsonl")
async def export_train_jsonl() -> PlainTextResponse:
    st = train_mgr.load_state()
    active_rules = "\n".join(f"- {r['instruction']}" for r in st.get("rules", []) if r.get("enabled", True))
    lines = []
    for ex in st.get("sft_examples", []):
        msgs = []
        if active_rules:
            msgs.append({"role": "system", "content": active_rules})
        msgs.append({"role": "user", "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": ex["response"]})
        lines.append(json.dumps({"messages": msgs, "category": ex.get("category", "General")}, ensure_ascii=False))
    return PlainTextResponse(
        "\n".join(lines),
        media_type="application/jsonl",
        headers={"Content-Disposition": 'attachment; filename="sparklocal_sft_dataset.jsonl"'},
    )


@app.post("/api/train/generate-synthetic")
async def generate_synthetic_dataset(req: TrainSyntheticRequest) -> dict[str, Any]:
    topic = req.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic / domain description cannot be empty.")
    selected = await _pick_chat_model_id(req.model)
    if not selected:
        raise HTTPException(status_code=400, detail="No local .gguf or Ollama model found.")

    style_note = f"Answer style requirement: {req.style_goal.strip()}." if req.style_goal.strip() else "Give clear, accurate, well-structured answers matching the requested language/tone."
    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI Dataset Engineer creating high-quality Supervised Fine-Tuning (SFT) training pairs. "
                f"Generate exactly {req.count} diverse, realistic user questions and ideal gold-standard answers about the user's topic. "
                f"{style_note} "
                'Output ONLY valid JSON lines (one JSON object per line): {"prompt": "...", "response": "..."}. '
                "Use single quotes inside text instead of unescaped double quotes, and do not emit markdown fences."
            ),
        },
        {"role": "user", "content": f"Topic/Domain: {topic}\nCount: {req.count}"},
    ]

    async def _noop(_t: str) -> None:
        return None

    raw = await _run_llm_for_app(selected, messages, num_ctx=4096, token_cb=_noop)
    items: list[dict[str, Any]] = []

    # 1) Try full JSON array parse (strict=False handles literal newlines inside strings)
    m_arr = re.search(r"\[[\s\S]*\]", raw)
    if m_arr:
        try:
            parsed = json.loads(m_arr.group(0), strict=False)
            if isinstance(parsed, list):
                items = [x for x in parsed if isinstance(x, dict)]
        except Exception:
            pass

    # 2) Fallback: parse line-by-line JSON objects (JSONL)
    if not items:
        for line in raw.splitlines():
            s = line.strip().rstrip(",")
            if not (s.startswith("{") and s.endswith("}")):
                continue
            try:
                obj = json.loads(s, strict=False)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue

    # 3) Fallback: regex-extract prompt/response pairs if unescaped quotes appeared
    if not items:
        for pm in re.finditer(r'"prompt"\s*:\s*"([\s\S]*?)"\s*,\s*"response"\s*:\s*"([\s\S]*?)"\s*\}', raw):
            items.append({"prompt": pm.group(1), "response": pm.group(2)})

    if not items:
        raise HTTPException(status_code=500, detail="Model did not return parseable training pairs. Try again.")

    added = []
    for it in items:
        if isinstance(it, dict) and it.get("prompt") and it.get("response"):
            added.append(train_mgr.add_sft_example(str(it["prompt"]), str(it["response"]), category="Synthetic"))
    return {"added_count": len(added), "examples": added}


@app.post("/api/train/download-base")
async def download_train_base(req: TrainDownloadBaseRequest) -> StreamingResponse:
    bases = {b["id"]: b for b in train_mgr.base_models_status()}
    base = bases.get(req.base_id)
    if not base:
        raise HTTPException(status_code=400, detail=f"Unknown base model '{req.base_id}'.")

    async def event_stream():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _cb(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ev)

        def _job():
            try:
                train_mgr.run_worker_sync(["download_base", "--repo", base["repo"], "--dest", base["local_dir"]], _cb)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "error": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(_job))
        while True:
            ev = await q.get()
            if ev is None:
                break
            yield json.dumps(ev) + "\n"
        await task

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/api/train/start-lora")
async def start_lora_training(req: TrainStartLoraRequest) -> StreamingResponse:
    bases = {b["id"]: b for b in train_mgr.base_models_status()}
    base = bases.get(req.base_id)
    if not base:
        raise HTTPException(status_code=400, detail=f"Unknown base model '{req.base_id}'.")

    st = train_mgr.load_state()
    active_rules = "\n".join(f"- {r['instruction']}" for r in st.get("rules", []) if r.get("enabled", True))
    rows = []
    if req.algorithm == "dpo":
        for p in st.get("dpo_pairs", []):
            if p.get("enabled", True):
                rows.append({"system": active_rules, "prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]})
        if not rows:
            raise HTTPException(status_code=400, detail="Add at least 1 enabled DPO preference pair (Chosen vs Rejected) before starting DPO training.")
    else:
        for ex in st.get("sft_examples", []):
            if ex.get("enabled", True):
                rows.append({"system": active_rules, "prompt": ex["prompt"], "response": ex["response"]})
        for p in st.get("dpo_pairs", []):
            if p.get("enabled", True):
                rows.append({"system": active_rules, "prompt": p["prompt"], "response": p["chosen"]})
        if not rows:
            raise HTTPException(status_code=400, detail="Add at least 1 enabled SFT example (or DPO Chosen pair) before starting LoRA training.")

    async def event_stream():
        # Free all GPU VRAM before launching PyTorch CUDA backprop on 6 GB RTX 3050.
        if llama_mgr.is_running():
            llama_mgr.stop()
        await voice_mgr.unload_tts(gpu_only=True, free_all_vram=True)

        work_dir = USER_DATA_DIR / "data" / "tmp_train"
        work_dir.mkdir(parents=True, exist_ok=True)
        ds_path = work_dir / "dataset.jsonl"
        cfg_path = work_dir / "train_config.json"
        out_dir = USER_DATA_DIR / "data" / "lora_adapters"
        out_dir.mkdir(parents=True, exist_ok=True)

        ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "run_name": req.run_name,
                    "base_repo": base["repo"],
                    "base_family": base["id"],
                    "base_model_dir": base["local_dir"],
                    "dataset_path": str(ds_path),
                    "out_dir": str(out_dir),
                    "algorithm": req.algorithm,
                    "epochs": req.epochs,
                    "learning_rate": req.learning_rate,
                    "lora_r": req.lora_r,
                    "lora_alpha": req.lora_alpha,
                    "max_seq_len": req.max_seq_len,
                    "dpo_beta": req.dpo_beta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _cb(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ev)

        def _dl_cb(ev: dict[str, Any]) -> None:
            if ev.get("type") == "done":
                return
            if ev.get("type") == "progress":
                scaled = 2 + int((int(ev.get("percent", 0)) / 100.0) * 18)
                ev = {**ev, "percent": scaled}
            loop.call_soon_threadsafe(q.put_nowait, ev)

        def _job():
            try:
                if not base["downloaded"]:
                    train_mgr.run_worker_sync(["download_base", "--repo", base["repo"], "--dest", base["local_dir"]], _dl_cb)
                train_mgr.run_worker_sync(["train", "--config", str(cfg_path)], _cb)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "error": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(_job))
        while True:
            ev = await q.get()
            if ev is None:
                break
            yield json.dumps(ev) + "\n"
        await task

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/api/train/cancel")
async def cancel_train_job() -> dict[str, bool]:
    train_mgr.cancel()
    return {"ok": True}


@app.delete("/api/train/adapters/{filename}")
async def delete_train_adapter(filename: str) -> dict[str, Any]:
    if not train_mgr.delete_adapter(filename):
        raise HTTPException(status_code=404, detail="Adapter not found.")
    return {"deleted": True}


@app.post("/api/train/eval-compare")
async def eval_compare_models(req: TrainEvalCompareRequest) -> dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Test question cannot be empty.")
    selected = await _pick_chat_model_id(req.model)
    if not selected:
        raise HTTPException(status_code=400, detail="No local .gguf or Ollama model found.")

    base_msgs = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": prompt},
    ]
    trained_block = train_mgr.build_training_prompt_block(prompt, ignore_toggle=True)
    trained_sys = (
        "You are SparkLocal, a helpful AI assistant. Follow the user's trained answer behavior rules and aligned demonstration examples carefully."
        + (f"\n\n{trained_block}" if trained_block else "")
    )
    trained_msgs = [
        {"role": "system", "content": trained_sys},
        {"role": "user", "content": prompt},
    ]

    async def _run_one(msgs: list[dict[str, str]], use_lora: bool) -> str:
        fake_req = ChatRequest(model=selected, messages=[ChatMessage(role="user", content=prompt)], mode="chat", temperature=0.25, num_ctx=req.num_ctx)
        if selected.startswith("ollama::"):
            stream = _stream_ollama(selected.removeprefix("ollama::"), msgs, fake_req)
        else:
            m_path = Path(selected.removeprefix("gguf::"))
            lora_path, lora_scale = train_mgr.get_lora_for_model(m_path) if use_lora else (None, 1.0)
            await llama_mgr.ensure_model(m_path, num_ctx=req.num_ctx, lora_path=lora_path, lora_scale=lora_scale)
            stream = _stream_llama_cpp(msgs, fake_req)
        buf = []
        async for raw_line in stream:
            ev = json.loads(raw_line)
            if ev.get("type") == "token":
                buf.append(ev["token"])
            elif ev.get("type") == "error":
                raise HTTPException(status_code=500, detail=ev["error"])
        return "".join(buf).strip()

    base_ans = await _run_one(base_msgs, use_lora=False)
    trained_ans = await _run_one(trained_msgs, use_lora=True)
    return {"base_answer": base_ans, "trained_answer": trained_ans}
