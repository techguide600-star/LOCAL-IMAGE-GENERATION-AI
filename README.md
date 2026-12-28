# SparkLocal — 100% Offline AI Studio

A fully offline, GPU-accelerated Windows AI suite built with **FastAPI**, **llama.cpp**, **stable-diffusion.cpp**, **PyTorch CUDA**, and a 3D dark-glass desktop UI.

## Key Capabilities
- **Offline Chat & Local Document Q&A (RAG):** `Qwen2.5-7B-Instruct`, `Gemma-3-12B-IT`, and `Qwen2.5-1.5B-Instruct` (`.gguf` Vulkan via `llama-server.exe`), with Hinglish/Hindi tuning and PDF/DOCX/code indexing.
- **Photorealistic Image Studio (`1920×1080`):** `RealVisXL V5.0` (Lightning & Full), `FLUX.1-Krea-dev` real-human/scene refiner, localized `YuNet + RealVisXL` FaceDetailer, `4x-UltraSharp` upscaler, and live step-by-step previews.
- **Identity- & Structure-Preserving Image Editing:** `FLUX.1-Kontext-dev` + optional SDXL fast edit mode with interactive brush-mask inpainting.
- **Offline Song & Vocal Studio (15s–4m):** `ACE-Step-v1-3.5B` (style prompt + lyrics → full vocal & instrumental `.wav` tracks) in an isolated Python 3.12 CUDA runtime.
- **Real-Time Emotional Voice Chat:** Low-latency `Whisper CUDA` STT + `Kokoro-82M` / `Chatterbox` voice synthesis & cloning.
- **Offline Android App Builder (`📱 App`):** Generates source projects and compiles signed `.apk` packages offline via local JDK + Android SDK build-tools (`aapt2`, `d8`, `zipalign`, `apksigner`).
- **Industry AI Training Studio (`🎓 Train`):** Custom behavioral rules, SFT & DPO preference datasets, and live PyTorch CUDA LoRA fine-tuning exported directly to `.gguf` adapters.

## Project Structure
- `app.py` — FastAPI backend, streaming endpoints, RAG & prompt enhancement
- `engine.py` — `llama.cpp`, `sd.cpp`, Voice, Music, APK Builder & LoRA training managers
- `launcher.py` — Desktop WebView / tray controller & single-instance launcher
- `rag.py` — Local document chunking & TF-IDF retrieval
- `music_worker.py`, `voice_worker.py`, `train_worker.py` — Isolated CUDA workers
- `static/` — 3D dark-glass frontend (`index.html`, `styles.css`, `app.js`)
- `SparkLocal.spec` — PyInstaller bundle specification
- `installer.iss` & `installer_assets/` — Inno Setup 6.7.3 3D dark-glass `.exe` + `.bin` installer configuration

## Local Run (Development)
```powershell
pip install -r requirements.txt
python launcher.py
```

## Windows Installer Packaging
1. Build the standalone app bundle:
   ```powershell
   python -m PyInstaller --noconfirm SparkLocal.spec
   ```
2. Compile the 3D AI `.exe` + `.bin` installer via **Inno Setup 6.7+**:
   ```powershell
   iscc installer.iss
   ```
