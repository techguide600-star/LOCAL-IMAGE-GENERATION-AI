"""Runtime path resolution and embedded llama-server lifecycle manager."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import httpx


def get_bundle_dir() -> Path:
    """Directory containing PyInstaller-bundled assets (_internal or _MEIPASS)."""
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS)
        exe_dir = Path(sys.executable).resolve().parent
        internal = exe_dir / "_internal"
        return internal if internal.exists() else exe_dir
    return Path(__file__).resolve().parent


def get_install_root() -> Path:
    """Top-level directory of the installed application or source checkout."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_d_drive_root() -> Path | None:
    d_root = Path("D:/SparkLocal")
    if Path("D:/").exists():
        return d_root
    return None


def get_user_data_dir() -> Path:
    """Writable user data directory; prefers D:\\SparkLocal\\UserData when D: SSD exists."""
    d_root = get_d_drive_root()
    if d_root is not None:
        path = d_root / "UserData"
    elif getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        path = base / "SparkLocal"
    else:
        path = Path(__file__).resolve().parent
    (path / "data" / "uploads").mkdir(parents=True, exist_ok=True)
    (path / "data" / "images").mkdir(parents=True, exist_ok=True)
    (path / "data" / "music").mkdir(parents=True, exist_ok=True)
    (path / "data" / "voice_samples").mkdir(parents=True, exist_ok=True)
    (path / "data" / "voice_audio").mkdir(parents=True, exist_ok=True)
    (path / "data" / "apps").mkdir(parents=True, exist_ok=True)
    (path / "data" / "app_projects").mkdir(parents=True, exist_ok=True)
    (path / "data" / "lora_adapters").mkdir(parents=True, exist_ok=True)
    (path / "models" / "train_base").mkdir(parents=True, exist_ok=True)
    (path / "models" / "image").mkdir(parents=True, exist_ok=True)
    (path / "models" / "edit").mkdir(parents=True, exist_ok=True)
    (path / "models" / "music").mkdir(parents=True, exist_ok=True)
    (path / "models" / "voice").mkdir(parents=True, exist_ok=True)
    return path


def _search_roots() -> list[Path]:
    roots = [get_install_root(), get_bundle_dir(), get_user_data_dir()]
    d_root = get_d_drive_root()
    if d_root is not None:
        roots.append(d_root)
    return roots


def find_static_dir() -> Path:
    for candidate in (
        get_bundle_dir() / "static",
        get_install_root() / "_internal" / "static",
        get_install_root() / "static",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate static web UI directory.")


def find_llama_server() -> Path | None:
    for root in _search_roots():
        candidate = root / "runtime" / "llama" / "llama-server.exe"
        if candidate.exists():
            return candidate
    which = shutil.which("llama-server")
    return Path(which) if which else None


def find_sd_cli() -> Path | None:
    for root in _search_roots():
        candidate = root / "runtime" / "sd" / "sd-cli.exe"
        if candidate.exists():
            return candidate
    which = shutil.which("sd-cli")
    return Path(which) if which else None


def find_music_runtime() -> dict[str, Path] | None:
    for root in _search_roots():
        py = root / "runtime" / "music_venv" / "Scripts" / "python.exe"
        worker = None
        for wroot in (get_install_root(), get_bundle_dir(), Path(__file__).resolve().parent):
            cand = wroot / "music_worker.py"
            if cand.exists():
                worker = cand
                break
        if py.exists() and worker is not None:
            ace_repo = root / "runtime" / "ACE-Step"
            return {
                "python": py,
                "worker": worker,
                "ace_repo": ace_repo if ace_repo.exists() else Path(""),
            }
    return None


def find_voice_runtime() -> dict[str, Path] | None:
    for root in _search_roots():
        py = root / "runtime" / "voice_venv" / "Scripts" / "python.exe"
        worker = None
        for wroot in (get_install_root(), get_bundle_dir(), Path(__file__).resolve().parent):
            cand = wroot / "voice_worker.py"
            if cand.exists():
                worker = cand
                break
        if py.exists() and worker is not None:
            return {"python": py, "worker": worker}
    return None


def find_train_runtime() -> dict[str, Path] | None:
    for root in _search_roots():
        py = root / "runtime" / "music_venv" / "Scripts" / "python.exe"
        worker = None
        for wroot in (get_install_root(), get_bundle_dir(), Path(__file__).resolve().parent):
            cand = wroot / "train_worker.py"
            if cand.exists():
                worker = cand
                break
        if py.exists() and worker is not None:
            return {"python": py, "worker": worker}
    return None


class LlamaServerManager:
    """Manages a local llama-server.exe subprocess for 100% offline GGUF inference."""

    def __init__(self, port: int = 11435) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.process: subprocess.Popen[bytes] | None = None
        self.active_model_path: Path | None = None
        self.active_ctx: int = 4096
        self.active_lora_path: Path | None = None
        self.active_lora_scale: float = 1.0
        self._lock = asyncio.Lock()
        self.last_error: str | None = None
        self._cached_device: str | None = None
        self._device_probed: bool = False

    def list_gguf_models(self) -> list[dict[str, Any]]:
        seen: set[Path] = set()
        seen_names: set[str] = set()
        models: list[dict[str, Any]] = []
        search_dirs = [root / "models" for root in _search_roots()]
        for folder in search_dirs:
            if not folder.exists():
                continue
            for p in sorted(folder.glob("*.gguf")):
                resolved = p.resolve()
                fname_key = resolved.name.lower()
                if resolved in seen or fname_key in seen_names:
                    continue
                seen.add(resolved)
                seen_names.add(fname_key)
                size_gb = round(resolved.stat().st_size / (1024**3), 2)
                models.append(
                    {
                        "id": f"gguf::{resolved}",
                        "name": resolved.stem,
                        "filename": resolved.name,
                        "path": str(resolved),
                        "size_gb": size_gb,
                        "backend": "llama.cpp",
                    }
                )
        # Prefer stronger multilingual 7B models (e.g., Qwen2.5-7B) first as the default.
        models.sort(key=lambda m: ("qwen2.5-7b" not in m["name"].lower(), -m["size_gb"], m["name"].lower()))
        return models

    def import_gguf_model(self, source_path: Path) -> dict[str, Any]:
        if not source_path.exists() or source_path.suffix.lower() != ".gguf":
            raise ValueError("Please provide an existing .gguf model file.")
        dest_dir = get_user_data_dir() / "models"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / source_path.name
        if source_path.resolve() != dest.resolve():
            shutil.copy2(source_path, dest)
        return {
            "id": f"gguf::{dest.resolve()}",
            "name": dest.stem,
            "path": str(dest.resolve()),
            "size_gb": round(dest.stat().st_size / (1024**3), 2),
        }

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        if self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            finally:
                self.process = None
                self.active_model_path = None
                self.active_lora_path = None
                self.active_lora_scale = 1.0

    async def ensure_model(
        self,
        model_path: Path,
        num_ctx: int = 3072,
        lora_path: Path | None = None,
        lora_scale: float = 1.0,
    ) -> None:
        """Start or switch llama-server.exe to the requested GGUF model (and optional LoRA)."""
        resolved = model_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Model file not found: {resolved}")
        resolved_lora = lora_path.resolve() if lora_path and lora_path.exists() else None
        eff_scale = round(max(0.1, min(2.0, float(lora_scale))), 2)

        # Allow 7B with Q8_0 KV-cache up to 8192 ctx on 6 GB VRAM; cap 12B+ (>5.0 GiB) at 6144 ctx to fit 16 GB RAM smoothly.
        file_bytes = resolved.stat().st_size
        if file_bytes > 5_400_000_000:
            effective_ctx = min(num_ctx, 6144)
        elif file_bytes > 3_500_000_000:
            effective_ctx = min(num_ctx, 8192)
        else:
            effective_ctx = min(num_ctx, 16384)

        async with self._lock:
            if (
                self.is_running()
                and self.active_model_path == resolved
                and self.active_ctx >= effective_ctx
                and self.active_lora_path == resolved_lora
            ):
                if await self._is_healthy():
                    if resolved_lora is not None and abs(self.active_lora_scale - eff_scale) >= 0.01:
                        try:
                            async with httpx.AsyncClient(timeout=3.0) as client:
                                await client.post(f"{self.base_url}/lora-adapters", json=[{"id": 0, "scale": eff_scale}])
                            self.active_lora_scale = eff_scale
                        except Exception:
                            pass
                    return

            self.stop()
            exe = find_llama_server()
            if exe is None:
                raise RuntimeError("Bundled llama-server.exe was not found.")

            need_autofit = file_bytes > 5_400_000_000 or (file_bytes > 3_500_000_000 and effective_ctx > 6144)
            cmd = [
                str(exe),
                "-m",
                str(resolved),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                *(["-fit", "on"] if need_autofit else ["-ngl", "99", "-fit", "off"]),
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "-np",
                "1",
                "-c",
                str(effective_ctx),
            ]
            if not self._device_probed:
                self._cached_device = self._pick_best_device(exe)
                self._device_probed = True
            if self._cached_device:
                cmd.extend(["--device", self._cached_device])
            if resolved_lora is not None:
                cmd.extend(["--lora", str(resolved_lora)])
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            log_dir = get_user_data_dir() / "data"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(log_dir / "llama-server.log", "wb")

            self.last_error = None
            try:
                self.process = subprocess.Popen(
                    cmd,
                    cwd=str(exe.parent),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                )
            finally:
                log_file.close()
            self.active_model_path = resolved
            self.active_ctx = effective_ctx
            self.active_lora_path = resolved_lora
            self.active_lora_scale = eff_scale

            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    self.last_error = (log_dir / "llama-server.log").read_text(
                        encoding="utf-8", errors="replace"
                    )[-1200:]
                    raise RuntimeError(
                        f"Local GPU engine exited unexpectedly: {self.last_error}"
                    )
                if await self._is_healthy():
                    if resolved_lora is not None and abs(eff_scale - 1.0) >= 0.01:
                        try:
                            async with httpx.AsyncClient(timeout=3.0) as client:
                                await client.post(f"{self.base_url}/lora-adapters", json=[{"id": 0, "scale": eff_scale}])
                        except Exception:
                            pass
                    return
                await asyncio.sleep(0.1)

            raise TimeoutError("Timed out waiting for local llama-server to load model.")

    @staticmethod
    def _pick_best_device(exe: Path) -> str | None:
        """Prefer discrete NVIDIA/AMD Vulkan device over integrated GPU if multiple exist."""
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(
                [str(exe), "--list-devices"],
                cwd=str(exe.parent),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
                creationflags=flags,
            )
            for line in out.splitlines():
                stripped = line.strip()
                if stripped.startswith("Vulkan") and ":" in stripped:
                    dev_id, desc = stripped.split(":", 1)
                    upper = desc.upper()
                    if any(k in upper for k in ("NVIDIA", "GEFORCE", "RTX", "GTX", "RADEON RX")):
                        return dev_id.strip()
        except Exception:
            pass
        return None

    async def _is_healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(f"{self.base_url}/health")
                return r.status_code == 200
        except Exception:
            return False


IMAGE_MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".gguf"}


class ImageGenManager:
    """Manages offline image generation via bundled stable-diffusion.cpp (sd-cli.exe)."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.active_proc: subprocess.Popen[str] | None = None

    def list_models(self) -> list[dict[str, Any]]:
        seen: set[Path] = set()
        seen_names: set[str] = set()
        models: list[dict[str, Any]] = []
        search_dirs = [root / "models" / "image" for root in _search_roots()]
        for folder in search_dirs:
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMAGE_MODEL_EXTENSIONS:
                    continue
                if Path(f"{p}.aria2").exists():
                    continue
                resolved = p.resolve()
                fname_key = resolved.name.lower()
                if resolved in seen or fname_key in seen_names:
                    continue
                seen.add(resolved)
                seen_names.add(fname_key)
                models.append(
                    {
                        "id": str(resolved),
                        "name": resolved.stem,
                        "filename": resolved.name,
                        "size_gb": round(resolved.stat().st_size / (1024**3), 2),
                    }
                )
        # Prefer V5.0 Lightning first for fast photorealism, FLUX.1-Krea next for max realism, then V4/Full SDXL.
        def _rank(m: dict[str, Any]) -> tuple[int, str]:
            low = m["name"].lower()
            if "v5.0_lightning" in low:
                return (0, low)
            if "flux" in low:
                return (1, low)
            if "lightning" in low or "turbo" in low:
                return (2, low)
            return (3, low)

        models.sort(key=_rank)
        return models

    def import_model(self, source_path: Path) -> dict[str, Any]:
        if not source_path.exists() or source_path.suffix.lower() not in IMAGE_MODEL_EXTENSIONS:
            raise ValueError("Please provide an existing .safetensors, .ckpt, or .gguf image model.")
        dest_dir = get_user_data_dir() / "models" / "image"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / source_path.name
        if source_path.resolve() != dest.resolve():
            shutil.copy2(source_path, dest)
        return {
            "id": str(dest.resolve()),
            "name": dest.stem,
            "filename": dest.name,
            "size_gb": round(dest.stat().st_size / (1024**3), 2),
        }

    def find_face_detector(self) -> Path | None:
        """Locate OpenCV YuNet ONNX face detector for localized FaceDetailer refinement."""
        for root in _search_roots():
            cand = root / "models" / "face" / "face_detection_yunet_2023mar.onnx"
            if cand.is_file() and cand.stat().st_size > 50_000:
                return cand.resolve()
        return None

    def find_krea_model(self) -> Path | None:
        """Locate FLUX.1-Krea-dev checkpoint in models/image for real-human skin/lighting refinement."""
        for root in _search_roots():
            folder = root / "models" / "image"
            if not folder.exists():
                continue
            cands = sorted(folder.glob("*krea*.gguf")) + sorted(folder.glob("*krea*.safetensors"))
            for p in cands:
                if p.is_file() and not Path(f"{p}.aria2").exists():
                    return p.resolve()
        return None

    def find_flux_encoders(self) -> dict[str, Path] | None:
        """Locate shared FLUX encoders (T5XXL + CLIP-L + AE VAE) across model roots."""
        search_dirs: list[Path] = []
        for root in _search_roots():
            search_dirs.append(root / "models" / "edit")
            search_dirs.append(root / "models" / "image")
        t5xxl: Path | None = None
        clip_l: Path | None = None
        vae: Path | None = None
        for d in search_dirs:
            if not d.exists():
                continue
            if t5xxl is None:
                cands = sorted(d.glob("t5-v1_1-xxl-encoder-*.gguf"))
                if cands:
                    t5xxl = cands[0].resolve()
            if clip_l is None and (d / "clip_l.safetensors").exists():
                clip_l = (d / "clip_l.safetensors").resolve()
            if vae is None and (d / "ae.safetensors").exists():
                vae = (d / "ae.safetensors").resolve()
        if t5xxl and clip_l and vae:
            return {"t5xxl": t5xxl, "clip_l": clip_l, "vae": vae}
        return None

    def find_kontext_bundle(self) -> dict[str, Path] | None:
        """Locate FLUX.1-Kontext-dev GGUF + T5XXL + CLIP-L + AE VAE across model roots."""
        edit_dirs = [root / "models" / "edit" for root in _search_roots()]
        diffusion: Path | None = None
        t5xxl: Path | None = None
        clip_l: Path | None = None
        vae: Path | None = None

        for d in edit_dirs:
            if not d.exists():
                continue
            if diffusion is None:
                cands = sorted(d.glob("flux1-kontext-dev-*.gguf"))
                if cands:
                    diffusion = cands[0].resolve()
            if t5xxl is None:
                cands = sorted(d.glob("t5-v1_1-xxl-encoder-*.gguf"))
                if cands:
                    t5xxl = cands[0].resolve()
            if clip_l is None and (d / "clip_l.safetensors").exists():
                clip_l = (d / "clip_l.safetensors").resolve()
            if vae is None and (d / "ae.safetensors").exists():
                vae = (d / "ae.safetensors").resolve()

        if diffusion and t5xxl and clip_l and vae:
            return {
                "diffusion": diffusion,
                "t5xxl": t5xxl,
                "clip_l": clip_l,
                "vae": vae,
            }
        return None

    def list_edit_models(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        bundle = self.find_kontext_bundle()
        if bundle:
            total_gb = round(sum(p.stat().st_size for p in bundle.values()) / (1024**3), 2)
            items.append(
                {
                    "id": f"kontext::{bundle['diffusion']}",
                    "name": f"FLUX.1-Kontext-dev ({bundle['diffusion'].stem.split('-')[-1]}) [Identity Preserving]",
                    "filename": bundle["diffusion"].name,
                    "size_gb": total_gb,
                    "kind": "kontext",
                }
            )
        for m in self.list_models():
            items.append({**m, "kind": "sd_img2img"})
        return items

    @staticmethod
    def _encode_preview_data_url(preview_path: Path) -> str | None:
        """Read intermediate preview PNG and encode as a lightweight JPEG data URL."""
        import base64
        import io
        from PIL import Image

        try:
            with Image.open(preview_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=78)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"
        except Exception:
            return None

    def _run_sd_cli_with_progress(
        self,
        *,
        exe: Path,
        cmd: list[str],
        model_name: str,
        resolution: str,
        base_steps: int,
        has_hires: bool,
        hires_steps: int,
        preview_path: Path | None,
        on_progress: Callable[[dict[str, Any]], None] | None,
        percent_range: tuple[int, int] = (2, 98),
        pass_mode: str = "generate",
    ) -> tuple[int, str]:
        """Run sd-cli.exe and emit structured real-time progress events from stdout & preview frames."""
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._cancelled = False
        proc = subprocess.Popen(
            cmd,
            cwd=str(exe.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=flags,
        )
        self.active_proc = proc
        started = time.perf_counter()
        tail_lines: list[str] = []
        p_lo, p_hi = percent_range
        p_span = max(1, p_hi - p_lo)
        phase = "upscale" if pass_mode == "upscale" else "init"
        pass_idx = 0
        percent = p_lo
        cur_step = 0
        tot_steps = base_steps
        stage = "Refining Image Details..." if pass_mode == "upscale" else "Initializing AI Model..."
        last_prev_mtime = 0

        def _scale_pct(frac: float) -> int:
            return p_lo + int(p_span * max(0.0, min(1.0, frac)))

        def _emit(detail: str, include_preview: bool = False) -> None:
            if not on_progress:
                return
            nonlocal last_prev_mtime
            preview_url = None
            if include_preview and preview_path is not None and preview_path.exists():
                try:
                    mtime = preview_path.stat().st_mtime_ns
                    if mtime != last_prev_mtime:
                        preview_url = self._encode_preview_data_url(preview_path)
                        if preview_url:
                            last_prev_mtime = mtime
                except Exception:
                    pass
            ev: dict[str, Any] = {
                "percent": max(0, min(99, percent)),
                "stage": stage,
                "detail": detail,
                "step": cur_step,
                "total_steps": tot_steps,
                "pass_name": phase,
                "model": model_name,
                "resolution": resolution,
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
            if preview_url:
                ev["preview_data_url"] = preview_url
            on_progress(ev)

        _emit(
            "Upscaling image with 4x-UltraSharp neural network..."
            if pass_mode == "upscale"
            else "Starting local RTX GPU inference engine..."
        )

        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        buf = ""
        bar_re = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\b")
        steps_re = re.compile(r"steps=(\d+)")

        def _handle_line(line: str) -> None:
            nonlocal phase, pass_idx, percent, cur_step, tot_steps, stage
            if not line:
                return
            tail_lines.append(line)
            if len(tail_lines) > 50:
                tail_lines.pop(0)
            low = line.lower()

            if pass_mode == "upscale":
                if "upscaling from" in low:
                    stage = "Refining Image Details..."
                    percent = max(percent, _scale_pct(0.05))
                    _emit(line)
                    return
                if "upscale completed" in low or "save result image" in low:
                    stage = "Finalizing Image..."
                    percent = max(percent, _scale_pct(0.98))
                    _emit(line)
                    return
                m_bar = bar_re.search(line)
                if m_bar:
                    cur_v = int(m_bar.group(1))
                    tot_v = max(1, int(m_bar.group(2)))
                    cur_step = cur_v
                    tot_steps = tot_v
                    percent = max(percent, _scale_pct(0.08 + 0.88 * (cur_v / tot_v)))
                    _emit(f"Neural 4x upscale tile {cur_v}/{tot_v}")
                return

            if "detected model family" in low:
                stage = "Initializing AI Model..."
                percent = max(percent, _scale_pct(0.03))
                _emit(line)
                return

            if "loading " in low and "tensors" in low:
                if pass_idx >= (2 if has_hires else 1):
                    phase = "vae_load"
                    stage = "Decoding Image..."
                    percent = max(percent, _scale_pct(0.90))
                    _emit(line)
                elif has_hires and pass_idx == 1:
                    phase = "hires_prep"
                    stage = "Refining Image Details..."
                    percent = max(percent, _scale_pct(0.65))
                    _emit("Preparing HiRes upscaled latents...")
                elif pass_idx == 0:
                    phase = "loading"
                    stage = "Loading Model into GPU..."
                    percent = max(percent, _scale_pct(0.06))
                    _emit(line)
                return

            if "loading tensors completed" in low and phase == "vae_load":
                phase = "vae_decode"
                stage = "Decoding Image..."
                percent = max(percent, _scale_pct(0.91))
                _emit("Decoding image tiles via GPU VAE...")
                return

            if "encode_prompt completed" in low:
                if pass_idx == 0:
                    phase = "prompt"
                    stage = "Processing Your Prompt..."
                    percent = max(percent, _scale_pct(0.16))
                    _emit(line)
                return

            if "get_sigmas" in low or "running in " in low:
                if pass_idx == 0 and phase in ("init", "loading", "prompt"):
                    phase = "latents"
                    stage = "Preparing Image Latents..."
                    percent = max(percent, _scale_pct(0.18))
                    _emit(line)
                return

            if "sampling started" in low:
                pass_idx += 1
                m_s = steps_re.search(line)
                reported_tot = int(m_s.group(1)) if m_s else (hires_steps if pass_idx >= 2 else base_steps)
                cur_step = 0
                tot_steps = max(1, reported_tot)
                if pass_idx >= 2 and has_hires:
                    phase = "sampling_hires"
                    stage = "Refining Image Details..."
                    percent = max(percent, _scale_pct(0.66))
                else:
                    phase = "sampling_base"
                    stage = "Generating Image..."
                    percent = max(percent, _scale_pct(0.20))
                _emit(line)
                return

            if "sample completed" in low:
                if pass_idx == 1 and has_hires:
                    phase = "hires_prep"
                    percent = max(percent, _scale_pct(0.65))
                    stage = "Refining Image Details..."
                    _emit("Base pass complete; starting HiRes detail pass...", include_preview=True)
                else:
                    phase = "vae_load"
                    percent = max(percent, _scale_pct(0.90))
                    stage = "Decoding Image..."
                    _emit("Sampling complete; preparing VAE decoder...", include_preview=True)
                return

            if "save result image" in low or ("vae_decode completed" in low and pass_idx >= (2 if has_hires else 1)):
                phase = "saving"
                stage = "Finalizing Image..."
                percent = max(percent, _scale_pct(0.99))
                _emit(line, include_preview=True)
                return

            m_bar = bar_re.search(line)
            if m_bar:
                cur_v = int(m_bar.group(1))
                tot_v = max(1, int(m_bar.group(2)))
                frac = min(1.0, max(0.0, cur_v / tot_v))
                if phase == "loading":
                    percent = max(percent, _scale_pct(0.06 + 0.08 * frac))
                    _emit(f"Loading tensors: {cur_v}/{tot_v}")
                elif phase == "sampling_base":
                    cur_step = cur_v
                    tot_steps = tot_v
                    span_f = 0.45 if has_hires else 0.70
                    percent = max(percent, _scale_pct(0.20 + span_f * frac))
                    _emit(f"Step {cur_v}/{tot_v}", include_preview=True)
                elif phase == "sampling_hires":
                    cur_step = cur_v
                    tot_steps = tot_v
                    percent = max(percent, _scale_pct(0.66 + 0.24 * frac))
                    _emit(f"HiRes step {cur_v}/{tot_v}", include_preview=True)
                elif phase == "vae_decode":
                    percent = max(percent, _scale_pct(0.91 + 0.08 * frac))
                    _emit(f"Decoding VAE tile {cur_v}/{tot_v}")
                return

        while True:
            chunk = os.read(fd, 512)
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
            while True:
                idx_r = buf.find("\r")
                idx_n = buf.find("\n")
                cuts = [i for i in (idx_r, idx_n) if i != -1]
                if not cuts:
                    break
                cut = min(cuts)
                line = buf[:cut].strip()
                buf = buf[cut + 1 :]
                _handle_line(line)

        if buf.strip():
            _handle_line(buf.strip())

        code = proc.wait()
        self.active_proc = None
        return code, "\n".join(tail_lines)

    async def generate_kontext_edit(
        self,
        *,
        prompt: str,
        init_image_bytes: bytes,
        mask_image_bytes: bytes | None = None,
        width: int = 1920,
        height: int = 1080,
        steps: int = 12,
        guidance: float = 2.5,
        seed: int = -1,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run structure- & face-preserving image editing with FLUX.1-Kontext-dev."""
        import io
        from PIL import Image, ImageFilter, ImageOps

        exe = find_sd_cli()
        if exe is None:
            raise RuntimeError("Bundled sd-cli.exe was not found.")
        bundle = self.find_kontext_bundle()
        if not bundle:
            raise FileNotFoundError("FLUX.1-Kontext-dev model bundle was not found in models/edit.")

        img_dir = get_user_data_dir() / "data" / "images"
        tmp_dir = get_user_data_dir() / "data" / "tmp_edit"
        img_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        out_name = f"img_{stamp}_{ms:03d}.png"
        out_path = img_dir / out_name

        # Run Kontext diffusion at ~1 MP matching target aspect ratio, then fit cleanly to target (e.g. 1920x1080)
        sd_w, sd_h = self._base_hires_dims(width, height)

        init_im = Image.open(io.BytesIO(init_image_bytes)).convert("RGB")
        fitted_ref = ImageOps.fit(init_im, (sd_w, sd_h), method=Image.Resampling.LANCZOS)
        ref_path = tmp_dir / f"ref_{stamp}_{ms:03d}.png"
        fitted_ref.save(ref_path, format="PNG")

        mask_path: Path | None = None
        if mask_image_bytes is not None:
            m_im = Image.open(io.BytesIO(mask_image_bytes)).convert("L")
            mask_path = tmp_dir / f"kmask_{stamp}_{ms:03d}.png"
            m_im.save(mask_path, format="PNG")

        dev = self._pick_vulkan_device(exe) or "vulkan0"
        prev_path = tmp_dir / f"prev_{stamp}_{ms:03d}.png"
        cmd = [
            str(exe),
            "--diffusion-model",
            str(bundle["diffusion"]),
            "--clip_l",
            str(bundle["clip_l"]),
            "--t5xxl",
            str(bundle["t5xxl"]),
            "--vae",
            str(bundle["vae"]),
            "-r",
            str(ref_path),
            "-p",
            prompt,
            "-W",
            str(sd_w),
            "-H",
            str(sd_h),
            "--steps",
            str(steps),
            "--cfg-scale",
            "1.0",
            "--guidance",
            str(guidance),
            "--sampling-method",
            "euler",
            "--scheduler",
            "discrete",
            "-s",
            str(seed),
            "--backend",
            f"te=cpu,diffusion={dev},vae={dev}",
            "--offload-to-cpu",
            "--vae-tiling",
            "--preview",
            "proj",
            "--preview-path",
            str(prev_path),
            "--preview-interval",
            "1",
            "-o",
            str(out_path),
        ]

        async with self._lock:
            started = time.perf_counter()

            try:
                code, log_tail = await asyncio.to_thread(
                    self._run_sd_cli_with_progress,
                    exe=exe,
                    cmd=cmd,
                    model_name=bundle["diffusion"].stem,
                    resolution=f"{width}×{height}",
                    base_steps=steps,
                    has_hires=False,
                    hires_steps=0,
                    preview_path=prev_path,
                    on_progress=on_progress,
                )
                elapsed = round(time.perf_counter() - started, 1)

                if getattr(self, "_cancelled", False):
                    raise RuntimeError("Image editing was cancelled.")
                if code != 0 or not out_path.exists():
                    raise RuntimeError(f"Kontext edit failed (exit {code}): {log_tail[-600:]}")

                if on_progress:
                    on_progress(
                        {
                            "percent": 99,
                            "stage": "Finalizing Image...",
                            "detail": "Fitting final resolution & compositing...",
                            "step": steps,
                            "total_steps": steps,
                            "pass_name": "saving",
                            "model": bundle["diffusion"].stem,
                            "resolution": f"{width}×{height}",
                            "elapsed_sec": elapsed,
                        }
                    )

                self._fit_exact_size(out_path, width, height)

                if mask_path is not None:
                    orig_full = ImageOps.fit(init_im, (width, height), method=Image.Resampling.LANCZOS)
                    with Image.open(out_path) as gen_im, Image.open(mask_path) as m_im:
                        gen_rgb = gen_im.convert("RGB")
                        soft_mask = (
                            m_im.convert("L")
                            .resize((width, height), Image.Resampling.BILINEAR)
                            .filter(ImageFilter.GaussianBlur(radius=3))
                        )
                        Image.composite(gen_rgb, orig_full, soft_mask).save(out_path, format="PNG")
            finally:
                ref_path.unlink(missing_ok=True)
                prev_path.unlink(missing_ok=True)
                if mask_path is not None:
                    mask_path.unlink(missing_ok=True)

            meta = {
                "filename": out_name,
                "prompt": prompt,
                "negative_prompt": "",
                "model": bundle["diffusion"].stem,
                "mode": "kontext",
                "width": width,
                "height": height,
                "steps": steps,
                "cfg_scale": guidance,
                "sampling_method": "euler",
                "scheduler": "discrete",
                "seed": seed,
                "elapsed_sec": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {
                **meta,
                "url": f"/api/image/file/{out_name}",
            }

    def list_gallery(self) -> list[dict[str, Any]]:
        img_dir = get_user_data_dir() / "data" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for png in sorted(img_dir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = png.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            items.append(
                {
                    "filename": png.name,
                    "url": f"/api/image/file/{png.name}",
                    "prompt": meta.get("prompt", ""),
                    "model": meta.get("model", ""),
                    "width": meta.get("width", 0),
                    "height": meta.get("height", 0),
                    "steps": meta.get("steps", 0),
                    "seed": meta.get("seed", -1),
                    "elapsed_sec": meta.get("elapsed_sec"),
                    "created_at": meta.get("created_at", ""),
                }
            )
        return items

    def delete_image(self, filename: str) -> bool:
        safe_name = Path(filename).name
        img_path = get_user_data_dir() / "data" / "images" / safe_name
        if not img_path.exists():
            return False
        img_path.unlink(missing_ok=True)
        img_path.with_suffix(".json").unlink(missing_ok=True)
        return True

    def stop(self) -> None:
        self._cancelled = True
        if self.active_proc is not None and self.active_proc.poll() is None:
            try:
                self.active_proc.terminate()
                self.active_proc.wait(timeout=3)
            except Exception:
                try:
                    self.active_proc.kill()
                except Exception:
                    pass
            finally:
                self.active_proc = None

    @staticmethod
    def _pick_vulkan_device(exe: Path) -> str | None:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(
                [str(exe), "--list-devices"],
                cwd=str(exe.parent),
                stderr=subprocess.STDOUT,
                text=True,
                timeout=4,
                creationflags=flags,
            )
            for line in out.splitlines():
                stripped = line.strip()
                if stripped.startswith("Vulkan") and "\t" in stripped:
                    dev_id, desc = stripped.split("\t", 1)
                    upper = desc.upper()
                    if any(k in upper for k in ("NVIDIA", "GEFORCE", "RTX", "GTX", "RADEON RX")):
                        return dev_id.strip().lower()
        except Exception:
            pass
        return None

    @staticmethod
    def _snap_dim(val: int, mult: int = 64) -> int:
        return max(256, int(round(val / mult) * mult))

    @staticmethod
    def find_upscaler_model() -> Path | None:
        for root in _search_roots():
            for name in ("4x-UltraSharp.pth", "RealESRGAN_x4plus.pth", "RealESRGAN_x4.pth"):
                cand = root / "models" / "upscalers" / name
                if cand.exists():
                    return cand.resolve()
        return None

    @staticmethod
    def _base_hires_dims(target_w: int, target_h: int, max_base: int = 1280) -> tuple[int, int]:
        """Choose SDXL-native base dimensions preserving aspect ratio before HiRes/ESRGAN upscale."""
        scale = min(max_base / target_w, max_base / target_h, 1.0)
        bw = max(512, int((target_w * scale) // 64) * 64)
        bh = max(512, int((target_h * scale) // 64) * 64)
        return bw, bh

    @staticmethod
    def _fit_exact_size(img_path: Path, target_w: int, target_h: int) -> None:
        from PIL import Image, ImageOps

        with Image.open(img_path) as im:
            if im.size != (target_w, target_h):
                fitted = ImageOps.fit(im.convert("RGB"), (target_w, target_h), method=Image.Resampling.LANCZOS)
                fitted.save(img_path, format="PNG")

    _HUMAN_PROMPT_RE = re.compile(
        r"\b(girl|boy|woman|man|lady|gentleman|person|people|portrait|selfie|face|bride|groom|model|actor|actress|kid|child|baby|couple|friends|ladki|ladka|aurat|aadmi|baccha|dulhan)\b"
    )
    _ART_STYLE_RE = re.compile(
        r"\b(painting|oil painting|watercolor|acrylic|pastel|illustration|anime|cartoon|manga|sketch|charcoal|comic|3d render|cgi|pixel art|concept art|digital art|fantasy art)\b"
    )

    @classmethod
    def _condition_photographic_prompt(cls, prompt: str) -> tuple[str, bool]:
        """Condition bare human or landscape/scene prompts with realistic DSLR/optical cues so SDXL avoids painterly HDR drift."""
        low = prompt.lower()
        is_human = bool(cls._HUMAN_PROMPT_RE.search(low))
        words = prompt.split()
        if cls._ART_STYLE_RE.search(low):
            return prompt, is_human

        if not is_human:
            if len(words) >= 18:
                return prompt, False
            enriched = prompt.rstrip(" ,.")
            if not any(k in low for k in ("photo", "photograph", "dslr", "lens", "mm", "camera", "candid", "shot")):
                enriched = f"{enriched}, candid natural photograph, 35mm DSLR lens"
            if not any(k in low for k in ("texture", "detail", "grain", "sharp")):
                enriched = f"{enriched}, crisp organic micro-texture"
            if not any(k in low for k in ("light", "sun", "sunset", "sunrise", "night", "golden hour", "morning", "daylight", "cloud")):
                enriched = f"{enriched}, natural daylight"
            if "dynamic range" not in low:
                enriched = f"{enriched}, realistic natural lighting and dynamic range"
            return enriched, False

        if len(words) >= 18:
            return prompt, True

        back_or_side = any(
            k in low
            for k in (
                "from behind",
                "back view",
                "facing away",
                "rear view",
                "backside",
                "silhouette",
                "side profile",
                "side view",
            )
        )
        has_camera = any(
            k in low
            for k in (
                "facing camera",
                "looking at camera",
                "eye contact",
                "front view",
                "three-quarter",
                "3/4",
            )
        )
        enriched = prompt.rstrip(" ,.")
        if not back_or_side and not has_camera:
            enriched = f"{enriched}, facing camera"
        if "skin" not in low:
            enriched = f"{enriched}, natural realistic skin texture, clear eyes"
        if not any(k in low for k in ("pose", "posture", "candid", "relaxed", "walking", "sitting", "leaning")):
            enriched = f"{enriched}, relaxed candid posture"
        if not any(k in low for k in ("light", "sun", "night", "golden hour", "sunset", "morning", "flash", "studio")):
            enriched = f"{enriched}, natural daylight"
        if not any(k in low for k in ("mm", "dslr", "lens", "photo", "3d", "anime", "painting", "cartoon")):
            enriched = f"{enriched}, 50mm DSLR photograph"
        return enriched, True

    @classmethod
    def _condition_human_portrait_prompt(cls, prompt: str) -> tuple[str, bool]:
        return cls._condition_photographic_prompt(prompt)

    async def generate(
        self,
        *,
        model_path: Path,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1920,
        height: int = 1080,
        steps: int = 6,
        cfg_scale: float = 2.0,
        sampling_method: str = "dpm++2m_sde",
        scheduler: str = "karras",
        seed: int = -1,
        init_image_bytes: bytes | None = None,
        mask_image_bytes: bytes | None = None,
        strength: float = 0.55,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        exe = find_sd_cli()
        if exe is None:
            raise RuntimeError("Bundled sd-cli.exe was not found.")
        resolved_model = model_path.resolve()
        if not resolved_model.exists():
            raise FileNotFoundError(f"Image model not found: {resolved_model}")

        img_dir = get_user_data_dir() / "data" / "images"
        tmp_dir = get_user_data_dir() / "data" / "tmp_edit"
        img_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        out_name = f"img_{stamp}_{ms:03d}.png"
        out_path = img_dir / out_name

        dev = self._pick_vulkan_device(exe) or "vulkan0"
        model_low = resolved_model.stem.lower()
        is_flux = "flux" in model_low
        is_fast_distilled = any(k in model_low for k in ("lightning", "turbo", "lcm"))
        flux_enc: dict[str, Path] | None = None
        effective_prompt, is_human = (
            self._condition_photographic_prompt(prompt)
            if init_image_bytes is None
            else (prompt, False)
        )

        if is_flux:
            flux_enc = self.find_flux_encoders()
            if not flux_enc:
                raise FileNotFoundError("Shared FLUX encoders (t5xxl, clip_l, ae.safetensors) were not found in models/edit.")
            if scheduler in ("sgm_uniform", "karras"):
                scheduler = "simple"
            if sampling_method == "dpm++2m_sde":
                sampling_method = "euler"
            if steps < 12:
                steps = 20
            if cfg_scale < 2.2 or cfg_scale > 6.0:
                cfg_scale = 3.5
        elif init_image_bytes is None:
            if is_fast_distilled:
                # RealVisXL Lightning checkpoints are distilled for sgm_uniform + dpm++2m at low CFG (1.5-2.0);
                # forcing karras + dpm++2m_sde creates over-contrasted oil-painting artifacts on landscapes and surfaces.
                if scheduler in ("", "karras"):
                    scheduler = "sgm_uniform"
                if sampling_method == "dpm++2m_sde":
                    sampling_method = "dpm++2m"
            else:
                # Full RealVisXL (non-Lightning) yields cleanest natural texture on Karras with 22+ steps.
                if scheduler == "sgm_uniform":
                    scheduler = "karras"
                if steps < 18:
                    steps = 22
                if cfg_scale < 3.5:
                    cfg_scale = 4.5

        upscaler_path = self.find_upscaler_model()
        want_hd = (init_image_bytes is None) and (width > 1024 or height > 1024)
        use_esrgan_upscale = want_hd and (upscaler_path is not None)
        use_hires = want_hd and (not use_esrgan_upscale) and (width > 1344 or height > 1344)

        init_path: Path | None = None
        mask_path: Path | None = None
        orig_for_composite: Path | None = None
        base_out_path = tmp_dir / f"base_{stamp}_{ms:03d}.png" if use_esrgan_upscale else out_path

        if init_image_bytes is not None:
            import io
            from PIL import Image, ImageOps

            # For direct img2img / inpainting, snap SD dimensions to multiple of 16
            sd_w = max(256, (width + 8) // 16 * 16)
            sd_h = max(256, (height + 8) // 16 * 16)
            init_im = Image.open(io.BytesIO(init_image_bytes)).convert("RGB")
            fitted_init = ImageOps.fit(init_im, (sd_w, sd_h), method=Image.Resampling.LANCZOS)
            init_path = tmp_dir / f"init_{stamp}_{ms:03d}.png"
            fitted_init.save(init_path, format="PNG")
            orig_for_composite = init_path

            if mask_image_bytes is not None:
                m_im = Image.open(io.BytesIO(mask_image_bytes)).convert("L")
                if m_im.size != (sd_w, sd_h):
                    m_im = m_im.resize((sd_w, sd_h), Image.Resampling.BILINEAR)
                mask_path = tmp_dir / f"mask_{stamp}_{ms:03d}.png"
                m_im.save(mask_path, format="PNG")
        elif use_esrgan_upscale:
            # Generate at SDXL-native ~1 MP (e.g. 1280x704 for 16:9) for sharp photorealistic detail.
            sd_w, sd_h = self._base_hires_dims(width, height, max_base=1280)
        elif use_hires:
            sd_w, sd_h = self._base_hires_dims(width, height, max_base=1280)
        else:
            sd_w, sd_h = width, height

        prev_path = tmp_dir / f"prev_{stamp}_{ms:03d}.png"
        if is_flux and flux_enc is not None:
            cmd = [
                str(exe),
                "--diffusion-model",
                str(resolved_model),
                "--clip_l",
                str(flux_enc["clip_l"]),
                "--t5xxl",
                str(flux_enc["t5xxl"]),
                "--vae",
                str(flux_enc["vae"]),
                "-p",
                effective_prompt,
                "-W",
                str(sd_w),
                "-H",
                str(sd_h),
                "--steps",
                str(steps),
                "--cfg-scale",
                "1.0",
                "--guidance",
                str(cfg_scale),
                "--sampling-method",
                sampling_method,
                "--scheduler",
                scheduler,
                "-s",
                str(seed),
                "--backend",
                f"te=cpu,diffusion={dev},vae={dev}",
                "--offload-to-cpu",
                "--vae-tiling",
                "--vae-tile-size",
                "512x512",
                "--preview",
                "proj",
                "--preview-path",
                str(prev_path),
                "--preview-interval",
                "1",
                "-o",
                str(base_out_path),
            ]
        else:
            cmd = [
                str(exe),
                "-m",
                str(resolved_model),
                "-p",
                effective_prompt,
                "-n",
                negative_prompt,
                "-W",
                str(sd_w),
                "-H",
                str(sd_h),
                "--steps",
                str(steps),
                "--cfg-scale",
                str(cfg_scale),
                "--sampling-method",
                sampling_method,
                "--scheduler",
                scheduler,
                "-s",
                str(seed),
                "--backend",
                f"te=cpu,diffusion={dev},vae={dev}",
                "--preview",
                "proj",
                "--preview-path",
                str(prev_path),
                "--preview-interval",
                "1",
                "-o",
                str(base_out_path),
            ]
            # Only enable tiled VAE when larger than 1 MP so 1280x704 faces decode seamlessly in one pass.
            if sd_w * sd_h > 1_048_576:
                cmd.extend(["--vae-tiling", "--vae-tile-size", "768x768"])
            # Skip --offload-to-cpu when the diffusion checkpoint fits inside 6 GB VRAM (~3x-5x faster).
            if resolved_model.stat().st_size > 5_400_000_000:
                cmd.append("--offload-to-cpu")

        # Note: Do NOT enable --cache-mode ucache on SDXL/Lightning — skipping UNet steps causes
        # heavy smeared/painterly artifacts and horizontal scanline banding.

        hires_steps = max(2, steps // 2) if use_hires else 0
        if init_path is not None:
            cmd.extend(["-i", str(init_path), "--strength", str(strength)])
            if mask_path is not None:
                cmd.extend(["--mask", str(mask_path)])
        elif use_hires:
            cmd.extend(
                [
                    "--hires",
                    "--hires-upscaler",
                    "Latent (antialiased)",
                    "--hires-width",
                    str(width),
                    "--hires-height",
                    str(height),
                    "--hires-steps",
                    str(hires_steps),
                    "--hires-denoising-strength",
                    "0.38",
                ]
            )

        async with self._lock:
            started = time.perf_counter()

            try:
                base_range = (2, 62) if use_esrgan_upscale else (2, 98)
                code, log_tail = await asyncio.to_thread(
                    self._run_sd_cli_with_progress,
                    exe=exe,
                    cmd=cmd,
                    model_name=resolved_model.stem,
                    resolution=f"{width}×{height}",
                    base_steps=steps,
                    has_hires=use_hires,
                    hires_steps=hires_steps,
                    preview_path=prev_path,
                    on_progress=on_progress,
                    percent_range=base_range,
                    pass_mode="generate",
                )
                elapsed = round(time.perf_counter() - started, 1)

                if getattr(self, "_cancelled", False):
                    raise RuntimeError("Image generation was cancelled.")
                if code != 0 or not base_out_path.exists():
                    raise RuntimeError(f"Image generation failed (exit {code}): {log_tail[-600:]}")

                if use_esrgan_upscale and upscaler_path is not None:
                    if on_progress:
                        preview_url = self._encode_preview_data_url(base_out_path)
                        ev_mid: dict[str, Any] = {
                            "percent": 64,
                            "stage": "Refining Image Details...",
                            "detail": f"Base image ready ({sd_w}×{sd_h}); upscaling with {upscaler_path.stem}...",
                            "step": steps,
                            "total_steps": steps,
                            "pass_name": "upscale",
                            "model": resolved_model.stem,
                            "resolution": f"{width}×{height}",
                            "elapsed_sec": elapsed,
                        }
                        if preview_url:
                            ev_mid["preview_data_url"] = preview_url
                        on_progress(ev_mid)

                    up_cmd = [
                        str(exe),
                        "-M",
                        "upscale",
                        "-i",
                        str(base_out_path),
                        "--upscale-model",
                        str(upscaler_path),
                        "--upscale-tile-size",
                        "256",
                        "-o",
                        str(out_path),
                    ]
                    up_code, up_tail = await asyncio.to_thread(
                        self._run_sd_cli_with_progress,
                        exe=exe,
                        cmd=up_cmd,
                        model_name=f"{resolved_model.stem} + {upscaler_path.stem}",
                        resolution=f"{width}×{height}",
                        base_steps=15,
                        has_hires=False,
                        hires_steps=0,
                        preview_path=base_out_path,
                        on_progress=on_progress,
                        percent_range=(65, 98),
                        pass_mode="upscale",
                    )
                    elapsed = round(time.perf_counter() - started, 1)
                    if getattr(self, "_cancelled", False):
                        raise RuntimeError("Image generation was cancelled.")
                    if up_code != 0 or not out_path.exists():
                        raise RuntimeError(f"Image upscale failed (exit {up_code}): {up_tail[-600:]}")

                    # Blend 4x-UltraSharp lightly with Lanczos so skin, rocks, and foliage keep organic DSLR grain instead of smooth paint.
                    from PIL import Image, ImageOps

                    with Image.open(base_out_path) as b_im, Image.open(out_path) as u_im:
                        b_fit = ImageOps.fit(b_im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
                        u_fit = ImageOps.fit(u_im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
                        blend_alpha = 0.28 if is_human else 0.34
                        Image.blend(b_fit, u_fit, blend_alpha).save(out_path, format="PNG")

                if on_progress:
                    on_progress(
                        {
                            "percent": 99,
                            "stage": "Finalizing Image...",
                            "detail": "Saving high-resolution PNG to local gallery...",
                            "step": steps,
                            "total_steps": steps,
                            "pass_name": "saving",
                            "model": resolved_model.stem,
                            "resolution": f"{width}×{height}",
                            "elapsed_sec": elapsed,
                        }
                    )

                # Keep unmasked pixels 100% crisp when a brush mask was used
                if mask_path is not None and orig_for_composite is not None:
                    from PIL import Image, ImageFilter

                    with (
                        Image.open(orig_for_composite) as orig_im,
                        Image.open(out_path) as gen_im,
                        Image.open(mask_path) as m_im,
                    ):
                        orig_rgb = orig_im.convert("RGB")
                        gen_rgb = gen_im.convert("RGB").resize(orig_rgb.size, Image.Resampling.LANCZOS)
                        soft_mask = m_im.convert("L").resize(orig_rgb.size, Image.Resampling.BILINEAR).filter(
                            ImageFilter.GaussianBlur(radius=2)
                        )
                        blended = Image.composite(gen_rgb, orig_rgb, soft_mask)
                        blended.save(out_path, format="PNG")

                self._fit_exact_size(out_path, width, height)
            finally:
                prev_path.unlink(missing_ok=True)
                if use_esrgan_upscale:
                    base_out_path.unlink(missing_ok=True)
                if init_path is not None:
                    init_path.unlink(missing_ok=True)
                if mask_path is not None:
                    mask_path.unlink(missing_ok=True)

            meta = {
                "filename": out_name,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "model": resolved_model.stem,
                "mode": "inpaint" if mask_path is not None else ("img2img" if init_path is not None else "txt2img"),
                "width": width,
                "height": height,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "sampling_method": sampling_method,
                "scheduler": scheduler,
                "seed": seed,
                "elapsed_sec": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {
                **meta,
                "url": f"/api/image/file/{out_name}",
            }

    async def refine_real_human(
        self,
        *,
        source_path: Path,
        prompt: str = "",
        strength: float = 0.30,
        steps: int = 10,
        guidance: float = 2.6,
        seed: int = -1,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        percent_range: tuple[int, int] = (2, 98),
    ) -> dict[str, Any]:
        """2nd-pass FLUX.1-Krea Img2Img refiner that turns smooth SDXL renders into authentic human DSLR skin & lighting."""
        from PIL import Image, ImageOps

        exe = find_sd_cli()
        if exe is None:
            raise RuntimeError("Bundled sd-cli.exe was not found.")
        resolved_src = source_path.resolve()
        if not resolved_src.exists():
            raise FileNotFoundError(f"Source image not found: {resolved_src}")

        krea_model = self.find_krea_model()
        flux_enc = self.find_flux_encoders()
        use_flux_krea = (krea_model is not None) and (flux_enc is not None)

        fallback_sdxl: Path | None = None
        if not use_flux_krea:
            for m in self.list_models():
                if "v5.0_fp16" in m["name"].lower():
                    fallback_sdxl = Path(m["id"])
                    break
            if fallback_sdxl is None:
                avail = self.list_models()
                if avail:
                    fallback_sdxl = Path(avail[0]["id"])
            if fallback_sdxl is None:
                raise FileNotFoundError("No FLUX.1-Krea or fallback SDXL checkpoint found for refinement.")

        img_dir = get_user_data_dir() / "data" / "images"
        tmp_dir = get_user_data_dir() / "data" / "tmp_edit"
        img_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        out_name = f"img_{stamp}_{ms:03d}.png"
        out_path = img_dir / out_name

        with Image.open(resolved_src) as im:
            target_w, target_h = im.size
            sd_w, sd_h = self._base_hires_dims(target_w, target_h, max_base=1280)
            fitted = ImageOps.fit(im.convert("RGB"), (sd_w, sd_h), method=Image.Resampling.LANCZOS)
            init_path = tmp_dir / f"refine_init_{stamp}_{ms:03d}.png"
            fitted.save(init_path, format="PNG")

        clean_orig = prompt.strip()
        is_human_refine = bool(self._HUMAN_PROMPT_RE.search(clean_orig.lower())) if clean_orig else True
        if is_human_refine:
            refine_prompt = (
                "raw unedited candid 50mm DSLR photograph, natural unretouched human skin texture with fine pores, "
                "subtle real skin imperfections and natural subsurface glow, crisp catchlights in both eyes, "
                "authentic hair strands, natural daylight shadows, zero airbrushing"
                + (f", {clean_orig}" if clean_orig else "")
            )
        else:
            refine_prompt = (
                "raw unedited 35mm DSLR landscape photograph, crisp organic rock foliage and water micro-texture, "
                "natural atmospheric depth, authentic daylight dynamic range, real camera optics, zero painting, zero airbrushing"
                + (f", {clean_orig}" if clean_orig else "")
            )

        dev = self._pick_vulkan_device(exe) or "vulkan0"
        prev_path = tmp_dir / f"refine_prev_{stamp}_{ms:03d}.png"

        if use_flux_krea and krea_model is not None and flux_enc is not None:
            model_label = f"{krea_model.stem} (Real-Human Refiner)"
            cmd = [
                str(exe),
                "--diffusion-model",
                str(krea_model),
                "--clip_l",
                str(flux_enc["clip_l"]),
                "--t5xxl",
                str(flux_enc["t5xxl"]),
                "--vae",
                str(flux_enc["vae"]),
                "-i",
                str(init_path),
                "--strength",
                str(strength),
                "-p",
                refine_prompt,
                "-W",
                str(sd_w),
                "-H",
                str(sd_h),
                "--steps",
                str(steps),
                "--cfg-scale",
                "1.0",
                "--guidance",
                str(guidance),
                "--sampling-method",
                "euler",
                "--scheduler",
                "simple",
                "-s",
                str(seed),
                "--backend",
                f"te=cpu,diffusion={dev},vae={dev}",
                "--offload-to-cpu",
                "--vae-tiling",
                "--vae-tile-size",
                "768x768",
                "--preview",
                "proj",
                "--preview-path",
                str(prev_path),
                "--preview-interval",
                "1",
                "-o",
                str(out_path),
            ]
        else:
            assert fallback_sdxl is not None
            model_label = f"{fallback_sdxl.stem} (Refiner)"
            steps = max(steps, 16)
            cmd = [
                str(exe),
                "-m",
                str(fallback_sdxl),
                "-i",
                str(init_path),
                "--strength",
                str(strength),
                "-p",
                refine_prompt,
                "-n",
                "airbrushed skin, waxy skin, plastic skin, smooth skin, cgi, 3d render, painting, cartoon, deformed, asymmetrical eyes",
                "-W",
                str(sd_w),
                "-H",
                str(sd_h),
                "--steps",
                str(steps),
                "--cfg-scale",
                "4.5",
                "--sampling-method",
                "dpm++2m_sde",
                "--scheduler",
                "karras",
                "-s",
                str(seed),
                "--backend",
                f"te=cpu,diffusion={dev},vae={dev}",
                "--preview",
                "proj",
                "--preview-path",
                str(prev_path),
                "--preview-interval",
                "1",
                "-o",
                str(out_path),
            ]
            if fallback_sdxl.stat().st_size > 5_400_000_000:
                cmd.append("--offload-to-cpu")

        async with self._lock:
            started = time.perf_counter()
            try:
                code, log_tail = await asyncio.to_thread(
                    self._run_sd_cli_with_progress,
                    exe=exe,
                    cmd=cmd,
                    model_name=model_label,
                    resolution=f"{target_w}×{target_h}",
                    base_steps=steps,
                    has_hires=False,
                    hires_steps=0,
                    preview_path=prev_path,
                    on_progress=on_progress,
                    percent_range=percent_range,
                    pass_mode="generate",
                )
                elapsed = round(time.perf_counter() - started, 1)

                if getattr(self, "_cancelled", False):
                    raise RuntimeError("Real-human refinement was cancelled.")
                if code != 0 or not out_path.exists():
                    raise RuntimeError(f"Real-human refinement failed (exit {code}): {log_tail[-600:]}")

                self._fit_exact_size(out_path, target_w, target_h)
            finally:
                init_path.unlink(missing_ok=True)
                prev_path.unlink(missing_ok=True)

            meta = {
                "filename": out_name,
                "prompt": clean_orig or "Real-human skin & DSLR refinement",
                "negative_prompt": "",
                "model": krea_model.stem if use_flux_krea and krea_model else model_label,
                "mode": "refine_krea",
                "source_filename": resolved_src.name,
                "width": target_w,
                "height": target_h,
                "steps": steps,
                "cfg_scale": guidance,
                "sampling_method": "euler" if use_flux_krea else "dpm++2m_sde",
                "scheduler": "simple" if use_flux_krea else "karras",
                "seed": seed,
                "elapsed_sec": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {
                **meta,
                "url": f"/api/image/file/{out_name}",
            }

    async def detail_faces(
        self,
        *,
        source_path: Path,
        prompt: str = "",
        strength: float = 0.38,
        seed: int = -1,
        in_place: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        percent_range: tuple[int, int] = (2, 98),
    ) -> dict[str, Any]:
        """Impact-Pack-style localized FaceDetailer: detect faces, upscale crops to 768x768, re-diffuse, and feather-blend."""
        import cv2
        from PIL import Image, ImageDraw, ImageFilter

        exe = find_sd_cli()
        if exe is None:
            raise RuntimeError("Bundled sd-cli.exe was not found.")
        det_path = self.find_face_detector()
        if det_path is None:
            raise FileNotFoundError("Face detector model (face_detection_yunet_2023mar.onnx) was not found in models/face.")
        resolved_src = source_path.resolve()
        if not resolved_src.exists():
            raise FileNotFoundError(f"Source image not found: {resolved_src}")

        # Prefer RealVisXL Full for crisp natural eyes/skin pores on close-up face crops, fallback to Lightning.
        detail_model: Path | None = None
        for m in self.list_models():
            if "v5.0_fp16" in m["name"].lower():
                detail_model = Path(m["id"])
                break
        if detail_model is None:
            avail = self.list_models()
            for m in avail:
                if "flux" not in m["name"].lower():
                    detail_model = Path(m["id"])
                    break
            if detail_model is None and avail:
                detail_model = Path(avail[0]["id"])
        if detail_model is None:
            raise FileNotFoundError("No local SDXL checkpoint found for FaceDetailer.")

        bgr = cv2.imread(str(resolved_src))
        if bgr is None:
            raise ValueError("Could not decode image for face detection.")
        ih, iw = bgr.shape[:2]
        detector = cv2.FaceDetectorYN.create(str(det_path), "", (iw, ih), 0.65, 0.3, 50)
        _, raw_faces = detector.detect(bgr)
        valid_faces = [
            f
            for f in (raw_faces if raw_faces is not None else [])
            if float(f[14]) >= 0.65 and min(float(f[2]), float(f[3])) >= 24
        ]
        valid_faces.sort(key=lambda f: float(f[2]) * float(f[3]), reverse=True)
        valid_faces = valid_faces[:4]

        img_dir = get_user_data_dir() / "data" / "images"
        tmp_dir = get_user_data_dir() / "data" / "tmp_edit"
        img_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        if in_place:
            out_name = resolved_src.name
            out_path = resolved_src
        else:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            ms = int((time.time() % 1) * 1000)
            out_name = f"img_{stamp}_{ms:03d}.png"
            out_path = img_dir / out_name

        if not valid_faces:
            if not in_place:
                shutil.copy2(resolved_src, out_path)
            return {
                "filename": out_name,
                "url": f"/api/image/file/{out_name}",
                "faces_refined": 0,
                "width": iw,
                "height": ih,
                "steps": 0,
                "model": detail_model.stem,
                "elapsed_sec": 0.1,
                "prompt": prompt,
            }

        is_distilled = any(k in detail_model.stem.lower() for k in ("lightning", "turbo", "lcm"))
        steps = 8 if is_distilled else 18
        cfg_scale = "2.0" if is_distilled else "4.5"
        dev = self._pick_vulkan_device(exe) or "vulkan0"
        face_prompt = (
            "close-up portrait photograph of a real human face, detailed symmetrical eyes with sharp irises and natural catchlights, "
            "natural realistic human skin texture with fine pores, realistic eyebrows and natural lips, crisp 85mm DSLR focus"
        )
        face_neg = (
            "blurry, distorted face, asymmetrical eyes, cross-eyed, deformed mouth, waxy skin, plastic skin, "
            "airbrushed skin, smooth plastic skin, blotchy skin, painting, illustration, cartoon, cgi, 3d render"
        )

        orig_pil = Image.open(resolved_src).convert("RGB")
        work_pil = orig_pil.copy()
        n_faces = len(valid_faces)
        p_lo, p_hi = percent_range
        p_span = max(1, p_hi - p_lo)

        async with self._lock:
            started = time.perf_counter()
            for idx, f in enumerate(valid_faces):
                bx, by, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                cx, cy = bx + bw * 0.5, by + bh * 0.5
                side = max(bw, bh) * 2.1
                x1 = max(0, int(round(cx - side * 0.5)))
                y1 = max(0, int(round(cy - side * 0.5)))
                x2 = min(iw, int(round(cx + side * 0.5)))
                y2 = min(ih, int(round(cy + side * 0.5)))
                cw, ch = max(16, x2 - x1), max(16, y2 - y1)

                stamp = time.strftime("%Y%m%d_%H%M%S")
                ms = int((time.time() % 1) * 1000)
                crop_in = tmp_dir / f"fd_in_{idx}_{stamp}_{ms:03d}.png"
                crop_out = tmp_dir / f"fd_out_{idx}_{stamp}_{ms:03d}.png"
                prev_path = tmp_dir / f"fd_prev_{idx}_{stamp}_{ms:03d}.png"

                work_pil.crop((x1, y1, x2, y2)).resize((768, 768), Image.Resampling.LANCZOS).save(crop_in, format="PNG")
                cmd = [
                    str(exe),
                    "-m",
                    str(detail_model),
                    "-i",
                    str(crop_in),
                    "--strength",
                    str(strength),
                    "-p",
                    face_prompt,
                    "-n",
                    face_neg,
                    "-W",
                    "768",
                    "-H",
                    "768",
                    "--steps",
                    str(steps),
                    "--cfg-scale",
                    cfg_scale,
                    "--sampling-method",
                    "dpm++2m_sde",
                    "--scheduler",
                    "karras",
                    "-s",
                    str(seed),
                    "--backend",
                    f"te=cpu,diffusion={dev},vae={dev}",
                    "--preview",
                    "proj",
                    "--preview-path",
                    str(prev_path),
                    "--preview-interval",
                    "1",
                    "-o",
                    str(crop_out),
                ]
                if detail_model.stat().st_size > 5_400_000_000:
                    cmd.append("--offload-to-cpu")

                f_lo = p_lo + int(p_span * (idx / n_faces))
                f_hi = p_lo + int(p_span * ((idx + 1) / n_faces))
                try:
                    code, log_tail = await asyncio.to_thread(
                        self._run_sd_cli_with_progress,
                        exe=exe,
                        cmd=cmd,
                        model_name=f"FaceDetailer {idx + 1}/{n_faces} ({detail_model.stem})",
                        resolution=f"{iw}×{ih}",
                        base_steps=steps,
                        has_hires=False,
                        hires_steps=0,
                        preview_path=prev_path,
                        on_progress=on_progress,
                        percent_range=(f_lo, f_hi),
                        pass_mode="generate",
                    )
                    if getattr(self, "_cancelled", False):
                        raise RuntimeError("FaceDetailer pass was cancelled.")
                    if code != 0 or not crop_out.exists():
                        raise RuntimeError(f"FaceDetailer failed (exit {code}): {log_tail[-500:]}")

                    with Image.open(crop_out) as ref_im:
                        ref_crop = (
                            ref_im.convert("RGB")
                            .filter(ImageFilter.UnsharpMask(radius=0.8, percent=45, threshold=2))
                            .resize((cw, ch), Image.Resampling.LANCZOS)
                        )
                    mask = Image.new("L", (cw, ch), 0)
                    draw = ImageDraw.Draw(mask)
                    pad_x, pad_y = int(cw * 0.20), int(ch * 0.16)
                    draw.ellipse([pad_x, pad_y, cw - pad_x, ch - pad_y], fill=255)
                    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(5, int(min(cw, ch) * 0.075))))
                    work_pil.paste(ref_crop, (x1, y1), mask)
                finally:
                    crop_in.unlink(missing_ok=True)
                    crop_out.unlink(missing_ok=True)
                    prev_path.unlink(missing_ok=True)

            elapsed = round(time.perf_counter() - started, 1)
            work_pil.save(out_path, format="PNG")

        meta: dict[str, Any] = {}
        if out_path.with_suffix(".json").exists():
            try:
                meta = json.loads(out_path.with_suffix(".json").read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if not in_place or not meta:
            meta = {
                "filename": out_name,
                "prompt": prompt or meta.get("prompt") or "FaceDetailer face & eye refinement",
                "negative_prompt": face_neg,
                "model": f"{detail_model.stem} + FaceDetailer",
                "mode": "face_detailer",
                "source_filename": resolved_src.name,
                "faces_refined": n_faces,
                "width": iw,
                "height": ih,
                "steps": steps,
                "cfg_scale": float(cfg_scale),
                "sampling_method": "dpm++2m_sde",
                "scheduler": "karras",
                "seed": seed,
                "elapsed_sec": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        else:
            meta["faces_refined"] = n_faces
            meta["face_detailer_sec"] = elapsed
            if "FaceDetailer" not in str(meta.get("model", "")):
                meta["model"] = f"{meta.get('model', '')} + FaceDetailer".strip(" +")
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            **meta,
            "url": f"/api/image/file/{out_name}",
        }


class MusicGenManager:
    """Manages offline full-song (vocals + lyrics + instruments) generation via ACE-Step."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.active_proc: subprocess.Popen[str] | None = None

    def find_checkpoint_dir(self) -> Path | None:
        for root in _search_roots():
            cand = root / "models" / "music" / "ACE-Step-v1-3.5B"
            if (cand / "ace_step_transformer" / "diffusion_pytorch_model.safetensors").exists():
                return cand.resolve()
        return None

    def is_ready(self) -> bool:
        return find_music_runtime() is not None and self.find_checkpoint_dir() is not None

    def list_tracks(self) -> list[dict[str, Any]]:
        music_dir = get_user_data_dir() / "data" / "music"
        music_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for wav in sorted(music_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = wav.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            items.append(
                {
                    "filename": wav.name,
                    "url": f"/api/music/file/{wav.name}",
                    "prompt": meta.get("prompt", ""),
                    "lyrics": meta.get("lyrics", ""),
                    "duration": meta.get("duration", 0),
                    "steps": meta.get("steps", 0),
                    "seed": meta.get("seed", -1),
                    "elapsed_sec": meta.get("elapsed_sec"),
                    "created_at": meta.get("created_at", ""),
                }
            )
        return items

    def delete_track(self, filename: str) -> bool:
        safe_name = Path(filename).name
        wav_path = get_user_data_dir() / "data" / "music" / safe_name
        if not wav_path.exists():
            return False
        wav_path.unlink(missing_ok=True)
        wav_path.with_suffix(".json").unlink(missing_ok=True)
        return True

    def stop(self) -> None:
        self._cancelled = True
        if self.active_proc is not None and self.active_proc.poll() is None:
            try:
                self.active_proc.terminate()
                self.active_proc.wait(timeout=4)
            except Exception:
                try:
                    self.active_proc.kill()
                except Exception:
                    pass
            finally:
                self.active_proc = None

    async def generate(
        self,
        *,
        prompt: str,
        lyrics: str = "",
        duration: int = 60,
        steps: int = 28,
        guidance_scale: float = 15.0,
        seed: int = -1,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        rt = find_music_runtime()
        if rt is None:
            raise RuntimeError("Music Python runtime (music_venv) was not found.")
        ckpt = self.find_checkpoint_dir()
        if ckpt is None:
            raise FileNotFoundError("ACE-Step-v1-3.5B checkpoint was not found in models/music.")

        music_dir = get_user_data_dir() / "data" / "music"
        tmp_dir = get_user_data_dir() / "data" / "tmp_music"
        music_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        out_name = f"song_{stamp}_{ms:03d}.wav"
        out_path = music_dir / out_name
        cfg_path = tmp_dir / f"job_{stamp}_{ms:03d}.json"

        cfg = {
            "checkpoint_dir": str(ckpt),
            "ace_repo_dir": str(rt["ace_repo"]) if str(rt["ace_repo"]) else "",
            "prompt": prompt,
            "lyrics": lyrics.strip() or "[instrumental]",
            "duration": duration,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "out_path": str(out_path),
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        worker_copy = tmp_dir / "music_worker.py"
        shutil.copy2(rt["worker"], worker_copy)

        cmd = [str(rt["python"]), "-P", str(worker_copy), "--config", str(cfg_path)]

        async with self._lock:
            started = time.perf_counter()

            def _run() -> tuple[int, str]:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._cancelled = False
                env = os.environ.copy()
                # Prevent frozen PyInstaller (_internal / Python 3.14) paths from leaking into the Python 3.12 music venv.
                for key in (
                    "PYTHONPATH",
                    "PYTHONHOME",
                    "PYTHONSTARTUP",
                    "TCL_LIBRARY",
                    "TK_LIBRARY",
                    "_MEIPASS2",
                ):
                    env.pop(key, None)
                bundle_dir = str(get_bundle_dir()).lower()
                internal_dir = str(get_install_root() / "_internal").lower()
                path_parts = [
                    p
                    for p in env.get("PATH", "").split(os.pathsep)
                    if p and p.lower().rstrip("\\") not in {bundle_dir.rstrip("\\"), internal_dir.rstrip("\\")}
                ]
                venv_scripts = str(rt["python"].parent)
                py_home = str(rt["python"].parent.parent)
                env["PATH"] = os.pathsep.join([venv_scripts] + path_parts)
                env["PYTHONSAFEPATH"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                proc = subprocess.Popen(
                    cmd,
                    cwd=py_home,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                    env=env,
                    creationflags=flags,
                )
                self.active_proc = proc
                tail_lines: list[str] = []
                assert proc.stdout is not None
                fd = proc.stdout.fileno()
                buf = ""

                percent = 3
                stage = "Initializing Music Engine..."
                cur_step = 0
                tot_steps = steps
                model_label = "ACE-Step-v1-3.5B (INT4)"
                bar_re = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")

                def _emit(detail: str) -> None:
                    if not on_progress:
                        return
                    on_progress(
                        {
                            "percent": max(0, min(99, percent)),
                            "stage": stage,
                            "detail": detail,
                            "step": cur_step,
                            "total_steps": tot_steps,
                            "model": model_label,
                            "duration": f"{duration}s",
                            "elapsed_sec": round(time.perf_counter() - started, 1),
                        }
                    )

                _emit("Starting Python 3.12 CUDA audio worker...")

                def _emit_music_line(line: str) -> None:
                    nonlocal percent, stage, cur_step, tot_steps
                    if not line:
                        return
                    tail_lines.append(line)
                    if len(tail_lines) > 40:
                        tail_lines.pop(0)
                    low = line.lower()

                    if line.startswith("PROGRESS:"):
                        msg = line.removeprefix("PROGRESS:").strip()
                        msg_low = msg.lower()
                        if "loading ace-step" in msg_low:
                            stage = "Loading ACE-Step 3.5B Model..."
                            percent = max(percent, 8)
                        elif "optimizing ace-step" in msg_low:
                            stage = "Optimizing Weights (INT4 GPU)..."
                            percent = max(percent, 15)
                        elif "generating" in msg_low:
                            stage = "Encoding Lyrics & Style Prompt..."
                            percent = max(percent, 23)
                        elif "decoding stereo" in msg_low:
                            stage = "Decoding Stereo 48kHz Audio..."
                            percent = max(percent, 94)
                        elif "done" in msg_low:
                            stage = "Finalizing WAV Track..."
                            percent = max(percent, 99)
                        _emit(msg)
                        return

                    if "load models from" in low:
                        stage = "Loading ACE-Step 3.5B Model..."
                        percent = max(percent, 10)
                        _emit("Reading transformer, DCAE & UMT5 weights from SSD...")
                        return

                    if "text2music_diffusion_process" in low or "start_idx:" in low:
                        stage = "Composing & Synthesizing Audio..."
                        percent = max(percent, 25)
                        _emit(f"Running {tot_steps}-step flow matching diffusion...")
                        return

                    if "using overlapped dcae" in low:
                        stage = "Decoding Stereo 48kHz Audio..."
                        percent = max(percent, 95)
                        _emit("Decoding latents via MusicDCAE & Vocoder...")
                        return

                    if "saving audio to" in low:
                        stage = "Finalizing WAV Track..."
                        percent = max(percent, 98)
                        _emit("Writing 48kHz stereo WAV file...")
                        return

                    if "%" in line and ("it/s" in line or "s/it" in line or "|" in line):
                        m_bar = bar_re.search(line)
                        if m_bar:
                            cur_v = int(m_bar.group(1))
                            tot_v = max(1, int(m_bar.group(2)))
                            if tot_v > 1 and "decoding" not in stage.lower():
                                cur_step = cur_v
                                tot_steps = tot_v
                                stage = "Composing & Synthesizing Audio..."
                                percent = max(percent, 26 + int(66 * min(1.0, cur_v / tot_v)))
                                _emit(f"Step {cur_v}/{tot_v} · {line.split('|')[-1].strip()}")
                                return

                while True:
                    chunk = os.read(fd, 512)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while True:
                        idx_r = buf.find("\r")
                        idx_n = buf.find("\n")
                        cuts = [i for i in (idx_r, idx_n) if i != -1]
                        if not cuts:
                            break
                        cut = min(cuts)
                        line = buf[:cut].strip()
                        buf = buf[cut + 1 :]
                        _emit_music_line(line)

                if buf.strip():
                    _emit_music_line(buf.strip())
                code = proc.wait()
                self.active_proc = None
                return code, "\n".join(tail_lines)

            try:
                code, log_tail = await asyncio.to_thread(_run)
                elapsed = round(time.perf_counter() - started, 1)
                if getattr(self, "_cancelled", False):
                    raise RuntimeError("Music generation was cancelled.")
                if code != 0 or not out_path.exists():
                    raise RuntimeError(f"Music generation failed (exit {code}): {log_tail[-700:]}")
            finally:
                cfg_path.unlink(missing_ok=True)

            meta = {
                "filename": out_name,
                "prompt": prompt,
                "lyrics": lyrics,
                "duration": duration,
                "steps": steps,
                "guidance_scale": guidance_scale,
                "seed": seed,
                "elapsed_sec": elapsed,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return {
                **meta,
                "url": f"/api/music/file/{out_name}",
            }


VOICE_PRESETS: list[dict[str, str]] = [
    {"id": "kokoro:af_heart", "name": "Sophia — Warm Natural Female (EN)", "gender": "Female", "engine": "fast"},
    {"id": "kokoro:af_bella", "name": "Aria — Expressive Bright Female (EN)", "gender": "Female", "engine": "fast"},
    {"id": "kokoro:bf_emma", "name": "Emma — Smooth Calm Female (UK EN)", "gender": "Female", "engine": "fast"},
    {"id": "kokoro:am_michael", "name": "Michael — Smooth Clear Male (EN)", "gender": "Male", "engine": "fast"},
    {"id": "kokoro:am_adam", "name": "Adam — Deep Confident Male (EN)", "gender": "Male", "engine": "fast"},
    {"id": "kokoro:bm_george", "name": "George — Warm Smooth Male (UK EN)", "gender": "Male", "engine": "fast"},
    {"id": "kokoro:hf_alpha", "name": "Ananya — Smooth Natural Female (Hindi)", "gender": "Female", "engine": "fast"},
    {"id": "kokoro:hm_omega", "name": "Aarav — Smooth Deep Male (Hindi)", "gender": "Male", "engine": "fast"},
    {"id": "chatterbox:expressive_female", "name": "Kavya — Emotional Expressive Female (HI/EN)", "gender": "Female", "engine": "expressive"},
    {"id": "chatterbox:expressive_male", "name": "Rohan — Emotional Expressive Male (HI/EN)", "gender": "Male", "engine": "expressive"},
]

ALLOWED_VOICE_SAMPLE_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}


class VoiceChatManager:
    """Manages persistent Python 3.12 Whisper STT + Kokoro/Chatterbox TTS worker."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[str] | None = None
        self._lock = asyncio.Lock()
        self._req_id = 0
        self._stderr_tail: deque[str] = deque(maxlen=80)
        self._stderr_thread: threading.Thread | None = None

    def find_models_root(self) -> Path | None:
        for root in _search_roots():
            cand = root / "models" / "voice"
            if cand.exists() and any(
                (cand / sub).exists() for sub in ("whisper-small", "kokoro-82m", "chatterbox")
            ):
                return cand.resolve()
        return None

    def status_summary(self) -> dict[str, Any]:
        rt = find_voice_runtime()
        mdir = self.find_models_root()
        whisper_ready = mdir is not None and (mdir / "whisper-small" / "model.bin").exists() and not (mdir / "whisper-small" / "model.bin.aria2").exists()
        kokoro_ready = mdir is not None and (mdir / "kokoro-82m" / "kokoro-v1_0.pth").exists() and not (mdir / "kokoro-82m" / "kokoro-v1_0.pth.aria2").exists()
        chatterbox_ready = (
            mdir is not None
            and (mdir / "chatterbox" / "t3_mtl23ls_v2.safetensors").exists()
            and not (mdir / "chatterbox" / "t3_mtl23ls_v2.safetensors.aria2").exists()
            and (mdir / "chatterbox" / "s3gen.pt").exists()
            and not (mdir / "chatterbox" / "s3gen.pt.aria2").exists()
        )
        return {
            "ready": rt is not None and whisper_ready and (kokoro_ready or chatterbox_ready),
            "runtime_ready": rt is not None,
            "whisper_ready": whisper_ready,
            "kokoro_ready": kokoro_ready,
            "chatterbox_ready": chatterbox_ready,
            "worker_running": self.proc is not None and self.proc.poll() is None,
        }

    def is_ready(self) -> bool:
        return bool(self.status_summary()["ready"])

    def list_samples(self) -> list[dict[str, Any]]:
        sdir = get_user_data_dir() / "data" / "voice_samples"
        sdir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for p in sorted(sdir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in ALLOWED_VOICE_SAMPLE_EXTS:
                items.append(
                    {
                        "id": f"sample:{p.name}",
                        "filename": p.name,
                        "name": p.stem.replace("_", " "),
                        "size_kb": round(p.stat().st_size / 1024, 1),
                        "url": f"/api/voice/samples/{p.name}",
                    }
                )
        return items

    def list_voices(self) -> dict[str, Any]:
        return {"presets": VOICE_PRESETS, "samples": self.list_samples()}

    def _clean_env(self, rt: dict[str, Path]) -> tuple[dict[str, str], str]:
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "TCL_LIBRARY", "TK_LIBRARY", "_MEIPASS2"):
            env.pop(key, None)
        bundle_dir = str(get_bundle_dir()).lower().rstrip("\\")
        internal_dir = str(get_install_root() / "_internal").lower().rstrip("\\")
        path_parts = [
            p for p in env.get("PATH", "").split(os.pathsep) if p and p.lower().rstrip("\\") not in {bundle_dir, internal_dir}
        ]
        venv_scripts = str(rt["python"].parent)
        py_home = str(rt["python"].parent.parent)
        env["PATH"] = os.pathsep.join([venv_scripts] + path_parts)
        env["PYTHONSAFEPATH"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TQDM_DISABLE"] = "1"
        mdir = self.find_models_root()
        if mdir is not None and (mdir / "pkuseg").exists():
            env["PKUSEG_HOME"] = str(mdir / "pkuseg")
        return env, py_home

    def _ensure_worker_sync(self) -> subprocess.Popen[str]:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        rt = find_voice_runtime()
        mdir = self.find_models_root()
        if rt is None:
            raise RuntimeError("Voice Python runtime (voice_venv) was not found.")
        if mdir is None:
            raise FileNotFoundError("Offline voice models were not found in models/voice.")

        refs_dir = get_user_data_dir() / "data" / "voice_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = get_user_data_dir() / "data" / "tmp_voice"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        worker_copy = tmp_dir / "voice_worker.py"
        shutil.copy2(rt["worker"], worker_copy)

        env, py_home = self._clean_env(rt)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [str(rt["python"]), "-P", str(worker_copy), str(mdir), str(refs_dir)],
            cwd=py_home,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            creationflags=flags,
        )
        assert proc.stdout is not None
        self._stderr_tail.clear()

        def _drain_stderr(stream) -> None:
            try:
                for line in stream:
                    self._stderr_tail.append(line.rstrip("\r\n"))
            except Exception:
                pass

        if proc.stderr is not None:
            self._stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr,), daemon=True)
            self._stderr_thread.start()

        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            err_tail = "\n".join(self._stderr_tail)
            proc.kill()
            raise RuntimeError(f"Voice worker failed to initialize: {err_tail[-500:]}")
        ready_msg = json.loads(ready_line)
        if not ready_msg.get("ready"):
            proc.kill()
            raise RuntimeError("Voice worker returned unexpected startup response.")
        self.proc = proc
        return proc

    def _rpc_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._ensure_worker_sync()
        assert proc.stdin is not None and proc.stdout is not None
        self._req_id += 1
        req = {**payload, "id": self._req_id}
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline().strip()
        if not resp_line:
            err_tail = "\n".join(self._stderr_tail)
            self.proc = None
            raise RuntimeError(f"Voice worker exited unexpectedly: {err_tail[-600:]}")
        data = json.loads(resp_line)
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Voice worker operation failed.")
        return data

    async def save_sample(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename or "sample.wav").name).strip("._") or "sample.wav"
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_VOICE_SAMPLE_EXTS:
            raise ValueError(f"Unsupported sample format {ext}. Use WAV, MP3, M4A, OGG, or WEBM.")
        sdir = get_user_data_dir() / "data" / "voice_samples"
        sdir.mkdir(parents=True, exist_ok=True)
        dest = sdir / safe_name
        dest.write_bytes(raw_bytes)

        refs_dir = get_user_data_dir() / "data" / "voice_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        cached_wav = refs_dir / f"user_{dest.stem}.wav"
        async with self._lock:
            await asyncio.to_thread(
                self._rpc_sync,
                {"action": "prepare_sample", "src_path": str(dest), "dst_path": str(cached_wav)},
            )
        return {
            "id": f"sample:{dest.name}",
            "filename": dest.name,
            "name": dest.stem.replace("_", " "),
            "size_kb": round(dest.stat().st_size / 1024, 1),
            "url": f"/api/voice/samples/{dest.name}",
        }

    def delete_sample(self, filename: str) -> bool:
        safe = Path(filename).name
        p = get_user_data_dir() / "data" / "voice_samples" / safe
        if not p.exists():
            return False
        p.unlink(missing_ok=True)
        ref = get_user_data_dir() / "data" / "voice_refs" / f"user_{p.stem}.wav"
        ref.unlink(missing_ok=True)
        return True

    async def transcribe(self, audio_bytes: bytes, ext: str = ".webm", language: str = "auto") -> dict[str, Any]:
        tmp_dir = get_user_data_dir() / "data" / "tmp_voice"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(time.time() * 1000)}"
        in_path = tmp_dir / f"mic_{stamp}{ext}"
        in_path.write_bytes(audio_bytes)
        try:
            async with self._lock:
                return await asyncio.to_thread(
                    self._rpc_sync,
                    {"action": "transcribe", "audio_path": str(in_path), "language": language},
                )
        finally:
            in_path.unlink(missing_ok=True)

    async def speak(
        self,
        *,
        text: str,
        voice_id: str = "kokoro:af_heart",
        emotion: str = "natural",
        exaggeration: float = 0.55,
        engagement: float = 0.52,
        variation: float = 0.78,
        speed: float = 1.0,
        pitch: float = 0.0,
        pause_ms: int = 160,
        engine: str = "auto",
        language: str = "auto",
    ) -> dict[str, Any]:
        audio_dir = get_user_data_dir() / "data" / "voice_audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        # Keep only the most recent 25 voice reply WAVs to avoid disk accumulation.
        existing = sorted(audio_dir.glob("reply_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in existing[24:]:
            old.unlink(missing_ok=True)

        out_name = f"reply_{time.strftime('%Y%m%d_%H%M%S')}_{int((time.time() % 1) * 1000):03d}.wav"
        out_path = audio_dir / out_name

        sample_path = ""
        if voice_id.startswith("sample:"):
            sname = Path(voice_id.split(":", 1)[1]).name
            sp = get_user_data_dir() / "data" / "voice_samples" / sname
            if not sp.exists():
                raise FileNotFoundError(f"Custom voice sample '{sname}' was not found.")
            sample_path = str(sp)

        payload = {
            "action": "speak",
            "text": text,
            "out_path": str(out_path),
            "voice_id": voice_id,
            "sample_path": sample_path,
            "emotion": emotion,
            "exaggeration": exaggeration,
            "engagement": engagement,
            "variation": variation,
            "speed": speed,
            "pitch": pitch,
            "pause_ms": pause_ms,
            "engine": engine,
            "language": language,
        }
        async with self._lock:
            res = await asyncio.to_thread(self._rpc_sync, payload)
        return {
            "filename": out_name,
            "url": f"/api/voice/audio/{out_name}",
            "duration_sec": res.get("duration_sec"),
            "engine_used": res.get("engine_used"),
            "language": res.get("language"),
            "elapsed_sec": res.get("elapsed_sec"),
        }

    async def prewarm(self) -> dict[str, Any]:
        async with self._lock:
            return await asyncio.to_thread(self._rpc_sync, {"action": "prewarm"})

    async def unload_tts(self, gpu_only: bool = True, free_all_vram: bool = False) -> None:
        if self.proc is not None and self.proc.poll() is None:
            async with self._lock:
                try:
                    await asyncio.to_thread(
                        self._rpc_sync,
                        {"action": "unload_tts", "gpu_only": gpu_only, "free_all_vram": free_all_vram},
                    )
                except Exception:
                    pass

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin is not None:
                    self.proc.stdin.write(json.dumps({"id": 0, "action": "shutdown"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            finally:
                self.proc = None


class AppBuilderManager:
    """Offline Android project scaffolder and zero-network APK compiler (JDK + Android SDK)."""

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._proc_lock:
            proc = self._active_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def find_jdk_home(self) -> Path | None:
        """Locate a working JDK containing javac.exe, jar.exe, and keytool.exe."""
        candidates: list[Path] = []
        env_java = os.environ.get("JAVA_HOME", "").strip()
        if env_java:
            candidates.append(Path(env_java))

        gradle_jdks = Path.home() / ".gradle" / "jdks"
        if gradle_jdks.exists():
            # Prefer JDK 21 or 17 over newer/experimental builds
            dirs = sorted(
                [d for d in gradle_jdks.iterdir() if d.is_dir()],
                key=lambda d: ("-21-" in d.name, "-17-" in d.name, d.name),
                reverse=True,
            )
            candidates.extend(dirs)

        for prog_root in (Path("C:/Program Files/Java"), Path("C:/Program Files/Eclipse Adoptium"), Path("C:/Program Files/OpenLogic")):
            if prog_root.exists():
                dirs = sorted(
                    [d for d in prog_root.iterdir() if d.is_dir()],
                    key=lambda d: ("21" in d.name or "17" in d.name, d.name),
                    reverse=True,
                )
                candidates.extend(dirs)

        javac_which = shutil.which("javac")
        if javac_which:
            candidates.append(Path(javac_which).resolve().parent.parent)

        for cand in candidates:
            bin_dir = cand / "bin"
            if (bin_dir / "javac.exe").exists() and (bin_dir / "keytool.exe").exists() and (bin_dir / "jar.exe").exists():
                return cand
        return None

    def find_android_sdk(self) -> dict[str, Any] | None:
        """Locate Android SDK platform android.jar, build-tools (aapt2, d8, zipalign, apksigner), and adb."""
        sdk_candidates: list[Path] = []
        for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
            val = os.environ.get(env_key, "").strip()
            if val:
                sdk_candidates.append(Path(val))
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        sdk_candidates.append(local_app / "Android" / "Sdk")
        sdk_candidates.append(Path("D:/Android/Sdk"))

        for sdk_root in sdk_candidates:
            if not sdk_root.exists():
                continue
            platforms_dir = sdk_root / "platforms"
            bt_dir = sdk_root / "build-tools"
            if not platforms_dir.exists() or not bt_dir.exists():
                continue

            def _ver_key(p: Path) -> tuple[int, ...]:
                nums = [int(x) for x in re.findall(r"\d+", p.name)]
                return tuple(nums) if nums else (0,)

            platform_dirs = sorted(
                [d for d in platforms_dir.iterdir() if d.is_dir() and (d / "android.jar").exists()],
                key=_ver_key,
                reverse=True,
            )
            bt_dirs = sorted(
                [
                    d
                    for d in bt_dir.iterdir()
                    if d.is_dir()
                    and (d / "aapt2.exe").exists()
                    and (d / "d8.bat").exists()
                    and (d / "zipalign.exe").exists()
                    and (d / "apksigner.bat").exists()
                ],
                key=_ver_key,
                reverse=True,
            )
            if not platform_dirs or not bt_dirs:
                continue

            chosen_plat = platform_dirs[0]
            chosen_bt = bt_dirs[0]
            adb = sdk_root / "platform-tools" / "adb.exe"
            nums = [int(x) for x in re.findall(r"\d+", chosen_plat.name)]
            target_sdk = max(24, min(36, nums[0])) if nums else 35
            return {
                "sdk_root": sdk_root,
                "platform_dir": chosen_plat,
                "platform_name": chosen_plat.name,
                "android_jar": chosen_plat / "android.jar",
                "target_sdk": target_sdk,
                "build_tools_dir": chosen_bt,
                "build_tools_name": chosen_bt.name,
                "adb": adb if adb.exists() else None,
            }
        return None

    def get_toolchain_status(self) -> dict[str, Any]:
        jdk = self.find_jdk_home()
        sdk = self.find_android_sdk()
        ready = jdk is not None and sdk is not None
        devices: list[dict[str, str]] = []
        if sdk and sdk.get("adb"):
            try:
                res = subprocess.run(
                    [str(sdk["adb"]), "devices", "-l"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
                for line in (res.stdout or "").splitlines()[1:]:
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[1] == "device":
                        model = next((p.split(":", 1)[1] for p in parts[2:] if p.startswith("model:")), parts[0])
                        devices.append({"serial": parts[0], "model": model.replace("_", " ")})
            except Exception:
                pass
        return {
            "ready": ready,
            "jdk_ready": jdk is not None,
            "jdk_name": jdk.name if jdk else None,
            "sdk_ready": sdk is not None,
            "platform": sdk["platform_name"] if sdk else None,
            "build_tools": sdk["build_tools_name"] if sdk else None,
            "adb_ready": bool(sdk and sdk.get("adb")),
            "adb_devices": devices,
        }

    @staticmethod
    def sanitize_slug(app_name: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", (app_name or "SparkApp").strip()).strip("_").lower()
        return slug[:40] or "spark_app"

    @staticmethod
    def sanitize_package(package_id: str, app_name: str) -> str:
        raw = (package_id or "").strip().lower()
        if not raw:
            slug = re.sub(r"[^a-z0-9]+", "", (app_name or "sparkapp").lower()) or "sparkapp"
            if slug[0].isdigit():
                slug = "app" + slug
            return f"com.sparklocal.{slug[:24]}"
        segs = []
        for seg in raw.split("."):
            clean = re.sub(r"[^a-z0-9_]", "", seg)
            if not clean:
                continue
            if clean[0].isdigit():
                clean = "a" + clean
            segs.append(clean)
        if len(segs) < 2:
            return f"com.sparklocal.{segs[0] if segs else 'myapp'}"
        return ".".join(segs[:5])

    def _ensure_keystore(self, jdk_home: Path) -> Path:
        apps_dir = get_user_data_dir() / "data" / "apps"
        apps_dir.mkdir(parents=True, exist_ok=True)
        ks_path = apps_dir / "sparklocal-debug.jks"
        if ks_path.exists() and ks_path.stat().st_size > 200:
            return ks_path
        keytool = jdk_home / "bin" / "keytool.exe"
        subprocess.run(
            [
                str(keytool),
                "-genkeypair",
                "-v",
                "-keystore",
                str(ks_path),
                "-storepass",
                "android",
                "-keypass",
                "android",
                "-alias",
                "androiddebugkey",
                "-keyalg",
                "RSA",
                "-keysize",
                "2048",
                "-validity",
                "10000",
                "-dname",
                "CN=SparkLocal,O=SparkLocal Offline,C=IN",
            ],
            check=True,
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        return ks_path

    @staticmethod
    def _generate_launcher_icon(out_png: Path, app_name: str, accent_hex: str) -> None:
        from PIL import Image, ImageDraw, ImageFont

        out_png.parent.mkdir(parents=True, exist_ok=True)
        hex_clean = re.sub(r"[^0-9a-fA-F]", "", accent_hex or "7c3aed")
        if len(hex_clean) != 6:
            hex_clean = "7c3aed"
        r1 = int(hex_clean[0:2], 16)
        g1 = int(hex_clean[2:4], 16)
        b1 = int(hex_clean[4:6], 16)
        r2 = max(12, int(r1 * 0.42))
        g2 = max(16, int(g1 * 0.42))
        b2 = min(255, int(b1 * 0.65) + 45)

        size = 192
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        for y in range(size):
            t = y / (size - 1)
            col = (int(r1 + (r2 - r1) * t), int(g1 + (g2 - g1) * t), int(b1 + (b2 - b1) * t), 255)
            draw.line([(0, y), (size, y)], fill=col)

        mask = Image.new("L", (size, size), 0)
        mdraw = ImageDraw.Draw(mask)
        mdraw.rounded_rectangle([(6, 6), (size - 7, size - 7)], radius=40, fill=255)
        img.putalpha(mask)

        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([(8, 8), (size - 9, size - 9)], radius=38, outline=(255, 255, 255, 70), width=4)

        words = [w for w in re.split(r"[^a-zA-Z0-9]+", app_name or "SA") if w]
        initials = (words[0][0] + (words[1][0] if len(words) > 1 else (words[0][1] if len(words[0]) > 1 else ""))).upper() if words else "SA"
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 76)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), initials, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((size - tw) / 2 - bbox[0], (size - th) / 2 - bbox[1] - 4), initials, fill=(255, 255, 255, 245), font=font)
        img.save(out_png, "PNG")

    @staticmethod
    def _xml_escape(text: str) -> str:
        return (
            (text or "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "\\'")
        )

    @staticmethod
    def _build_webview_main_java(package_id: str, accent_hex: str) -> str:
        hex_clean = re.sub(r"[^0-9a-fA-F]", "", accent_hex or "0b0e14")
        if len(hex_clean) != 6:
            hex_clean = "0b0e14"
        return f"""package {package_id};

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.JsResult;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;
import android.app.AlertDialog;

public class MainActivity extends Activity {{
    private WebView webView;

    private static class SparkBridge {{
        private final Activity activity;

        SparkBridge(Activity activity) {{
            this.activity = activity;
        }}

        @JavascriptInterface
        public void toast(String message) {{
            activity.runOnUiThread(() ->
                Toast.makeText(activity, message == null ? "" : message, Toast.LENGTH_SHORT).show()
            );
        }}

        @JavascriptInterface
        public void copyText(String text) {{
            activity.runOnUiThread(() -> {{
                ClipboardManager cm = (ClipboardManager) activity.getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null) {{
                    cm.setPrimaryClip(ClipData.newPlainText("SparkLocal", text == null ? "" : text));
                    Toast.makeText(activity, "Copied to clipboard", Toast.LENGTH_SHORT).show();
                }}
            }});
        }}

        @JavascriptInterface
        public void shareText(String title, String text) {{
            activity.runOnUiThread(() -> {{
                Intent sendIntent = new Intent(Intent.ACTION_SEND);
                sendIntent.setType("text/plain");
                sendIntent.putExtra(Intent.EXTRA_SUBJECT, title == null ? "Shared from App" : title);
                sendIntent.putExtra(Intent.EXTRA_TEXT, text == null ? "" : text);
                activity.startActivity(Intent.createChooser(sendIntent, "Share via"));
            }});
        }}
    }}

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {{
        super.onCreate(savedInstanceState);
        try {{
            getWindow().setStatusBarColor(Color.parseColor("#{hex_clean}"));
        }} catch (Exception ignored) {{
            getWindow().setStatusBarColor(Color.parseColor("#0b0e14"));
        }}

        webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#0b0e14"));
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setAllowFileAccess(true);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setBuiltInZoomControls(false);
        settings.setDisplayZoomControls(false);

        webView.setWebViewClient(new WebViewClient());
        webView.setWebChromeClient(new WebChromeClient() {{
            @Override
            public boolean onJsAlert(WebView view, String url, String message, JsResult result) {{
                new AlertDialog.Builder(MainActivity.this)
                    .setMessage(message)
                    .setPositiveButton("OK", (d, w) -> result.confirm())
                    .setCancelable(false)
                    .show();
                return true;
            }}
        }});
        webView.addJavascriptInterface(new SparkBridge(this), "SparkBridge");
        webView.loadUrl("file:///android_asset/www/index.html");
        setContentView(webView);
    }}

    @Override
    public void onBackPressed() {{
        if (webView != null && webView.canGoBack()) {{
            webView.goBack();
        }} else {{
            super.onBackPressed();
        }}
    }}
}}
"""

    def _run_tool(self, cmd: list[str], env: dict[str, str], cwd: Path | None = None) -> tuple[int, str]:
        if self._cancel_event.is_set():
            raise RuntimeError("Build cancelled by user.")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        with self._proc_lock:
            self._active_proc = proc
        out, _ = proc.communicate()
        with self._proc_lock:
            if self._active_proc is proc:
                self._active_proc = None
        if self._cancel_event.is_set():
            raise RuntimeError("Build cancelled by user.")
        return int(proc.returncode or 0), (out or "").strip()

    def scaffold_project(
        self,
        *,
        app_name: str,
        package_id: str,
        version_name: str,
        mode: str,
        accent_hex: str,
        allow_internet: bool,
        code: str,
        prompt: str = "",
    ) -> dict[str, Any]:
        slug = self.sanitize_slug(app_name)
        pkg = self.sanitize_package(package_id, app_name)
        proj_dir = get_user_data_dir() / "data" / "app_projects" / slug
        if proj_dir.exists():
            shutil.rmtree(proj_dir, ignore_errors=True)
        main_dir = proj_dir / "app" / "src" / "main"
        pkg_path = Path(*pkg.split("."))
        java_dir = main_dir / "java" / pkg_path
        res_dir = main_dir / "res"
        assets_dir = main_dir / "assets" / "www"
        java_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "values").mkdir(parents=True, exist_ok=True)
        (res_dir / "mipmap-xxhdpi").mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)

        perm_xml = '    <uses-permission android:name="android.permission.INTERNET" />\n' if allow_internet else ""
        manifest_xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            f'<manifest xmlns:android="http://schemas.android.com/apk/res/android"\n'
            f'    package="{pkg}">\n'
            f"{perm_xml}"
            '    <application\n'
            '        android:allowBackup="true"\n'
            '        android:icon="@mipmap/ic_launcher"\n'
            '        android:label="@string/app_name"\n'
            '        android:supportsRtl="true"\n'
            '        android:usesCleartextTraffic="true"\n'
            '        android:theme="@android:style/Theme.Material.NoActionBar">\n'
            '        <activity\n'
            f'            android:name="{pkg}.MainActivity"\n'
            '            android:configChanges="orientation|screenSize|keyboardHidden"\n'
            '            android:exported="true">\n'
            '            <intent-filter>\n'
            '                <action android:name="android.intent.action.MAIN" />\n'
            '                <category android:name="android.intent.category.LAUNCHER" />\n'
            '            </intent-filter>\n'
            '        </activity>\n'
            '    </application>\n'
            '</manifest>\n'
        )
        (main_dir / "AndroidManifest.xml").write_text(manifest_xml, encoding="utf-8")

        strings_xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<resources>\n'
            f'    <string name="app_name">{self._xml_escape(app_name.strip() or "SparkApp")}</string>\n'
            '</resources>\n'
        )
        (res_dir / "values" / "strings.xml").write_text(strings_xml, encoding="utf-8")
        self._generate_launcher_icon(res_dir / "mipmap-xxhdpi" / "ic_launcher.png", app_name, accent_hex)

        if mode == "native":
            java_code = re.sub(r"^\s*package\s+[a-zA-Z0-9_.]+\s*;", f"package {pkg};", code.strip(), count=1)
            if not re.match(r"^\s*package\s+", java_code):
                java_code = f"package {pkg};\n\n{java_code}"
            (java_dir / "MainActivity.java").write_text(java_code, encoding="utf-8")
            html_code = ""
        else:
            html_code = code.strip()
            (assets_dir / "index.html").write_text(html_code, encoding="utf-8")
            java_code = self._build_webview_main_java(pkg, accent_hex)
            (java_dir / "MainActivity.java").write_text(java_code, encoding="utf-8")

        # Also save Android Studio / Gradle files so user can open the exported ZIP in Android Studio
        (proj_dir / "settings.gradle.kts").write_text(
            f'rootProject.name = "{slug}"\ninclude(":app")\n',
            encoding="utf-8",
        )
        (proj_dir / "build.gradle.kts").write_text(
            'plugins {\n    id("com.android.application") version "9.1.1" apply false\n}\n',
            encoding="utf-8",
        )
        (proj_dir / "gradle.properties").write_text(
            "org.gradle.jvmargs=-Xmx2048m -Dfile.encoding=UTF-8\nandroid.useAndroidX=true\n",
            encoding="utf-8",
        )
        (proj_dir / "app" / "build.gradle.kts").write_text(
            'plugins {\n    id("com.android.application")\n}\n\n'
            f'android {{\n    namespace = "{pkg}"\n    compileSdk = 35\n\n'
            f'    defaultConfig {{\n        applicationId = "{pkg}"\n        minSdk = 24\n        targetSdk = 35\n        versionCode = 1\n        versionName = "{version_name}"\n    }}\n\n'
            '    compileOptions {\n        sourceCompatibility = JavaVersion.VERSION_11\n        targetCompatibility = JavaVersion.VERSION_11\n    }\n}\n\ndependencies {}\n',
            encoding="utf-8",
        )
        meta = {
            "slug": slug,
            "app_name": app_name.strip() or "SparkApp",
            "package_id": pkg,
            "version_name": version_name,
            "mode": mode,
            "accent_hex": accent_hex,
            "allow_internet": allow_internet,
            "prompt": prompt,
            "has_html": bool(html_code),
        }
        (proj_dir / "spark_project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"slug": slug, "package_id": pkg, "proj_dir": proj_dir, "main_dir": main_dir, "java_file": java_dir / "MainActivity.java"}

    def compile_apk_sync(
        self,
        *,
        slug: str,
        app_name: str,
        package_id: str,
        version_name: str,
        mode: str,
        progress_cb: Callable[[str, int, str], None],
    ) -> dict[str, Any]:
        self._cancel_event.clear()
        jdk_home = self.find_jdk_home()
        sdk = self.find_android_sdk()
        if jdk_home is None:
            raise RuntimeError("No working JDK (javac/keytool/jar) found. Install JDK 17 or 21.")
        if sdk is None:
            raise RuntimeError("Android SDK (platforms + build-tools) not found under AppData\\Local\\Android\\Sdk.")

        proj_dir = get_user_data_dir() / "data" / "app_projects" / slug
        main_dir = proj_dir / "app" / "src" / "main"
        work_dir = proj_dir / "build_work"
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        for sub in ("gen", "obj", "dex"):
            (work_dir / sub).mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["JAVA_HOME"] = str(jdk_home)
        env["ANDROID_HOME"] = str(sdk["sdk_root"])
        env["PATH"] = f"{jdk_home / 'bin'};{sdk['build_tools_dir']};{env.get('PATH', '')}"

        bt = sdk["build_tools_dir"]
        android_jar = sdk["android_jar"]
        target_sdk = int(sdk["target_sdk"])
        ver_code = int(time.time()) % 1000000 + 1

        progress_cb("compiling_resources", 60, "Compiling app icon, strings, and AndroidManifest.xml with aapt2…")
        res_zip = work_dir / "res.zip"
        rc, out = self._run_tool(
            [str(bt / "aapt2.exe"), "compile", "--dir", str(main_dir / "res"), "-o", str(res_zip)],
            env,
        )
        if rc != 0:
            raise RuntimeError(f"aapt2 compile failed:\n{out}")

        unaligned_apk = work_dir / "unaligned.apk"
        link_cmd = [
            str(bt / "aapt2.exe"),
            "link",
            "--manifest",
            str(main_dir / "AndroidManifest.xml"),
            "-I",
            str(android_jar),
            str(res_zip),
            "--min-sdk-version",
            "24",
            "--target-sdk-version",
            str(target_sdk),
            "--version-code",
            str(ver_code),
            "--version-name",
            version_name or "1.0.0",
            "--java",
            str(work_dir / "gen"),
            "-o",
            str(unaligned_apk),
        ]
        assets_root = main_dir / "assets"
        if assets_root.exists() and any(assets_root.rglob("*")):
            link_cmd.extend(["-A", str(assets_root)])
        rc, out = self._run_tool(link_cmd, env)
        if rc != 0:
            raise RuntimeError(f"aapt2 link failed:\n{out}")

        progress_cb("compiling_java", 72, f"Compiling Java/Android classes with {jdk_home.name}…")
        java_files = [str(p) for p in (main_dir / "java").rglob("*.java")]
        java_files.extend(str(p) for p in (work_dir / "gen").rglob("*.java"))
        rc, out = self._run_tool(
            [
                str(jdk_home / "bin" / "javac.exe"),
                "-encoding",
                "UTF-8",
                "-source",
                "11",
                "-target",
                "11",
                "-classpath",
                str(android_jar),
                "-d",
                str(work_dir / "obj"),
                *java_files,
            ],
            env,
        )
        if rc != 0:
            raise RuntimeError(f"javac failed:\n{out}")

        progress_cb("dexing_apk", 82, "Translating JVM bytecode to Android DEX (d8)…")
        class_files = [str(p) for p in (work_dir / "obj").rglob("*.class")]
        if not class_files:
            raise RuntimeError("No compiled .class files produced.")
        rc, out = self._run_tool(
            [
                str(bt / "d8.bat"),
                "--release",
                "--min-api",
                "24",
                "--lib",
                str(android_jar),
                "--output",
                str(work_dir / "dex"),
                *class_files,
            ],
            env,
        )
        if rc != 0:
            raise RuntimeError(f"d8 dexing failed:\n{out}")

        dex_files = [p.name for p in (work_dir / "dex").glob("*.dex")]
        if not dex_files:
            raise RuntimeError("d8 produced no classes.dex file.")

        with_dex = work_dir / "with_dex.apk"
        shutil.copy2(unaligned_apk, with_dex)
        rc, out = self._run_tool(
            [str(jdk_home / "bin" / "jar.exe"), "uf", str(with_dex), *dex_files],
            env,
            cwd=work_dir / "dex",
        )
        if rc != 0:
            raise RuntimeError(f"Packaging classes.dex failed:\n{out}")

        progress_cb("signing_apk", 91, "Zip-aligning & signing final Android .apk (v2 + v3)…")
        aligned_apk = work_dir / "aligned.apk"
        rc, out = self._run_tool([str(bt / "zipalign.exe"), "-f", "4", str(with_dex), str(aligned_apk)], env)
        if rc != 0:
            raise RuntimeError(f"zipalign failed:\n{out}")

        apps_out_dir = get_user_data_dir() / "data" / "apps"
        apps_out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        apk_filename = f"{slug}_{stamp}.apk"
        final_apk = apps_out_dir / apk_filename
        ks_path = self._ensure_keystore(jdk_home)

        rc, out = self._run_tool(
            [
                str(bt / "apksigner.bat"),
                "sign",
                "--ks",
                str(ks_path),
                "--ks-pass",
                "pass:android",
                "--key-pass",
                "pass:android",
                "--out",
                str(final_apk),
                str(aligned_apk),
            ],
            env,
        )
        if rc != 0:
            raise RuntimeError(f"apksigner failed:\n{out}")

        progress_cb("verifying_apk", 96, "Verifying APK signature and exporting Android Studio source ZIP…")
        rc, verify_out = self._run_tool([str(bt / "apksigner.bat"), "verify", "--verbose", str(final_apk)], env)
        if rc != 0:
            raise RuntimeError(f"APK signature verification failed:\n{verify_out}")

        # Export clean project ZIP (excluding temporary build_work)
        zip_filename = f"{slug}_{stamp}_source.zip"
        zip_path = apps_out_dir / zip_filename
        import zipfile

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in proj_dir.rglob("*"):
                if "build_work" in item.parts or item.is_dir():
                    continue
                zf.write(item, item.relative_to(proj_dir))

        meta = {
            "filename": apk_filename,
            "zip_filename": zip_filename,
            "slug": slug,
            "app_name": app_name,
            "package_id": package_id,
            "version_name": version_name,
            "mode": mode,
            "size_bytes": final_apk.stat().st_size,
            "size_mb": round(final_apk.stat().st_size / (1024 * 1024), 2),
            "platform": sdk["platform_name"],
            "build_tools": sdk["build_tools_name"],
            "jdk": jdk_home.name,
            "created_at": time.time(),
            "apk_url": f"/api/apps/file/{apk_filename}",
            "zip_url": f"/api/apps/file/{zip_filename}",
            "preview_url": f"/api/apps/preview/{slug}" if (main_dir / "assets" / "www" / "index.html").exists() else None,
        }
        (apps_out_dir / f"{final_apk.stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def list_apks(self) -> list[dict[str, Any]]:
        apps_dir = get_user_data_dir() / "data" / "apps"
        if not apps_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for apk_path in sorted(apps_dir.glob("*.apk"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = apps_dir / f"{apk_path.stem}.json"
            if meta_file.exists():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    data["size_bytes"] = apk_path.stat().st_size
                    data["size_mb"] = round(apk_path.stat().st_size / (1024 * 1024), 2)
                    items.append(data)
                    continue
                except Exception:
                    pass
            items.append(
                {
                    "filename": apk_path.name,
                    "app_name": apk_path.stem,
                    "package_id": "com.sparklocal.app",
                    "version_name": "1.0.0",
                    "mode": "webapp",
                    "size_bytes": apk_path.stat().st_size,
                    "size_mb": round(apk_path.stat().st_size / (1024 * 1024), 2),
                    "created_at": apk_path.stat().st_mtime,
                    "apk_url": f"/api/apps/file/{apk_path.name}",
                }
            )
        return items

    def install_via_adb_sync(self, filename: str) -> str:
        sdk = self.find_android_sdk()
        if not sdk or not sdk.get("adb"):
            raise RuntimeError("ADB (platform-tools/adb.exe) not found.")
        apk_path = get_user_data_dir() / "data" / "apps" / Path(filename).name
        if not apk_path.exists():
            raise FileNotFoundError(f"APK '{filename}' not found.")
        res = subprocess.run(
            [str(sdk["adb"]), "install", "-r", str(apk_path)],
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        output = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        if res.returncode != 0 or "Success" not in output:
            raise RuntimeError(output or "ADB install failed. Ensure USB debugging is enabled.")
        return output


TRAIN_BASE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "qwen2.5-1.5b",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen2.5-1.5B-Instruct (FP16 · ~3.1 GB) — Matches local 1.5B GGUF",
        "size_gb": 3.1,
        "gguf_match": "qwen2.5-1.5b",
    },
    {
        "id": "qwen2.5-0.5b",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "Qwen2.5-0.5B-Instruct (FP16 · ~1.0 GB) — Ultra-Fast Training",
        "size_gb": 1.0,
        "gguf_match": "qwen2.5-0.5b",
    },
]


class TrainManager:
    """Manages industry-style AI training datasets (SFT/DPO/Rules), active style injection, and GPU LoRA fine-tuning."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancel_event = threading.Event()
        self._state_path = get_user_data_dir() / "data" / "training_studio.json"

    def _default_state(self) -> dict[str, Any]:
        return {
            "settings": {
                "apply_trained_style": True,
                "active_lora": "",
                "lora_scale": 1.0,
            },
            "rules": [
                {
                    "id": "rule_hinglish",
                    "title": "Clean Hinglish Matching",
                    "instruction": "When the user asks in Hinglish (Hindi written in English letters), reply in natural Hinglish with clear English technical keywords and simple everyday Hindi connectors.",
                    "enabled": True,
                },
                {
                    "id": "rule_structured",
                    "title": "Structured Industry Answers",
                    "instruction": "Start with a direct 1-line conclusion, then give clean numbered steps or actionable bullet points without filler fluff.",
                    "enabled": False,
                },
            ],
            "sft_examples": [],
            "dpo_pairs": [],
        }

    def load_state(self) -> dict[str, Any]:
        with self._lock:
            if not self._state_path.exists():
                data = self._default_state()
                self.save_state(data)
                return data
            try:
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
                default = self._default_state()
                for k, v in default.items():
                    data.setdefault(k, v)
                if isinstance(data.get("settings"), dict):
                    for sk, sv in default["settings"].items():
                        data["settings"].setdefault(sk, sv)
                return data
            except Exception:
                return self._default_state()

    def save_state(self, data: dict[str, Any]) -> None:
        with self._lock:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def add_rule(self, title: str, instruction: str, enabled: bool = True) -> dict[str, Any]:
        with self._lock:
            st = self.load_state()
            item = {
                "id": f"rule_{int(time.time() * 1000)}",
                "title": (title or "Custom Rule").strip(),
                "instruction": instruction.strip(),
                "enabled": bool(enabled),
            }
            st["rules"].insert(0, item)
            self.save_state(st)
            return item

    def toggle_rule(self, rule_id: str, enabled: bool) -> bool:
        with self._lock:
            st = self.load_state()
            for r in st["rules"]:
                if r["id"] == rule_id:
                    r["enabled"] = bool(enabled)
                    self.save_state(st)
                    return True
            return False

    def delete_rule(self, rule_id: str) -> bool:
        with self._lock:
            st = self.load_state()
            before = len(st["rules"])
            st["rules"] = [r for r in st["rules"] if r["id"] != rule_id]
            if len(st["rules"]) != before:
                self.save_state(st)
                return True
            return False

    def add_sft_example(self, prompt: str, response: str, category: str = "General", enabled: bool = True) -> dict[str, Any]:
        with self._lock:
            st = self.load_state()
            item = {
                "id": f"sft_{int(time.time() * 1000)}_{len(st['sft_examples'])}",
                "prompt": prompt.strip(),
                "response": response.strip(),
                "category": (category or "General").strip(),
                "enabled": bool(enabled),
                "created_at": time.time(),
            }
            st["sft_examples"].insert(0, item)
            self.save_state(st)
            return item

    def delete_sft_example(self, ex_id: str) -> bool:
        with self._lock:
            st = self.load_state()
            before = len(st["sft_examples"])
            st["sft_examples"] = [x for x in st["sft_examples"] if x["id"] != ex_id]
            if len(st["sft_examples"]) != before:
                self.save_state(st)
                return True
            return False

    def add_dpo_pair(self, prompt: str, chosen: str, rejected: str, enabled: bool = True) -> dict[str, Any]:
        with self._lock:
            st = self.load_state()
            item = {
                "id": f"dpo_{int(time.time() * 1000)}_{len(st['dpo_pairs'])}",
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
                "enabled": bool(enabled),
                "created_at": time.time(),
            }
            st["dpo_pairs"].insert(0, item)
            self.save_state(st)
            return item

    def delete_dpo_pair(self, pair_id: str) -> bool:
        with self._lock:
            st = self.load_state()
            before = len(st["dpo_pairs"])
            st["dpo_pairs"] = [x for x in st["dpo_pairs"] if x["id"] != pair_id]
            if len(st["dpo_pairs"]) != before:
                self.save_state(st)
                return True
            return False

    def update_settings(self, *, apply_trained_style: bool | None = None, active_lora: str | None = None, lora_scale: float | None = None) -> dict[str, Any]:
        with self._lock:
            st = self.load_state()
            if apply_trained_style is not None:
                st["settings"]["apply_trained_style"] = bool(apply_trained_style)
            if active_lora is not None:
                st["settings"]["active_lora"] = Path(active_lora).name if active_lora.strip() else ""
            if lora_scale is not None:
                st["settings"]["lora_scale"] = round(max(0.1, min(2.0, float(lora_scale))), 2)
            self.save_state(st)
            return st["settings"]

    @staticmethod
    def _toks(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9\u0900-\u097f]{2,}", (text or "").lower()))

    def retrieve_relevant_examples(self, query: str, k: int = 3) -> list[dict[str, str]]:
        st = self.load_state()
        q_toks = self._toks(query)
        candidates: list[tuple[float, dict[str, str]]] = []
        for idx, ex in enumerate(st.get("sft_examples", [])):
            if not ex.get("enabled", True):
                continue
            p_toks = self._toks(ex.get("prompt", "") + " " + ex.get("category", ""))
            overlap = len(q_toks & p_toks) / max(1, len(q_toks | p_toks)) if q_toks and p_toks else 0.0
            recency_bonus = max(0.0, 0.08 - idx * 0.005)
            candidates.append((overlap + recency_bonus, {"prompt": ex["prompt"], "response": ex["response"], "kind": "SFT"}))
        for idx, dp in enumerate(st.get("dpo_pairs", [])):
            if not dp.get("enabled", True):
                continue
            p_toks = self._toks(dp.get("prompt", ""))
            overlap = len(q_toks & p_toks) / max(1, len(q_toks | p_toks)) if q_toks and p_toks else 0.0
            recency_bonus = max(0.0, 0.06 - idx * 0.005)
            candidates.append((overlap + recency_bonus, {"prompt": dp["prompt"], "response": dp["chosen"], "kind": "DPO"}))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in candidates[:k]]

    def build_training_prompt_block(self, query: str, ignore_toggle: bool = False) -> str:
        st = self.load_state()
        if not ignore_toggle and not st["settings"].get("apply_trained_style", True):
            return ""
        active_rules = [r for r in st.get("rules", []) if r.get("enabled", True) and r.get("instruction", "").strip()]
        examples = self.retrieve_relevant_examples(query, k=3)
        if not active_rules and not examples:
            return ""
        parts = ["USER-TRAINED ANSWER BEHAVIOR & EXAMPLES (HIGH PRIORITY — FOLLOW THIS STYLE):"]
        for r in active_rules[:8]:
            parts.append(f"- [{r.get('title', 'Rule')}] {r['instruction']}")
        if examples:
            parts.append("ALIGNED DEMONSTRATION EXAMPLES:")
            for idx, ex in enumerate(examples, start=1):
                ans_trim = ex["response"][:900]
                parts.append(f"Example {idx} User: {ex['prompt'][:250]}\nExample {idx} Ideal Answer: {ans_trim}")
        return "\n".join(parts)

    def get_lora_for_model(self, model_path: Path) -> tuple[Path | None, float]:
        st = self.load_state()
        fname = (st["settings"].get("active_lora") or "").strip()
        if not fname:
            return None, 1.0
        lora_dir = get_user_data_dir() / "data" / "lora_adapters"
        adapter_path = lora_dir / Path(fname).name
        if not adapter_path.exists():
            return None, 1.0
        meta_path = adapter_path.with_suffix(".json")
        base_family = "qwen2.5-1.5b"
        if meta_path.exists():
            try:
                base_family = json.loads(meta_path.read_text(encoding="utf-8")).get("base_family", base_family)
            except Exception:
                pass
        model_low = model_path.name.lower()
        if base_family == "qwen2.5-1.5b" and "1.5b" not in model_low:
            return None, 1.0
        if base_family == "qwen2.5-0.5b" and "0.5b" not in model_low:
            return None, 1.0
        return adapter_path, float(st["settings"].get("lora_scale", 1.0))

    def base_models_status(self) -> list[dict[str, Any]]:
        root = get_user_data_dir() / "models" / "train_base"
        root.mkdir(parents=True, exist_ok=True)
        out = []
        for item in TRAIN_BASE_CATALOG:
            dest = root / item["id"]
            has_weights = dest.exists() and (dest / "config.json").exists() and any(dest.glob("*.safetensors"))
            out.append({
                **item,
                "local_dir": str(dest),
                "downloaded": has_weights,
            })
        return out

    def list_adapters(self) -> list[dict[str, Any]]:
        lora_dir = get_user_data_dir() / "data" / "lora_adapters"
        lora_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for p in sorted(lora_dir.glob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True):
            meta_file = p.with_suffix(".json")
            if meta_file.exists():
                try:
                    items.append(json.loads(meta_file.read_text(encoding="utf-8")))
                    continue
                except Exception:
                    pass
            items.append({
                "filename": p.name,
                "run_name": p.stem,
                "base_family": "qwen2.5-1.5b",
                "algorithm": "SFT",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "created_at": p.stat().st_mtime,
            })
        return items

    def delete_adapter(self, filename: str) -> bool:
        safe = Path(filename).name
        lora_dir = get_user_data_dir() / "data" / "lora_adapters"
        p = lora_dir / safe
        if not p.exists():
            return False
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
        peft_dir = lora_dir / f"{p.stem}_peft"
        if peft_dir.exists():
            shutil.rmtree(peft_dir, ignore_errors=True)
        st = self.load_state()
        if st["settings"].get("active_lora") == safe:
            self.update_settings(active_lora="")
        return True

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._proc_lock:
            proc = self._active_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def run_worker_sync(self, args: list[str], event_cb: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        self._cancel_event.clear()
        rt = find_train_runtime()
        if rt is None:
            raise RuntimeError("PyTorch CUDA training runtime (music_venv + train_worker.py) not found.")

        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "TCL_LIBRARY", "TK_LIBRARY", "_MEIPASS2"):
            env.pop(key, None)
        venv_scripts = str(rt["python"].parent)
        py_home = str(rt["python"].parent.parent)
        env["PATH"] = os.pathsep.join([venv_scripts, env.get("PATH", "")])
        env["PYTHONSAFEPATH"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["TQDM_DISABLE"] = "1"

        cmd = [str(rt["python"]), "-P", str(rt["worker"]), *args]
        proc = subprocess.Popen(
            cmd,
            cwd=py_home,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        with self._proc_lock:
            self._active_proc = proc

        last_done: dict[str, Any] = {}
        tail_lines: deque[str] = deque(maxlen=40)
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        ev = json.loads(line)
                        if ev.get("type") == "error":
                            raise RuntimeError(ev.get("error") or "Training worker failed.")
                        if ev.get("type") == "done":
                            last_done = ev
                        event_cb(ev)
                        continue
                    except json.JSONDecodeError:
                        pass
                tail_lines.append(line)
            rc = proc.wait()
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

        if self._cancel_event.is_set():
            raise RuntimeError("Training cancelled by user.")
        if rc != 0:
            raise RuntimeError(f"Training process exited ({rc}):\n" + "\n".join(tail_lines)[-1200:])
        return last_done


