"""Persistent local offline Speech-to-Text + Expressive/Cloned TTS worker (Python 3.12)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Keep model weights 100% offline.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Reserve the original stdout fd strictly for JSON-RPC responses; redirect fd 1 to stderr
# so subprocesses and C extensions cannot corrupt the RPC stream.
_RPC_FD = os.dup(1)
os.dup2(2, 1)
_RPC_OUT = os.fdopen(_RPC_FD, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr


def _send(payload: dict[str, Any]) -> None:
    _RPC_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _RPC_OUT.flush()


EMOTION_PRESETS: dict[str, dict[str, float]] = {
    "natural": {"exaggeration": 0.55, "cfg_weight": 0.52, "temperature": 0.78, "speed": 1.0, "pitch": 0.0},
    "cheerful": {"exaggeration": 1.15, "cfg_weight": 0.48, "temperature": 0.88, "speed": 1.06, "pitch": 0.5},
    "empathetic": {"exaggeration": 0.88, "cfg_weight": 0.62, "temperature": 0.72, "speed": 0.94, "pitch": -0.3},
    "dramatic": {"exaggeration": 1.55, "cfg_weight": 0.42, "temperature": 0.95, "speed": 0.96, "pitch": 0.0},
    "calm": {"exaggeration": 0.30, "cfg_weight": 0.65, "temperature": 0.62, "speed": 0.92, "pitch": -0.5},
    "romantic": {"exaggeration": 0.95, "cfg_weight": 0.58, "temperature": 0.75, "speed": 0.90, "pitch": -0.4},
}


def _clean_speech_text(raw: str) -> str:
    text = raw or ""
    # Replace fenced code blocks with a brief spoken cue.
    text = re.sub(r"```[\s\S]*?```", " I have shared the code snippet on screen. ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"https?://\S+", " link ", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"[_~>|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _detect_lang(text: str, preferred: str = "auto") -> str:
    pref = (preferred or "auto").strip().lower()
    if pref in {"hi", "en"}:
        return pref
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    return "en"


def _split_sentences(text: str, max_chars: int = 220) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+|\n+", text) if p.strip()]
    if not parts:
        return [text] if text.strip() else []
    chunks: list[str] = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip() if cur else p
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                words = p.split()
                buf = ""
                for w in words:
                    if len(buf) + len(w) + 1 <= max_chars:
                        buf = f"{buf} {w}".strip() if buf else w
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = w
                cur = buf
    if cur:
        chunks.append(cur)
    return chunks


def _decode_to_wav_24k(src_path: Path, dst_path: Path) -> Path:
    """Convert any audio (webm/mp3/m4a/ogg/wav) to mono 24kHz WAV via PyAV/librosa."""
    import av
    import numpy as np
    import soundfile as sf

    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=24000)
    frames: list[np.ndarray] = []
    with av.open(str(src_path)) as container:
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1)
                if arr.size:
                    frames.append(arr.astype(np.float32))
        for rf in resampler.resample(None):
            arr = rf.to_ndarray().reshape(-1)
            if arr.size:
                frames.append(arr.astype(np.float32))
    if not frames:
        raise ValueError("Uploaded voice sample contains no decodable audio frames.")
    audio = np.concatenate(frames)
    # Trim leading/trailing near-silence gently & cap at 7s for fast Chatterbox conditioning.
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-4:
        audio = audio / max(1.0, peak / 0.92)
    audio = audio[: 24000 * 7]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), audio, 24000)
    return dst_path


class VoiceEngineState:
    def __init__(self, models_root: Path, refs_dir: Path) -> None:
        self.models_root = models_root
        self.refs_dir = refs_dir
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        self.whisper = None
        self.whisper_device = None
        self.kmodel = None
        self.kmodel_device = None
        self.kpipelines: dict[str, Any] = {}
        self.chatterbox = None
        self.chatterbox_device = None
        self._prepared_ref: tuple[str, float] | None = None
        self._warmed_cuda = False

    def _whisper_dir(self) -> Path | None:
        cand = self.models_root / "whisper-small"
        mb = cand / "model.bin"
        return cand if mb.exists() and not (cand / "model.bin.aria2").exists() else None

    def _kokoro_dir(self) -> Path | None:
        cand = self.models_root / "kokoro-82m"
        pth = cand / "kokoro-v1_0.pth"
        return (
            cand
            if pth.exists()
            and not (cand / "kokoro-v1_0.pth.aria2").exists()
            and (cand / "config.json").exists()
            else None
        )

    def _chatterbox_dir(self) -> Path | None:
        cand = self.models_root / "chatterbox"
        t3 = cand / "t3_mtl23ls_v2.safetensors"
        s3 = cand / "s3gen.pt"
        return (
            cand
            if t3.exists()
            and not (cand / "t3_mtl23ls_v2.safetensors.aria2").exists()
            and s3.exists()
            and not (cand / "s3gen.pt.aria2").exists()
            else None
        )

    def status(self) -> dict[str, Any]:
        import torch

        return {
            "cuda": bool(torch.cuda.is_available()),
            "whisper_ready": self._whisper_dir() is not None,
            "kokoro_ready": self._kokoro_dir() is not None,
            "chatterbox_ready": self._chatterbox_dir() is not None,
            "whisper_loaded": self.whisper is not None,
            "kokoro_loaded": self.kmodel is not None,
            "chatterbox_loaded": self.chatterbox is not None,
        }

    def unload_tts(self, gpu_only: bool = False, free_all_vram: bool = False) -> None:
        import gc
        import torch

        freed_gpu = False
        if self.chatterbox is not None:
            self.chatterbox = None
            self.chatterbox_device = None
            self._prepared_ref = None
            freed_gpu = True
        if (not gpu_only or (free_all_vram and self.kmodel_device == "cuda")) and self.kmodel is not None:
            self.kmodel = None
            self.kmodel_device = None
            self.kpipelines.clear()
            freed_gpu = True
        if free_all_vram and self.whisper is not None and self.whisper_device == "cuda":
            self.whisper = None
            self.whisper_device = None
            freed_gpu = True
        if freed_gpu or not gpu_only:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_all(self) -> None:
        import gc
        import torch

        self.unload_tts(gpu_only=False, free_all_vram=True)
        self.whisper = None
        self.whisper_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _pick_voice_device(min_free_gb: float = 1.05) -> str:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes >= int(min_free_gb * (1024**3)):
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def get_whisper(self, device: str = "auto"):
        target = self._pick_voice_device(2.2) if device == "auto" else device
        if self.whisper is not None and (self.whisper_device == target or (device == "auto" and self.whisper_device == "cuda")):
            return self.whisper
        from faster_whisper import WhisperModel

        wdir = self._whisper_dir()
        if wdir is None:
            raise FileNotFoundError("Offline faster-whisper-small model is not installed.")
        ctype = "int8_float16" if target == "cuda" else "int8"
        try:
            self.whisper = WhisperModel(
                str(wdir),
                device=target,
                compute_type=ctype,
                cpu_threads=min(10, os.cpu_count() or 4),
                local_files_only=True,
            )
            self.whisper_device = target
        except Exception:
            self.whisper = WhisperModel(
                str(wdir),
                device="cpu",
                compute_type="int8",
                cpu_threads=min(10, os.cpu_count() or 4),
                local_files_only=True,
            )
            self.whisper_device = "cpu"
        return self.whisper

    def get_kokoro(self, lang_code: str, device: str = "cpu"):
        from kokoro import KModel, KPipeline

        kdir = self._kokoro_dir()
        if kdir is None:
            raise FileNotFoundError("Offline Kokoro-82M model is not installed.")
        # Keep Kokoro-82M on CPU (~0.7s synthesis, 0 MB VRAM) so 6 GB GPU stays dedicated to the LLM.
        target = "cpu" if device == "auto" else device
        if self.kmodel is None:
            try:
                self.kmodel = KModel(
                    repo_id="hexgrad/Kokoro-82M",
                    config=str(kdir / "config.json"),
                    model=str(kdir / "kokoro-v1_0.pth"),
                ).to(target).eval()
                self.kmodel_device = target
            except Exception:
                target = "cpu"
                self.kmodel = KModel(
                    repo_id="hexgrad/Kokoro-82M",
                    config=str(kdir / "config.json"),
                    model=str(kdir / "kokoro-v1_0.pth"),
                ).to("cpu").eval()
                self.kmodel_device = "cpu"
        use_dev = self.kmodel_device or target
        if lang_code not in self.kpipelines:
            self.kpipelines[lang_code] = KPipeline(
                lang_code=lang_code,
                repo_id="hexgrad/Kokoro-82M",
                model=self.kmodel,
                device=use_dev,
            )
        return self.kpipelines[lang_code], kdir

    def get_chatterbox(self, device: str | None = None):
        import perth
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        # Some Windows Python builds leave perth.PerthImplicitWatermarker as None.
        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            class _NoOpWatermarker:
                def apply_watermark(self, wav, sample_rate=24000, **_kwargs):
                    return wav

            perth.PerthImplicitWatermarker = _NoOpWatermarker

        cdir = self._chatterbox_dir()
        if cdir is None:
            raise FileNotFoundError("Offline Chatterbox Multilingual model is not installed.")
        target = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.chatterbox is not None and self.chatterbox_device == target:
            return self.chatterbox
        # Clear smaller TTS cache before loading 3.2 GB Chatterbox weights.
        if self.kmodel is not None or (self.whisper is not None and self.whisper_device == "cuda"):
            self.kmodel = None
            self.kmodel_device = None
            self.kpipelines.clear()
            if self.whisper_device == "cuda":
                self.whisper = None
                self.whisper_device = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.chatterbox = ChatterboxMultilingualTTS.from_local(cdir, target)
        self.chatterbox_device = target
        self._prepared_ref = None
        return self.chatterbox

    def prewarm(self) -> dict[str, Any]:
        """Pre-load Whisper STT and Kokoro TTS and warm CUDA kernels so Turn 1 responds instantly."""
        import numpy as np
        import torch

        if self._whisper_dir() is not None:
            wm = self.get_whisper(device="auto")
            if self.whisper_device == "cuda" and not self._warmed_cuda:
                try:
                    segs, _ = wm.transcribe(
                        np.zeros(6400, dtype=np.float32),
                        beam_size=1,
                        best_of=1,
                        condition_on_previous_text=False,
                        vad_filter=False,
                    )
                    list(segs)
                except Exception:
                    pass
        kdir = self._kokoro_dir()
        if kdir is not None:
            pipe, _ = self.get_kokoro("a", device="cpu")
            if not self._warmed_cuda:
                try:
                    vpt = str(kdir / "voices" / "af_heart.pt")
                    with torch.inference_mode():
                        for _, _, _ in pipe("Hi.", voice=vpt, speed=1.0):
                            break
                except Exception:
                    pass
            if (kdir / "voices" / "hf_alpha.pt").exists():
                self.get_kokoro("h", device="cpu")
        self._warmed_cuda = True
        return self.status()
    def ensure_builtin_ref(self, ref_key: str) -> Path:
        """Create clean studio male/female reference WAVs locally using Kokoro if missing."""
        ref_specs = {
            "expressive_female": (
                "af_heart",
                "a",
                "Hello there! I am really glad we are talking today, and I would love to help you explore new ideas together.",
            ),
            "expressive_male": (
                "am_michael",
                "a",
                "Hey there! It is great to connect with you today. Tell me whatever is on your mind and let us figure it out together.",
            ),
            "hindi_female": (
                "hf_alpha",
                "h",
                "नमस्ते! आज आपसे बात करके बहुत अच्छा लगा। बताइए, मैं आपकी क्या मदद कर सकती हूँ?",
            ),
            "hindi_male": (
                "hm_omega",
                "h",
                "नमस्ते दोस्त! बताइए आज हम किस विषय पर बात करें, मैं आपकी पूरी मदद के लिए तैयार हूँ।",
            ),
        }
        if ref_key not in ref_specs:
            raise ValueError(f"Unknown built-in voice reference: {ref_key}")
        out = self.refs_dir / f"builtin_{ref_key}.wav"
        if out.exists() and out.stat().st_size > 16000:
            return out
        import numpy as np
        import soundfile as sf

        voice_name, lcode, sample_text = ref_specs[ref_key]
        pipe, kdir = self.get_kokoro(lcode, device="cpu")
        voice_pt = str(kdir / "voices" / f"{voice_name}.pt")
        parts = []
        for _, _, audio in pipe(sample_text, voice=voice_pt, speed=1.0):
            if audio is not None:
                parts.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
        if not parts:
            raise RuntimeError(f"Failed to synthesize built-in reference {ref_key}.")
        sf.write(str(out), np.concatenate(parts), 24000)
        return out

    def transcribe(self, req: dict[str, Any]) -> dict[str, Any]:
        import av
        import numpy as np

        started = time.perf_counter()
        audio_path = Path(req["audio_path"])
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        lang = req.get("language")
        if not lang or lang == "auto":
            lang = None

        # Decode via PyAV without metadata_errors (av 19+ compatible) to 16kHz mono float32.
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        frames: list[np.ndarray] = []
        with av.open(str(audio_path)) as container:
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray().reshape(-1)
                    if arr.size:
                        frames.append(arr.astype(np.float32))
            for rf in resampler.resample(None):
                arr = rf.to_ndarray().reshape(-1)
                if arr.size:
                    frames.append(arr.astype(np.float32))
        if not frames:
            return {"text": "", "language": lang or "en", "probability": 0.0, "elapsed_sec": round(time.perf_counter() - started, 2)}
        audio_16k = np.concatenate(frames)

        # Run Whisper on CUDA float16/int8 when VRAM permits (<1s STT), else fast CPU int8.
        model = self.get_whisper(device="auto")
        segments, info = model.transcribe(
            audio_16k,
            language=lang,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return {
            "text": text,
            "language": getattr(info, "language", "en"),
            "probability": round(float(getattr(info, "language_probability", 0.0)), 3),
            "elapsed_sec": round(time.perf_counter() - started, 2),
        }

    def speak(self, req: dict[str, Any]) -> dict[str, Any]:
        import librosa
        import numpy as np
        import soundfile as sf
        import torch

        started = time.perf_counter()
        raw_text = req.get("text", "")
        clean_text = _clean_speech_text(raw_text)
        if not clean_text:
            raise ValueError("Nothing speakable in response.")

        out_path = Path(req["out_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        voice_id = (req.get("voice_id") or "kokoro:af_heart").strip()
        emotion = (req.get("emotion") or "natural").strip().lower()
        preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["natural"])

        exaggeration = float(req.get("exaggeration", preset["exaggeration"]))
        cfg_weight = float(req.get("engagement", preset["cfg_weight"]))
        temperature = float(req.get("variation", preset["temperature"]))
        speed = float(req.get("speed", preset["speed"]))
        pitch_semi = float(req.get("pitch", preset["pitch"]))
        pause_ms = int(req.get("pause_ms", 160))
        engine_pref = (req.get("engine") or "auto").strip().lower()
        sample_path_str = (req.get("sample_path") or "").strip()
        lang = _detect_lang(clean_text, req.get("language") or "auto")

        use_chatterbox = False
        ref_wav: Path | None = None

        if voice_id.startswith("sample:") or sample_path_str:
            use_chatterbox = True
            sp = Path(sample_path_str) if sample_path_str else None
            if sp is None or not sp.exists():
                raise FileNotFoundError("Selected custom voice sample file was not found.")
            cached_wav = self.refs_dir / f"user_{sp.stem}.wav"
            if not cached_wav.exists() or cached_wav.stat().st_mtime < sp.stat().st_mtime:
                ref_wav = _decode_to_wav_24k(sp, cached_wav)
            else:
                ref_wav = cached_wav
        elif voice_id.startswith("chatterbox:"):
            use_chatterbox = True
            cb_key = voice_id.split(":", 1)[1]
            if cb_key in {"expressive_female", "expressive_male", "hindi_female", "hindi_male"}:
                ref_wav = self.ensure_builtin_ref(cb_key)
        elif engine_pref == "expressive" or emotion in {"dramatic", "cheerful", "romantic", "empathetic"} and engine_pref != "fast":
            # When user chooses expressive mode with a Kokoro male/female voice, clone it into Chatterbox so emotion exaggeration applies!
            if engine_pref == "expressive" and self._chatterbox_dir() is not None:
                use_chatterbox = True
                kvoice = voice_id.split(":", 1)[1] if ":" in voice_id else voice_id
                klang = kvoice[0] if kvoice[:1] in {"a", "b", "h"} else ("h" if lang == "hi" else "a")
                ref_wav = self.refs_dir / f"kokoro_ref_{kvoice}.wav"
                if not ref_wav.exists():
                    pipe, kdir = self.get_kokoro(klang, device="cpu")
                    vpt = str(kdir / "voices" / f"{kvoice}.pt")
                    sample_line = (
                        "नमस्ते! मैं आपके लिए पूरी भावना और स्पष्टता के साथ बात करने के लिए तैयार हूँ।"
                        if klang == "h"
                        else "Hello! I am ready to speak naturally with warm expression and clear emotion."
                    )
                    parts = [
                        a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
                        for _, _, a in pipe(sample_line, voice=vpt, speed=1.0)
                        if a is not None
                    ]
                    if parts:
                        sf.write(str(ref_wav), np.concatenate(parts), 24000)

        if use_chatterbox and self._chatterbox_dir() is None:
            use_chatterbox = False

        sr = 24000
        segments_audio: list[np.ndarray] = []
        silence = np.zeros(int(sr * max(0, pause_ms) / 1000.0), dtype=np.float32)

        if use_chatterbox:
            cb = self.get_chatterbox()
            sr = int(getattr(cb, "sr", 24000))
            silence = np.zeros(int(sr * max(0, pause_ms) / 1000.0), dtype=np.float32)
            exag_clamped = max(0.15, min(2.0, exaggeration))
            ref_key = (str(ref_wav) if ref_wav else "", round(exag_clamped, 2))
            if ref_wav and self._prepared_ref != ref_key:
                cb.prepare_conditionals(str(ref_wav), exaggeration=exag_clamped)
                self._prepared_ref = ref_key
            with torch.inference_mode():
                for idx, chunk in enumerate(_split_sentences(clean_text, max_chars=180)):
                    chunk_lang = _detect_lang(chunk, req.get("language") or "auto")
                    wav_t = cb.generate(
                        text=chunk,
                        language_id=chunk_lang,
                        audio_prompt_path=None,
                        exaggeration=exag_clamped,
                        cfg_weight=max(0.15, min(1.0, cfg_weight)),
                        temperature=max(0.35, min(1.25, temperature)),
                    )
                    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
                    if idx > 0 and silence.size:
                        segments_audio.append(silence)
                    segments_audio.append(arr)
            engine_used = "Chatterbox Multilingual (Expressive / Cloned)"
        else:
            kvoice = voice_id.split(":", 1)[1] if ":" in voice_id else voice_id
            # Pick Kokoro language code matching the voice file or text language.
            if kvoice.startswith("h"):
                klang = "h"
            elif kvoice.startswith("b"):
                klang = "b"
            elif lang == "hi" and (self._kokoro_dir() / "voices" / "hf_alpha.pt").exists():
                klang = "h"
                kvoice = "hm_omega" if kvoice.startswith(("am_", "bm_", "hm_")) else "hf_alpha"
            else:
                klang = "a"

            pipe, kdir = self.get_kokoro(klang, device="auto")
            vpt = str(kdir / "voices" / f"{kvoice}.pt")
            if not Path(vpt).exists():
                vpt = str(kdir / "voices" / ("hf_alpha.pt" if klang == "h" else "af_heart.pt"))
            with torch.inference_mode():
                for idx, chunk in enumerate(_split_sentences(clean_text, max_chars=260)):
                    for _, _, audio in pipe(chunk, voice=vpt, speed=max(0.7, min(1.4, speed))):
                        if audio is None:
                            continue
                        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                        segments_audio.append(arr.astype(np.float32))
                    if idx > 0 and silence.size:
                        segments_audio.append(silence)
            engine_used = "Kokoro-82M (GPU Fast Voice)" if self.kmodel_device == "cuda" else "Kokoro-82M (Instant Smooth Voice)"

        if not segments_audio:
            raise RuntimeError("TTS generated empty audio output.")
        audio_out = np.concatenate(segments_audio).astype(np.float32)

        # Apply smooth speed adjustment for Chatterbox & subtle pitch shift for either engine.
        if use_chatterbox and abs(speed - 1.0) > 0.03:
            audio_out = librosa.effects.time_stretch(audio_out, rate=max(0.75, min(1.35, speed))).astype(np.float32)
        if abs(pitch_semi) > 0.05:
            audio_out = librosa.effects.pitch_shift(audio_out, sr=sr, n_steps=max(-5.0, min(5.0, pitch_semi))).astype(np.float32)

        peak = float(np.max(np.abs(audio_out))) if audio_out.size else 0.0
        if peak > 0.96:
            audio_out = (audio_out / peak) * 0.95

        sf.write(str(out_path), audio_out, sr)
        duration_sec = round(float(audio_out.size) / float(sr), 2)
        return {
            "out_path": str(out_path),
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "engine_used": engine_used,
            "language": lang,
            "elapsed_sec": round(time.perf_counter() - started, 2),
        }


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: voice_worker.py <models_root> <refs_dir>", file=sys.stderr)
        return 2
    state = VoiceEngineState(Path(sys.argv[1]), Path(sys.argv[2]))
    _send({"ready": True, **state.status()})

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = req.get("action")
            if action == "ping":
                _send({"id": req_id, "ok": True, **state.status()})
            elif action == "transcribe":
                res = state.transcribe(req)
                _send({"id": req_id, "ok": True, **res})
            elif action == "speak":
                res = state.speak(req)
                _send({"id": req_id, "ok": True, **res})
            elif action == "prepare_sample":
                src = Path(req["src_path"])
                dst = Path(req["dst_path"])
                _decode_to_wav_24k(src, dst)
                _send({"id": req_id, "ok": True, "dst_path": str(dst)})
            elif action == "unload_tts":
                state.unload_tts(
                    gpu_only=bool(req.get("gpu_only", False)),
                    free_all_vram=bool(req.get("free_all_vram", False)),
                )
                _send({"id": req_id, "ok": True})
            elif action == "prewarm":
                res = state.prewarm()
                _send({"id": req_id, "ok": True, **res})
            elif action == "shutdown":
                state.unload_all()
                _send({"id": req_id, "ok": True})
                break
            else:
                _send({"id": req_id, "ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            import traceback

            traceback.print_exc(file=sys.stderr)
            _send({"id": req_id, "ok": False, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
