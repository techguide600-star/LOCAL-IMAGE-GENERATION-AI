"""Subprocess worker for 100% offline ACE-Step music & vocal generation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path


def _apply_fast_gpu_optimizations(pipe) -> None:
    """Fit ACE-Step 3.5B cleanly inside 6 GB VRAM via INT4 TensorCore quantization."""
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        return

    torch.backends.cudnn.benchmark = True
    try:
        from torchao.quantization import int4_weight_only, quantize_
    except Exception:
        return

    print("PROGRESS: Optimizing ACE-Step 3.5B weights (INT4 TensorCore) for fast GPU generation...", flush=True)
    for blk in list(pipe.ace_step_transformer.transformer_blocks):
        blk.to("cuda")
        quantize_(blk, int4_weight_only(group_size=128), filter_fn=lambda m, _fqn: isinstance(m, nn.Linear))
    pipe.ace_step_transformer.to("cuda")
    pipe.ace_step_transformer.torchao_quantized = True
    torch.cuda.empty_cache()

    orig_latents2audio = pipe.latents2audio

    def _free_transformer_then_decode(*args, **kwargs):
        print("PROGRESS: Diffusion complete — decoding stereo 48kHz audio...", flush=True)
        try:
            del pipe.ace_step_transformer
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        return orig_latents2audio(*args, **kwargs)

    pipe.latents2audio = _free_transformer_then_decode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    # Enforce strict offline mode for Hugging Face / Transformers
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    repo_dir = cfg.get("ace_repo_dir")
    if repo_dir and Path(repo_dir).exists() and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    print("PROGRESS: Loading ACE-Step 3.5B pipeline...", flush=True)
    from acestep.pipeline_ace_step import ACEStepPipeline

    pipe = ACEStepPipeline(
        checkpoint_dir=cfg["checkpoint_dir"],
        dtype="bfloat16",
        cpu_offload=True,
        overlapped_decode=True,
    )
    if not pipe.loaded:
        pipe.load_checkpoint(pipe.checkpoint_dir)

    _apply_fast_gpu_optimizations(pipe)

    orig_get_lang = pipe.get_lang

    def _get_lang_with_devanagari(text: str) -> str:
        if any("\u0900" <= ch <= "\u097f" for ch in text):
            return "hi"
        return orig_get_lang(text)

    pipe.get_lang = _get_lang_with_devanagari

    seed = int(cfg.get("seed", -1))
    manual_seeds = [seed] if seed >= 0 else None

    print(
        f"PROGRESS: Generating {cfg['duration']}s track ({cfg['steps']} steps) on RTX GPU...",
        flush=True,
    )
    out = pipe(
        format="wav",
        audio_duration=float(cfg["duration"]),
        prompt=cfg["prompt"],
        lyrics=cfg.get("lyrics") or "[instrumental]",
        infer_step=int(cfg.get("steps", 28)),
        guidance_scale=float(cfg.get("guidance_scale", 15.0)),
        scheduler_type=cfg.get("scheduler_type", "euler"),
        cfg_type="apg",
        manual_seeds=manual_seeds,
        save_path=cfg["out_path"],
    )

    # ACEStepPipeline returns [audio_path, ..., params_dict]
    if not Path(cfg["out_path"]).exists() and isinstance(out, (list, tuple)) and out:
        first_audio = Path(str(out[0]))
        if first_audio.exists() and first_audio.resolve() != Path(cfg["out_path"]).resolve():
            first_audio.replace(cfg["out_path"])

    if not Path(cfg["out_path"]).exists():
        print("ERROR: Output audio file was not created.", file=sys.stderr, flush=True)
        return 1

    print("PROGRESS: Done!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
