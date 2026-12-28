"""Offline PyTorch CUDA LoRA Trainer (SFT & DPO) + GGUF LoRA Adapter Exporter."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _download_base(repo_id: str, dest_dir: Path) -> int:
    import shutil
    import subprocess
    from huggingface_hub import HfApi

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    dest_dir.mkdir(parents=True, exist_ok=True)
    emit({"type": "progress", "stage": "downloading_base", "percent": 2, "detail": f"Fetching file list for {repo_id}..."})

    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    wanted = []
    total_bytes = 0
    for sib in info.siblings or []:
        fn = sib.rfilename
        if fn.endswith((".safetensors", ".json", ".txt", ".model")) and not fn.startswith("."):
            sz = int(getattr(sib, "size", 0) or 0)
            wanted.append((fn, sz))
            total_bytes += sz

    if not wanted:
        raise RuntimeError(f"No downloadable model files found in {repo_id}")

    curl_exe = shutil.which("curl.exe") or shutil.which("curl")
    done_before = 0
    for idx, (fn, sz) in enumerate(wanted, start=1):
        target_path = dest_dir / fn
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if sz > 0 and target_path.exists() and target_path.stat().st_size == sz:
            done_before += sz
            continue

        file_url = f"https://huggingface.co/{repo_id}/resolve/main/{fn}"
        if curl_exe:
            ok = False
            for attempt in range(1, 20):
                cur_sz = target_path.stat().st_size if target_path.exists() else 0
                pct = min(96, max(4, int(((done_before + cur_sz) / max(total_bytes, 1)) * 92) + 4))
                emit({
                    "type": "progress",
                    "stage": "downloading_base",
                    "percent": pct,
                    "detail": f"Downloading {fn} ({idx}/{len(wanted)}) — {round(cur_sz / (1024**3), 2)} GB...",
                })
                proc = subprocess.Popen(
                    [curl_exe, "-sS", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "--speed-limit", "20000", "--speed-time", "30", "-o", str(target_path), file_url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                while proc.poll() is None:
                    time.sleep(2.5)
                    now_sz = target_path.stat().st_size if target_path.exists() else 0
                    pct = min(96, max(4, int(((done_before + now_sz) / max(total_bytes, 1)) * 92) + 4))
                    emit({
                        "type": "progress",
                        "stage": "downloading_base",
                        "percent": pct,
                        "detail": f"Downloading {fn} ({idx}/{len(wanted)}) — {round(now_sz / (1024**3), 2)} / {round(sz / (1024**3), 2)} GB",
                    })
                rc = proc.returncode or 0
                err_txt = (proc.stderr.read() or "").strip() if proc.stderr else ""
                if rc == 0 and (sz == 0 or (target_path.exists() and target_path.stat().st_size >= sz)):
                    ok = True
                    break
                time.sleep(2.0)
            if not ok:
                raise RuntimeError(f"Failed downloading {fn} after retries: {err_txt}")
        else:
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(dest_dir))
        done_before += sz

    emit({
        "type": "done",
        "percent": 100,
        "repo_id": repo_id,
        "local_dir": str(dest_dir),
        "size_gb": round(sum(p.stat().st_size for p in dest_dir.rglob("*") if p.is_file()) / (1024**3), 2),
    })
    return 0


def _convert_peft_to_gguf(adapter_dir: Path, out_gguf: Path, lora_alpha: float, base_arch: str = "qwen2") -> None:
    import gguf
    import numpy as np
    from safetensors.torch import load_file

    sf_path = adapter_dir / "adapter_model.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError("Trained PEFT adapter_model.safetensors not found.")

    state_dict = load_file(str(sf_path))
    target_map = {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
    }

    writer = gguf.GGUFWriter(str(out_gguf), base_arch)
    writer.add_string(gguf.Keys.General.TYPE, "adapter")
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(lora_alpha))

    added = 0
    for key, tensor in state_dict.items():
        m = re.search(r"layers\.(\d+)\.([a-zA-Z0-9_.]+)\.(lora_A|lora_B)\.weight$", key)
        if not m:
            continue
        layer_idx = m.group(1)
        mod_name = m.group(2)
        ab = "lora_a" if m.group(3) == "lora_A" else "lora_b"
        gguf_target = target_map.get(mod_name)
        if not gguf_target:
            continue
        arr = tensor.detach().cpu().to(dtype=tensor.dtype).float().numpy().astype(np.float16)
        writer.add_tensor(f"blk.{layer_idx}.{gguf_target}.weight.{ab}", arr)
        added += 1

    if added == 0:
        raise RuntimeError("No matching LoRA tensors exported from PEFT weights.")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _format_sft_pair(tokenizer, system_prompt: str, user_msg: str, assistant_msg: str, max_len: int):
    import torch

    msgs_prompt = []
    if system_prompt.strip():
        msgs_prompt.append({"role": "system", "content": system_prompt.strip()})
    msgs_prompt.append({"role": "user", "content": user_msg.strip()})

    prompt_text = tokenizer.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    full_text = prompt_text + assistant_msg.strip() + (tokenizer.eos_token or "<|im_end|>")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    if len(full_ids) <= len(prompt_ids) + 1:
        # Ensure at least answer tail is kept if prompt was very long
        keep_prompt = max(16, max_len // 2)
        prompt_ids = prompt_ids[:keep_prompt]
        ans_ids = tokenizer(assistant_msg.strip() + (tokenizer.eos_token or "<|im_end|>"), add_special_tokens=False, truncation=True, max_length=max_len - len(prompt_ids))["input_ids"]
        full_ids = prompt_ids + ans_ids

    mask_len = min(len(prompt_ids), len(full_ids))
    labels = ([-100] * mask_len) + full_ids[mask_len:]
    if all(x == -100 for x in labels):
        return None
    return {
        "input_ids": torch.tensor([full_ids], dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def _seq_logps(model, input_ids, labels) -> Any:
    import torch
    import torch.nn.functional as F

    out = model(input_ids=input_ids)
    logits = out.logits[:, :-1, :]
    target = labels[:, 1:]
    mask = target != -100
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    log_probs = F.log_softmax(logits.float(), dim=-1)
    per_tok = torch.gather(log_probs, dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    return (per_tok * mask.float()).sum(dim=-1)


def _run_training(cfg_path: Path) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_dir = Path(cfg["base_model_dir"])
    dataset_path = Path(cfg["dataset_path"])
    out_dir = Path(cfg["out_dir"])
    run_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", cfg.get("run_name", "spark_lora")).strip("_") or "spark_lora"
    algorithm = cfg.get("algorithm", "sft").lower()
    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("learning_rate", 2e-4))
    lora_r = int(cfg.get("lora_r", 8))
    lora_alpha = int(cfg.get("lora_alpha", lora_r * 2))
    max_seq_len = int(cfg.get("max_seq_len", 768))
    dpo_beta = float(cfg.get("dpo_beta", 0.1))
    grad_accum = int(cfg.get("grad_accum", 2))

    raw_items = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_items:
        raise RuntimeError("Training dataset is empty. Add at least 1 example first.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for PyTorch LoRA training.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    emit({"type": "progress", "stage": "loading_model", "percent": 6, "detail": f"Loading base weights from {base_dir.name} onto RTX CUDA..."})
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    model.train()

    emit({"type": "progress", "stage": "tokenizing", "percent": 14, "detail": f"Tokenizing {len(raw_items)} {algorithm.upper()} training records..."})
    encoded = []
    for item in raw_items:
        sys_p = item.get("system", "")
        user_p = item.get("prompt", "")
        if algorithm == "dpo":
            c_pair = _format_sft_pair(tokenizer, sys_p, user_p, item.get("chosen", ""), max_seq_len)
            r_pair = _format_sft_pair(tokenizer, sys_p, user_p, item.get("rejected", ""), max_seq_len)
            if c_pair and r_pair:
                encoded.append({"chosen": c_pair, "rejected": r_pair})
        else:
            s_pair = _format_sft_pair(tokenizer, sys_p, user_p, item.get("response", ""), max_seq_len)
            if s_pair:
                encoded.append(s_pair)

    if not encoded:
        raise RuntimeError(f"No valid {algorithm.upper()} examples found to train on.")

    total_micro_steps = len(encoded) * epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / grad_accum))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.01)

    def _lr_for_step(step_idx: int) -> float:
        warmup = max(1, int(total_opt_steps * 0.1))
        if step_idx < warmup:
            return lr * float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(1, total_opt_steps - warmup))
        return lr * max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    started = time.perf_counter()
    loss_history: list[dict[str, Any]] = []
    micro_step = 0
    opt_step = 0
    total_tokens = 0
    accum_loss = 0.0
    accum_count = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        for idx, sample in enumerate(encoded):
            micro_step += 1
            if algorithm == "dpo":
                c_ids = sample["chosen"]["input_ids"].to("cuda")
                c_lbl = sample["chosen"]["labels"].to("cuda")
                r_ids = sample["rejected"]["input_ids"].to("cuda")
                r_lbl = sample["rejected"]["labels"].to("cuda")
                total_tokens += int(c_ids.numel() + r_ids.numel())

                with torch.no_grad():
                    with model.disable_adapter():
                        ref_c = _seq_logps(model, c_ids, c_lbl)
                        ref_r = _seq_logps(model, r_ids, r_lbl)
                pol_c = _seq_logps(model, c_ids, c_lbl)
                pol_r = _seq_logps(model, r_ids, r_lbl)
                logits = (pol_c - ref_c) - (pol_r - ref_r)
                loss = -F.logsigmoid(dpo_beta * logits).mean()
            else:
                ids = sample["input_ids"].to("cuda")
                lbl = sample["labels"].to("cuda")
                total_tokens += int(ids.numel())
                out = model(input_ids=ids, labels=lbl)
                loss = out.loss

            raw_loss_val = float(loss.detach().cpu().item())
            (loss / grad_accum).backward()
            accum_loss += raw_loss_val
            accum_count += 1

            is_last = epoch == epochs and idx == len(encoded) - 1
            if micro_step % grad_accum == 0 or is_last:
                opt_step += 1
                cur_lr = _lr_for_step(opt_step - 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                avg_loss = round(accum_loss / max(1, accum_count), 4)
                accum_loss = 0.0
                accum_count = 0
                elapsed = max(0.1, time.perf_counter() - started)
                tps = round(total_tokens / elapsed, 1)
                vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                pct = 15 + int((micro_step / total_micro_steps) * 74)
                eta = round((elapsed / micro_step) * (total_micro_steps - micro_step), 1)

                point = {"step": opt_step, "epoch": epoch, "loss": avg_loss, "lr": round(cur_lr, 7)}
                loss_history.append(point)
                emit({
                    "type": "metric",
                    "stage": "training",
                    "percent": pct,
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "step": opt_step,
                    "total_steps": total_opt_steps,
                    "loss": avg_loss,
                    "lr": cur_lr,
                    "tok_per_sec": tps,
                    "vram_gb": vram_gb,
                    "eta_sec": eta,
                    "detail": f"Epoch {epoch}/{epochs} · Step {opt_step}/{total_opt_steps} · Loss {avg_loss:.4f}",
                })

    emit({"type": "progress", "stage": "exporting_gguf", "percent": 92, "detail": "Saving LoRA weights & converting to llama.cpp .gguf adapter..."})
    adapter_dir = out_dir / f"{run_name}_peft"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))

    gguf_path = out_dir / f"{run_name}.gguf"
    _convert_peft_to_gguf(adapter_dir, gguf_path, lora_alpha=float(lora_alpha), base_arch="qwen2")

    final_loss = loss_history[-1]["loss"] if loss_history else 0.0
    first_loss = loss_history[0]["loss"] if loss_history else 0.0
    elapsed_total = round(time.perf_counter() - started, 1)

    meta = {
        "filename": gguf_path.name,
        "run_name": run_name,
        "base_repo": cfg.get("base_repo", "Qwen/Qwen2.5-1.5B-Instruct"),
        "base_family": cfg.get("base_family", "qwen2.5-1.5b"),
        "algorithm": algorithm.upper(),
        "examples_count": len(encoded),
        "epochs": epochs,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "learning_rate": lr,
        "initial_loss": first_loss,
        "final_loss": final_loss,
        "loss_history": loss_history,
        "size_mb": round(gguf_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": elapsed_total,
        "created_at": time.time(),
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    emit({"type": "done", "percent": 100, "adapter": meta})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download_base")
    dl.add_argument("--repo", required=True)
    dl.add_argument("--dest", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--config", required=True)

    args = parser.parse_args()
    try:
        if args.cmd == "download_base":
            return _download_base(args.repo, Path(args.dest))
        return _run_training(Path(args.config))
    except Exception as exc:
        import traceback

        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
