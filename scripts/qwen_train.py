"""Training-only Qwen LoRA worker; CPU parameter offload, no inference mapping."""

import os
import sys
import time
import hashlib
import resource
import importlib.metadata
from qwen import load, save


def train(directory):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import tempfile

    with tempfile.TemporaryDirectory(prefix="qwen-rendezvous-") as rendezvous:
        try:
            return _train(directory, rendezvous)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def _train(directory, rendezvous):
    import torch
    import deepspeed

    os.environ["PATH"] = (
        str(__import__("pathlib").Path(sys.executable).parent)
        + os.pathsep
        + os.environ.get("PATH", "")
    )
    from transformers import AutoModelForCausalLM
    from transformers.integrations import HfDeepSpeedConfig
    from peft import LoraConfig, get_peft_model

    c = load(directory / "config.json")
    t = c["training"]
    seed = c["seed"]
    import re

    if not re.fullmatch(r"[0-9a-f]{40}", t["revision"]):
        raise ValueError("set revision to an immutable checkpoint commit")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0)
    os.environ.setdefault("LOCAL_RANK", "0")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            "nccl", init_method="file://" + rendezvous + "/init", rank=0, world_size=1
        )
    ds = {
        "train_micro_batch_size_per_gpu": t["microbatch"],
        "gradient_accumulation_steps": t["accumulation"],
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 3,
            "offload_param": {"device": "cpu", "pin_memory": True},
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "stage3_param_persistence_threshold": 0,
            "stage3_prefetch_bucket_size": 0,
            "stage3_max_live_parameters": 100000000,
            "stage3_max_reuse_distance": 0,
            "overlap_comm": False,
            "reduce_bucket_size": 1000000,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": t["learning_rate"],
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
            },
        },
    }
    integration = HfDeepSpeedConfig(ds)  # noqa: F841 -- Transformers holds only a weak reference.
    model = AutoModelForCausalLM.from_pretrained(
        t["model"],
        revision=t["revision"],
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    if any(
        p.requires_grad and "lora_" not in name for name, p in model.named_parameters()
    ):
        raise RuntimeError("unexpected trainable base parameter")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    gradient_seen = [False]

    def check_gradient(gradient):
        if not torch.isfinite(gradient).all():
            raise RuntimeError("nonfinite adapter gradient")
        if torch.any(gradient != 0):
            gradient_seen[0] = True
        return gradient

    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.register_hook(check_gradient)
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds,
    )
    engine.train()
    generator = torch.Generator().manual_seed(seed + 1000)

    def step():
        loss_sum = 0.0
        for _ in range(t["accumulation"]):
            offsets = torch.randint(
                model.config.vocab_size, (t["microbatch"], 1), generator=generator
            )
            x = (
                (offsets + torch.arange(t["sequence"])) % model.config.vocab_size
            ).cuda()
            loss = engine(input_ids=x, labels=x).loss
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            engine.backward(loss)
            engine.step()
            torch.cuda.synchronize()
            loss_sum += loss.detach().float().item() / t["accumulation"]
            if t["pause_ms"]:
                time.sleep(t["pause_ms"] / 1000)
        return loss_sum

    def base_digest():
        digest = hashlib.sha256()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                # Hash CPU partitions directly; single-rank ZeRO owns every element.
                value = getattr(p, "ds_tensor", p).detach().cpu().contiguous()
                digest.update(name.encode())
                digest.update(value.view(torch.uint8).numpy().data)
        return digest.hexdigest()

    frozen_before = base_digest()
    for _ in range(t["warmup_steps"]):
        step()
    if t.get("profile_steps", 0):
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
        ) as profiler:
            for _ in range(t["profile_steps"]):
                step()
        profiler.export_chrome_trace(str(directory / "transfers.trace.json"))
        trace = directory / "transfers.trace.json"
        save(
            directory / "profile.json",
            {
                "sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
                "steps": t["profile_steps"],
                "scored": False,
            },
        )

    def snapshot():
        result = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                with deepspeed.zero.GatheredParameters([p]):
                    result[name] = p.detach().cpu().clone()
        return result

    first = snapshot()
    gradient_seen[0] = False
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.mem_get_info()
    (directory / "ready").touch()
    if sys.stdin.readline().strip() != "GO":
        raise RuntimeError("missing GO")
    torch.cuda.synchronize()
    begin = time.monotonic_ns()
    losses = []
    for i in range(t["steps"]):
        losses.append(step())
        save(directory / "progress.json", {"completed_steps": i + 1, "losses": losses})
    torch.cuda.synchronize()
    end = time.monotonic_ns()
    last = snapshot()
    changed = any(not torch.equal(first[n], last[n]) for n in first)
    if not changed:
        raise RuntimeError("adapter weights did not change")
    if not gradient_seen[0]:
        raise RuntimeError("no nonzero adapter gradients")
    frozen_after = base_digest()
    if frozen_before != frozen_after:
        raise RuntimeError("frozen base weights changed")
    if t.get("save_validation_adapters"):
        torch.save(last, directory / "adapters.pt")
    count = len(losses) * t["microbatch"] * t["accumulation"] * (t["sequence"] - 1)
    save(
        directory / "training.json",
        {
            "begin_ns": begin,
            "end_ns": end,
            "elapsed_s": (end - begin) / 1e9,
            "tokens": count,
            "tokens_per_s": count / ((end - begin) / 1e9),
            "steps": len(losses),
            "losses": losses,
            "parameter_changed": changed,
            "parameters": sum(
                getattr(p, "ds_numel", p.numel()) for p in model.parameters()
            ),
            "device": "cuda",
            "hbm_before_training": before,
            "hbm_after_training": torch.cuda.mem_get_info(),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(),
            "checkpoint_revision": t["revision"],
            "base_sha256": frozen_after,
            "nonzero_adapter_gradient": gradient_seen[0],
            "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ["torch", "transformers", "peft", "deepspeed"]
            },
        },
    )
