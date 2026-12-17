"""Hardware integration check: tiny Qwen CPU-offloaded vs GPU AdamW updates.
Requires the Qwen training environment and one real CUDA GPU. No timing claims.
"""

import json
import pathlib
import subprocess
import sys
import tempfile
import uuid


def main():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, AutoModelForCausalLM
    from peft import get_peft_model, LoraConfig

    if not torch.cuda.is_available():
        raise RuntimeError("requires real CUDA hardware")
    with tempfile.TemporaryDirectory() as temp:
        root = pathlib.Path(temp)
        checkpoint = root / "model"
        out = (
            pathlib.Path(__file__).resolve().parents[1]
            / "results"
            / ("qwen-update-" + uuid.uuid4().hex[:12])
        )
        out.mkdir(parents=True)
        torch.manual_seed(7)
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
            )
        ).to(torch.bfloat16).save_pretrained(checkpoint)
        t = {
            "workload": "qwen_lora",
            "model": str(checkpoint),
            "revision": "0" * 40,
            "microbatch": 1,
            "accumulation": 1,
            "sequence": 16,
            "warmup_steps": 1,
            "steps": 1,
            "pause_ms": 0,
            "learning_rate": 0.0001,
            "save_validation_adapters": True,
        }
        (out / "config.json").write_text(json.dumps({"training": t, "seed": 0}))
        worker = subprocess.run(
            [
                sys.executable,
                str(pathlib.Path(__file__).with_name("lockdown.py")),
                "train",
                str(out),
            ],
            input="GO\n",
            text=True,
            capture_output=True,
        )
        (out / "process.json").write_text(
            json.dumps(
                {
                    "command": [
                        sys.executable,
                        "scripts/lockdown.py",
                        "train",
                        str(out.relative_to(out.parents[1])),
                    ],
                    "exit_code": worker.returncode,
                    "last_lines": (worker.stdout + worker.stderr)
                    .replace(str(root), "[temporary]")
                    .replace(str(pathlib.Path.home()), "[home]")
                    .splitlines()[-30:],
                },
                indent=2,
            )
        )
        if worker.returncode:
            raise RuntimeError(
                "offloaded update failed, exit "
                + str(worker.returncode)
                + "; see results validation directory"
            )
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16
        )
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        ).to(device="cuda", dtype=torch.bfloat16)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.train()
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=t["learning_rate"]
        )
        generator = torch.Generator().manual_seed(1000)
        for _ in range(2):
            x = (
                (torch.randint(128, (1, 1), generator=generator) + torch.arange(16))
                % 128
            ).cuda()
            optimizer.zero_grad()
            model(input_ids=x, labels=x).loss.backward()
            optimizer.step()
        actual = torch.load(out / "adapters.pt", map_location="cpu", weights_only=True)
        for name, p in model.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(
                    actual[name], p.detach().cpu(), rtol=0.05, atol=0.001
                )
        report = json.loads((out / "training.json").read_text())
        assert report["parameter_changed"] and report["nonzero_adapter_gradient"]
        print(
            "PASS: tiny hardware offloaded/reference updates agree (rtol=0.05, atol=0.001); frozen digest checked by worker"
        )


if __name__ == "__main__":
    main()
