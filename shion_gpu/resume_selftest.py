"""Offline CPU interruption/resume check using real Trainer and tiny synthetic LoRA."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import checkpoints, numerics


IDENTITY = {"steps": 6, "checkpoint_every": 6, "first_checkpoint": 5,
            "require_smoke": True, "require_scaler": False,
            "fixture": "tiny-synthetic-lora-adamw-v1"}


def worker(root, mode):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)

    torch.set_num_threads(1)
    set_seed(841)
    model = get_peft_model(
        LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
            intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, pad_token_id=0, use_cache=False)),
        LoraConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=["q_proj"],
                   task_type="CAUSAL_LM"))
    watched = next(p for n, p in model.named_parameters() if ".lora_B." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    rows = [{"input_ids": [(i + 3*j) % 29 + 1 for j in range(8)],
             "labels": [-100] * 4 + [(i + 3*j) % 29 + 1 for j in range(4, 8)]}
            for i in range(20)]
    archive = checkpoints.probe(root / ("baseline" if mode == "baseline" else "interrupted"))
    work = root / ("work-" + mode)
    work.mkdir()
    proof = work / "shion-smoke.json"
    previous = None
    if mode == "resume":
        previous = checkpoints.restore(checkpoints.latest(archive, IDENTITY), work, IDENTITY)
        assert previous.name == "checkpoint-5"
        proof.write_bytes((previous / proof.name).read_bytes())
    gate = numerics.UpdateGate()
    smoke = []
    observed = []

    class ObservedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            if model.training:
                gate.loss((result[0] if return_outputs else result).detach().item())
            return result

    class Guard(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            gate.start(state.global_step)

        def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            gate.before([group["lr"] for group in optimizer.param_groups], norm.item())
            self.before = watched.detach().clone()

        def on_optimizer_step(self, args, state, control, **kwargs):
            result = gate.after(skipped=trainer.accelerator.optimizer_step_was_skipped,
                               delta=(watched.detach() - self.before).abs().max().item())
            observed.append(result)
            if result["step"] <= numerics.SMOKE_STEPS:
                smoke.append(result)
                if result["step"] == numerics.SMOKE_STEPS:
                    proof.write_text(json.dumps(smoke, allow_nan=False))

    class SaveAndMaybeInterrupt(checkpoints.PrivateCheckpoint, TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            super().on_save(args, state, control, **kwargs)
            if mode == "interrupt" and state.global_step == 5:
                os._exit(75)  # Deliberately skip Trainer finalization after the durable save.

    config = TrainingArguments(output_dir=str(work), use_cpu=True,
        seed=841, data_seed=841, full_determinism=True, max_steps=6,
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        max_grad_norm=0.0, learning_rate=1e-3, lr_scheduler_type="cosine",
        save_strategy="steps", save_steps=6, save_total_limit=2, logging_strategy="no",
        label_names=["labels"], prediction_loss_only=True, report_to=[], disable_tqdm=True)
    trainer = ObservedTrainer(model=model, args=config, train_dataset=rows, eval_dataset=rows[:2],
        callbacks=[Guard(), SaveAndMaybeInterrupt(archive, IDENTITY, gate)])
    trainer.train(resume_from_checkpoint=str(previous) if previous else None)
    gate.require(6)
    assert math.isfinite(trainer.evaluate()["eval_loss"])
    (work / "updates.json").write_text(json.dumps(observed, allow_nan=False))


def compare(root):
    import torch
    import numpy as np
    from safetensors.torch import load_file

    def equal(left, right):
        assert type(left) is type(right)
        if isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for x, y in zip(left, right):
                equal(x, y)
        elif isinstance(left, torch.Tensor):
            assert torch.equal(left, right)
        elif isinstance(left, np.ndarray):
            assert np.array_equal(left, right)
        else:
            assert left == right

    baseline, resumed = (checkpoints.latest(root / name, IDENTITY)
                         for name in ("baseline", "interrupted"))
    assert baseline.name == resumed.name == "checkpoint-6"
    equal(load_file(baseline / "adapter_model.safetensors"),
          load_file(resumed / "adapter_model.safetensors"))
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        # Only unpickle artifacts generated by this selftest in its own private temporary directory.
        equal(*(torch.load(path / name, map_location="cpu", weights_only=False)
                for path in (baseline, resumed)))
    expected, actual = (json.loads((root / ("work-" + mode) / "updates.json").read_text())
                        for mode in ("baseline", "resume"))
    assert [row["step"] for row in actual] == [6]
    assert actual == expected[-1:]
    print("SHION_CPU_RESUME_OK: interruption au pas 5, reprise au pas 6, "
          "LoRA/optimiseur/planificateur/RNG identiques.", flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[2] in {"baseline", "interrupt", "resume"}:
        worker(Path(sys.argv[1]), sys.argv[2])
        return
    if len(sys.argv) != 1:
        raise SystemExit("Usage : python -m shion_gpu.resume_selftest")
    with tempfile.TemporaryDirectory(prefix="shion-resume-cpu-") as directory:
        root = Path(directory)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        for mode, code in (("baseline", 0), ("interrupt", 75), ("resume", 0)):
            result = subprocess.run([sys.executable, "-m", "shion_gpu.resume_selftest",
                                     directory, mode], env=env)
            if result.returncode != code:
                raise RuntimeError(f"Fixture {mode}: code {result.returncode}, attendu {code}.")
            if mode == "interrupt":
                assert checkpoints.latest(root / "interrupted", IDENTITY).name == "checkpoint-5"
        compare(root)


if __name__ == "__main__":
    main()
