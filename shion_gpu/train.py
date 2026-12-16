"""Run opt-in, single-GPU QLoRA; saves the adapter and optional resumable private snapshots."""
import argparse
import json
import os
from pathlib import Path

from . import BASE, REVISION
from .data import check_splits, digest, encode, read_rows
from . import checkpoints


def train(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("WANDB_DISABLED", "true")
    import importlib.metadata
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        raise SystemExit("Une GPU CUDA est requise ; aucun entraînement CPU implicite.")
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose une seule GPU via CUDA_VISIBLE_DEVICES.")
    if torch.cuda.get_device_properties(0).total_memory < 14 * 1024**3:
        raise SystemExit("GPU ~16 Go requise pour le réglage T4.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    set_seed(args.seed)
    train_raw, valid_raw = read_rows(args.train), read_rows(args.validation)
    check_splits(train_raw,valid_raw)
    versions = {k:importlib.metadata.version(k) for k in
                ("torch","transformers","accelerate","bitsandbytes","peft")}
    identity = {"base":BASE,"revision":REVISION,"seed":args.seed,
        "context":args.context,"accumulate":args.accumulate,"steps":args.steps,"lr":args.lr,
        "checkpoint_every":args.checkpoint_every,"require_scaler":True,
        "train_sha256":digest(args.train),"validation_sha256":digest(args.validation),
        "versions":versions,"cuda":torch.version.cuda,"hardware":torch.cuda.get_device_name(0),
        "code_sha256":{name:digest(Path(__file__).with_name(name))
                         for name in ("train.py","data.py","checkpoints.py")}}
    archive = checkpoints.probe(args.checkpoint_dir) if args.checkpoint_dir else None
    remote = checkpoints.latest(archive,identity) if archive else None
    if args.resume and remote is None:
        raise ValueError("Aucun checkpoint vérifié à reprendre.")
    if remote and not args.resume:
        raise ValueError("Ce dossier contient déjà un run ; utilise --resume ou un autre dossier.")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    resume = checkpoints.restore(remote,out/"trainer",identity) if remote else None
    auth = dict(revision=REVISION, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(BASE,use_fast=True,**auth)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    def encoded(rows):
        return [sample for r in rows if (sample := encode(r["messages"],tok,args.context)) is not None]
    train_rows, valid_rows = encoded(train_raw), encoded(valid_raw)
    if not train_rows or not valid_rows:
        raise ValueError("Partition vide après filtrage de la longueur.")
    model = AutoModelForCausalLM.from_pretrained(
        BASE, **auth, use_safetensors=True, torch_dtype=torch.float16, device_map={"":0},
        attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=torch.float16))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant":False})
    model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM"))
    def collate(rows):
        size = max(len(r["input_ids"]) for r in rows)
        pads = dict(input_ids=tok.pad_token_id, labels=-100, attention_mask=0)
        return {key:torch.tensor([r[key] + [pad]*(size-len(r[key])) for r in rows])
                for key,pad in pads.items()}
    config = TrainingArguments(output_dir=str(out/"trainer"),seed=args.seed,data_seed=args.seed,
        full_determinism=True,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulate, optim="paged_adamw_8bit",
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        fp16=True,bf16=False,tf32=False,learning_rate=args.lr,max_grad_norm=1.0,
        warmup_ratio=0.03,max_steps=args.steps,eval_strategy="no",save_strategy="steps",
        save_steps=args.checkpoint_every,logging_steps=5,save_total_limit=2,
        prediction_loss_only=True,report_to=[],dataloader_num_workers=0,save_safetensors=True,
        load_best_model_at_end=False,save_only_model=False)
    class DriveCheckpoint(TrainerCallback):
        def on_save(self, config, state, control, **kwargs):
            local=Path(config.output_dir)/f"checkpoint-{state.global_step}"
            saved=checkpoints.save(local,archive,identity)
            print(f"Checkpoint complet vérifié : {saved.name}",flush=True)

    trainer=Trainer(model=model,args=config,train_dataset=train_rows,eval_dataset=valid_rows,
                    data_collator=collate,callbacks=[DriveCheckpoint()] if archive else [])
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step != args.steps:
        raise RuntimeError("Budget complet de pas optimiseur non atteint.")
    after=trainer.evaluate()
    trainer.save_model(str(out/"adapter"))
    tok.save_pretrained(out/"adapter")
    info = {"base":BASE,"revision":REVISION,"base_license":"Apache-2.0","parameters":vars(args),
            "hardware":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
            "versions":versions,"train_sha256":identity["train_sha256"],
            "validation_sha256":identity["validation_sha256"],
            "optimizer_steps":trainer.state.global_step,"resume_stage":resume.name if resume else None,
            "rows":{"train":len(train_rows),"validation":len(valid_rows),
                    "train_rejected_length":len(train_raw)-len(train_rows),
                    "validation_rejected_length":len(valid_raw)-len(valid_rows)},
            "validation_strategy":"final-only","after":after,"history":trainer.state.log_history}
    (out/"training.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("train","validation","out"):
        p.add_argument("--"+name,required=True)
    for name,default in (("seed",2027),("context",1024),("accumulate",16),("steps",100),("eval-every",25)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--checkpoint-dir",help="Dossier privé dédié, persistant et accessible.")
    p.add_argument("--checkpoint-every",type=int,default=25,choices=(25,50))
    p.add_argument("--resume",action="store_true",help="Reprend le dernier jalon complet dans --checkpoint-dir.")
    args=p.parse_args()
    if args.resume and not args.checkpoint_dir:
        p.error("--resume nécessite --checkpoint-dir.")
    if not (64 <= args.context <= 1536 and 1 <= args.accumulate <= 64
            and 1 <= args.eval_every <= args.steps <= 10000 and args.steps % args.eval_every == 0 and args.steps % args.checkpoint_every == 0
            and 0 < args.lr < .005):
        p.error("Budget hors limites ; --steps doit être un multiple de --eval-every.")
    train(args)


if __name__ == "__main__":
    main()
