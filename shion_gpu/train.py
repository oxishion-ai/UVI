"""Run opt-in, single-GPU QLoRA; saves only the adapter and provenance."""
import argparse
import json
import os
from pathlib import Path

from . import BASE, REVISION
from .data import check_splits, digest, encode, read_rows


def train(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("WANDB_DISABLED", "true")
    import importlib.metadata
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)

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
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    config = TrainingArguments(output_dir=str(out/"trainer"),seed=args.seed,data_seed=args.seed,
        full_determinism=True,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulate, optim="paged_adamw_8bit",
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        fp16=True,bf16=False,tf32=False,learning_rate=args.lr,max_grad_norm=1.0,
        warmup_ratio=0.03,max_steps=args.steps,eval_strategy="steps",save_strategy="steps",
        eval_steps=args.eval_every,save_steps=args.eval_every,logging_steps=5,save_total_limit=2,
        prediction_loss_only=True,report_to=[],dataloader_num_workers=0,save_safetensors=True,
        load_best_model_at_end=True,metric_for_best_model="eval_loss",greater_is_better=False)
    trainer=Trainer(model=model,args=config,train_dataset=train_rows,eval_dataset=valid_rows,
                    data_collator=collate)
    before=trainer.evaluate()
    trainer.train()
    after=trainer.evaluate()
    trainer.save_model(str(out/"adapter"))
    tok.save_pretrained(out/"adapter")
    info = {"base":BASE,"revision":REVISION,"base_license":"Apache-2.0","parameters":vars(args),
            "hardware":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
            "versions":{k:importlib.metadata.version(k) for k in
                        ("torch","transformers","accelerate","bitsandbytes","peft")},
            "train_sha256":digest(args.train),"validation_sha256":digest(args.validation),
            "rows":{"train":len(train_rows),"validation":len(valid_rows),
                    "train_rejected_length":len(train_raw)-len(train_rows),
                    "validation_rejected_length":len(valid_raw)-len(valid_rows)},
            "before":before,"after":after,"history":trainer.state.log_history}
    (out/"training.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("train","validation","out"):
        p.add_argument("--"+name,required=True)
    for name,default in (("seed",2027),("context",1024),("accumulate",16),("steps",100),("eval-every",25)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--lr",type=float,default=1e-4)
    args=p.parse_args()
    if not (64 <= args.context <= 1536 and 1 <= args.accumulate <= 64
            and 1 <= args.eval_every <= args.steps <= 10000 and args.steps % args.eval_every == 0
            and 0 < args.lr < .005):
        p.error("Budget hors limites ; --steps doit être un multiple de --eval-every.")
    train(args)


if __name__ == "__main__":
    main()
