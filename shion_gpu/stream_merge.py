"""RAM-bounded merge of pinned, unquantized Qwen shards and standard LoRA."""
import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import errno

from . import BASE, REVISION
from .data import digest
from .export import _atomic_dir, _merged_checks, _model_card, _write

_SUFFIX = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight\Z")
_TARGETS = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
_SNAPSHOT = ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
             "tokenizer.model","special_tokens_map.json","vocab.json","merges.txt","LICENSE")
_DTYPES = {"F16":2,"BF16":2,"F32":4}


def merge_shards(base, adapter, out, *, rank=16, alpha=32, chunk_rows=256):
    import torch
    from safetensors import safe_open
    if not (1 <= rank <= 64 and 0 < alpha <= 128 and 1 <= chunk_rows <= 1024):
        raise ValueError("Budget LoRA invalide.")
    base,adapter,out=Path(base),Path(adapter),Path(out)
    index=base/"model.safetensors.index.json"
    by_shard={}
    if index.is_file():
        for name,filename in json.loads(index.read_text())["weight_map"].items():
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Index tensoriel invalide.")
            by_shard.setdefault(filename,set()).add(name)
    else:
        with safe_open(base/"model.safetensors",framework="pt",device="cpu") as f:
            by_shard["model.safetensors"]=set(f.keys())
    with safe_open(adapter,framework="pt",device="cpu") as ad:
        pairs={}
        for name in ad.keys():
            m=_SUFFIX.fullmatch(name)
            if not m or m[1].split(".")[-1] not in _TARGETS:
                raise ValueError(f"Tenseur d'adaptateur non géré : {name}")
            pairs.setdefault(m[1]+".weight",{})[m[2]]=name
        if not pairs or any(set(pair)!={"A","B"} for pair in pairs.values()):
            raise ValueError("Paires LoRA A/B incomplètes.")
        if not pairs.keys() <= set().union(*by_shard.values()):
            raise ValueError("Poids LoRA sans équivalent dans la base.")
        for filename,names in sorted(by_shard.items()):
            original,destination=base/filename,out/filename
            with safe_open(original,framework="pt",device="cpu") as src:
                if set(src.keys()) != names:
                    raise ValueError("Index et shard safetensors désaccordés.")
                with original.open("rb") as sp,destination.open("xb") as dp:
                    length=struct.unpack("<Q",sp.read(8))[0]
                    if not 2 <= length <= 32*1024**2:
                        raise ValueError("En-tête safetensors hors limites.")
                    metadata=json.loads(sp.read(length))
                    sp.seek(0)
                    shutil.copyfileobj(sp,dp,length=1024**2)
                with destination.open("r+b",buffering=0) as dp:
                    for key in sorted(names & pairs.keys()):
                        info=metadata[key]
                        if info["dtype"] not in _DTYPES or len(info["shape"]) != 2:
                            raise ValueError(f"Poids dense flottant requis : {key}")
                        rows,cols=info["shape"]
                        start,end=info["data_offsets"]
                        size=_DTYPES[info["dtype"]]
                        if end-start != rows*cols*size:
                            raise ValueError("Décalage tensoriel invalide.")
                        pair=pairs[key]
                        a,b=ad.get_slice(pair["A"]),ad.get_slice(pair["B"])
                        if a.get_shape() != [rank,cols] or b.get_shape() != [rows,rank]:
                            raise ValueError(f"Dimensions LoRA incompatibles : {key}")
                        # PEFT loads standard adapters in FP32 by default and
                        # rounds each updated element to the original weight dtype.
                        af=a[:,:].float()
                        weight=src.get_slice(key)
                        for lo in range(0,rows,chunk_rows):
                            hi=min(lo+chunk_rows,rows)
                            original_chunk=weight[lo:hi,:]
                            delta=(b[lo:hi,:].float() @ af).mul_(alpha/rank)
                            merged=original_chunk+delta.to(original_chunk.dtype)
                            if not torch.isfinite(merged).all().item():
                                raise ValueError(f"Poids fusionné non fini : {key}")
                            dp.seek(8+length+start+lo*cols*size)
                            dp.write(merged.view(torch.uint8).contiguous().numpy().tobytes())
            with safe_open(destination,framework="pt",device="cpu") as verify:
                if set(verify.keys()) != names:
                    raise ValueError("Shard de sortie incomplet.")
    if index.is_file():
        shutil.copyfile(index,out/index.name)
    return len(pairs)


def merge(args):
    import torch
    from huggingface_hub import snapshot_download
    adapter=Path(args.adapter).resolve()
    conf=json.loads((adapter/"adapter_config.json").read_text())
    evidence=json.loads((adapter.parent/"training.json").read_text())
    settings=(conf.get("peft_type")=="LORA" and conf.get("bias")=="none"
              and conf.get("r")==16 and conf.get("lora_alpha")==32
              and set(conf.get("target_modules",())) == _TARGETS
              and not any(conf.get(k) for k in ("use_dora","use_rslora","rank_pattern",
                           "alpha_pattern","fan_in_fan_out","modules_to_save","lora_bias")))
    if (not settings or conf.get("base_model_name_or_path")!=BASE or evidence.get("base")!=BASE
            or evidence.get("revision")!=REVISION):
        raise ValueError("Adaptateur standard ou base épinglée incompatible.")
    base=Path(snapshot_download(BASE,revision=REVISION,local_files_only=args.offline,
        allow_patterns=[*_SNAPSHOT,"model*.safetensors","model.safetensors.index.json"]))
    if base.name != REVISION or not (base/"LICENSE").is_file():
        raise ValueError("Révision de base ou licence invalide.")
    torch.set_num_threads(args.threads)
    raw_bytes = sum(p.stat().st_size for p in base.glob("model*.safetensors"))
    destination = Path(args.out).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < raw_bytes + (1 << 30):
        raise OSError(errno.ENOSPC, "Espace insuffisant pour les shards fusionnés.")
    def operation(stage):
        weights=adapter/"adapter_model.safetensors"
        patched=merge_shards(base,weights,stage,chunk_rows=args.chunk_rows)
        for name in _SNAPSHOT:
            source=adapter/name if name not in ("config.json","generation_config.json","LICENSE") and (adapter/name).is_file() else base/name
            if source.is_file():
                shutil.copyfile(source,stage/name)
        cfg=json.loads((stage/"config.json").read_text())
        if patched != cfg["num_hidden_layers"] * len(_TARGETS):
            raise ValueError("Adaptateur incomplet : un ou plusieurs modules LoRA manquent.")
        cfg["_name_or_path"]="Shion-UVI"
        cfg["use_cache"]=True
        _write(stage/"config.json",cfg)
        _model_card(stage)
        _write(stage/"shion-export.json",{"format":"shion-merged-v1","base":BASE,
               "base_revision":REVISION,"license":"Apache-2.0","dtype":cfg.get("torch_dtype"),
               "merge":"streamed-standard-lora-v1","chunk_rows":args.chunk_rows,
               "patched_matrices":patched,"adapter_sha256":digest(weights),
               "training_sha256":digest(adapter.parent/"training.json"),"experimental":True})
        _merged_checks(stage)
        from transformers import AutoConfig,AutoTokenizer
        AutoConfig.from_pretrained(stage,local_files_only=True,trust_remote_code=False)
        AutoTokenizer.from_pretrained(stage,local_files_only=True,trust_remote_code=False)
    _atomic_dir(args.out,operation)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--chunk-rows",type=int,default=256)
    args=parser.parse_args()
    if not (1 <= args.threads <= 16 and 16 <= args.chunk_rows <= 1024):
        parser.error("Budget de fusion hors limites.")
    merge(args)


if __name__=="__main__":
    main()
