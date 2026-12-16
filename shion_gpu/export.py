"""Export a standalone merged Shion artifact; no adapter or upstream needed at runtime."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import BASE, LLAMA_CPP, REVISION
from .data import digest


def _write(path,payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _atomic_dir(out, operation):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".shion-export-",dir=out.parent) as tmp:
        staged = Path(tmp)/"artifact"
        staged.mkdir()
        operation(staged)
        if out.exists():
            raise FileExistsError(out)
        staged.rename(out)


def _model_card(stage):
    (stage / "MODEL_CARD.md").write_text(
        "# Shion UVI (experimental)\n\n"
        f"Derived from [{BASE}](https://huggingface.co/{BASE}/tree/{REVISION}). "
        "Modifications: UVI supervised LoRA adaptation and merge into full local weights. "
        "The original Apache-2.0 license is bundled. Not activated or endorsed for production.\n",
        encoding="utf-8")


def _merged_checks(model_dir):
    config=json.loads((model_dir/"config.json").read_text())
    manifest=json.loads((model_dir/"shion-export.json").read_text())
    if (manifest.get("format") != "shion-merged-v1" or manifest.get("base") != BASE
            or manifest.get("base_revision") != REVISION or config.get("model_type") != "qwen2"
            or config.get("quantization_config") or config.get("auto_map")
            or list(model_dir.glob("adapter*")) or not list(model_dir.glob("*.safetensors"))
            or not (model_dir/"tokenizer_config.json").is_file() or not (model_dir/"LICENSE").is_file()):
        raise ValueError("Le dossier n'est pas un export autonome Shion attendu.")


def merge(args):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM,AutoTokenizer
    adapter=Path(args.adapter).resolve()
    config=json.loads((adapter/"adapter_config.json").read_text())
    provenance=json.loads((adapter.parent/"training.json").read_text())
    if (config.get("base_model_name_or_path") != BASE or provenance.get("base") != BASE
            or provenance.get("revision") != REVISION or not (adapter/"adapter_model.safetensors").is_file()):
        raise ValueError("Base/commit incohérent dans la provenance de l'adaptateur.")
    torch.set_num_threads(args.threads)
    def operation(staged):
        kw=dict(revision=REVISION, trust_remote_code=False,local_files_only=args.offline)
        # Reload original, non-quantized full weights, not the NF4 training object.
        base=AutoModelForCausalLM.from_pretrained(BASE,**kw,use_safetensors=True,
            device_map={"":"cpu"},torch_dtype=torch.float16,low_cpu_mem_usage=True)
        merged=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).merge_and_unload(safe_merge=True)
        merged.config.use_cache=True
        merged.config._name_or_path="Shion-UVI"
        merged.save_pretrained(staged,safe_serialization=True,max_shard_size="2GB")
        tokenizer=AutoTokenizer.from_pretrained(str(adapter),local_files_only=True,trust_remote_code=False)
        tokenizer.save_pretrained(staged)
        license_file = hf_hub_download(BASE,"LICENSE",revision=REVISION,local_files_only=args.offline)
        shutil.copyfile(license_file,staged/"LICENSE")
        _model_card(staged)
        _write(staged/"shion-export.json",{"format":"shion-merged-v1","base":BASE,
            "base_revision":REVISION,"license":"Apache-2.0","dtype":"float16",
            "adapter_sha256":digest(adapter/"adapter_model.safetensors"),
            "training_sha256":digest(adapter.parent/"training.json"),"experimental":True})
        _merged_checks(staged)
        del merged,base
        gc.collect()
        # Load metadata and tokenizer strictly offline to verify local paths.
        from transformers import AutoConfig
        AutoConfig.from_pretrained(staged,local_files_only=True,trust_remote_code=False)
        AutoTokenizer.from_pretrained(staged,local_files_only=True,trust_remote_code=False)
    _atomic_dir(args.out,operation)


def validate_gguf(path):
    # The converter environment supplies gguf. Header validation is independent
    # of llama-server and does not load model weights onto CPU/GPU.
    from gguf import GGUFReader, GGMLQuantizationType
    reader=GGUFReader(path)
    field=reader.get_field("general.file_type")
    if field is None or int(field.parts[field.data[0]][0]) != 15:
        raise ValueError("Export GGUF n'est pas du type Q4_K_M.")
    if not any(t.tensor_type == GGMLQuantizationType.Q4_K for t in reader.tensors):
        raise ValueError("Aucun tenseur Q4_K trouvé.")
    return len(reader.tensors)


def gguf(args):
    upstream=Path(args.llama_cpp).resolve()
    binary=Path(args.quantizer).resolve()
    model_dir=Path(args.model).resolve()
    _merged_checks(model_dir)
    revision=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    if revision != LLAMA_CPP:
        raise ValueError("Révision de conversion llama.cpp incompatible.")
    converter=upstream/"convert_hf_to_gguf.py"
    if subprocess.check_output(["git","-C",str(upstream),"status","--porcelain"],text=True).strip():
        raise ValueError("La copie llama.cpp doit être propre.")
    def operation(staged):
        intermediate=staged/"temporary-f16.gguf"
        output=staged/"Shion-UVI-Q4_K_M.gguf"
        subprocess.run([sys.executable,str(converter),str(model_dir),"--outtype","f16",
                        "--outfile",str(intermediate)],check=True)
        subprocess.run([str(binary),str(intermediate),str(output),"Q4_K_M",str(args.threads)],check=True)
        count=validate_gguf(output)
        intermediate.unlink()
        shutil.copyfile(model_dir/"LICENSE",staged/"LICENSE")
        card = (model_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
        (staged / "MODEL_CARD.md").write_text(card + "\nExport: GGUF Q4_K_M measured separately.\n",
                                              encoding="utf-8")
        upstream_manifest=json.loads((model_dir/"shion-export.json").read_text())
        _write(staged/"shion-export.json",{**upstream_manifest,"format":"shion-gguf-v1","quantization":"Q4_K_M",
             "llama_cpp_revision":revision,"quantizer_sha256":digest(binary),
             "file_sha256":digest(output),"tensors":count})
    _atomic_dir(args.out,operation)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="step",required=True)
    m=commands.add_parser("merge")
    m.add_argument("--adapter",required=True)
    m.add_argument("--offline",action="store_true",help="Résoudre la base et sa licence uniquement dans le cache local.")
    g=commands.add_parser("gguf")
    for x in ("model","llama-cpp","quantizer"):
        g.add_argument("--"+x,required=True)
    for p in (m,g):
        p.add_argument("--out",required=True)
        p.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if not 1 <= args.threads <= 32:
        parser.error("Budget de calcul hors limites.")
    {"merge":merge,"gguf":gguf}[args.step](args)


if __name__ == "__main__":
    main()
