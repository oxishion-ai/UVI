"""Opt-in CPU test (PyTorch, PEFT, Transformers; no download or GPU)."""
import tempfile
from pathlib import Path

from .stream_merge import merge_shards


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file
    from transformers import Qwen2Config,Qwen2ForCausalLM

    torch.manual_seed(514)
    torch.set_num_threads(1)
    cfg=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=32,tie_word_embeddings=False)
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=root/"base"; adapter=root/"adapter"; out=root/"out"; out.mkdir()
            net=Qwen2ForCausalLM(cfg).to(dtype)
            net.save_pretrained(base,max_shard_size="12KB")
            lora=get_peft_model(net,LoraConfig(r=4,lora_alpha=8,bias="none",
                                       target_modules=["q_proj","o_proj"],task_type="CAUSAL_LM"))
            with torch.no_grad():
                for name,p in lora.named_parameters():
                    if "lora_B" in name:
                        p.normal_(std=0.1)
            lora.save_pretrained(adapter)
            expected=PeftModel.from_pretrained(
                Qwen2ForCausalLM.from_pretrained(base,torch_dtype=dtype),adapter
            ).merge_and_unload(safe_merge=True).state_dict()
            assert merge_shards(base,adapter/"adapter_model.safetensors",out,
                                rank=4,alpha=8,chunk_rows=3)==4
            merged={}
            for shard in out.glob("*.safetensors"):
                merged.update(load_file(shard))
            assert set(merged)==set(expected)
            for name in merged:
                torch.testing.assert_close(merged[name],expected[name],rtol=0,atol=0)
            for shard in base.glob("*.safetensors"):
                orig=load_file(shard)
                if any(name.endswith(("q_proj.weight","o_proj.weight")) for name in orig):
                    assert any(not torch.equal(val,merged[name]) for name,val in orig.items())
            print(f"{dtype}: {len(merged)} tenseurs exactement identiques à PEFT")


if __name__=="__main__":
    main()
