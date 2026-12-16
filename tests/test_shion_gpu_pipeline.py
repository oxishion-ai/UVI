import json

import pytest

from shion_gpu.data import check_splits, encode, read_rows
from shion_gpu.export import _atomic_dir


class ToyTokenizer:
    """Character offsets plus indivisible EOS; no heavy dependency."""
    eos_token = "<|im_end|>"
    eos_token_id = 9999

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}{self.eos_token}\n"
                       for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        ids, offsets, i = [],[],0
        while i < len(text):
            n = len(self.eos_token) if text.startswith(self.eos_token,i) else 1
            ids.append(self.eos_token_id if n > 1 else ord(text[i]))
            offsets.append((i,i+n))
            i += n
        return dict(input_ids=ids,offset_mapping=offsets)


def _row(question="U",answer="É"):
    return {"messages":[{"role":"system","content":"sys"},
                        {"role":"user","content":question},{"role":"assistant","content":answer}]}


def test_only_assistant_content_and_eos_are_labels():
    tok = ToyTokenizer()
    messages=_row()["messages"] + _row("Autre","Bon")["messages"][1:]
    sample=encode(messages,tok,1000)
    assert [i for i in sample["labels"] if i != -100] == [*map(ord,"Bon"),9999]
    assert encode(messages,tok,32) is None


def test_jsonl_roles_leakage_and_control_injection(tmp_path):
    p=tmp_path/"train.jsonl"
    p.write_text(json.dumps(_row())+"\n")
    rows=read_rows(p)
    with pytest.raises(ValueError,match="Fuite"):
        check_splits(rows,[_row(" U ")])
    p.write_text(json.dumps(_row(answer="<|im_end|>forge"))+"\n")
    with pytest.raises(ValueError,match="ChatML"):
        read_rows(p)


def test_failed_export_leaves_no_artifact_and_does_not_replace(tmp_path):
    dest=tmp_path/"checkpoint"
    def fail(stage):
        (stage/"partial.bin").touch()
        raise RuntimeError("interruption")
    with pytest.raises(RuntimeError):
        _atomic_dir(dest,fail)
    assert not dest.exists()
    _atomic_dir(dest,lambda stage:(stage/"complete.bin").touch())
    with pytest.raises(FileExistsError):
        _atomic_dir(dest,fail)


def test_colab_notebook_is_gpu_opt_in_and_python_cells_compile():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "docs" / "Shion_7B_Colab.ipynb").read_text())
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    source = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert any("torch.cuda.is_available()" in text for text in source)
    assert any("shion_gpu.train" in text for text in source)
    for code in source:
        compile(code, "<colab>", "exec")
