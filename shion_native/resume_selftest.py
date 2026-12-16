"""Small deterministic bit-for-bit test for interrupted training recovery."""
from pathlib import Path
from types import SimpleNamespace
import tempfile

import torch

from shion_native import train as base
from shion_native.cycle2 import train
from shion_native.model import Config, Decoder, Tokenizer


def test_resume_equivalent_to_uninterrupted_train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [{"task": "generate", "prompt": "Make an UVI example", "answer": '@UVI\n! 7'},
            {"task": "chat", "prompt": "Explain the prior output", "answer": "It prints 7."}]
    data = {"train": rows, "validation": rows, "test": []}
    def start(path, seed, device):
        del path
        torch.manual_seed(seed)
        tok = Tokenizer.fit([v[k] for v in rows for k in ("prompt", "answer")]*3)
        return Decoder(Config(vocab=len(tok),context=96,width=64,heads=4,layers=1)).to(device), tok
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        def run(name):
            args = SimpleNamespace(device="cpu",seed=400,init="demonstration",out=path/name,
                                   batch=2,steps=4,lr=0.0004,threads=1,interval=2,resume_every=1)
            train(args,data,[],warm_start=start,prepare=lambda row,use_slots=True:row,
                  mixture={"generate":1,"chat":1})
        run("uninterrupted")
        class Interruption(Exception): pass
        save = base.atomic_save
        def intercept(obj, filename):
            save(obj, filename)
            if filename.name == "resume.pt" and obj["step"] == 2:
                raise Interruption
        base.atomic_save = intercept
        try:
            try: run("resumed")
            except Interruption: pass
            else: raise AssertionError("Interruption simulée absente")
        finally:
            base.atomic_save = save
        run("resumed")
        a,b = [torch.load(path/k/"resume.pt",weights_only=True) for k in ("uninterrupted","resumed")]
        assert a["step"] == b["step"] == 4
        assert a["tokens"] == b["tokens"]
        assert a["python_random"] == b["python_random"]
        for key in a["model"]:
            assert torch.equal(a["model"][key],b["model"][key]), key
        for key in a["optimizer"]["state"]:
            for name in a["optimizer"]["state"][key]:
                assert torch.equal(a["optimizer"]["state"][key][name],b["optimizer"]["state"][key][name]), (key,name)


if __name__ == "__main__":
    test_resume_equivalent_to_uninterrupted_train()
