"""Small neural self-test (requires PyTorch, no shipped weights or network)."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import Config, Decoder, Tokenizer, load_model
from .train import cross_entropy, pack


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    prompt = 'Explique :\n@UVI\n    ! "Éléphant 🐘"'
    answer = 'Le texte affiché est « Éléphant 🐘 ».'
    tok = Tokenizer.fit([prompt, answer] * 5)
    assert tok.decode(tok.encode(prompt)) == prompt
    cfg = Config(vocab=len(tok), context=96, width=64, heads=4, layers=2)
    model = Decoder(cfg)
    row = pack({"prompt": prompt, "answer": answer}, tok, cfg.context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)

    def loss():
        num, den = cross_entropy(model, [row], "cpu")
        return num / den

    initial = loss().item()
    for _ in range(50):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    assert loss().item() < initial / 10

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke.pt"
        torch.save({"format": "shion-native-v1", "config": asdict(cfg),
                    "pieces": [p.hex() for p in tok.pieces], "weights": model.state_dict()}, path)
        restored = load_model(path)
        # Compare cached decoding against full forward, not just shapes.
        ids = torch.tensor([row[0][:20]])
        with torch.no_grad():
            full = restored.model(ids)[0][:, -1:]
            _, cache = restored.model(ids[:, :-1], incremental=True)
            nxt, _ = restored.model(ids[:, -1:], cache, incremental=True)
            torch.testing.assert_close(nxt, full, atol=1e-5, rtol=1e-5)
        assert restored.experimental
        assert restored.generate(prompt, max_tokens=40) == answer
    print("Shion : UTF-8, apprentissage, rechargement et cache de génération vérifiés.")


if __name__ == "__main__":
    main()
