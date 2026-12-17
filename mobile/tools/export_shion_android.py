"""Export the actual native Shion intent checkpoint for the Android runtime.

Build-time only: PyTorch is not packaged into the APK. FP16 checkpoint
weights are widened to little-endian FP32 exactly, not re-quantized.
"""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

PILOT_SHA256 = "559e32aa685c057107e102e799f565fe0d3c592bb369bce76050943481cb68e3"
CONFIG = {"vocab": 1218, "context": 512, "width": 512, "heads": 8, "layers": 8}
LAYER = (
    "norm_a.weight", "norm_a.bias", "qkv.weight", "qkv.bias",
    "out.weight", "out.bias", "norm_b.weight", "norm_b.bias",
    "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
)


def tensor_layout(config):
    v, c, w = (config[key] for key in ("vocab", "context", "width"))
    yield "tokens.weight", (v, w)
    yield "position.weight", (c, w)
    shapes = ((w,), (w,), (3*w, w), (3*w,), (w,w), (w,), (w,), (w,),
              (4*w,w), (4*w,), (w,4*w), (w,))
    for index in range(config["layers"]):
        yield from ((f"blocks.{index}.{key}", shape) for key, shape in zip(LAYER, shapes))
    yield "norm.weight", (w,)
    yield "norm.bias", (w,)


def export(checkpoint, output):
    import torch

    with checkpoint.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
        if digest != PILOT_SHA256:
            raise ValueError("Le checkpoint ne correspond pas au pilote Shion natif attendu.")
        f.seek(0)
        data = torch.load(f, map_location="cpu", weights_only=True)
    meta = data.get("meta", {})
    if (data.get("format") != "shion-native-v1" or data.get("config") != CONFIG
            or meta.get("pilot_intent") is not True or meta.get("experimental") is not True
            or meta.get("step") != 520):
        raise ValueError("Le checkpoint Shion n’a pas les métadonnées attendues.")
    pieces = data["pieces"]
    parsed = [bytes.fromhex(p) for p in pieces]
    if (len(parsed) != CONFIG["vocab"] - 260 or len(set(parsed)) != len(parsed)
            or any(not 2 <= len(p) <= 48 for p in parsed)):
        raise ValueError("Vocabulaire Shion invalide.")
    weights = data["weights"]
    layout = tuple(tensor_layout(CONFIG))
    if set(weights) != {key for key, _shape in layout}:
        raise ValueError("Structure de poids non reconnue.")
    output.mkdir(parents=True, exist_ok=True)
    h = sha256()
    with TemporaryDirectory(dir=output) as temp:
        temp = Path(temp)
        with (temp / "weights.bin").open("wb") as target:
            for name, shape in layout:
                tensor = weights[name]
                if (tuple(tensor.shape) != shape or tensor.dtype != torch.float16
                        or not bool(torch.isfinite(tensor).all())):
                    raise ValueError(f"Tenseur invalide : {name}")
                block = tensor.float().contiguous().numpy().astype("<f4", copy=False).tobytes()
                target.write(block)
                h.update(block)
        metadata = {
            "format": "shion-portable-f32-v1", "config": CONFIG, "pieces": pieces,
            "checkpoint_sha256": digest, "weights_sha256": h.hexdigest(),
            "meta": {"experimental": True, "pilot_intent": True, "step": meta["step"],
                     "parameters": meta["parameters"], "layout_mode": meta["layout_mode"]},
        }
        (temp / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        (temp / "weights.bin").replace(output / "weights.bin")
        (temp / "metadata.json").replace(output / "metadata.json")
    print(f"Shion pilote {digest}: export {h.hexdigest()}")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--output", type=Path,
                     default=Path(__file__).resolve().parents[1] / "uvi_mobile" / "model_bundle")
    args = cli.parse_args()
    export(args.checkpoint, args.output)
