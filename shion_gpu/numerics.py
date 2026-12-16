"""Fail-closed checks for a real QLoRA optimizer update."""
import math


SMOKE_STEPS = 5
PRECISION = "nf4-fp32-no-amp-v1"


def finite(value, label, step, *, positive=False):
    if not math.isfinite(value) or (positive and value <= 0):
        raise RuntimeError(f"Shion pas {step}: {label} invalide ({value!r}).")
    return value


class UpdateGate:
    def __init__(self):
        self.steps = 0
        self.pending = None
        self.losses = []

    def start(self, previous=0):
        self.steps = previous
        self.pending = None
        self.losses.clear()

    def loss(self, value):
        self.losses.append(finite(value, "perte brute", self.steps + 1))

    def before(self, rates, norm):
        step = self.steps + 1
        if not rates or not self.losses or self.pending is not None:
            raise RuntimeError(f"Shion pas {step}: mesure de mise à jour incomplète.")
        for rate in rates:
            finite(rate, "learning rate", step, positive=True)
        finite(norm, "norme des gradients", step, positive=True)
        self.pending = dict(step=step, loss_min=min(self.losses), loss_max=max(self.losses),
                            learning_rate=min(rates), grad_norm=norm)

    def after(self, *, skipped, delta):
        if self.pending is None or skipped:
            raise RuntimeError(f"Shion pas {self.steps + 1}: mise à jour ignorée ou non vérifiée.")
        self.pending["adapter_max_delta"] = finite(
            delta, "variation des poids LoRA", self.steps + 1, positive=True)
        result = self.pending
        self.steps += 1
        self.pending = None
        self.losses.clear()
        return result

    def require(self, expected):
        if self.steps != expected or self.steps < SMOKE_STEPS or self.pending is not None:
            raise RuntimeError("Shion : nombre de mises à jour vérifiées insuffisant.")


def probe_cuda(torch):
    """Observe NF4 backward with FP32 and FP16/GradScaler on the actual device."""
    import bitsandbytes as bnb

    def attempt(dtype, use_scaler):
        layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=dtype,
                                  compress_statistics=True, quant_type="nf4")
        with torch.no_grad():
            layer.weight.fill_(1 / 64)
        layer = layer.requires_grad_(False).to("cuda")
        adapter = torch.nn.Parameter(torch.zeros((2, 64), device="cuda", dtype=torch.float32))
        optimizer = torch.optim.SGD([adapter], lr=0.1)
        scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=use_scaler)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_scaler):
            prediction = layer((adapter + 0.125).to(dtype)).float()
            loss = prediction.square().mean()
        finite(loss.item(), "perte NF4", 0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        finite(adapter.grad.norm().item(), "gradient NF4", 0, positive=True)
        scaler.step(optimizer)
        scaler.update()
        finite(adapter.detach().abs().max().item(), "variation NF4", 0, positive=True)
        return "ok"

    capability = torch.cuda.get_device_capability()
    result = {"gpu": torch.cuda.get_device_name(), "compute_capability": list(capability),
              "bf16_native": capability[0] >= 8 and torch.cuda.is_bf16_supported(),
              "training_precision": PRECISION}
    result["nf4_fp32"] = attempt(torch.float32, False)
    try:
        result["nf4_fp16_grad_scaler"] = attempt(torch.float16, True)
    except (RuntimeError, ValueError) as error:
        result["nf4_fp16_grad_scaler"] = f"échec: {error}"
    return result
