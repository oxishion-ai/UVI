"""Shion decoder-only transformer and local checkpoint inference."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

from .literals import GENERATION_HEADER, MODE, bind, restore
from .plan import PLAN_MODE, plan_prompt, lower_plan
from .layout import HEADER, LAYOUT_MODE, MARGINS, Layout, opens_block, unpack_layout

PAD, BOS, RESPONSE, EOS = range(4)
BASE = 4
PARTS = re.compile(rb" ?[A-Za-z0-9_\x80-\xff]+|[^A-Za-z0-9_\x80-\xff]")


class Tokenizer:
    """Lossless UTF-8 bytes plus frequent word pieces from the training split."""

    def __init__(self, pieces=()):
        pieces = tuple(pieces)
        if (len(pieces) > 4000 or len(set(pieces)) != len(pieces)
                or any(not isinstance(p, bytes) or not 1 < len(p) <= 48 for p in pieces)):
            raise ValueError("Vocabulaire Shion invalide")
        self.pieces = tuple(pieces)
        self.lookup = {p: i for i, p in enumerate(pieces, start=BASE + 256)}
        self.max_size = max(map(len, pieces), default=1)

    @classmethod
    def fit(cls, texts, size=2048):
        counts = Counter()
        for txt in texts:
            for word in PARTS.findall(txt.encode()):
                if len(word) > 48:
                    continue
                counts[word] += 1
                for n in (3, 5):
                    if len(word) > n:
                        counts[word[:n]] += 1
        ranked = sorted((p for p, count in counts.items() if count > 2 and len(p) > 1),
                        key=lambda p: (-counts[p] * (len(p) - 1), p))
        return cls(ranked[:size - BASE - 256])

    def __len__(self):
        return BASE + 256 + len(self.pieces)

    def encode(self, text):
        output = []
        for word in PARTS.findall(text.encode()):
            pos = 0
            while pos < len(word):
                for end in range(min(len(word), pos + self.max_size), pos + 1, -1):
                    token = self.lookup.get(word[pos:end])
                    if token is not None:
                        output.append(token)
                        pos = end
                        break
                else:
                    output.append(word[pos] + BASE)
                    pos += 1
        return output

    def decode(self, ids):
        return b"".join(bytes((i - BASE,)) if i < BASE + 256 else self.pieces[i - BASE - 256]
                        for i in ids if i >= BASE).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int = 384
    width: int = 512
    heads: int = 8
    layers: int = 8

    def __post_init__(self):
        if not (260 <= self.vocab <= 4260 and 64 <= self.context <= 4096
                and 64 <= self.width <= 1024 and 1 <= self.layers <= 24
                and 1 <= self.heads <= 32 and self.width % self.heads == 0):
            raise ValueError("Configuration Shion invalide")


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.norm_a = nn.LayerNorm(cfg.width)
        self.norm_b = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.mlp = nn.Sequential(nn.Linear(cfg.width, cfg.width * 4),
                                 nn.GELU(approximate="tanh"), nn.Linear(cfg.width * 4, cfg.width))

    def forward(self, x, cache=None, incremental=False):
        batch, steps, width = x.shape
        q, k, v = (s.reshape(batch, steps, self.heads, width // self.heads).transpose(1, 2)
                   for s in self.qkv(self.norm_a(x)).chunk(3, dim=-1))
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.out(a.transpose(1, 2).reshape(batch, steps, width))
        return x + self.mlp(self.norm_b(x)), (k, v) if incremental else None


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids, caches=None, incremental=False):
        offset = 0 if caches is None else caches[0][0].shape[-2]
        x = self.tokens(ids) + self.position(torch.arange(offset, offset + ids.shape[1], device=ids.device))
        result = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if caches is None else caches[i], incremental)
            if incremental:
                result.append(cache)
        x = self.norm(x)
        if incremental:
            x = x[:, -1:]
        return F.linear(x, self.tokens.weight), result


class Shion:
    def __init__(self, model, tokenizer, experimental=True, literal_mode=None, layout_mode=None, plan_mode=None, evidence_mode=False, constrained_plans=False):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.experimental = experimental
        self.literal_mode = literal_mode
        self.layout_mode = layout_mode
        self.plan_mode, self.evidence_mode = plan_mode, evidence_mode
        self.constrained_plans = constrained_plans

    @torch.inference_mode()
    def generate(self, prompt: str, max_tokens: int = 160, temperature: float = 0.0,
                 *, constrain_layout: bool = True, use_plan: bool = True, use_evidence: bool = True,
                 constrain_plan: bool | None = None) -> str:
        max_tokens = max(1, min(int(max_tokens), self.model.cfg.context // 2, 256))
        constrained = self.constrained_plans if constrain_plan is None else constrain_plan
        if constrained and use_plan and self.plan_mode == PLAN_MODE and prompt.startswith(GENERATION_HEADER):
            from .constrained import generate_plan
            plan = generate_plan(self, prompt, max_tokens=max_tokens, temperature=temperature)
            try:
                return lower_plan(plan) if plan else ""
            except ValueError:
                return ""
        cap = self.model.cfg.context - max_tokens - 2
        prompt, table = bind(prompt) if self.literal_mode == MODE else (prompt, {})
        planning = self.plan_mode == PLAN_MODE and use_plan and prompt.startswith(GENERATION_HEADER)
        if planning:
            prompt = plan_prompt(prompt)
        elif self.evidence_mode and use_evidence and prompt.startswith("Conversation"):
            from .cycle4_dialogue import with_evidence
            prompt = with_evidence(prompt)
        tokens = self.tokenizer.encode(prompt)
        encoded_layout = self.layout_mode == LAYOUT_MODE and not planning and prompt.startswith(GENERATION_HEADER)
        guide = Layout() if encoded_layout and constrain_layout else None
        prefix_code = self.tokenizer.encode(HEADER) if guide else []
        if guide and len(prefix_code) >= max_tokens:
            return ""
        if len(tokens) > cap:
            # Preserve the task header and the most recent text in long conversations.
            prefix = min(24, cap // 4)
            tokens = tokens[:prefix] + tokens[-(cap - prefix):]
        device = self.model.tokens.weight.device
        ids = torch.tensor([[BOS, *tokens, RESPONSE, *prefix_code]], device=device)
        cache = None
        answer = prefix_code[:]
        if guide:
            margin_ids = [self.tokenizer.lookup[m.encode()] for m in MARGINS]
            newline_id = BASE + 10
            opening_whitespace = [BASE + b for b in (9, 10, 13, 32)]
            opening_whitespace += [BASE + 256 + i for i, p in enumerate(self.tokenizer.pieces)
                                   if p[:1].isspace()]
        elif encoded_layout:
            # Decoding for the unmasked comparison still understands the
            # representation that was learned during training.
            margin_ids = []
        else:
            # A code-only marker is not a valid token in conversation.
            margin_ids = [self.tokenizer.lookup[m.encode()] for m in MARGINS
                          if m.encode() in self.tokenizer.lookup]
        for _ in range(max_tokens - len(prefix_code)):
            logits, cache = self.model(ids, cache, incremental=True)
            logits = logits[0, -1]
            logits[:EOS] = -torch.inf
            if guide and guide.expect_margin:
                allowed = [margin_ids[n] for n in guide.margins()]
                if guide.has_body and not guide.must_enter:
                    allowed.append(EOS)
                if not allowed:
                    return ""  # Layout budget exhausted; don't emit an invented body.
                chosen = logits[allowed].clone()
                logits.fill_(-torch.inf)
                logits[allowed] = chosen
            elif guide:
                logits[margin_ids] = -torch.inf
                if not guide.line:
                    logits[opening_whitespace] = -torch.inf
                    logits[EOS] = -torch.inf
                elif opens_block(self.tokenizer.decode(guide.line)):
                    logits[EOS] = -torch.inf
            elif margin_ids:
                logits[margin_ids] = -torch.inf
            if temperature > 0:
                values, indices = logits.topk(32)
                token = indices[torch.multinomial((values / max(0.05, temperature)).softmax(0), 1)].item()
            else:
                token = logits.argmax().item()
            if token == EOS:
                break
            answer.append(token)
            if guide:
                if guide.expect_margin:
                    guide.put_margin(margin_ids.index(token))
                elif token == newline_id:
                    guide.newline(self.tokenizer.decode)
                else:
                    guide.content(token)
            ids = torch.tensor([[token]], device=device)
        decoded = self.tokenizer.decode(answer).strip("\n ")
        if encoded_layout:
            decoded = unpack_layout(decoded)
        decoded = restore(decoded, table) if table else decoded
        if planning:
            try:
                return lower_plan(decoded)
            except ValueError:
                return ""
        return decoded


def load_model(path, device="cpu"):
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    if artifact.get("format") != "shion-native-v1":
        raise ValueError("Ce fichier n'est pas un checkpoint natif de Shion")
    tok = Tokenizer(bytes.fromhex(p) for p in artifact["pieces"])
    config = Config(**artifact["config"])
    if len(tok) != config.vocab:
        raise ValueError("Le vocabulaire ne correspond pas au modèle de Shion")
    model = Decoder(config)
    model.load_state_dict(artifact["weights"], strict=True)
    meta = artifact.get("meta", {})
    literal_mode = meta.get("literal_mode")
    if literal_mode not in (None, MODE):
        raise ValueError("Mode de liaison des littéraux inconnu")
    layout_mode = meta.get("layout_mode")
    if layout_mode not in (None, LAYOUT_MODE):
        raise ValueError("Mode de retrait expérimental inconnu")
    if layout_mode and not all(m.encode() in tok.lookup for m in MARGINS):
        raise ValueError("Jetons d'indentation manquants")
    plan_mode = meta.get("plan_mode")
    if plan_mode not in (None, PLAN_MODE):
        raise ValueError("Mode de plan inconnu")
    return Shion(model.to(device), tok, experimental=meta.get("experimental") is not False,
                 literal_mode=literal_mode, layout_mode=layout_mode, plan_mode=plan_mode,
                 evidence_mode=meta.get("evidence_mode") is True,
                 constrained_plans=meta.get("constrained_plans") is True)
