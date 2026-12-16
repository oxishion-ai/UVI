"""Autoregressive UVI plan masking, with the production parser as oracle.

A probe's artificial body/closers never enter model history or output.
Syntactic validity does not establish runtime termination or user intent.
"""
from functools import lru_cache

from .literals import MODE, _MARKER, bind, restore
from .plan import _SIMPLE, lower_plan, plan_prompt

_OPENERS = {*_SIMPLE, "DEF"}
_PLAIN = {"SET", "OUT", "TAB", "GET", "PUSH", "LEN", "PUT", "POP", "CALL", "STOP"}
_MAX_BYTES = 2500
_MAX_LINES = 64


class PlanConstraint:
    """Reusable token-prefix predicate; explicit finalization never repairs text."""

    def __init__(self, table=None):
        self.table = dict(table or {})
        self._closed = lru_cache(maxsize=256)(self._validate_lines)

    def _restore(self, text):
        if any(m.group() not in self.table for m in _MARKER.finditer(text)):
            raise ValueError("Littéral de plan non lié.")
        return restore(text, self.table)

    def _validate_lines(self, complete):
        stack = []
        for line in complete:
            if not line or line.strip() != line:
                raise ValueError("Ligne de plan vide ou indentée.")
            op, _, arg = line.partition(" ")
            if op in _OPENERS:
                if not arg or len(stack) >= 6:
                    raise ValueError("Bloc incomplet ou trop profond.")
                stack.append(op)
            elif op == "ELSE" and not arg:
                if not stack or stack[-1] != "IF":
                    raise ValueError("ELSE sans IF.")
                stack[-1] = "ELSE"
            elif op == "END" and not arg:
                if not stack:
                    raise ValueError("END sans bloc.")
                stack.pop()

        if complete:
            # Only the innermost current branch can be newly empty. A branch
            # already explicitly ended or replaced with ELSE stays empty so
            # the real parser rejects it. Probes append, never patch history.
            scratch = ["OUT 0"] if complete[-1].partition(" ")[0] in _OPENERS | {"ELSE"} else []
            probe = (*complete, *scratch, *(["END"] * len(stack)))
            # The oracle allows 64 lines including temporary closers. Reserve
            # space also in live prefixes; it bounds work and depth.
            lower_plan(self._restore("\n".join(probe)))
        return tuple(stack)

    @staticmethod
    def _decode(raw, final=False):
        if len(raw) > _MAX_BYTES or any(ch < 32 and ch != 10 or ch == 127 for ch in raw):
            raise ValueError("Plan hors budget ou contrôle interdit.")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            if not final and exc.end == len(raw) and exc.reason == "unexpected end of data":
                return raw[:exc.start].decode("utf-8")
            raise

    def accepts(self, raw):
        try:
            text = self._decode(raw)
            *lines, tail = text.split("\n")
            if len(lines) >= _MAX_LINES or len(tail) > 160:
                return False
            stack = self._closed(tuple(lines))
            options = set(_PLAIN)
            if len(stack) < 6:
                options.update(_OPENERS)
            if stack:
                options.add("END")
                if stack[-1] == "IF":
                    options.add("ELSE")
            op, space, _ = tail.partition(" ")
            if not space:
                if not any(candidate.startswith(op) for candidate in options):
                    return False
                if len(tail.encode("utf-8")) != len(raw.rsplit(b"\n", 1)[-1]):
                    return False  # Incomplete UTF-8 cannot become an ASCII opcode.
                if op in {"END", "ELSE", "STOP"}:
                    self._closed(tuple([*lines, op]))
                return True
            return op in options - {"ELSE", "END", "STOP"}
        except ValueError:
            return False

    def finish(self, raw):
        try:
            decoded = self._decode(raw, final=True)
            if any(not line or line != line.strip() for line in decoded.removesuffix("\n").split("\n")):
                return ""
            plan = self._restore(decoded.removesuffix("\n"))
            lower_plan(plan)
            return plan
        except ValueError:
            return ""


def _pieces(tokenizer):
    from .model import BASE
    return tuple(bytes((n,)) for n in range(256)) + tuple(tokenizer.pieces)


def generate_plan(model, prompt, *, max_tokens=160, temperature=0.0):
    """Decode a native plan checkpoint; return a verified grounded plan or ''."""
    import torch

    from .model import BASE, BOS, EOS, RESPONSE
    from .plan import PLAN_MODE

    if model.plan_mode != PLAN_MODE:
        return ""
    tokenizer, decoder = model.tokenizer, model.model
    prompt, table = bind(prompt) if model.literal_mode == MODE else (prompt, {})
    try:
        prompt = plan_prompt(prompt)
    except ValueError:
        return ""
    guide = PlanConstraint(table)
    max_tokens = max(1, min(int(max_tokens), decoder.cfg.context // 2, 256))
    cap = decoder.cfg.context - max_tokens - 2
    tokens = tokenizer.encode(prompt)
    if len(tokens) > cap:
        prefix = min(24, cap // 4)
        tokens = tokens[:prefix] + tokens[-(cap - prefix):]
    device = decoder.tokens.weight.device
    ids = torch.tensor([[BOS, *tokens, RESPONSE]], device=device)
    parts = _pieces(tokenizer)
    raw, cache = b"", None
    with torch.inference_mode():
        for _ in range(max_tokens):
            logits, cache = decoder(ids, cache, incremental=True)
            scores = logits[0, -1].float()
            order = scores.argsort(descending=True, stable=True).tolist()
            candidates = []
            for token in order:
                if token == EOS:
                    if not guide.finish(raw):
                        continue
                elif token < BASE or not guide.accepts(raw + parts[token - BASE]):
                    continue
                if not torch.isfinite(scores[token]).item():
                    continue
                candidates.append(token)
                if len(candidates) >= (32 if temperature > 0 else 1):
                    break
            if not candidates:
                return ""
            if temperature > 0:
                weights = (scores[candidates] / max(0.05, temperature)).softmax(0)
                token = candidates[torch.multinomial(weights, 1).item()]
            else:
                token = candidates[0]
            if token == EOS:
                return guide.finish(raw)
            raw += parts[token - BASE]
            ids = torch.tensor([[token]], device=device)
    # A complete plan may consume the final available token; no repair.
    return guide.finish(raw)
