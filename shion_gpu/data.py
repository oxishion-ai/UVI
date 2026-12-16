"""Strict local message JSONL and assistant-only labels."""
import hashlib
import json
from pathlib import Path
import re

_FORBIDDEN = re.compile(r"<\|[^<>\n]{1,60}\|>")


def read_rows(path):
    rows = []
    for line, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(raw)
            messages = row["messages"]
            if not isinstance(messages, list) or not 2 <= len(messages) <= 23:
                raise ValueError("Nombre de messages invalide.")
            roles = [m["role"] for m in messages]
            body = roles[1:] if roles[0] == "system" else roles
            if len(body) < 2 or len(body) % 2 or body != ["user","assistant"]*(len(body)//2):
                raise ValueError("Alternance user/assistant requise.")
            indices = row.get("supervised_message_indices", [len(messages) - 1])
            if indices != [len(messages) - 1]:
                raise ValueError("Seule la réponse assistant finale peut servir de cible.")
            for m in messages:
                text = m["content"]
                if not isinstance(text,str) or not text.strip() or len(text) > 16000 or _FORBIDDEN.search(text):
                    raise ValueError("Contenu vide, trop long, ou jeton de contrôle ChatML.")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{line} : {exc}") from exc
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} : partition vide.")
    return rows


def check_splits(train, validation):
    def normalized(text):
        return " ".join(text.split())
    def questions(rows):
        # The same follow-up (“what is the output?”) can describe different
        # snippets. Match the complete dialogue, excluding the target.
        return {tuple((m["role"], normalized(m["content"])) for m in row["messages"][:-1])
                for row in rows}
    groups = lambda rows: {r["group"] for r in rows if r.get("group") is not None}
    if questions(train) & questions(validation) or groups(train) & groups(validation):
        raise ValueError("Fuite train/validation : question ou groupe commun.")


def encode(messages, tokenizer, max_length):
    # Derive assistant spans from the exact pinned tokenizer chat template,
    # including EOS and excluding role markers, users and system messages.
    render = lambda ms, generation=False: tokenizer.apply_chat_template(
        ms, tokenize=False, add_generation_prompt=generation)
    full = render(messages)
    spans = []
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("La cible doit être une réponse assistant finale.")
    pre = render(messages[:-1], True)
    if not full.startswith(pre):
        raise ValueError("Le gabarit n'est pas compatible avec le masquage assistant.")
    suffix = messages[-1]["content"] + tokenizer.eos_token
    if full[len(pre):].rstrip("\n") != suffix:
        raise ValueError("La terminaison assistant n'est pas celle attendue (EOS).")
    spans.append((len(pre), len(pre) + len(suffix)))
    tokenized = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokenized["input_ids"]
    if len(ids) > max_length:
        return None  # never train truncated/incomplete assistant answers
    labels = [token if start < end and any(a <= start < end <= b for a,b in spans) else -100
              for token,(start,end) in zip(ids,tokenized["offset_mapping"])]
    # Tokenizers with offsets that erase an EOS or transform message boundaries
    # fail closed instead of silently including the wrong label span.
    if labels.count(tokenizer.eos_token_id) != len(spans) or not any(
        x not in (-100,tokenizer.eos_token_id) for x in labels
    ):
        raise ValueError("Aucune cible assistant vérifiable ou EOS mal masqué.")
    return {"input_ids":ids, "labels":labels, "attention_mask":[1]*len(ids)}


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
