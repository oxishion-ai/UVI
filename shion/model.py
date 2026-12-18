"""shion/model.py — Shion : Transformer causal minimal, attention par
fenêtre glissante, MLP SwiGLU, RMSNorm, embedding/tête liés.

Style délibérément FONCTIONNEL (dict de paramètres nommés + fonctions
forward/backward pures) plutôt qu'orienté-objet façon PyTorch nn.Module :
il n'y a PAS de framework d'autodiff ici (c'est tout le sujet — voir
docs/SHION_ARCHITECTURE.md §1, "aucun framework lourd ou superflu"), donc
chaque forward est apparié À LA MAIN à son backward. Une classe aurait
caché cet appariement derrière de l'héritage ; des fonctions jumelles
forward_xxx/backward_xxx le rendent visible et vérifiable (voir le
gradient-check en bas de fichier, qui compare CHAQUE gradient analytique à
une dérivée numérique avant que quiconque ne fasse confiance à
l'entraînement de train.py).

Toutes les fonctions sont indépendantes du dtype (float32 en usage normal,
float64 dans le gradient-check pour ne pas confondre une vraie erreur
analytique avec du simple bruit d'arrondi float32).

Forme des séquences : (T, d_model) -- UNE séquence à la fois (chemin
historique, utilisé par l'inférence et par défaut à l'entraînement), ou
(B, T, d_model) avec un axe de batch explicite (Track B, lot vitesse :
train.py --batch-size, défaut 1 = chemin historique inchangé). Le chemin
batché calcule EXACTEMENT la moyenne des pertes/gradients par séquence
(perte normalisée par B*T, masque de fenêtre et positions RoPE identiques
pour chaque ligne du lot) ; il ne change que la forme des matmuls, qui
deviennent assez grands pour saturer BLAS au lieu d'enchaîner de petits
produits (T=128) un par un. L'accumulation de gradients de train.py reste
disponible par-dessus : un pas d'optimiseur moyenne alors
batch_size * grad_accum_steps séquences.

Perte completion-only (Track B, opt-in) : cross_entropy_loss /
forward_loss acceptent un loss_mask optionnel (1 = jeton supervisé,
0 = ignoré, aligné sur les cibles) normalisé en moyenne par séquence
puis sur le lot -- voir la docstring de cross_entropy_loss pour la
sémantique exacte. Défaut None = perte historique sur tous les jetons.
"""

from __future__ import annotations

from typing import Dict, Tuple

from .backend import xp as np

NEG_INF = -1.0e9


def _scatter_add(dest: np.ndarray, indices, src: np.ndarray) -> None:
    """dest[indices] += src, avec ACCUMULATION correcte sur les indices
    dupliqués (un même token peut apparaître plusieurs fois dans une
    séquence -- dest[indices] = src écraserait au lieu d'accumuler leurs
    gradients). np.add.at fait ça nativement ; CuPy expose la même
    opération sous cupyx.scatter_add plutôt que ufunc.at (couverture plus
    fiable entre versions CuPy que de compter sur add.at).

    Décidé sur le type RÉEL de `dest`, pas sur backend.GPU : le
    gradient-check en bas de fichier force volontairement du NumPy pur
    (précision float64) même quand CuPy est installé et actif ailleurs --
    se fier au flag global romprait précisément CE cas."""
    if type(dest).__module__.startswith("cupy"):
        import cupyx
        cupyx.scatter_add(dest, indices, src)
    else:
        import numpy as _np
        _np.add.at(dest, indices, src)


# =============================================================================
# RMSNorm
# =============================================================================

def rmsnorm_forward(x: np.ndarray, gain: np.ndarray, eps: float) -> Tuple[np.ndarray, tuple]:
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    n = x / rms
    out = n * gain
    return out, (n, rms, gain)


def rmsnorm_backward(dout: np.ndarray, cache: tuple):
    n, rms, gain = cache
    d = n.shape[-1]
    # Somme sur tous les axes sauf le dernier : (T, d) historique comme
    # (B, T, d) batché donnent le même dgain (somme des contributions).
    dgain = (dout * n).sum(axis=tuple(range(dout.ndim - 1)))
    dn = dout * gain
    dx = (dn - n * (dn * n).mean(axis=-1, keepdims=True)) / rms
    return dx, dgain


# =============================================================================
# RoPE (Rotary Position Embedding) — Track B, opt-in via config.use_rope
# Adapté du motif de karpathy/llama2.c (MIT, Copyright (c) 2023 Andrej) :
# précalcul cos/sin par position (precompute_freqs_cis) et rotation des
# paires de dimensions de Q/K (apply_rotary_emb), réécrit en NumPy avec
# backward manuel. Voir THIRD_PARTY_NOTICES.md.
# =============================================================================

def rope_cos_sin(positions, head_dim: int, theta: float, dtype):
    """cos/sin (T, head_dim/2) pour les positions absolues données.

    Fréquences theta^(-2i/head_dim), paires de dimensions (2i, 2i+1)
    tournées de l'angle position * fréquence. Aucun paramètre entraîné :
    le nombre de paramètres et le format de checkpoint sont inchangés,
    seul le calcul d'attention change (d'où le flag config + meta)."""
    if head_dim % 2:
        raise ValueError("RoPE exige un head_dim pair, reçu %d" % head_dim)
    pos = np.asarray(positions, dtype=dtype).reshape(-1, 1)
    i = np.arange(head_dim // 2, dtype=dtype).reshape(1, -1)
    freqs = theta ** (-2.0 * i / head_dim)
    angles = pos * freqs
    return np.cos(angles), np.sin(angles)


def apply_rope(x, cos, sin):
    """Tourne les paires (x[..., 2i], x[..., 2i+1]) de x (..., T, head_dim).

    cos/sin (T, head_dim/2) se diffusent (broadcast) sur les axes de tête
    éventuels (batch, têtes) : mêmes positions absolues pour chaque ligne."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def apply_rope_backward(dout, cos, sin):
    """Transposée de la rotation (rotation inverse) : gradient de apply_rope."""
    d1, d2 = dout[..., 0::2], dout[..., 1::2]
    dx = np.empty_like(dout)
    dx[..., 0::2] = d1 * cos + d2 * sin
    dx[..., 1::2] = -d1 * sin + d2 * cos
    return dx


# =============================================================================
# Attention causale par fenêtre glissante (multi-têtes)
# =============================================================================

def _causal_window_mask(T: int, window: int) -> np.ndarray:
    idx = np.arange(T)
    rows, cols = idx[:, None], idx[None, :]
    return (cols <= rows) & (cols > rows - window)


def _attention_forward_batched(x_norm, Wq, Wk, Wv, Wo, n_head: int,
                               window: int, rope_theta=None,
                               pos_offset: int = 0):
    """Attention batchée : x_norm (B, T, d) -> (B, T, d).

    Même calcul que attention_forward appliqué ligne par ligne : masque
    causal/fenêtre (T, T) et positions RoPE partagés par tout le lot,
    aucune interaction entre lignes. Les têtes deviennent un axe de
    matmul batché (B, n_head, T, T) au lieu d'une boucle Python sur les
    têtes, et les projections voient B*T lignes d'un coup."""
    B, T, d = x_norm.shape
    Dh = d // n_head
    Q, K, V = x_norm @ Wq, x_norm @ Wk, x_norm @ Wv
    mask = _causal_window_mask(T, window)
    # float() Python, PAS np.float64 : sous NumPy 2 (NEP 50) un scalaire
    # np.float64 promeut scores/P/O en float64, et tout le réseau suit
    # (mesuré : lot 2x plus lent). Le chemin historique échappe à la
    # contamination car O y est pré-alloué au dtype d'entrée ; ici le
    # scalaire Python garde le dtype des activations (float32 en prod,
    # float64 dans le gradient-check, valeur identique dans les deux).
    scale = float(1.0 / np.sqrt(Dh))

    cos = sin = None
    if rope_theta is not None:
        cos, sin = rope_cos_sin(
            np.arange(pos_offset, pos_offset + T), Dh, rope_theta, Q.dtype)

    def heads(X):
        return X.reshape(B, T, n_head, Dh).transpose(0, 2, 1, 3)

    Qh, Kh, Vh = heads(Q), heads(K), heads(V)
    if cos is not None:
        Qh = apply_rope(Qh, cos, sin)
        Kh = apply_rope(Kh, cos, sin)
    scores = np.where(mask, (Qh @ Kh.transpose(0, 1, 3, 2)) * scale, NEG_INF)
    scores = scores - scores.max(axis=-1, keepdims=True)
    expo = np.exp(scores) * mask  # positions masquées EXACTEMENT à zéro
    expo /= expo.sum(axis=-1, keepdims=True)
    P = expo
    O = (P @ Vh).transpose(0, 2, 1, 3).reshape(B, T, d)

    attn_out = O @ Wo
    cache = (x_norm, Q, K, V, O, P, mask, Dh, n_head, Wq, Wk, Wv, Wo, cos, sin)
    return attn_out, cache


def _attention_backward_batched(dattn_out, cache):
    x_norm, Q, K, V, O, P, mask, Dh, n_head, Wq, Wk, Wv, Wo, cos, sin = cache
    B, T, d = x_norm.shape
    dO = dattn_out @ Wo.T
    dWo = O.reshape(B * T, d).T @ dattn_out.reshape(B * T, d)
    scale = float(1.0 / np.sqrt(Dh))  # cf. forward batché : pas de promotion f64

    def heads(X):
        return X.reshape(B, T, n_head, Dh).transpose(0, 2, 1, 3)

    def unheads(Xh):
        return Xh.transpose(0, 2, 1, 3).reshape(B, T, d)

    Qh, Kh, Vh, dOh = heads(Q), heads(K), heads(V), heads(dO)
    if cos is not None:
        Qh = apply_rope(Qh, cos, sin)
        Kh = apply_rope(Kh, cos, sin)
    dP = dOh @ Vh.transpose(0, 1, 3, 2)
    dVh = P.transpose(0, 1, 3, 2) @ dOh
    row_dot = (P * dP).sum(axis=-1, keepdims=True)
    dscores = P * (dP - row_dot) * mask
    dQh = (dscores @ Kh) * scale
    dKh = (dscores.transpose(0, 1, 3, 2) @ Qh) * scale
    if cos is not None:
        dQh = apply_rope_backward(dQh, cos, sin)
        dKh = apply_rope_backward(dKh, cos, sin)
    dQ, dK, dV = unheads(dQh), unheads(dKh), unheads(dVh)

    flat_x = x_norm.reshape(B * T, d)
    dWq = flat_x.T @ dQ.reshape(B * T, d)
    dWk = flat_x.T @ dK.reshape(B * T, d)
    dWv = flat_x.T @ dV.reshape(B * T, d)
    dx_norm = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    return dx_norm, dWq, dWk, dWv, dWo


def attention_forward(x_norm, Wq, Wk, Wv, Wo, n_head: int, window: int,
                      rope_theta=None, pos_offset: int = 0):
    if x_norm.ndim == 3:
        return _attention_forward_batched(
            x_norm, Wq, Wk, Wv, Wo, n_head, window,
            rope_theta=rope_theta, pos_offset=pos_offset)
    T, d = x_norm.shape
    Dh = d // n_head
    Q, K, V = x_norm @ Wq, x_norm @ Wk, x_norm @ Wv
    mask = _causal_window_mask(T, window)
    scale = 1.0 / np.sqrt(Dh)

    # RoPE : Q/K tournés par position absolue (pos_offset + t) AVANT les
    # scores ; V n'est jamais tourné. Le produit Q·K ne dépend alors que
    # de l'écart de position, ce qui donne l'information d'ordre qui
    # manquait entièrement au modèle historique.
    cos = sin = None
    if rope_theta is not None:
        cos, sin = rope_cos_sin(
            np.arange(pos_offset, pos_offset + T), Dh, rope_theta, Q.dtype)

    O = np.zeros_like(x_norm)
    P_heads = []
    for h in range(n_head):
        sl = slice(h * Dh, (h + 1) * Dh)
        Qh, Kh, Vh = Q[:, sl], K[:, sl], V[:, sl]
        if cos is not None:
            Qh = apply_rope(Qh, cos, sin)
            Kh = apply_rope(Kh, cos, sin)
        scores = np.where(mask, (Qh @ Kh.T) * scale, NEG_INF)
        scores = scores - scores.max(axis=1, keepdims=True)
        expo = np.exp(scores) * mask  # positions masquées EXACTEMENT à zéro, pas juste ~0
        P = expo / expo.sum(axis=1, keepdims=True)
        O[:, sl] = P @ Vh
        P_heads.append(P)

    attn_out = O @ Wo
    cache = (x_norm, Q, K, V, O, P_heads, mask, Dh, n_head, Wq, Wk, Wv, Wo, cos, sin)
    return attn_out, cache


def attention_backward(dattn_out, cache):
    if cache[0].ndim == 3:
        return _attention_backward_batched(dattn_out, cache)
    x_norm, Q, K, V, O, P_heads, mask, Dh, n_head, Wq, Wk, Wv, Wo, cos, sin = cache
    dO = dattn_out @ Wo.T
    dWo = O.T @ dattn_out
    dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    scale = 1.0 / np.sqrt(Dh)

    for h in range(n_head):
        sl = slice(h * Dh, (h + 1) * Dh)
        P, Vh, dOh = P_heads[h], V[:, sl], dO[:, sl]
        dP = dOh @ Vh.T
        dV[:, sl] = P.T @ dOh
        row_dot = (P * dP).sum(axis=1, keepdims=True)
        dscores = P * (dP - row_dot) * mask  # cf. docstring module : sécurité, déjà nul par construction
        Qh, Kh = Q[:, sl], K[:, sl]
        if cos is not None:
            Qh = apply_rope(Qh, cos, sin)
            Kh = apply_rope(Kh, cos, sin)
        dQh = (dscores @ Kh) * scale
        dKh = (dscores.T @ Qh) * scale
        if cos is not None:
            # Gradient à travers la rotation = rotation inverse.
            dQh = apply_rope_backward(dQh, cos, sin)
            dKh = apply_rope_backward(dKh, cos, sin)
        dQ[:, sl] = dQh
        dK[:, sl] = dKh

    dWq = x_norm.T @ dQ
    dWk = x_norm.T @ dK
    dWv = x_norm.T @ dV
    dx_norm = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    return dx_norm, dWq, dWk, dWv, dWo


# =============================================================================
# MLP SwiGLU
# =============================================================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def mlp_forward(x_norm, Win, Wout):
    d_ff = Win.shape[1] // 2
    u = x_norm @ Win
    gate, up = u[..., :d_ff], u[..., d_ff:]
    s = sigmoid(gate)
    silu_gate = gate * s
    act = silu_gate * up
    out = act @ Wout
    # silu_gate/act ne sont PAS cachés : recalculés au backward depuis
    # gate/s/up (mêmes opérations, valeurs identiques) -- deux tenseurs
    # (..., d_ff) de moins par couche en mémoire d'activations, ce qui
    # compte dès que le lot grandit.
    cache = (x_norm, gate, up, s, Win, Wout, d_ff)
    return out, cache


def mlp_backward(dout, cache):
    x_norm, gate, up, s, Win, Wout, d_ff = cache
    silu_gate = gate * s
    act = silu_gate * up
    dact = dout @ Wout.T
    # Réduction sur (B*T) lignes : reshape(-1, d) vaut l'identité sur le
    # chemin historique (T, d) et empile le lot sinon -- dW est la somme
    # des contributions de chaque séquence, comme l'accumulation manuelle.
    dWout = act.reshape(-1, act.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])
    dup = dact * silu_gate
    dsilu_gate = dact * up
    dgate = dsilu_gate * (s + gate * s * (1.0 - s))  # d(silu)/dx = s + x*s*(1-s)
    du = np.concatenate([dgate, dup], axis=-1)
    dWin = x_norm.reshape(-1, x_norm.shape[-1]).T @ du.reshape(-1, du.shape[-1])
    dx_norm = du @ Win.T
    return dx_norm, dWin, dWout


# =============================================================================
# Bloc = RMSNorm -> Attention -> résiduel -> RMSNorm -> MLP -> résiduel
# =============================================================================

def block_forward(x, p, prefix, n_head, window, eps, rope_theta=None, pos_offset: int = 0):
    n1, c_n1 = rmsnorm_forward(x, p[prefix + "norm1"], eps)
    attn_out, c_attn = attention_forward(
        n1, p[prefix + "attn_wq"], p[prefix + "attn_wk"],
        p[prefix + "attn_wv"], p[prefix + "attn_wo"], n_head, window,
        rope_theta=rope_theta, pos_offset=pos_offset,
    )
    h = x + attn_out
    n2, c_n2 = rmsnorm_forward(h, p[prefix + "norm2"], eps)
    mlp_out, c_mlp = mlp_forward(n2, p[prefix + "mlp_win"], p[prefix + "mlp_wout"])
    y = h + mlp_out
    return y, (c_n1, c_attn, c_n2, c_mlp)


def block_backward(dy, cache, prefix):
    c_n1, c_attn, c_n2, c_mlp = cache
    grads = {}

    dh = dy
    dmlp_out = dy
    dn2, grads[prefix + "mlp_win"], grads[prefix + "mlp_wout"] = mlp_backward(dmlp_out, c_mlp)
    dx_from_n2, grads[prefix + "norm2"] = rmsnorm_backward(dn2, c_n2)
    dh = dh + dx_from_n2

    dx = dh
    dattn_out = dh
    (dn1, grads[prefix + "attn_wq"], grads[prefix + "attn_wk"],
     grads[prefix + "attn_wv"], grads[prefix + "attn_wo"]) = attention_backward(dattn_out, c_attn)
    dx_from_n1, grads[prefix + "norm1"] = rmsnorm_backward(dn1, c_n1)
    dx = dx + dx_from_n1

    return dx, grads


# =============================================================================
# Modèle complet : embedding -> blocs -> RMSNorm finale -> tête liée
# =============================================================================

def init_params(config, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    def lin(fan_in, fan_out):
        return (rng.standard_normal((fan_in, fan_out)) * (0.02)).astype(np.float32)

    p: Dict[str, np.ndarray] = {
        "embed": (rng.standard_normal((config.vocab_size, config.d_model)) * 0.02).astype(np.float32),
        "final_norm": np.ones(config.d_model, dtype=np.float32),
    }
    for i in range(config.n_layer):
        pre = "layer.%d." % i
        p[pre + "attn_wq"] = lin(config.d_model, config.d_model)
        p[pre + "attn_wk"] = lin(config.d_model, config.d_model)
        p[pre + "attn_wv"] = lin(config.d_model, config.d_model)
        p[pre + "attn_wo"] = lin(config.d_model, config.d_model)
        p[pre + "mlp_win"] = lin(config.d_model, 2 * config.d_ff)
        p[pre + "mlp_wout"] = lin(config.d_ff, config.d_model)
        p[pre + "norm1"] = np.ones(config.d_model, dtype=np.float32)
        p[pre + "norm2"] = np.ones(config.d_model, dtype=np.float32)
    return p


def forward_logits(params, config, token_ids: np.ndarray):
    """token_ids: (T,) int (une séquence, historique) ou (B, T) int (lot).
    Retourne logits (T, vocab_size) ou (B, T, vocab_size) et un cache
    pour backward_loss. Utilisé tel quel par train.py (avec cible) et,
    sans la partie perte, par engine.py (génération -- voir sa propre
    boucle qui n'a besoin que du dernier pas de temps)."""
    if token_ids.ndim not in (1, 2):
        raise ValueError(
            "token_ids doit être (T,) ou (B, T), reçu forme %r"
            % (token_ids.shape,))
    embed = params["embed"]
    x = embed[token_ids]
    block_caches = []
    rope_theta = config.rope_theta if getattr(config, "use_rope", False) else None
    for i in range(config.n_layer):
        x, c = block_forward(x, params, "layer.%d." % i, config.n_head, config.window,
                             config.rms_eps, rope_theta=rope_theta)
        block_caches.append(c)
    y_final, c_final_norm = rmsnorm_forward(x, params["final_norm"], config.rms_eps)
    logits = y_final @ embed.T
    cache = (token_ids, block_caches, c_final_norm, y_final, embed)
    return logits, cache


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray,
                       loss_mask: np.ndarray = None):
    """Perte moyenne par jeton : normalisée par T pour (T, vocab), par
    B*T pour (B, T, vocab) -- donc exactement la moyenne des pertes par
    séquence (chaque séquence du lot a même longueur T), et de même pour
    le gradient. C'est ce qui rend le lot équivalent à l'accumulation
    manuelle de gradients moyennés de train.py.

    `loss_mask` (optionnel, même forme que `targets`, 1 = jeton
    supervisé, 0 = ignoré ; completion-only, Track B) : sémantique
    EXACTE = moyenne PAR SÉQUENCE des jetons supervisés, puis moyenne
    sur les séquences du lot :

        loss = (1/B) * sum_b [ sum_t mask[b,t]*nll[b,t]
                               / sum_t mask[b,t] ]

    (B = 1 pour une séquence seule (T, vocab).) Chaque enregistrement
    pèse donc autant quelle que soit la longueur de sa complétion, le
    gradient batché égale EXACTEMENT la moyenne des gradients par
    séquence (même invariant que le chemin historique, donc même
    équivalence avec l'accumulation de train.py), et la perte de
    validation est une moyenne par enregistrement. Ce n'est PAS la
    moyenne globale par jeton supervisé (sum(mask*nll)/sum(mask) sur
    tout le lot), qui pondérerait les longues complétions davantage et
    casserait l'équivalence lot/accumulation.

    Une séquence sans aucun jeton supervisé (masque tout à zéro)
    contribue 0 à la perte et au gradient mais compte quand même dans
    le dénominateur B ; le chemin completion-only de train.py ne produit
    jamais de telle séquence (les enregistrements trop longs sont
    écartés, pas tronqués). Les lignes de dlogits masquées sont
    EXACTEMENT zéro : aucun gradient direct ne pousse à prédire un
    jeton de prompt/padding (les jetons de prompt influencent toujours
    la perte via le contexte d'attention, comme à l'inférence).

    loss_mask=None (défaut) : chemin historique inchangé, bit à bit.
    Un masque tout à 1 donne la même perte/gradient que None, à
    l'arrondi flottant près (multiplication par 1/(B*T) au lieu d'une
    division par B*T)."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    vocab = logits.shape[-1]
    flat_probs = probs.reshape(-1, vocab)
    n = flat_probs.shape[0]  # T, ou B*T en batché
    flat_targets = targets.reshape(-1)
    nll = -np.log(np.clip(flat_probs[np.arange(n), flat_targets], 1e-12, None))
    dlogits = probs  # réutilisé en place : probs n'est plus lu après nll
    dlogits.reshape(-1, vocab)[np.arange(n), flat_targets] -= 1.0
    if loss_mask is None:
        loss = nll.mean()
        dlogits /= n
        return loss, dlogits
    if loss_mask.shape != targets.shape:
        raise ValueError(
            "loss_mask doit avoir la forme de targets %r, reçu %r"
            % (targets.shape, loss_mask.shape))
    # Même dtype que les logits : pas de promotion float64 du réseau
    # (cf. scale d'attention batché), float64 conservé en gradient-check.
    mask = np.asarray(loss_mask, dtype=logits.dtype)
    if mask.ndim == 1:
        counts = mask.sum()
        weights = mask / counts if counts > 0 else mask * 0.0
    else:
        counts = mask.sum(axis=1, keepdims=True)          # (B, 1)
        # where= évite 0/0 pour une séquence sans jeton supervisé :
        # ses poids restent exactement zéro (voir docstring).
        weights = np.zeros_like(mask)
        np.divide(mask, counts * mask.shape[0], out=weights,
                  where=counts > 0)
    loss = (weights.reshape(-1) * nll).sum()
    dlogits *= weights[..., None]
    return loss, dlogits


def backward_loss(dlogits, cache, config):
    token_ids, block_caches, c_final_norm, y_final, embed = cache
    grads: Dict[str, np.ndarray] = {}

    dy_final = dlogits @ embed
    # Tête liée : réduction sur T lignes (historique) ou B*T (batché).
    d_embed_from_head = (dlogits.reshape(-1, embed.shape[0]).T
                         @ y_final.reshape(-1, embed.shape[1]))

    dx, grads["final_norm"] = rmsnorm_backward(dy_final, c_final_norm)

    for i in reversed(range(config.n_layer)):
        dx, layer_grads = block_backward(dx, block_caches[i], "layer.%d." % i)
        grads.update(layer_grads)

    d_embed = np.zeros_like(embed)
    _scatter_add(d_embed, token_ids.reshape(-1),
                 dx.reshape(-1, embed.shape[1]))  # gradient de l'embedding d'ENTRÉE (lookup)
    d_embed += d_embed_from_head          # + gradient de la tête de sortie LIÉE
    grads["embed"] = d_embed
    return grads


def forward_loss(params, config, token_ids: np.ndarray, targets: np.ndarray,
                 loss_mask: np.ndarray = None):
    """forward_logits + cross_entropy_loss (voir sa docstring pour la
    sémantique exacte de `loss_mask`, completion-only). Défaut None =
    perte historique sur tous les jetons."""
    logits, cache = forward_logits(params, config, token_ids)
    loss, dlogits = cross_entropy_loss(logits, targets, loss_mask=loss_mask)
    return loss, dlogits, cache


def backward(dlogits, cache, config) -> Dict[str, np.ndarray]:
    return backward_loss(dlogits, cache, config)


if __name__ == "__main__":
    from dataclasses import replace

    import numpy as np  # NumPy pur, PAS le backend actif : gradient-check en
    # float64 (précision) + np.nditer (sans équivalent CuPy) -- une
    # vérification de CORRECTION, indépendante de quel backend sert
    # l'entraînement réel. Rebinding local du nom `np` pour ce bloc
    # __main__ seulement (n'affecte jamais le reste du module importé
    # ailleurs, qui garde le backend choisi par shion/backend.py).

    from .config import NANO

    rng = np.random.default_rng(42)
    tiny = replace(NANO, vocab_size=12, d_model=8, n_layer=2, n_head=2, d_ff=10, window=3,
                   use_rope=True)  # RoPE inclus dans la vérification par différences finies
    params = init_params(tiny, rng)
    params = {k: v.astype(np.float64) for k, v in params.items()}  # float64 : le bruit d'arrondi
    T = 6                                                            # ne doit pas masquer un vrai bug
    token_ids = rng.integers(0, tiny.vocab_size, size=T)
    targets = rng.integers(0, tiny.vocab_size, size=T)

    loss, dlogits, cache = forward_loss(params, tiny, token_ids, targets)
    grads = backward(dlogits, cache, tiny)

    def loss_fn():
        logits, _ = forward_logits(params, tiny, token_ids)
        l, _ = cross_entropy_loss(logits, targets)
        return l

    eps = 1e-5
    worst = 0.0
    for name, arr in params.items():
        g_analytic = grads[name]
        it = np.nditer(arr, flags=["multi_index"])
        checked = 0
        for _ in it:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            l_plus = loss_fn()
            arr[idx] = orig - eps
            l_minus = loss_fn()
            arr[idx] = orig
            g_num = (l_plus - l_minus) / (2 * eps)
            diff = abs(g_num - g_analytic[idx])
            denom = max(1e-6, abs(g_num), abs(g_analytic[idx]))
            worst = max(worst, diff / denom)
            checked += 1
            if checked >= 6:  # quelques coordonnées par tenseur suffisent, pas un balayage complet
                break
    print("perte=%.4f  écart relatif max (gradient numérique vs analytique) = %.2e" % (loss, worst))
    assert worst < 5e-3, "gradient-check ÉCHOUÉ — bug dans une passe backward"
    print("OK — forward/backward vérifiés par différences finies sur tous les tenseurs de paramètres.")
