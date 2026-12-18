"""shion/engine.py — Inférence : charge un checkpoint quantifié et génère du
texte, avec une empreinte mémoire BORNÉE quel que soit le nombre de tokens
déjà générés.

Différence assumée avec model.py (entraînement) : model.py calcule
l'attention par fenêtre glissante via une matrice (T,T) MASQUÉE -- simple à
dériver et à vérifier par gradient-check, mais O(window) de calcul RÉEL
gâché en zéros au-delà de la fenêtre, et O(T) de mémoire pour la matrice de
masque. ICI, en génération, la fenêtre est un vrai ANNEAU : on ne garde en
mémoire QUE les `window` dernières clés/valeurs par tête et par couche, pas
l'historique complet. C'est ce qui tient la promesse "empreinte mémoire
fixe même avec un long contexte" de docs/SHION_ARCHITECTURE.md §2.3 -- une
conversation de 10 000 tokens ne coûte pas plus cher qu'une de 100.

Couplé à memory.LazyLayerCache (voir ce module) pour la seconde moitié de
la promesse : les poids eux-mêmes ne sont dé-quantifiés en RAM que pour les
`max_resident_layers` couches actuellement utiles, pas tout le modèle.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .backend import xp as np

from . import tokenizer
from .memory import GlobalWeights, LazyLayerCache, load_bpe_merges
from .model import apply_rope, rmsnorm_forward, rope_cos_sin, sigmoid  # réutilisés tels quels (inférence = sous-ensemble de forward)


class _RollingKV:
    """Tampon circulaire des `window` dernières clés/valeurs, PAR COUCHE.

    C'est la structure qui rend l'attention réellement O(window) en mémoire
    pendant la génération (contrairement à model.py, qui matérialise (T,T)
    pour pouvoir en dériver le gradient). Pas de gradient ici : c'est de
    l'inférence pure."""

    def __init__(self, window: int, d_model: int):
        self.window = window
        self.K = np.zeros((window, d_model), dtype=np.float32)
        self.V = np.zeros((window, d_model), dtype=np.float32)
        self.filled = 0   # nombre d'entrées valides (<= window)
        self._pos = 0       # prochain index d'écriture (anneau)

    def push(self, k_vec: np.ndarray, v_vec: np.ndarray):
        self.K[self._pos] = k_vec
        self.V[self._pos] = v_vec
        self._pos = (self._pos + 1) % self.window
        self.filled = min(self.filled + 1, self.window)

    def ordered(self):
        """Renvoie (K, V) dans l'ordre chronologique (plus ancien -> plus
        récent), tronqués à `filled` entrées."""
        if self.filled < self.window:
            return self.K[:self.filled], self.V[:self.filled]
        # Anneau plein : la position d'écriture actuelle est aussi le plus
        # ancien élément (celui qui va être écrasé au prochain push).
        idx = np.concatenate([np.arange(self._pos, self.window), np.arange(0, self._pos)])
        return self.K[idx], self.V[idx]


class ShionEngine:
    """Moteur d'inférence Shion, EN PROCESSUS (pas de serveur HTTP). Utilisé
    directement par shion/server.py, et par ShionServingClient en repli
    local (voir serving.py) quand aucun serveur dédié n'est joignable."""

    def __init__(self, weights_dir: str, config, max_resident_layers: int = 2):
        self.config = config
        self.weights_dir = weights_dir
        self.globals = GlobalWeights(weights_dir)
        self.cache = LazyLayerCache(weights_dir, config, max_resident_layers)
        # Tokenizer choisi par la config du checkpoint : "byte"
        # historique par défaut ; "bpe" charge les fusions EMBARQUÉES
        # dans le checkpoint (bpe_merges.json) et vérifie leur
        # empreinte/vocabulaire (load_bpe_merges refuse tout désaccord).
        self._bpe = None
        if getattr(config, "tokenizer", "byte") == "bpe":
            self._bpe = load_bpe_merges(weights_dir, config)
        elif getattr(config, "tokenizer", "byte") != "byte":
            raise ValueError(
                "Tokenizer inconnu dans la config : %r"
                % getattr(config, "tokenizer", None))

    def _encode(self, text: str) -> List[int]:
        if self._bpe is not None:
            return self._bpe.encode(text, add_bos=True)
        return tokenizer.encode(text, add_bos=True)

    def _decode(self, ids: List[int]) -> str:
        if self._bpe is not None:
            return self._bpe.decode(ids)
        return tokenizer.decode(ids)

    @classmethod
    def from_preset(cls, weights_dir: str, preset_name: str = "shion-nano", **kw) -> "ShionEngine":
        from .config import get_config
        return cls(weights_dir, get_config(preset_name), **kw)

    def _forward_step(self, x: np.ndarray, kv_state: List[_RollingKV], position: int = 0) -> np.ndarray:
        """Une seule position (T=1) à travers toutes les couches, en
        s'appuyant sur le contexte déjà accumulé dans `kv_state` (une
        _RollingKV par couche) plutôt que de refaire la passe complète sur
        toute la séquence à chaque nouveau token -- c'est le pendant
        "génération" du calcul par blocs de model.py (qui, lui, traite un
        bloc complet d'un coup parce qu'il n'a pas besoin d'être
        incrémental pour l'entraînement)."""
        cfg = self.config
        n_head, Dh = cfg.n_head, cfg.head_dim
        scale = 1.0 / np.sqrt(Dh)

        for i in range(cfg.n_layer):
            w = self.cache.get_layer(i)
            n1, _ = rmsnorm_forward(x, w["norm1"], cfg.rms_eps)
            q = n1 @ w["attn_wq"]
            k = n1 @ w["attn_wk"]
            v = n1 @ w["attn_wv"]
            if getattr(cfg, "use_rope", False):
                # Même rotation que model.py, à la position absolue du
                # token courant ; la clé tournée est ce qui entre dans
                # l'anneau KV (les positions passées gardent leur angle).
                cos, sin = rope_cos_sin([position], Dh, cfg.rope_theta, q.dtype)
                for h in range(n_head):
                    sl = slice(h * Dh, (h + 1) * Dh)
                    q[:, sl] = apply_rope(q[:, sl], cos, sin)
                    k[:, sl] = apply_rope(k[:, sl], cos, sin)
            kv_state[i].push(k[0], v[0])
            K_hist, V_hist = kv_state[i].ordered()  # (Wc, d_model), Wc <= window

            out = np.zeros((1, cfg.d_model), dtype=np.float32)
            for h in range(n_head):
                sl = slice(h * Dh, (h + 1) * Dh)
                qh = q[:, sl]                      # (1, Dh)
                kh, vh = K_hist[:, sl], V_hist[:, sl]  # (Wc, Dh)
                scores = (qh @ kh.T) * scale         # (1, Wc) -- pas de masque : kv_state ne
                scores -= scores.max()                # contient QUE le passé, la fenêtre EST le masque
                p = np.exp(scores)
                p /= p.sum()
                out[:, sl] = p @ vh
            attn_out = out @ w["attn_wo"]
            h1 = x + attn_out

            n2, _ = rmsnorm_forward(h1, w["norm2"], cfg.rms_eps)
            d_ff = w["mlp_win"].shape[1] // 2
            u = n2 @ w["mlp_win"]
            gate, up = u[:, :d_ff], u[:, d_ff:]
            act = (gate * sigmoid(gate)) * up
            x = h1 + act @ w["mlp_wout"]

        y_final, _ = rmsnorm_forward(x, self.globals.final_norm, cfg.rms_eps)
        logits = y_final @ self.globals.embed.T
        return logits[0]  # (vocab_size,)

    def chat(self, history: List[tuple], prompt: str, max_new_tokens: int = 200,
              temperature: float = 0.8, top_p: float = 0.9,
              rng: Optional[np.random.Generator] = None,
              repetition_penalty: float = 1.0,
              frequency_penalty: float = 0.0,
              no_repeat_ngram_size: int = 0) -> str:
        """Formate `history` (liste de (question, réponse)) + `prompt` selon
        le gabarit "Q: ...\\nR: ...\\n\\n" -- EXACTEMENT celui produit par
        distill.pairs_to_training_text pour l'entraînement (voir train.py).
        Un modèle causal générique comme Shion-Nano n'a pas de gabarit de
        conversation appris séparément : le format d'inférence DOIT
        reproduire le format d'entraînement, sans quoi le modèle continue
        n'importe comment (il n'a jamais vu cette structure).

        Point d'entrée COMMUN à shion/server.py et au repli local de
        serving.py -- centralisé ici pour que les deux ne puissent PAS
        diverger sur le gabarit utilisé.

        Décodage (voir `generate` pour le détail) : `temperature <= 0`
        = greedy déterministe (argmax, `rng` et `top_p` ignorés) ;
        `repetition_penalty=1.0`, `frequency_penalty=0.0` et
        `no_repeat_ngram_size=0` (défauts) reproduisent EXACTEMENT le
        comportement historique température/top-p seul."""
        transcript = "".join(
            "Q: %s\nR: %s\n\n" % (q.strip(), r.strip()) for q, r in history
        )
        transcript += "Q: %s\nR:" % prompt.strip()
        brut = self.generate(transcript, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_p=top_p, rng=rng,
                              repetition_penalty=repetition_penalty,
                              frequency_penalty=frequency_penalty,
                              no_repeat_ngram_size=no_repeat_ngram_size)
        # Le modèle n'a aucune notion explicite de "fin de réponse" hors
        # <eos> (rare, tant qu'il est peu entraîné) -- on coupe donc aussi
        # dès qu'il commence à hallucider un nouveau tour "Q:", pour ne
        # jamais renvoyer un faux dialogue complet en guise de réponse.
        return brut.split("\nQ:")[0].strip()

    def generate(self, prompt: str, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_p: float = 0.9,
                 rng: Optional[np.random.Generator] = None,
                 repetition_penalty: float = 1.0,
                 frequency_penalty: float = 0.0,
                 no_repeat_ngram_size: int = 0) -> str:
        """Génère au plus `max_new_tokens` tokens après `prompt`.

        Paramètres de décodage (tous rétro-compatibles) :

        - `temperature <= 0` : greedy STRICT -- argmax déterministe des
          logits (après pénalités), `rng` n'est jamais consommé et
          `top_p` est ignoré. Avant, une température minuscule passait
          encore par `rng.choice` : quasi-greedy mais pas reproductible
          sans graine fixée.
        - `repetition_penalty` (> 0, défaut 1.0 = désactivé) : pénalité
          type CTRL appliquée aux tokens DÉJÀ GÉNÉRÉS (pas au prompt --
          les identifiants/littéraux de la consigne doivent rester
          copiables) : logit positif divisé par la pénalité, logit
          négatif multiplié. > 1 décourage la répétition, < 1
          l'encourage.
        - `frequency_penalty` (défaut 0.0 = désactivé) : soustrait
          `frequency_penalty * nombre d'occurrences déjà générées` au
          logit de chaque token. Positif = anti-répétition graduée.
        - `no_repeat_ngram_size` (défaut 0 = désactivé) : interdit tout
          token qui compléterait un n-gramme déjà présent dans la
          sortie générée (1 = aucun token répété). À manier avec
          prudence sur du code : les lignes répétées légitimes
          (`    ! x`, fermetures de blocs) partagent des n-grammes.

        Avec les valeurs par défaut, l'échantillonnage est bit à bit
        celui d'origine (température/top-p seuls). Le choix de ces
        réglages se fait sur validation synthétique held-out, jamais
        sur le jeu d'évaluation (voir `shion_data.decoding`)."""
        _validate_decoding(temperature, repetition_penalty,
                           frequency_penalty, no_repeat_ngram_size)
        if rng is None:
            rng = np.random.default_rng()
        cfg = self.config
        ids = self._encode(prompt)
        ids = ids[-cfg.max_seq_len:]

        kv_state = [_RollingKV(cfg.window, cfg.d_model) for _ in range(cfg.n_layer)]
        # "Amorçage" : rejoue tout le prompt token par token pour remplir
        # kv_state, comme le ferait la génération elle-même -- pas de
        # chemin de code séparé "prompt" vs "génération" à maintenir.
        logits = None
        for position, tok in enumerate(ids):
            x = self.globals.embed[[tok]]
            logits = self._forward_step(x, kv_state, position=position)

        out_ids: List[int] = []
        for _ in range(max_new_tokens):
            next_id = _sample(logits, temperature, top_p, rng,
                              history_ids=out_ids,
                              repetition_penalty=repetition_penalty,
                              frequency_penalty=frequency_penalty,
                              no_repeat_ngram_size=no_repeat_ngram_size)
            if next_id == tokenizer.EOS:
                break
            out_ids.append(next_id)
            x = self.globals.embed[[next_id]]
            logits = self._forward_step(x, kv_state, position=len(ids) + len(out_ids) - 1)
        return self._decode(out_ids)


def _validate_decoding(temperature: float, repetition_penalty: float,
                       frequency_penalty: float,
                       no_repeat_ngram_size: int) -> None:
    if not math.isfinite(temperature):
        raise ValueError("temperature doit être finie (<= 0 = greedy) : %r"
                         % (temperature,))
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty doit être > 0 (1.0 = désactivé) : %r"
                         % (repetition_penalty,))
    if not math.isfinite(frequency_penalty):
        raise ValueError("frequency_penalty doit être finie (0.0 = désactivé) : %r"
                         % (frequency_penalty,))
    if (not isinstance(no_repeat_ngram_size, int)
            or isinstance(no_repeat_ngram_size, bool)
            or no_repeat_ngram_size < 0):
        raise ValueError("no_repeat_ngram_size doit être un entier >= 0 "
                         "(0 = désactivé) : %r" % (no_repeat_ngram_size,))


def apply_decoding_penalties(logits: np.ndarray,
                             history_ids: Sequence[int] = (),
                             repetition_penalty: float = 1.0,
                             frequency_penalty: float = 0.0,
                             no_repeat_ngram_size: int = 0) -> np.ndarray:
    """Renvoie une COPIE des logits pénalisés selon les tokens déjà
    générés (`history_ids`, prompt exclu) ; l'entrée n'est jamais mutée.

    Avec les défauts (1.0 / 0.0 / 0) ou un historique vide, renvoie une
    copie à l'identique : c'est ce qui garantit le comportement
    historique exact quand aucune pénalité n'est demandée.

    - répétition (CTRL) : par token distinct déjà généré, logit > 0
      divisé par `repetition_penalty`, logit <= 0 multiplié ;
    - fréquence : logit -= `frequency_penalty` * occurrences ;
    - no-repeat-ngram : logit = -inf pour tout token complétant un
      n-gramme déjà présent. Si l'interdiction bannissait TOUT le
      vocabulaire (petit vocabulaire, n=1, historique couvrant tout),
      elle est ignorée plutôt que de produire un argmax arbitraire
      sur des -inf."""
    _validate_decoding(1.0, repetition_penalty, frequency_penalty,
                       no_repeat_ngram_size)
    adjusted = np.array(logits, dtype=np.float64, copy=True)
    history = [int(t) for t in history_ids]
    if not history:
        return adjusted
    vocab = adjusted.shape[0]

    if repetition_penalty != 1.0 or frequency_penalty != 0.0:
        counts = {}
        for tok in history:
            if 0 <= tok < vocab:
                counts[tok] = counts.get(tok, 0) + 1
        for tok, count in counts.items():
            if repetition_penalty != 1.0:
                if adjusted[tok] > 0:
                    adjusted[tok] /= repetition_penalty
                else:
                    adjusted[tok] *= repetition_penalty
            if frequency_penalty != 0.0:
                adjusted[tok] -= frequency_penalty * count

    n = no_repeat_ngram_size
    if n >= 1 and len(history) >= n:
        prefix = tuple(history[-(n - 1):]) if n > 1 else ()
        banned = set()
        for i in range(len(history) - n + 1):
            ngram = tuple(history[i:i + n])
            if ngram[:-1] == prefix and 0 <= ngram[-1] < vocab:
                banned.add(ngram[-1])
        if banned and len(banned) < vocab:
            for tok in banned:
                adjusted[tok] = -np.inf
    return adjusted


def _sample(logits: np.ndarray, temperature: float, top_p: float,
            rng: np.random.Generator,
            history_ids: Sequence[int] = (),
            repetition_penalty: float = 1.0,
            frequency_penalty: float = 0.0,
            no_repeat_ngram_size: int = 0) -> int:
    """Échantillonne un token. `temperature <= 0` = greedy déterministe
    (argmax après pénalités, `rng` intact, `top_p` ignoré) ; sinon
    température + nucleus (top-p) comme historiquement, pénalités
    appliquées AVANT la division par la température."""
    _validate_decoding(temperature, repetition_penalty, frequency_penalty,
                       no_repeat_ngram_size)
    if (repetition_penalty != 1.0 or frequency_penalty != 0.0
            or no_repeat_ngram_size >= 1):
        logits = apply_decoding_penalties(
            logits, history_ids, repetition_penalty, frequency_penalty,
            no_repeat_ngram_size)
    if temperature <= 0:
        return int(np.argmax(logits))
    logits = logits / max(temperature, 1e-4)
    order = np.argsort(-logits)
    sorted_logits = logits[order]
    probs = np.exp(sorted_logits - sorted_logits.max())
    probs /= probs.sum()
    cumulative = np.cumsum(probs)
    # int(...) : sur backend GPU, cutoff est un scalaire device (tableau
    # 0-d) -- max(1, cutoff) et le slicing qui suit veulent un entier Python
    # nu, pas une comparaison élément-par-élément ambiguë.
    cutoff = int(np.searchsorted(cumulative, top_p)) + 1
    keep = order[:max(1, cutoff)]
    p_keep = probs[:max(1, cutoff)]
    p_keep = p_keep / p_keep.sum()
    return int(rng.choice(keep, p=p_keep))
