"""Données synthétiques d'entraînement UVI v7 pour Shion (Track B).

TRAINING-ONLY : voir ``README.md`` dans ce dossier. Le générateur est
``shion_data.synthetic`` ; le jeu généré vit dans ``data/train_v7.jsonl``
avec son manifeste ``data/train_v7_manifest.json``. Strictement disjoint
du jeu d'évaluation v7 (PR #3, eval-only).

Les symboles publics sont importés paresseusement pour que
``python3 -m shion_data.synthetic`` ne charge pas le module deux fois.
"""

__all__ = [
    "DEFAULT_SEED",
    "GENERATOR_VERSION",
    "QUOTAS",
    "REFERENCE_COMMIT",
    "SYSTEM_PROMPT",
    "generate_dataset",
    "load_eval_digests",
    "output_digest",
    "overlap_counts",
    "scaled_quotas",
    "verify_code",
]


def __getattr__(name):
    if name in __all__:
        from . import synthetic
        return getattr(synthetic, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
