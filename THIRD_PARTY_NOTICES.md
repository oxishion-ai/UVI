# Notices tierces / Third-party notices

UVI est distribué sous GNU GPLv3 (voir `LICENSE`). Les composants ou motifs
repris de projets tiers sont listés ici, avec leur licence d'origine. Aucun
code sans licence n'est repris.

## pygls — motifs de protocole LSP adaptés

- Projet : pygls, https://github.com/openlawlibrary/pygls
- Copyright : Copyright (c) Open Law Library. All rights reserved.
- Licence : Apache License, Version 2.0 (compatible GPLv3).
  Texte complet : [`licenses/pygls-Apache-2.0.txt`](licenses/pygls-Apache-2.0.txt)
- Ce qui est repris : les **motifs** de protocole de `pygls/protocol/json_rpc.py`
  et du serveur stdio — cadrage JSON-RPC par en-têtes `Content-Length`,
  boucle de lecture sur stdio, dispatch requête/notification, codes
  d'erreur JSON-RPC standard — réécrits en Python standard dans
  `uvi_lsp.py` (fonctions `read_message` / `write_message`, classe
  `UviLanguageServer.handle`, boucle `serve`).
- Ce qui n'est **pas** repris : le framework pygls lui-même (asyncio, attrs,
  lsprotocol, gestionnaire de fonctionnalités) n'est ni vendu ni requis ;
  `uvi_lsp.py` ne dépend que de la bibliothèque standard et du parseur UVI.
- Modifications par rapport à l'original : implémentation synchrone
  mono-thread, diagnostics/complétion/hover spécifiques au langage UVI,
  messages en français. L'en-tête de `uvi_lsp.py` porte l'attribution.
