# Contrat d’hôte UVI V1

Le moteur ne dépend ni de Tkinter ni de Kivy. Le mot « hôte » désigne
l’intégration de l’exécution, pas l’éditeur ni un bac à sable système.
Le contrat minimal est structurel : pas de classe de base obligatoire.

| Surface | Contrat |
| --- | --- |
| Console | `log(text, level="info")`. `info` est la sortie du script ; `sys`, `ok` et `err` sont des messages annexes. |
| Saisie | `request_input(var_name) -> str`. L’hôte fournit le texte brut ; UVI convertit les entrées typées. Sur desktop et mobile, l’attente se fait hors du thread d’interface. |
| VFS | Objet injecté séparément : `list_files`, `read_file` (texte ou `None` si absent), `write_file`, `delete_file` (booléen) et `exists`. `InMemoryVFS` ne persiste rien. |
| Interruption | L’interpréteur lit `stop_requested`. La VM accepte `stop_signal` (objet portant le drapeau `stop_requested`) et renvoie `HOST_CANCELLED` sans exécuter l’instruction suivante. L’hôte qui débloque la saisie pose d’abord son drapeau d’arrêt. |
| Ports texte | Le moteur accepte une carte facultative de capacités de lecture et d’écriture, documentées dans les [ports texte V1](PORTS_TEXTE.md). Aucun port n’est accordé par défaut. |
| Autorisation `@admin` | L’hôte décide avant d’exécuter et ne transmet `admin_memory_authorized=True` que pour l’exécution approuvée. Le contrat de console/saisie ne peut pas octroyer ce droit. |

`canvas_draw` et la paire `key_is_down`/`key_was_pressed` sont facultatifs.
Le moteur signale une capacité indisponible au lieu d’inventer un canevas ou
un clavier. `pump_events`, `update_vfs_list`, `_set_status` et
`_empiler_toast` sont des notifications d’interface facultatives ;
`_poster_ui` permet à l’hôte graphique de planifier un rappel sur son thread.
Ces crochets historiques restent compatibles. L’agent et l’éditeur, qui
manipulent les widgets et l’état de l’application, ne font pas partie du
contrat d’exécution.

## Intégration sans interface

```python
from uvi_engine import (
    HeadlessHost, InMemoryVFS, UVILexer, UVIParser, UVIBytecodeCompilerV2,
    compile_and_run,
)
from uvi_host import vm_host_callbacks

host = HeadlessHost(input_fn=lambda name: "Ada")
result = compile_and_run(
    ["@UVI", "?nom", "! nom"],
    UVIParser(UVILexer()), UVIBytecodeCompilerV2(),
    vfs=InMemoryVFS(), **vm_host_callbacks(host),
)
assert result.output == host.sortie == ["Ada"]
```

L’adaptateur commun fournit des callbacks à la VM ; les callbacks
individuels existants restent utilisables. Le mobile reçoit les lignes au
fil de l’eau. Le bureau garde sa sortie groupée à la fin
(`stream_output=False`). Ne pas réafficher `result.output` lorsque les
lignes ont déjà été envoyées à l’hôte.

L’arrêt est coopératif : il n’annule pas une instruction bloquante ni un
appel externe en cours. Les hôtes de référence réveillent leur saisie en
attente. Dans la VM, les modules partagent le signal d’arrêt et la
libération des buffers `@admin` reste garantie en sortie. `@STOP` dans le
script conserve sa sémantique : ce n’est pas un arrêt demandé par l’hôte.

## Limites du lot

Hors des exécutions qui accordent des ports texte, les commandes historiques
`IMPORT`/`MODULE` de C0 et leur résolution sur disque restent inchangées ; injecter un VFS mémoire dans C0 ne rend
donc pas l’ensemble du moteur isolé du système. La voie VFS stricte du
bootstrap reste distincte. Les [modules standard](BIBLIOTHEQUE_STANDARD.md)
fournis peuvent se charger en mémoire sans registre et ne proposent pas
d’accès au système. Les ports texte injectés sont indépendants du VFS et
ne modifient pas le périmètre historique du moteur.
