# Entrées/sorties portables : ports texte V1

Un port texte est un nom logique relié à un callback que l’hôte choisit.
Il ne s’agit ni d’un chemin de fichier ni d’une adresse réseau.

```uvi
@UVI
IO.READ "message" -> texte
IO.WRITE "resultat" -> texte
```

`IO.READ port -> variable` reçoit le texte tel quel, y compris les
espaces ou les sauts de ligne. `IO.WRITE port -> texte` transmet une
chaîne sans ajouter de saut de ligne et sans conversion implicite.
Le port peut être une expression évaluée en nom logique : 1 à 64
caractères ASCII, une lettre initiale, puis lettres, chiffres, `_` ou
`-`. La comparaison des noms est sensible à la casse. Les deux
instructions fonctionnent dans C0, en syntaxe historique ou indentée.

## Intégration par l’hôte

L’hôte choisit quels ports sont lisibles et lesquels sont inscriptibles ;
les deux droits sont indépendants. Les interpréteurs et les VM ne
découvrent pas de droits dans le VFS ni dans des méthodes de l’IDE.

```python
from uvi_engine import (
    HeadlessHost, InMemoryVFS, UVILexer, UVIParser, UVIBytecodeCompilerV2,
    UVIEngine, compile_and_run,
)
from uvi_host import UVITextPort

sortie = []
ports = {
    "message": UVITextPort(read=lambda: "Bonjour, 🐘"),
    "resultat": UVITextPort(write=sortie.append),
}
source = ['@UVI', 'IO.READ "message" -> texte', 'IO.WRITE "resultat" -> texte']

result = compile_and_run(source, UVIParser(UVILexer()),
                         UVIBytecodeCompilerV2(), text_ports=ports)
assert result.trapped is None and sortie == ["Bonjour, 🐘"]

UVIEngine(HeadlessHost(), InMemoryVFS(), text_ports=ports).run_sequence(source)
assert sortie == ["Bonjour, 🐘", "Bonjour, 🐘"]
```

Le callback de lecture est appelé sans argument et renvoie une chaîne
(`""` est une donnée valide) ou `None` si aucune donnée n’est
disponible. Le callback d’écriture reçoit uniquement le texte ; aucun
nom de port ni chemin fourni par le script ne lui est transmis.
Les droits sont copiés à la création de l’instance ; pour accorder
d’autres droits ou les retirer, l’hôte crée une nouvelle instance.
Les callbacks sont synchrones : l’hôte gère leur temps d’attente,
leurs quotas et leurs effets. Une interruption ou une erreur ne peut
pas annuler une écriture que le callback a déjà effectuée.

## Périmètre et erreurs

Aucun port n’est configuré par défaut, y compris dans les IDE. Les
capacités ne sont ni héritées par les modules isolés (`MODULE`), ni
accordées par `@admin`. L’interpréteur refuse `IMPORT` historique dans
une portée dotée de ports, car `IMPORT` y introduit des fonctions et
routines dans la même portée. Les commandes historiques du VFS n’ont
pas été modifiées et les ports texte ne transforment pas C0 en bac à
sable général. Le bootstrap B6 ne compile pas ces nouvelles instructions.

| Code | Signification |
| --- | --- |
| `IO_INVALID_PORT` | Le nom évalué ne respecte pas le format des ports. |
| `IO_PERMISSION` | Aucun droit n’a été injecté pour ce port et cette opération. |
| `IO_NO_DATA` | Le fournisseur de lecture a renvoyé `None`. |
| `IO_INVALID_TEXT` | La valeur à écrire, ou celle fournie en lecture, n’est pas une chaîne. |
| `IO_LIMIT` | La chaîne à la frontière du port dépasse la limite de caractères de l’exécution. Une réponse de l’hôte trop longue est refusée, jamais tronquée. Les expressions UVI gardent leurs propres règles de taille avant l’appel. |
| `IO_HOST_ERROR` | Le callback a échoué. Les détails de l’exception de l’hôte ne sont pas transmis au programme. |
| `IO_IMPORT_UNSUPPORTED` | L’interpréteur refuse une inclusion historique dans une portée disposant de ports. |
