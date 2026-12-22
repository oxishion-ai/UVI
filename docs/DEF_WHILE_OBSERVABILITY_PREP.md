# DEF + WHILE : préparation d'observabilité privée (22 décembre)

Base figée : f5f52876fd72ddc9c4e1d251e08a610c2d0ef91f, descendant de
21903db et f9a1308. **Préparation uniquement.** Le point d'entrée de
génération réelle est verrouillé par PREPARATION_ONLY avant accès au
lot, au serveur ou aux poids. Aucun fichier d'approbation n'est fourni.
Le lot précédent n'a pas été chargé, exécuté, ni réutilisé. Un futur
protocole de lancement devra être séparément approuvé, remplacer la
sélection de lot historique par un lot inédit et réépingle toutes ses
identités. Cette branche ne peut donc pas servir à un nouveau run.

## Pourquoi

Le diagnostic précédent (8 requêtes) a conclu à six refus du parseur,
deux refus de format, aucun passage à la structure/VM. Il n'avait pas
conservé de sorties brutes : on ne peut pas retrouver les causes lexicales
exactes de ces huit réponses. Cette préparation concerne uniquement
l'instrumentation de futures réponses, pas une réanalyse de ce lot.

## Ce qui sera consigné en privé

Chaque réponse mesurable conserve son bras, famille (identifiant borné),
empreintes existantes et le premier blocage, plus une observation courte :
```json
{"schema":1,"format_code":"FORMAT_OK","parse":{"code":"EXPR_EXPECTED","line":2,"column":5,"detail_code":null}}
```
Ce JSON est un exemple synthétique. Le format est contrôlé sur les octets
UTF-8 originaux : vide, encodage, taille >8192 octets, clôture Markdown,
en-tête @UVI sans LF canonique ou en-tête absent. Le premier refus
est déterministe ; une réponse refusée ne passe jamais au parseur.
Aucune suppression de clôture, correction d'indentation, réécriture,
réparation ni deuxième génération.

Le parseur UVI réel reste l'arbitre. La classification réutilise ses codes
structurés (liste fermée) : en-tête, indentation, blocs, expressions. La
ligne physique comprend l'en-tête (et une éventuelle directive de
syntaxe) ; colonne 1-based du parseur. Pour un UnknownNode historique,
seule la ligne existe ; colonne null. En cas d'exception non structurée ou
code inconnu, catégorie générique et coordonnées null. Pour le diagnostic
générique INDENT_SYNTAX, un détail stable est émis à partir d'une liste de
messages statiques du moteur ou de préfixes fixes pour instruction
inconnue/caractère inattendu, sinon OTHER_SYNTAX. Aucun texte dynamique,
nom de fichier, lexème, extrait, message d'erreur, AST ou trace d'exception
n'est exporté. Les codes bootstrap-only ne sont pas déclarés comme
diagnostics du parseur C0. INDENT_DEPTH est couvert par une fixture
structurée injectée car sa profondeur minimale dépasse 8192 octets.

## Tests et garde-fous

Les fixtures publiques sont synthétiques, distinctes du lot privé.
Elles couvrent les 7 codes format, 25 codes parse (y compris les
non-évalués, succès, et cas de secours), détails génériques, positions
physiques, absence de contenu sensible, équivalence du gate historique,
worker borné, candidat valide et refus réel de lancement.
L'observateur est ajouté aux empreintes protocol/scorer ; le delta ne
modifie pas le moteur, le vérificateur ni les seuils de score.
Seuls les agrégats anonymisés devront être publiés ; les informations
individuelles resteront dans la destination privée déjà validée.
Le futur runner et un lot réellement inédit seront présentés séparément
pour deux décisions, puis prévol et autorisation explicite de génération.
Shion reste désactivé ; aucun entraînement, aucune fusion, aucun appel
au 7B pour cette préparation.
