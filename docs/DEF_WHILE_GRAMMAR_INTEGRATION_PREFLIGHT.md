# DEF + WHILE — intégration HTTP → contrôle natif, uniquement factice

Le candidat de préparation reste **verrouillé**. La CLI n'accepte ni
`--run`, ni fichier GO, ni chemin de modèle/serveur réel, ni adresse
distante ou activation. Aucun appel au modèle. Le runner historique,
le scoreur borné, la grammaire et le transport de sauvegardes ne sont
pas modifiés.

## Deux prévols disjoints

1. Relecture du nouveau lot privé avec SHA-256 exact donné par le
   propriétaire. Le lot est validé par le schéma historique et le
   nouveau namespace grammaire. La pure construction des deux prompts
   appariés vérifie l'identité des messages et paramètres en mémoire ;
   seul le champ `grammar` diffère. Aucune requête, sortie privée ou
   oracle transmis à l'autre prévol. Aucun lot antérieur chargé.
2. Prévol intégral avec quatre **témoins publics synthétiques** fixes,
   deux bras par témoin (AB/BA/AB/BA), huit réponses manuscrites.
   Après ACK du prévol, un serveur HTTP factice est créé exclusivement
   sur une adresse loopback et un port alloué par l'OS. Le helper HTTP
   historique envoie le JSON exact. Le récepteur vérifie sa conformité
   au corps apparié, et pour le bras GBNF transmet les octets du champ
   reçu (vérifiés SHA-256) au véritable témoin natif b13595, compilé
   depuis le source public épinglé et lié aux deux libs officielles.
   Le témoin réalise 224 contrôles natifs de pièces synthétiques
   par appel ; le bras de base n'invoque pas ce témoin. Il n'y a pas
   de modèle, pas de vrai vocabulaire ni d'appel `apply_impl`.
   Les sorties HTTP sont des scripts manuscrits, pas des générations.
   Le scoreur borné historique note la réponse brute, sans réparation.

Le superviseur Bibliothèque inchangé confirme chaque instantané hors
hôte avant/après requête, par comparaison exacte des octets et SHA-256.
Le report a `fake_backend:true` et `generation_authorized:false` y
compris dans l'enveloppe historique `while_lock_diagnostic_real` que
le superviseur reconnaît. Le plafond de 8 requêtes factices, zéro
retry, ACK 90 s, génération 180 s (ici seulement réponse factice),
attente 300 s, limite 45 min sont conservés. Une erreur de réception,
de masque, de scoreur ou de sauvegarde arrête sans nouvel envoi.
Dénominateurs appariés et `length` du module précédent inchangés.

## Exécution à blanc

Depuis le checkout, à l'aide des actifs natifs publics épinglés
décrits dans DEF_WHILE_TOKEN_MASK_PREPARATION.md :

```sh
python -m shion_data.def_while_grammar_integration_preflight \
 --check-lot /private/lot.json --lot-sha256 <empreinte-exacte-privée>
python -m pytest -q tests/test_def_while_grammar_integration_preflight.py
python -m shion_data.def_while_grammar_integration_preflight --dry-run \
 --source /path/to/llama.cpp --lib /path/to/llama-b13595 \
 --mailbox /private/mailbox --run-id grammar-synthetic-example
```

Le dernier lancement attend le superviseur de sauvegardes privé
indépendant (attente 300 > 180, ACK 90, expectedFakeBackend=true).
Ne pas substituer de faux ACK au prévol réel du stockage. Les tests
unitaires simulent seulement des ACK pour vérifier les arrêts ;
ils n'envoient rien à la Bibliothèque.

Ce prévol démontre uniquement la propagation du champ HTTP reçu
vers le noyau natif du masque sur des morceaux synthétiques dans
notre récepteur factice, non le chemin de production de llama-server,
le vocabulaire du 7B, le sampler réel ni la qualité du modèle. La
création d'un candidat de lancement réel séparé, ses nouvelles
empreintes, l'identité du modèle, la signature explicite du nouveau
lot et l'autorisation unique du propriétaire restent indispensables.
Aucune activation, fusion ou entraînement.
