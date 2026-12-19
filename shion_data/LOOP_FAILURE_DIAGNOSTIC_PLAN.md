# Plan diagnostic échecs DEF+WHILE / DEF+condition-boucle

Feu vert Axel (2026-12-19) après le comparatif CPU unique
Qwen2.5-Coder-7B / Micro v5 (24+24) : Micro conformité
complète 0/24 ; Qwen 9/24, dont 0/6 parse sur DEF+WHILE et
0/6 sur DEF+condition-boucle.

Décisions d'Axel : 7B uniquement référence externe ; les
24 cas ne sont pas recyclés ; analyse des échecs avant tout
nouvel entraînement ; Shion désactivé, banc figé fermé.

## Alignement sur le préenregistrement Ylan (7875155140)

Notre premier plan (16 cas, deux backends) est remplacé,
avant toute inférence, par le protocole préenregistré par
Ylan :

- lot dev inédit **3 cas DEF+WHILE + 3 cas
  DEF+condition-boucle** (gabarits distincts des 24 ;
  lot distinct de celui de Ylan, dont l'empreinte de plan
  local `ef2c6e1b…` est notée — cas non partagés) ;
- **deux conditions appariées par cas** : rappel ciblé de
  syntaxe vs aucun rappel, **ordre alterné** par cas, figé
  au manifeste (12 générations au total) ;
- même 7B externe, même décodage, plafond **192 tokens**,
  aucune reprise ni réparation ;
- critères : **parseur et conformité complète** d'abord,
  puis raison d'arrêt, jetons, erreurs du parseur et
  extraction seule en diagnostic séparé ;
- aucun contenu brut, corrigé ni poids publié ; les 24 cas
  précédents ne sont pas rejoués.

Micro est hors de ce protocole aligné (diagnostic 7B
d'abord) ; aucun run Micro n'est décidé ici. Références
vérifiées interpréteur + VM, appel hors exemples inclus,
nom/signature exacts imposés. Manifeste hashes seuls
commité, ancre figée avant génération. Séparation en
signatures normalisées prompt et code contre les 24, le
panel v10, le lot contrat 48 et le générateur v11.

Aucune inférence ni entraînement avant la revue de Ylan de
ce plan aligné et la preuve du lanceur à blanc.
