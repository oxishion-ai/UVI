# UVI.7 : bilan de clôture de la branche

Les cinq axes sont livrés sur `uvi/v7-dev`. Cette note prépare la
recette sur PC et téléphone Android. Elle n’annonce ni fusion dans
`main`, ni publication d’un APK.

## Ce qui a été livré

1. **Qualité et parité.** L’interpréteur et la VM partagent les limites
   de chaînes, tableaux et appels, ainsi que le diagnostic de division
   par zéro. Le [contrôle qualité](QUALITE_UVI.md) vérifie les écarts.
2. **Auto-compilation.** Le [bootstrap B6](../bootstrap/README.md)
   compile le sous-ensemble UVI pris en charge, jusqu’aux modules VFS et
   à la compilation de blocs `@admin`. Il vérifie que C2 et C3 produisent
   le même bytecode canonique. Les ports texte de C0 ne font pas partie de B6.
3. **Syntaxe et migration.** `@SYNTAX INDENT` active les blocs indentés ;
   le dialecte historique reste le défaut. Les diagnostics localisent
   les erreurs. Le [migrateur](MIGRATION_INDENT.md) vérifie l’arbre de
   syntaxe et écrit une copie sans jamais écraser l’original.
4. **Portabilité.** Le [contrat hôte](CONTRAT_HOTE.md) découple le moteur
   des interfaces et permet l’arrêt coopératif en VM. La
   [bibliothèque standard](BIBLIOTHEQUE_STANDARD.md) comprend `std:math`,
   `std:text` et `std:array`. Les [ports texte](PORTS_TEXTE.md)
   n’accordent aucun accès implicite.
5. **Mémoire et vitesse.** Les [frames compactes](PERF_VM_FRAMES.md)
   réduisent d’environ 4 % le pic d’allocations Python sur le scénario
   récursif mesuré, sans modifier la portée ni le bytecode.
   [`@admin`](ADMIN_MEMORY_V1.md) reste réservé à la VM : tampons bornés,
   libération en sortie de bloc et autorisation par exécution.

## Vérifier depuis la racine du dépôt

Avec Python 3.12 et Tkinter installé :

```sh
python -m pip install -r requirements-dev.txt
python -m bootstrap.uvi_bootstrap verify
python scripts/check_uvi.py --benchmark 15
python -m scripts.migrate_uvi UVI_Storage/test-script.uvi --check
python -m scripts.migrate_uvi UVI_Storage/test-script.uvi -o test-script-indente.uvi
```

Le contrôle qualité lance toute la suite de tests, le bootstrap et le
banc VM. La dernière commande exige un nom de sortie libre. Sur PC,
lancer l’IDE avec `python uvi_core.py` et comparer les sorties des deux
moteurs avant de tester le même script sur téléphone.

## Checklist Android

Le workflow [APK Android](../.github/workflows/android.yml) peut être
lancé manuellement depuis **Actions → APK Android → Run workflow** en
sélectionnant `uvi/v7-dev`, sans tag. Télécharger l’artefact
`uvi-android-apk` seulement après un run réussi et vérifier qu’il
correspond au commit à tester.

- [ ] Installer l’APK de test sur l’appareil, lancer UVI et noter le
  modèle du téléphone, la version Android et le commit du build.
- [ ] Ouvrir le script historique et sa copie indentée. Les exécuter
  avec **EXÉCUTER** puis **VM**, avec les mêmes saisies, et comparer
  leurs sorties au PC. Enregistrer et rouvrir la copie pour vérifier
  que les espaces d’indentation sont conservés.
- [ ] Dans une copie jetable, retirer le corps d’un bloc indenté et
  vérifier que le diagnostic affiche la ligne et la colonne attendues.
- [ ] Pendant une saisie, appuyer sur **ARRÊTER** : la saisie se ferme
  et l’éditeur permet une nouvelle exécution.
- [ ] Lancer [l’exemple `@admin`](examples/admin-memory.uvi) en VM :
  refuser d’abord (aucune exécution), relancer et accepter (sorties
  `Avant : 0` et `Après : 42`), puis vérifier qu’une nouvelle exécution redemande le droit.

Le parcours de migration a été vérifié dans Kivy hors écran. La
compilation de l’APK, son installation et la recette sur téléphone
restent à valider.
