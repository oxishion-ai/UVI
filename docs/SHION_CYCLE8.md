# Shion : Cycle 8, contrefactuels et copie de faits vérifiés

Shion reste expérimental et désactivé par défaut. Les poids sont issus
uniquement des entraînements souverains précédents. Le Cycle 7 a régressé
sur la syntaxe hors corpus et n’a amélioré ni la fidélité ni le dialogue :
le Cycle 8 repart donc des meilleurs poids structurels du Cycle 6, mais
conserve le dépôt, les tests et les acquis d’ingénierie du Cycle 7. Les
deux checkpoints anciens sont réévalués sur le même lot frais : revenir
au niveau antérieur ne constitue pas un gain nouveau. Aucun LLM externe,
ni distillation, ni repli externe.

## Ce qui change

- **Code.** Le modèle reçoit des références réversibles pour certains
  nombres et textes explicitement cités dans la demande. Il doit toujours
  choisir les instructions, les variables, l’ordre et la structure. Les
  références sont résolues avant validation par le véritable parseur. Un
  jeton non lié n’est pas deviné. Un plan terminé ne peut être retenu que
  s’il s’exécute dans la VM isolée, sans modifier l’hôte.
- **Dialogue.** Le réseau reçoit des faits mesurés (diagnostic, déclaration,
  trace) uniquement à partir d’un bloc UVI explicitement fourni dans le
  tour courant, quand ce bloc est sans ambiguïté et vérifiable. Les jetons
  de copie sont réversibles. Aucun ancien extrait n’est implicitement
  présenté comme version courante. Sur un bloc hors périmètre, aucune
  exécution n’est lancée. Le texte de la réponse reste choisi par Shion.
- **Apprentissage.** Les exemples contrefactuels opposent des demandes
  voisines dont une contrainte change. Une reprise atomique préserve poids,
  optimiseur et générateurs aléatoires. Le meilleur checkpoint est choisi
  sur validation par groupes, jamais sur les tests.
- **Mesure.** Certains contrats exigent un état final, un nom déclaré ou
  un nombre précis de nœuds, indépendamment de la trace console. Le lot
  externe de 60 cas comporte 10 familles distinctes par modalité, avec
  trois variantes chacune. Les réponses et états attendus ne sont jamais
  fournis au décodeur. On réévalue le parent sur les mêmes cas et on
  compare le même réseau avec et sans aide de copie.

La validité syntaxique, l’exécution sans piège, la fidélité à la demande
et le dialogue restent quatre résultats distincts.

```bash
python -m shion_native.cycle8 --freeze
python -m shion_native.cycle8 --init <cycle6>/best.pt --parent-sha <sha256> --out <cycle8>
python -m shion_native.cycle8 --evaluate <cycle7>/best.pt --baseline
python -m shion_native.cycle8 --evaluate <cycle6>/best.pt --baseline
python -m shion_native.cycle8 --evaluate <cycle8>/best.pt
python scripts/check_uvi.py --benchmark 15
```
