# Journal — ré-identification jour 1 → jour 2

## Cadre éthique

On apparie uniquement des sessions **à l'intérieur du dataset** : retrouver,
parmi les sessions du jour 2, celle qui appartient à chaque identifiant
pseudonymisé du jour 1. On ne cherche jamais à relier un participant à une
identité extérieure au dataset. L'angle du projet est de montrer que *les
données neurophysiologiques se comportent comme une donnée biométrique*, donc
qu'une pseudonymisation par identifiant ne suffit pas à les protéger.

Conditions d'accès au dataset (Hugging Face) : pas de tentative de
ré-identification des participants, pas de redistribution d'enregistrements ni
de dérivés permettant d'identifier un participant, suppression de la copie à la
fin du projet. Le dépôt GitHub est **public**. Conséquences pour le dépôt :

- on ne commite ni données, ni features, ni embeddings, ni matrices de scores
  par participant (`data/`, `cache/`, `out/`, `*.npz`, `*.parquet` ignorés) ;
- `results/inventory.csv` ne contient que ce que la liste publique des fichiers
  montre déjà (identifiants, jours, tâches, durées). Cohorte, âge, genre et nom
  de protocole sont joints à l'exécution depuis `participants_train.csv` et les
  `metadata.json` (`reid.inventory.load_inventory`) ;
- on ne commite que des métriques agrégées, des splits (identifiants
  pseudonymisés, déjà publics dans la liste des fichiers) et des figures
  agrégées ;
- le contrôle « candidats doublons » (identifiants différents, même personne)
  ressemble à de la mise en relation d'enregistrements : **non implémenté tant
  que HABS ne l'a pas validé**, et sa sortie ne sera jamais commitée.

## Environnement

Python 3.12 (`uv venv --python 3.12 .venv`), `requirements.txt`, plus pour le
développement : `scikit-learn==1.9.1 matplotlib==3.10.8 pytest==9.2.0
ruff==0.17.5 huggingface_hub==2.4.0`. Tests : `.venv/bin/python -m pytest tests/reid`.

---

## 2026-11-14 — Étape 0 : inventaire

**Objectif** : connaître la taille réelle du problème avant d'écrire du code
d'évaluation.

**Ce qui a été fait** : branche `reid/baselines`, arborescence du projet
(modules vides avec docstring), `reid/config.py`, `reid/inventory.py`,
`scripts/reid_inventory.py`, `tests/reid/test_inventory.py` (5 tests).
L'inventaire se construit depuis un dossier local (`--data`, lit les
`metadata.json`) ou depuis la liste publique des fichiers Hugging Face (`--hf`,
noms et tailles uniquement, sans authentification). `results/inventory.csv`
vient de la liste HF : cohorte et protocole inconnus tant que les tables ne sont
pas téléchargées ; durées estimées à partir de la taille des BDF
(`duration_source = bdf_size`, ajustement linéaire calé sur les deux BDF de P001).

**Choix et pourquoi** :
- âge et genre retirés de l'inventaire (dépôt public, voir le cadre éthique) ;
- durées estimées depuis la taille des fichiers : suffisant pour planifier
  (repérer les sessions de repos tronquées), remplacé par les durées exactes
  des `metadata.json` après téléchargement ;
- jeu de données par défaut : `CURATED` + notre propre prétraitement.
  `PREPROCESSED` (documenté dans `docs/Dataset_Paper.pdf`, section
  Preprocessing) retire T9/T10, filtre 0,5–48 Hz, référence moyenne, puis ICA
  Picard + ICLabel avec rejet des composantes oculaires (p ≥ 0,75) et
  musculaires / bruit de ligne / bruit de canal (p ≥ 0,90). Le nombre de
  composantes retirées varie selon la session, ce qui peut créer ou effacer de
  l'information propre à la session. À garder comme ablation, pas comme défaut.

**Résultats** (liste HF, `CURATED`) : 355 participants, 596 sessions.

| jours disponibles | 1 | 2 | 1+2 | 1+3 | 2+3 | 1+2+3 |
|---|---|---|---|---|---|---|
| personnes | 75 | 61 | 191 | 4 | 2 | 22 |

Soit 136 personnes à un seul jour et 219 à au moins deux jours.

| scénario | repos sur les deux jours | artefact | vidéo | au moins une tâche |
|---|---|---|---|---|
| d1 → d2 | 208 | **0** | 213 | 213 |
| d1 → d3 | 22 | 0 | 26 | 26 |
| d2 → d3 | 23 | 0 | 24 | 24 |

Hasard top-1 pour d1 → d2 avec une galerie complète : 1/213 ≈ 0,5 %.

**Écarts avec le cahier des charges** :
- 355 participants / 596 sessions dans la release, contre 383 / 690 dans le
  papier : la différence correspond aux 29 participants held-out (sans
  enregistrements). `PREPROCESSED` en compte 354.
- **Le bloc artefact n'existe qu'une fois par personne** (222 sessions : 190 au
  jour 1, 32 au jour 2, jamais aux deux). Pas de comparaison artefact → artefact
  entre jours : ce bloc ne peut servir qu'en transfert entre tâches (par ex.
  repos EO du bloc artefact contre repos du jour suivant) ou comme données
  d'entraînement.
- 6 sessions sans repos (4 au jour 1 avec artefact + vidéo, 2 avec vidéo seule).
- 61 personnes n'ont que le jour 2. Hypothèse : leur jour 1 n'a pas été publié.
  À ne pas creuser par appariement (voir le cadre éthique).
- Durées de repos : 91–99 s (médiane 95,6 s), donc les 30 s EO et 60 s EC sont
  normalement complètes ; 8 sessions sous 92 s à vérifier.
- Sur P001 (vérifié sur les BDF) : 84 colonnes, 64 EEG en µV, ECG en « mV »,
  Resp en AU, GSR en µS après conversion, 17 colonnes d'oculométrie stockées à
  166 Hz (fréquence effective 166,36 Hz, ~83 % de NaN sur la grille 1 kHz, ce qui
  est normal). Distance inter-oculaire : médiane 63,00 mm, écart interquartile
  0,07 mm (repos) et 0,04 mm (artefact). Confirmé.
- **Unité de l'ECG suspecte** : écart-type de 156 « mV » au repos (un ECG fait
  environ 1 mV). Probablement des µV ou des unités brutes : à vérifier avant les
  features d'amplitude (le battement moyen sera normalisé de toute façon).
- Repos de P001 : 10002 (30 s, yeux ouverts *sans cligner*) au début du segment,
  puis 10004 (60 s, yeux fermés) à +35,1 s. Artefact : 10000 (60 s) ×2 et
  10006–10018 (5 s). Codes conformes au cahier des charges sur P001 ; stabilité
  entre cohortes à vérifier sur les `metadata.json`.

**Interprétation** : le scénario principal d1 → d2 porte sur environ
210 personnes avec repos et vidéo. Les scénarios avec le jour 3 sont petits
(environ 25 personnes) : IC larges attendus.

**Limites / à vérifier** : cohortes inconnues tant que `participants_train.csv`
n'est pas téléchargé (accès HF non encore accordé sur cette machine) ; durées
estimées.

**Prochaine étape** : télécharger tables + `metadata.json` + repos + artefact,
régénérer l'inventaire avec `--data ./data`, puis étape 1 (pipeline d'évaluation).

---

## 2026-11-15 — Décisions : CURATED, pas d'oculométrie, inventaire public minimal

**Objectif** : figer les choix de données avant le pipeline d'évaluation.

**Ce qui a été fait** : `reid/config.py` (modalités, fenêtres, bandes),
suppression de `features/gaze.py` et `features/anatomy.py`, inventaire public
réduit aux colonnes issues de la liste des fichiers.

**Choix et pourquoi** :
- `CURATED` + notre propre prétraitement (décision de l'équipe).
- **Oculométrie entièrement retirée** (regard, pupille, centres des globes
  oculaires, axes optiques) : le flux n'est pas synchronisé de façon fiable avec
  les autres. Conséquence : le contrôle « anatomie » (distance inter-oculaire)
  disparaît aussi. Les mouvements oculaires restent visibles dans l'EEG
  frontal (clignements, saccades) : on ne les retire pas, on le garde en tête
  en interprétant les résultats, en particulier sur le bloc artefact.
- Le nom du protocole est retiré de l'inventaire public : `PerfumFemme2025`
  (P001) laisse deviner le genre.

**Limites / à vérifier** : sans oculométrie, les modalités sont EEG, ECG, EDA et
respiration.

**Prochaine étape** : pipeline d'évaluation commun (étape 1).

---

## 2026-11-15 — Étape 1 : pipeline d'évaluation commun

**Objectif** : un seul chemin d'évaluation pour tous les modèles de l'équipe,
avec les mêmes plis, des IC et des contrôles.

**Ce qui a été fait** : `reid/eval/` (`protocol.py`, `interface.py`,
`matching.py`, `metrics.py`, `controls.py`, `runner.py`, `report.py`,
`README.md`), `scripts/reid_run.py`, `scripts/reid_report.py`,
`tests/reid/test_eval.py` + `tests/reid/synthetic.py` (8 tests).

**Choix et pourquoi** :
- Unité commune : la **fenêtre de 10 s** (la durée d'un essai vidéo). Les
  features en cache ont une ligne par fenêtre, ce qui permet les moitiés de
  session (plafond même-jour) et les ablations de durée sans recalcul.
- `fit` ne voit aucune session des personnes de test, même pas leur galerie :
  c'est plus strict que demandé et plus simple à vérifier. L'enrôlement se fait
  dans `score`.
- Les personnes à un seul jour sont réparties dans les plis : elles servent de
  distracteurs pour leur pli et d'entraînement pour les quatre autres (au lieu
  d'être « toujours » en entraînement), pour que les distracteurs soient
  inconnus du modèle.
- Ex-æquo départagés au hasard en espérance, pour que les scores grossiers
  (démographie) ne soient ni avantagés ni pénalisés.
- `folds.json` n'est **pas encore généré** : il sera créé une seule fois, quand
  `participants_train.csv` permettra de stratifier par cohorte.

**Résultats** (synthétiques uniquement) : embeddings parfaits → top-1 = 1 ;
embeddings aléatoires et labels mélangés → hasard dans l'IC ; Hongrois > plus
proche voisin sur un cas construit ; aucune personne de test dans `fit`.

**Interprétation** : le contrôle démographique atteint 0,81 de top-1 sur les
données synthétiques, parce que l'âge exact et le genre sont fixes par personne.
Sur les vraies données, il sera aussi probablement bien au-dessus du hasard :
c'est la barre à battre, pas le hasard seul.

**Limites / à vérifier** : galeries d'environ 43 personnes avec 5 plis ;
courbe de taille de galerie limitée à la taille d'un pli.

**Prochaine étape** : extraction des features (fin de l'étape 0), puis
baselines.

---

## 2026-11-15 — Étape 0 (suite) : extraction des features en cache

**Objectif** : calculer une fois pour toutes, par session, les features dont
toutes les baselines ont besoin.

**Ce qui a été fait** : `reid/segments.py` (sous-segments depuis
`metadata.json`, lecture paresseuse des canaux utiles avec MNE),
`reid/preprocess.py`, `reid/features/` (`eeg_psd`, `eeg_cov`, `ecg`, `eda`,
`resp`, orchestrateur dans `__init__.py`), `scripts/reid_extract.py`,
`process.py` + `reid_job.yaml`, `requirements.txt` (scikit-learn, pyriemann,
neurokit2, pyyaml, matplotlib), `tests/reid/test_extract.py`.
`habs run --data ./sample --out ./out` écrit `features/rest/P001_day-1.npz` et
`features/artefact/P001_day-1.npz`.

**Choix et pourquoi** :
- **`process.py` remplacé** : l'exemple « puissance alpha » du template laisse
  place à l'extraction pilotée par `reid_job.yaml` (tâches, modalités, shard
  `i/n` pour rester sous une heure par job).
- Lecture fenêtre par fenêtre avec `mne.io.read_raw_bdf(preload=False)` : on ne
  charge jamais le DataFrame complet (indispensable pour les vidéos).
- Fenêtres de 10 s dans chaque sous-segment : repos EO (3), EC (6), repos du bloc
  artefact (12), une fenêtre par action de 5 s (7), un essai vidéo = une fenêtre.
- EEG : **T9 et T10 exclus** (62 électrodes), comme dans `PREPROCESSED`. Chez
  P001, T10 a une amplitude crête-à-crête médiane de 917 µV contre 65 µV pour
  les autres électrodes. Il faisait monter le seuil de rejet à 1 316 µV ; sans
  T9/T10, le seuil est de 276 µV et 3,7 % des époques sont rejetées.
- Filtre Butterworth d'ordre 4 à phase nulle, avec 2 s de signal de part et
  d'autre de chaque fenêtre pour absorber les effets de bord.
- PSD : périodogramme de Hann par époque de 2 s, recouvrement 50 %, moyenne des
  époques propres = Welch. Résolution 0,5 Hz, 1–45 Hz, en µV²/Hz.
- Covariances OAS par époque et par bande (1–45, thêta, alpha, bêta), puis
  moyenne riemannienne des époques propres de la fenêtre.
- ECG, EDA, respiration : `neurokit2`, NaN en cas d'échec. EDA et respiration
  utilisent ±10 s de contexte (une fenêtre de 10 s contient environ trois
  respirations). L'unité de l'ECG étant douteuse, on n'utilise que des features
  sans unité : FC, SDNN, RMSSD, battement moyen normalisé.

**Résultats** (P001 jour 1) : repos 9 fenêtres en 1,8 s ; artefact 19 fenêtres
en 4,2 s ; FC ≈ 80 bpm, respiration ≈ 18/min, EDA ≈ 2,4 µS. La fenêtre « tête
haut-bas » n'a aucune époque propre (NaN), ce qui est attendu.

**Limites / à vérifier** : pas de détection de canaux défectueux au-delà de
T9/T10 ; features lentes bruitées sur 10 s ; taille du cache estimée à environ
2 Go pour toutes les tâches.

**Prochaine étape** : baselines 1 à 3.

---

## 2026-11-15 — Étape 2 : baseline 1, corrélation des spectres (code seul)

**Objectif** : un plancher sans apprentissage, à battre par tout le reste.

**Ce qui a été fait** : `reid/baselines/common.py` (assemblage des features,
z-score, Pearson), `reid/baselines/b1_spectral_corr.py` (`CorrModel`), 9
variantes EEG (`abs`/`rel`/`bands` × EC/EO/EC+EO) et 4 variantes « une modalité »
pour l'étape 4 (`ecg`, `ecg_beat`, `eda`, `resp`), `tests/reid/test_baselines.py`
avec un générateur synthétique au format du cache.

**Choix et pourquoi** :
- Spectre de session = log de la PSD moyenne des époques propres (pondérée par
  le nombre d'époques par fenêtre), c'est-à-dire le Welch de toute la condition.
- z-score avec les sessions d'entraînement du pli uniquement ; valeurs
  manquantes → 0 après z-score (neutre pour la corrélation).
- Le même `CorrModel` sert pour les autres modalités (moyenne des fenêtres).

**Résultats** : pas encore de données réelles. Sur synthétique : top-1 > 0,8
avec identité, hasard sans identité ; avec un fort gain d'électrode par jour,
`rel` bat `abs`, comme attendu.

**Prochaine étape** : baseline 2 (covariances riemanniennes).

---

## 2026-11-15 — Étape 3 : baseline 2, covariances riemanniennes (code seul)

**Objectif** : tester si la structure spatiale de l'EEG (covariance entre
électrodes, liée à la géométrie de la tête) identifie mieux que le spectre.

**Ce qui a été fait** : `reid/baselines/b2_riemann.py` (`RiemannModel`), 13
variantes (`airm`/`tangent` × large bande/filter bank × EC/EO/EC+EO, plus le
contrôle `_recentered`), tests synthétiques.

**Choix et pourquoi** :
- Covariance de session = moyenne riemannienne des covariances de fenêtres
  (elles-mêmes moyennes riemanniennes des époques OAS), par condition et par
  bande.
- `tangent` : point de référence et z-score appris sur les sessions
  d'entraînement du pli uniquement.
- `airm` : distances au carré sommées sur conditions × bandes.
- Contrôle `_recentered` : chaque session est blanchie par sa propre
  covariance moyenne. Il reste seulement le contraste EC/EO, et l'identité doit
  disparaître.
- Les 62 électrodes : la distance d'un pli complet (45 × 45) prend environ
  0,2 s, donc pas besoin du sous-ensemble de 32 électrodes.

**Résultats** (synthétiques) : les deux métriques retrouvent l'identité
(top-1 = 1,0 sans gain par jour). Le recentrage l'efface. **Observation à
vérifier sur les vraies données** : avec un gain d'électrode qui change d'un jour
à l'autre (écart-type 0,3 en log10), `airm` tombe à 0,40 alors que `tangent`
reste à 0,96. `airm` pèse toutes les directions de la même façon, alors que le
z-score de l'espace tangent apprend à ignorer celles qui bougent avec
l'impédance.

**Prochaine étape** : baseline 3 (PCA + LDA, puis PLDA).

---

## 2026-11-15 — Étape 5 : baseline 3, PCA + LDA puis PLDA (code seul)

**Objectif** : apprendre à ignorer ce qui change d'un jour à l'autre.

**Ce qui a été fait** : `reid/baselines/b3_lda_plda.py` (`LdaModel`,
`TwoCovPLDA`), 4 variantes (`b3_lda_eeg`, `b3_lda_all`, `b3_plda_eeg`,
`b3_plda_all`), tests synthétiques dont une vérification de la PLDA contre la
log-vraisemblance calculée par force brute (`scipy.stats.multivariate_normal`).

**Choix et pourquoi** :
- Entrée par fenêtre de 10 s : spectre EEG relatif (62 × 89), ECG (3 + battement
  moyen 128), EDA (2), respiration (3), soit 5 654 features. Imputation par la
  médiane → standardisation → PCA → LDA (`eigen`, `shrinkage="auto"`), une
  classe par personne d'entraînement **ayant au moins deux jours**.
- Nombre de composantes PCA (32/64/128/256) choisi par validation interne :
  20 % des personnes d'entraînement ayant les jours 1 et 2, top-1 jour 1 →
  jour 2.
- Embedding de session = moyenne des projections de ses fenêtres → cosinus.
- PLDA à deux covariances ajustée sur les embeddings de session des personnes
  d'entraînement (moments : W intra-personne, B = covariance des moyennes − W/n),
  normalisation de longueur, score = log-rapport de vraisemblance exact.
  Log-déterminants par Cholesky (numpy/Accelerate émettait de faux warnings avec
  `slogdet`).
- Un ajustement PCA 256 + LDA à la taille réelle prend environ 1,6 s.

**Résultats** (synthétiques) : la PLDA bat nettement le cosinus quand le bruit
de session est concentré là où les personnes ne diffèrent pas. Avec un fort gain
par jour, la LDA fait au moins aussi bien que la baseline 1 `abs`.

**Limites / à vérifier** : la PLDA est ajustée sur les embeddings des sessions
qui ont servi à la LDA, ce qui sous-estime W (biais classique, aussi présent en
vérification du locuteur). Si c'est gênant, il faudra l'ajuster sur la PCA ou
sur des données mises de côté.

**Prochaine étape** : baseline 5 (réseau siamois), puis tout lancer sur les
vraies données.

---

## 2026-11-15 — Étape 7 : baseline 5, réseau siamois (code seul)

**Objectif** : tester si une projection non linéaire fait mieux que la LDA.

**Ce qui a été fait** : `reid/baselines/b5_siamese.py` (`SiameseModel`,
`supcon_loss`), 3 seeds enregistrées (`b5_siamese_s0..s2`), tests (la perte
n'utilise que les positifs entre jours différents ; identité retrouvée sur
synthétique). Correction de `make_folds` quand un groupe a moins de personnes
que de plis.

**Choix et pourquoi** :
- Entrée = features standardisées de l'étape 5 (avant PCA) ; MLP
  256 → 128 → 64, dropout 0,2, sortie normalisée L2.
- SupCon : positifs = même personne, **jour différent** ; les paires même
  personne + même jour sont retirées du dénominateur.
- Lots : 32 personnes × 2 jours × 4 fenêtres. Augmentations : bruit gaussien,
  masquage de blocs de modalité (p = 0,2), décalage par électrode sur le bloc
  EEG (simule l'impédance).
- Arrêt précoce (patience 30 itérations) sur les mêmes 20 % de personnes de
  validation interne que la LDA. Résultat à rapporter = moyenne des 3 seeds.
- `torch` n'est pas ajouté à `requirements.txt` : il est déjà dans l'image de la
  plateforme.

**Essai de bout en bout sur le vrai format de cache** : le fichier de P001
dupliqué en 24 « personnes » × 2 jours, seule différence = un gain par
électrode. Les 31 modèles tournent sans erreur. `abs` et covariances retrouvent
l'identité, `rel`/`bands`/LDA sur `rel` sont au hasard, comme attendu (le
spectre relatif annule les gains). **Nuance** : le contrôle « recentrage par
session » reste à 1,00 dans ce cas. Blanchir une session par sa propre moyenne
retire la moyenne mais laisse une rotation qui dépend des gains d'électrode :
le recentrage n'efface pas forcément toute l'identité. À regarder sur les vraies
données.

**Prochaine étape** : code des ablations (étape 6), puis tout lancer dès que
les données sont là.

---

## 2026-11-15 — Étape 6 : ablations (code seul)

**Objectif** : produire les figures principales du papier (modalité, tâche,
durée, émotion) avec la meilleure méthode, quand les données seront là.

**Ce qui a été fait** : `reid/baselines/b4_ablations.py`,
`scripts/reid_ablations.py`, figures d'ablation dans `reid/eval/report.py`
(heatmap modalités, barres tâches/arousal, courbe durée), paramètre `part`
(N premières secondes de la galerie et de la probe) et conditions qui dépendent
de la tâche dans le pipeline. Test de bout en bout sur synthétique.

**Choix et pourquoi** :
- Durée = N premières secondes **de chaque condition**, en galerie comme en
  probe (repos : 10/20/30/60 s ; vidéo : 10 à 360 s). L'entraînement garde
  toutes ses fenêtres.
- Transfert entre tâches : l'entraînement voit les deux tâches. Sans cela, la
  LDA n'aurait aucune personne avec le bloc artefact sur deux jours.
- Repos EO du bloc artefact (jour 1) → repos EO du jour 2 : seul usage possible
  du bloc artefact entre deux jours. **Les actions (clignements, saccades,
  mâchoire, déglutition) ne peuvent pas être comparées d'un jour à l'autre** :
  le bloc n'existe qu'un jour par personne.
- Arousal : découpage à la médiane de chaque session (les échelles diffèrent
  entre cohortes : entiers en cohorte 1, continu ailleurs), essais repérés par
  `start_marker`.

**Limites / à vérifier** : la correspondance `start_marker` ↔ `w_marker` et le
format de la colonne `day` de `labels_train.csv` sont à vérifier sur les vraies
tables.

**Prochaine étape** : données → inventaire exact → `folds.json` → extraction →
lancer les baselines.

## 2026-11-16 — Données : accès, vérifications, plis partagés

**Objectif** : récupérer CURATED (repos + artefact), vérifier les hypothèses
faites sans données, figer les plis de toute l'équipe.

**Ce qui a été fait** :
- Accès HF accordé. Commande correcte (un `--include` **par motif** : avec
  `--include a b c`, `hf` lit b et c comme des noms de fichiers) :
  `hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data --include "*.csv" --include "CURATED/*/*_metadata.json" --include "CURATED/*/*.record_map" --include "CURATED/*/*resting-state*" --include "CURATED/*/*artefact*"`.
- Connexion très lente ce jour-là (~120 ko/s, mesuré aussi hors HF) :
  téléchargement relancé sous watchdog, repos en priorité.
- Marqueurs vérifiés sur les 596 métadonnées (5 cohortes) : 590 sessions de
  repos ont toutes 3 fenêtres EO + 6 EC, 222 sessions artefact ont toutes
  12 fenêtres EO + les 7 actions. Aucune exception.
- `labels_train.csv` : `day` est un flottant (1.0/2.0/NaN), `start_marker` un
  entier qui correspond aux marqueurs vidéo. **Bug corrigé** dans
  `arousal_split` (1.0 devenait le jour 10) + test de non-régression.
- `participants_train.csv` : 383 lignes ; P057 (une session) n'y figure pas
  (cohorte inconnue, gardé, non stratifié).
- `results/splits/folds.json` : 5 plis sur les 355 personnes de l'inventaire,
  stratifiés par cohorte ; ~44 personnes multi-jours de test + ~27
  distracteurs par pli. Ne contient que des identifiants déjà publics.

**Choix et pourquoi** : plis tirés sur l'inventaire complet (et non sur les
fichiers déjà téléchargés), pour qu'ils ne changent pas quand le reste arrive.

## 2026-11-16 — Correctifs trouvés sur les vraies données

**Ce qui a été fait** (premier passage sur ~240 personnes déjà téléchargées) :
- **Sessions à 998 Hz** (P029, P066, P108, …) : la grille du périodogramme de
  2 s n'était plus exactement à 0,5 Hz, 88 bins au lieu de 89 → les modèles
  plantaient (vecteurs de tailles différentes). Les spectres sont maintenant
  interpolés sur une grille fixe de 89 bins (identité exacte à 1000 Hz, donc
  seules les sessions à 998 Hz ont été réextraites). `VERSION = 2` dans les npz.
  Test : même grille et même pic à 998, 1000 et 1024 Hz.
- **Contrôle démographique** : 3 sessions sans genre (`pd.NA`) faisaient planter
  la comparaison. Genre manquant = pas de pénalité. Test ajouté.
- **B2 lent** (253 s pour `b2_tangent_fb`) : 90 % du temps dans les moyennes
  riemanniennes par session, recalculées à chaque pli. Mémoïsées par contenu
  (hash des covariances, pas les identifiants, que les tests synthétiques et
  les ablations réutilisent) : 76 s, résultats identiques.

**Constats** :
- Le contrôle démographique est **très fort** : âge en années entières, un
  couple (âge, genre) regroupe en médiane 4 personnes du dataset entier, donc il
  est souvent unique dans une galerie de ~30-45 personnes. Premier passage :
  top-1 ≈ 0,75, EER ≈ 0,01. C'est la barre à battre, pas le hasard.
- Features physiologiques plausibles (FC 55-109 bpm, EDA tonique 1-9 µS,
  respiration ~16 /min, 6 % d'epochs EEG rejetées en médiane).
- **Contrôle « cohorte prévisible »** : il empilait les embeddings de tous les
  plis, alors que chaque pli a son propre modèle (espaces différents, et même
  tailles différentes pour la LDA, d'où un plantage). Calculé maintenant pli
  par pli (galerie du pli), moyenne pondérée. Test de non-régression.
- **PLDA** : sur le pli 0, top-1 PLDA 0,29 contre 0,93 au cosinus. Diagnostic :
  la PLDA s'effondre quand la dimension approche le nombre de personnes
  d'entraînement (~170) — 0,81 en 32 dimensions, 0,73 en 64, 0,29 en 172 —
  alors que le choix de dimension se faisait au cosinus (qui préfère 256). La
  validation interne utilise maintenant le score du modèle lui-même (PLDA
  ajustée sur les personnes internes) ; grille 16-256.
- Téléchargement terminé : 590 sessions repos + 222 artefact (21 Go), toutes
  extraites sans échec.

## 2026-11-16 — Premiers résultats : baselines B1-B5 et ablations (repos)

**Objectif** : faire tourner les 34 modèles enregistrés sur les 6 scénarios
(repos, plis partagés) et les ablations de la meilleure méthode.

**Ce qui a été fait** : 204 runs + 18 ablations (`results/runs/`, agrégats
seulement : ni identifiant, ni âge, ni genre), `results/leaderboard.csv`,
figures dans `results/figures/`. Deux correctifs en route :
- **Appariement hongrois et égalités** : `linear_sum_assignment` garde le
  premier optimum ; galerie et sondes étant triées par le même identifiant, la
  diagonale (la bonne réponse) gagnait toutes les égalités. Seul le contrôle
  démographique (scores entiers) était touché : 1,00 → 0,78. Égalités tirées au
  hasard (moyenne de 20 permutations), test ajouté ; les modèles à scores
  continus ne changent pas (vérifié sur `b1_abs_ec+eo`).
- Figures : courbe de taille de galerie = meilleur modèle par famille + la
  démographie (et non trois ablations quasi identiques) ; légende des barres
  sous le graphique.

**Résultats (d1 → d2, 208 sondes, galerie ~42, hasard 0,024 ; IC 95 % bootstrap
sur les personnes)** :

| modèle | top-1 | IC 95 % | top-5 | hongrois | EER |
|---|---|---|---|---|---|
| b3_lda_all (EEG+ECG+EDA+resp) | 0,83 | 0,77-0,88 | 0,95 | 0,93 | 0,08 |
| b3_lda_eeg | 0,78 | 0,73-0,84 | 0,91 | 0,85 | 0,11 |
| b3_plda_all | 0,74 | 0,67-0,80 | 0,91 | 0,81 | 0,12 |
| **contrôle démographique** (âge, genre) | 0,71 | 0,67-0,75 | 1,00 | 0,78 | 0,01 |
| b1_abs_ec+eo (corrélation des spectres) | 0,66 | 0,60-0,72 | 0,86 | 0,70 | 0,14 |
| b1_ecg_beat (forme du battement seule) | 0,60 | 0,53-0,66 | 0,80 | 0,57 | 0,19 |
| b5_siamese (meilleure graine) | 0,60 | 0,53-0,66 | 0,84 | 0,67 | 0,21 |
| b2_tangent_fb_ec (riemannien) | 0,52 | 0,45-0,59 | 0,80 | 0,59 | 0,17 |
| b2_airm_broad_ec | 0,20 | 0,15-0,26 | 0,45 | 0,41 | 0,35 |
| b1_ecg / eda / resp (FC, HRV, EDA, resp.) | 0,07-0,09 | | | | |

Autres scénarios pour b3_lda_all : avec distracteurs 0,81 (démographie 0,56) ;
dans la cohorte 0,91 (0,88) ; plafond même jour 1,00 (0,70) ; d1 → d3 1,00 et
d2 → d3 0,87, mais 22-23 sondes seulement (hasard 0,22), IC très larges.

Ablations (b3_lda, toutes modalités) :
- modalités : EEG seul 0,78, forme du battement ECG seule 0,69, FC/HRV,
  EDA, respiration seules ≈ 0,10 ; sans EEG 0,72 (porté par le battement) ;
  retirer FC/HRV, EDA ou respiration ne change rien.
- tâche : EC 0,80 > EO 0,74 ; EC+EO 0,83 ; repos EO du bloc artefact (j1) →
  repos EO (j2) 0,68.
- durée par condition : 10 s 0,71 ; 20 s 0,75 ; 30 s 0,81 ; 60 s 0,83.
- vidéo / arousal : non lancées (données vidéo, 152 Go, non téléchargées).

**Lecture** :
- La LDA (apprendre ce qui reste stable d'un jour à l'autre) est nettement la
  meilleure ; la PLDA ne l'améliore pas avec ~170 personnes d'entraînement ; le
  siamois sous-performe la LDA (peu de données, pas encore réglé).
- **La démographie seule est la vraie barre** : sur 42 personnes, elle est à
  0,71 ; seules les LDA la dépassent, et l'écart grandit avec la galerie
  (`gallery_size.png`) et avec des distracteurs.
- **La forme du battement cardiaque est un identifiant presque aussi fort que
  l'EEG** (biométrie ECG connue) ; les marqueurs autonomes (FC, HRV, EDA,
  respiration) varient trop d'un jour à l'autre pour identifier.
- Les embeddings LDA ne prédisent pas la cohorte mieux que la classe majoritaire
  (0,44 contre 0,44) : pas de confusion cohorte ↔ identité visible.
- AIRM brut s'effondre (0,20) alors que l'espace tangent tient (0,41-0,52) : la
  standardisation apprise sur l'entraînement absorbe les gains du jour, comme
  sur synthétique. Le recentrage par session n'efface pas l'identité (0,50).

**Limites** : d → d3 trop peu nombreux pour conclure ; un seul découpage en
5 plis ; hyperparamètres du siamois non réglés ; ECG en unités du header.

---

## 2026-11-19 — Modèle final, étapes 1-2 : cache brut et un encodeur par signal

**Objectif** : préparer le modèle final (EEG, forme du battement cardiaque,
respiration ; EDA, FC/HRV et oculométrie écartées) à partir des signaux bruts,
et vérifier que chaque encodeur entraîné seul bat la LDA sur le même signal.

**Ce qui a été fait** :
- `reid/final/raw.py` + `scripts/reid_extract.py --raw` : cache
  `cache/raw/<tâche>/<PID>_day-<d>.npz` (1,2 Go, jamais commité). Par
  sous-segment (repos yeux fermés / ouverts, blocs yeux ouverts de la tâche
  artefact) : EEG référence moyenne, 1-45 Hz, 128 Hz, float16 ; battements ECG
  individuels (-250/+450 ms, 128 points) et leurs instants ; respiration
  nettoyée à 25 Hz ; seuil crête-à-crête de la séance (médiane + 5 MAD des
  époques de 2 s). 590 repos + 222 artefact, aucun échec. Rééchantillonnage
  polyphase exact pour 998 / 1000 / 1024 Hz.
- `reid/final/crops.py` (fenêtres), `encoders.py`, `model.py`
  (`ContrastiveModel`, interface `ReIDModel` commune) ; modèles `f_<signal>_s<k>`
  dans `scripts/reid_run.py`, qui lisent le cache brut.
- 9 tests (`tests/reid/test_final.py`) : extraction sur P001, fenêtres qui
  évitent un artefact, battements aberrants retirés, identité retrouvée sur
  données synthétiques brutes (EEG et battement).

**Choix et pourquoi** :
- Repos seulement (EC + EO, 90 s par séance) : même épreuve que les baselines,
  comparaison directe avec la LDA.
- Fenêtres : EEG 4 s (tirage aléatoire sur une grille de 0,25 s, gardée si
  toutes ses époques de 2 s passent le seuil) ; ECG 16 battements consécutifs
  normalisés un à un (forme seule, les unités varient), battements corrélés
  < 0,5 au battement médian retirés ; respiration 20 s normalisée. Embedding
  de séance = moyenne des fenêtres sur une grille fixe (2 s, 8 battements, 5 s).
- Encodeurs petits (~10⁴-10⁵ paramètres, ~170 personnes à deux jours par pli) :
  EEG = spectre de Welch de chaque électrode (relatif + puissance totale) comme
  jeton, plongement d'électrode appris, transformer 2 couches entre électrodes,
  masquage aléatoire de 10 % des électrodes ; ECG = CNN 1D par battement,
  moyenne sur le groupe ; respiration = CNN 1D, moyenne + max.
- Perte SupCon, positifs = même personne **autre jour** ; les personnes venues
  un seul jour servent de négatifs supplémentaires. Lots de 32 personnes × 2
  jours × 4 fenêtres + 16 personnes d'un jour. AdamW, montée puis décroissance
  cosinus, arrêt précoce sur les mêmes personnes de validation interne que la
  LDA. Augmentations : gain par électrode (~10 %), décalage du pic R ± 2
  points, bruit.
- Calcul local sur le GPU du Mac (MPS) : ~30 s par pli et par signal.

**Correctif** : 12 séances ont des pics > 65 mV qui débordaient du float16
(valeurs infinies → embeddings NaN). L'EEG est écrêté à ± 60 mV à l'extraction
(VERSION = 2) ; ces passages échouent de toute façon au test d'amplitude.

**Résultats (d1 → d2, repos, 208 sondes, hasard 0,024, graine 0)** :

| signal | encodeur | top-1 [IC 95 %] | top-5 | EER | LDA même signal |
|---|---|---|---|---|---|
| EEG | `f_eeg_s0` | 0,68 [0,62-0,74] | 0,87 | 0,15 | **0,78** |
| battement ECG | `f_ecg_beat_s0` | 0,63 [0,56-0,69] | 0,86 | 0,15 | **0,69** |
| respiration | `f_resp_s0` | **0,38** [0,32-0,45] | 0,72 | 0,24 | 0,09 |

**Lecture** :
- La respiration passe de 0,09 à 0,38 : la *forme* de l'onde respiratoire
  identifie, alors que ses statistiques (fréquence, variabilité, I/E) non. À
  vérifier : identité réelle ou empreinte du capteur (ceinture, serrage) ?
- EEG et battement restent sous la LDA. L'arrêt précoce tombe très tôt (pas
  100-600 sur ~1000) : le réseau surapprend vite, la validation interne (33
  personnes) est bruitée et optimiste (0,70-0,85 contre 0,68 en test).
- Aucun embedding ne prédit la cohorte mieux que la classe majoritaire.

**Limites** : une seule graine ; aucun réglage ; les réglages à venir se feront
sur la validation interne seulement (pas sur les plis de test).

**Prochaine étape** : régler EEG et battement sur la validation interne (durée
de fenêtre, puissance totale ou non, régularisation), puis fusion.

---

## 2026-11-19 — Modèle final, étape 2 bis : réglage sur validation interne

**Objectif** : rapprocher les encodeurs EEG et battement de la LDA sans
regarder les plis de test.

**Méthode** : chaque configuration est entraînée sur les 5 plis et jugée par
la moyenne du top-1 de **validation interne** (mêmes 20 % de personnes que la
LDA) ; les plis de test ne sont lancés qu'une fois, sur la configuration
retenue. Script de balayage hors dépôt (bloc-notes de session).

**Validation interne (moyenne 5 plis, ~33 personnes par pli)** :

| configuration | EEG | battement |
|---|---|---|
| LDA, même découpage (meilleure dimension, donc flattée) | 0,817 | 0,756 |
| encodeur de départ (fenêtres isolées, 32 personnes / lot) | 0,780 | 0,732 |
| sans puissance totale / fenêtre 8 s / plus petit / masquage 30 % / lr 3e-4 | 0,756-0,786 | — |
| 8 ou 32 battements par groupe / lr 3e-4 | — | 0,720-0,738 |
| moyenne de 4 fenêtres par (personne, jour) avant la perte | 0,793 | 0,738 |
| **moyenne de 8 fenêtres, 64 personnes / lot** | **0,841** | 0,702 |
| 8 fenêtres non moyennées, 64 personnes / lot | 0,762 | — |
| moyenne de 16 fenêtres, 64 personnes / lot | 0,848 | — |
| moyenne de 8 fenêtres, 96 personnes / lot | 0,835 | — |

Les hyperparamètres classiques ne changent rien (bruit ± 0,03). Ce qui aide
l'EEG : **apprendre au niveau de la séance** (option `pool_crops` : l'unité de
la perte est la moyenne normalisée de 8 fenêtres d'une personne un jour donné,
comme à l'évaluation), et non la taille des lots. Retenu : 8 fenêtres, 64
personnes (16 fenêtres n'est pas différent et coûte deux fois plus). Rien
n'aide le battement : on garde l'encodeur de départ.

**Plis de test, une seule fois (d1 → d2, repos, 208 sondes)** :

| modèle | top-1 [IC 95 %] | top-5 | hongrois | EER |
|---|---|---|---|---|
| `f_eeg_pool_s0` | 0,70 [0,64-0,76] | 0,90 | 0,84 | 0,13 |
| `f_eeg_pool_s1` | 0,71 [0,64-0,76] | 0,89 | 0,80 | 0,11 |
| `f_eeg_pool_s2` | 0,72 [0,66-0,78] | 0,90 | 0,79 | 0,11 |
| `f_eeg_s0` (départ) | 0,68 [0,62-0,74] | 0,87 | 0,72 | 0,15 |
| `b3_lda_eeg` | **0,78** [0,73-0,84] | 0,91 | 0,85 | 0,11 |

**Lecture** : le gain de validation ne se transfère qu'en partie (+0,03 en
top-1, +0,03 en top-5, EER 0,15 → 0,11). L'encodeur EEG reste sous la LDA.
Un désavantage de protocole reste : le réseau n'est entraîné que sur 80 % des
personnes d'entraînement (les 20 % de validation servent à l'arrêt précoce),
alors que la LDA est réajustée sur toutes une fois sa dimension choisie.

**Prochaine étape** : réentraîner sur toutes les personnes d'entraînement
jusqu'au pas choisi (parité avec la LDA), puis fusion des trois encodeurs.

---

## 2026-11-19 — Modèle final, étape 2 ter : réentraînement sur toutes les personnes

**Objectif** : même traitement que la LDA. Jusqu'ici le réseau n'apprenait que
sur 80 % des personnes d'entraînement (les 20 % de validation servaient à
l'arrêt précoce) ; la LDA est réajustée sur toutes une fois sa dimension choisie.

**Ce qui a été fait** : option `refit` de `ContrastiveModel` : après l'arrêt
précoce, un réseau neuf (même graine, même calendrier de taux d'apprentissage)
est entraîné sur toutes les personnes d'entraînement jusqu'au pas retenu, sans
validation. Décidé avant de voir les résultats (parité de protocole, pas un
réglage). Test : sur synthétique, le réseau réentraîné voit toutes les personnes
et retrouve l'identité (couvre aussi `pool_crops`).

**Plis de test (d1 → d2, repos, 208 sondes ; moyenne de 3 graines, plage)** :

| signal | sans réentraînement | **avec réentraînement** | LDA même signal |
|---|---|---|---|
| EEG (moyenne de 8 fenêtres) | 0,708 (0,70-0,72) | **0,726** (0,72-0,74), EER 0,12 | 0,784 |
| battement ECG | 0,630 (graine 0) | **0,659** (0,65-0,67), EER 0,15 | 0,688 |
| respiration | 0,385 (graine 0) | 0,338 (0,32-0,35), EER 0,23 | 0,087 |

**Lecture** : le réentraînement aide un peu l'EEG et le battement (+0,02 à
+0,03), sans les amener au niveau de la LDA ; la respiration ne change pas au-delà
de la variation entre graines (une seule graine sans réentraînement). La
respiration apprise reste l'apport nouveau : 0,34 contre 0,09 pour ses
statistiques, information que la LDA n'exploite pas. Aucun embedding ne prédit
la cohorte mieux que la classe majoritaire (0,33-0,39 contre 0,44).

**Prochaine étape** : fusion des trois signaux, en comparant (a) un modèle
appris de bout en bout et (b) une fusion des scores LDA (EEG + battement) et de
l'encodeur respiration, poids choisis sur validation interne.

---

## 2026-11-22 — Fusion dans main, modèle final étape 3 : fusion des scores

**Fusion dans main** (avec l'accord explicite) : `reid/baselines` puis
`reid/final` fusionnées dans `main`. Conflit sur `process.py` : la version de
l'équipe (classification) est gardée ; le point d'entrée reid est déplacé dans
`reid/platform.py`. Pour les jobs GPU (la clé ne marche que depuis `main`),
`process.py` délègue temporairement à `reid/platform.py`, le code de l'équipe
restant en commentaire à l'identique (un `git revert` du commit le rétablit).
Signalé à l'utilisateur ; à coordonner avec l'équipe.

**Job GPU** (`reid_job.yaml`, `job: final`) : une job ne lit pas la sortie d'une
autre, donc tout se fait dans une seule : extraction des deux caches (features et
crops bruts) en parallèle dans un scratch local, puis un processus par groupe de
modèles (une graine par groupe) ; runs dans `out_dir/runs`, journaux dans
`out_dir/logs`, matériel et durées dans `out_dir/job.json`. Testé de bout en bout
sur `sample/` (pas de sonde jour 2 dans l'échantillon : les modèles sont sautés).

**Fusion des scores** (`reid/final/fusion.py`, `ScoreFusion`) : tout `ReIDModel`
peut être membre, chacun lisant son propre cache. Les scores de chaque membre
sont z-normalisés par sonde (sur la galerie), puis sommés avec des poids. Poids
« réglés » : simplexe au pas 0,1, top-1 de validation interne (départage MRR puis
proximité des poids égaux), à partir des scores de validation que la LDA (à sa
dimension retenue) et l'encodeur (à son pas d'arrêt) calculent déjà sans les
personnes de validation : pas de second entraînement. Les encodeurs d'une fusion
partagent le split interne de la LDA (`split_seed`). Poids « égaux » : rien de
réglé. Les 7 configurations ci-dessous ont été fixées avant les résultats et
lancées une fois chacune.

**Plis de test (d1 → d2, repos, 208 sondes, chance 0,024 ; 3 graines des encodeurs)** :

| fusion | membres | top-1 (graines 0 / 1 / 2) | moyenne | top-5 | EER |
|---|---|---|---|---|---|
| référence | LDA EEG + battement + resp. (features concaténées) | 0,827 [0,77-0,88] | 0,827 | 0,952 | 0,059 |
| LDA3 + resp. | référence + encodeur resp., réglés | 0,851 / 0,880 / 0,851 | 0,861 | 0,960 | 0,053 |
| LDA2 + resp. | LDA EEG, LDA battement, encodeur resp., réglés | 0,889 / 0,909 / 0,909 | 0,902 | 0,981 | 0,039 |
| 3 encodeurs | EEG, battement, resp., réglés | 0,904 / 0,880 / 0,875 | 0,886 | 0,954 | 0,058 |
| 3 encodeurs | idem, poids égaux | 0,894 / 0,918 / 0,861 | 0,891 | 0,982 | 0,044 |
| 5 membres | LDA EEG, LDA battement, 3 encodeurs, réglés | 0,942 / 0,918 / 0,947 | 0,936 | 0,979 | 0,033 |
| **5 membres** | idem, **poids égaux** | **0,966 / 0,957 / 0,952** | **0,958** | 0,986 | **0,022** |

IC à 95 % de la meilleure : [0,92-0,99] selon la graine, disjoint de celui de la
référence [0,77-0,88]. Contrôles : identités permutées 0,019 (chance 0,024) ;
démographie seule 0,713 ; prédiction de la cohorte 0,35-0,47 pour une classe
majoritaire à 0,44 (aucun embedding ne la prédit mieux).

**Lecture** :
- Les trois encodeurs appris, seuls tous sous la LDA de leur signal, dépassent
  la référence une fois fusionnés (0,89) : leurs erreurs sont peu corrélées.
- LDA et encodeurs se complètent : 5 membres > LDA seules (0,90) et > encodeurs
  seuls (0,89). Les deux familles regardent le même signal autrement (spectre
  par fenêtre et projection linéaire contre attention entre électrodes et
  contraste au niveau de la séance).
- Les poids égaux valent ou battent les poids réglés : 33 sondes de validation
  par pli ne suffisent pas à régler 5 poids. **Réserve** : la variante à poids
  égaux a été désignée meilleure en regardant le test. Elle n'enregistrait pas
  de score de validation ; c'est corrigé (`val_top1_equal`) pour que le choix
  entre variantes se fasse dorénavant sur validation. Les 7 variantes étant
  fixées d'avance, la LDA2 + resp. réglée (0,902) et la 5 membres réglée
  (0,936) sont les chiffres sans aucune sélection sur le test.

**Prochaine étape** : job GPU (reproduction de ces fusions sur H100), puis
pré-entraînement « world model » de l'encodeur EEG sur l'EEG des vidéos
(seulement disponible sur le GPU) ; fusion apprise de bout en bout à comparer à
la fusion à poids égaux.

## 2026-11-22 — Récupérer les résultats d'un job GPU depuis GitHub

Le premier job GPU (`20261122T003121-0fcdc8`) a été soumis par `submit.yml`,
dont l'étape `habs watch` abandonne au bout d'1 h, alors que les résultats
restent dans le stockage de l'équipe (`out/<job>/`). Sans lien de résultats,
on ne pouvait pas les lire.

Ajout de `.github/workflows/results.yml` (hors reid/, signalé) : workflow
manuel, sans GPU ni nouveau job. Il se connecte avec la même clé d'équipe
que `submit.yml` (donc seulement depuis main), affiche `habs status`,
télécharge `out/<job>/` par `habs get` plus la sortie console (`habs logs`),
et joint le tout au run en artefact conservé 7 jours. Le repo étant public,
les listes d'échecs (`failures_*.csv`, qui nomment des participants) sont
retirées de l'artefact ; seul leur nombre de lignes est affiché.

Testé en local : client `habs` sur un stockage simulé (`HABS_STORE_DIR`),
étapes du workflow exécutées telles quelles, avec un id de job et sans id
(dernier job). Le fichier d'échecs est bien écarté, le reste est conservé.

Correctif : sur le job `20261122T003121-0fcdc8`, `habs get` n'a rien
téléchargé (le job n'avait rien écrit dans `out/`). Le dossier n'était donc pas
créé, l'écriture de `console.log` échouait sans bruit et l'artefact était vide.
Le workflow crée désormais le dossier d'abord, garde toujours `status.txt`,
`ls.txt` et `console.log`, affiche les 60 dernières lignes de la sortie du job
dans le run, et publie l'artefact même si le téléchargement échoue. Retesté sur
un job terminé, un job sans fichiers et un id inconnu.

Second correctif : l'identifiant complet d'un job est `<clé d'équipe>--<id>`.
`habs watch` accepte l'id court, mais `status`, `ls`, `get` et `logs` exigent
l'id complet ; d'où « no jobs yet » et « wrote nothing » au lieu des vrais
résultats. Le workflow complète désormais l'id et liste tous les jobs de
l'équipe. Retesté sur le stockage simulé (id court et id complet).

## 2026-11-22 — Premier job GPU : bloqué à l'extraction, tué à 1 h

**Constat** (log complet récupéré par le workflow « HABS results ») : le job
`20261122T003121-0fcdc8` a démarré à 00:36 sur une H100 NVL (40 CPU,
`cuda: true`), a extrait **une seule séance en une heure**, puis a été tué
par la plateforme (`MaxWallClockTimeExceeded`, 1:00:57). Un job tué ne garde
rien : `out/` est vide. 1,0 h GPU consommée pour rien.

**Cause probable** : l'extraction lançait un pool de processus par *fork*
depuis un parent qui venait de charger torch et d'initialiser CUDA (pour
afficher le nom du GPU) ; chaque processus utilisait en plus tous les cœurs
pour ses calculs (40 × 40 threads). Le Mac extrait les 590 séances en 18 min
avec un seul processus : l'extraction n'était pas lente, elle était bloquée.

**Correctifs** (`reid/platform.py`) :
- chaque morceau d'extraction (cache features et cache brut, `workers`
  morceaux chacun) est un processus `scripts/reid_extract.py` indépendant, sans
  fork, avec un seul thread de calcul ; un log par morceau dans `out/logs/` ;
- les groupes de modèles se partagent les CPU (`OMP_NUM_THREADS` = CPU /
  groupes) ;
- limite interne `deadline_min` (52 min dans `reid_job.yaml`) : à l'échéance,
  ce qui tourne encore est arrêté, `job.json` est écrit quand même et les
  fichiers de résultats des modèles finis sont conservés ; les morceaux
  interrompus remontent ce qu'ils ont extrait.

**Tests** :
- 2 tests (`tests/reid/test_platform.py`) : lecture des compteurs, arrêt à
  l'échéance d'un processus qui dort, codes de sortie. Le premier a trouvé un
  bug du correctif lui-même (découpage de la ligne au mauvais `": "`) ;
- job complet en local sur les vraies données (18 CPU, caches vides) :
  limite de 1 min respectée (60,1 s, 358 séances extraites, rapport écrit) ;
  sans limite, extraction des deux caches en 105 s (590 + 590, aucun échec),
  puis deux groupes en parallèle : `fuse_ref_lda3_s0` 0,827 [0,774-0,880] et
  `fuse_lda3_resp_s0` 0,851 [0,803-0,899], chance 0,024, identiques aux runs
  précédents ; total 3 min 42 s ;
- suite complète : 54 tests passent, ruff propre.

**À surveiller au prochain job** : durée de l'entraînement des encodeurs sur
H100 (≈ 40 min par graine sur le Mac). Si les 3 graines ne tiennent pas dans
52 min, les modèles finis sont gardés et on répartit le reste sur un 2e job.

## 2026-11-22 — Découper le travail GPU en jobs de moins d'une heure

Un job ne reçoit aucun paramètre : il exécute le commit soumis. Pour lancer des
morceaux différents sans un commit sur main par job :
- `reid_job.yaml` décrit des **parts** (`all` : les 3 graines en 6 processus ;
  `s0`, `s1`, `s2` : une graine en 2 processus, fusions LDA d'un côté,
  fusions à encodeurs de l'autre) ; `part: all` par défaut ;
- `reid/platform.py` (`select_part`) exécute la part écrite dans
  `reid_job_part` si ce fichier existe, sinon `part` ;
- nouveau workflow `.github/workflows/reid_gpu.yml` (« reid GPU », hors reid/,
  signalé ; `submit.yml` intact) : champ `part`, écrit `reid_job_part` dans un
  commit fait sur la machine GitHub seulement (jamais poussé ; `habs submit`
  envoie `git archive HEAD`), soumet, suit le job puis joint ses résultats en
  artefact (sans les `failures_*.csv`). `reid_job_part` est ignoré par git.

Tests : 2 de plus (choix de la part par fichier ou par défaut, part inconnue
refusée ; tous les modèles cités dans les parts existent). L'étape du
workflow a été exécutée telle quelle sur des clones jetables : part valide
committée et présente dans l'archive, part inconnue et nom invalide refusés.
56 tests passent.

## 2026-11-23 — Premier job GPU réussi : fusions reproduites sur H100

**Job** `20261123T151528-d48999`, part `all` (3 graines, 6 processus sur une
H100 NVL, 40 CPU). Extraction des deux caches : 590 + 590 séances, aucun
échec, **130 s** (le premier job : une séance en une heure). Total
**31 min 49 s**, 6 codes de sortie à 0. Encodeur EEG : ~215 s par pli à 6
processus sur le GPU, contre ~380 s seul sur le Mac. Fichiers de résultats et
`job.json` dans `results/gpu/20261123T151528-d48999/` (pas les logs, qui
citent des participants).

**Résultats** (top-1 repos jour 1 -> jour 2, moyenne des 3 graines, chance
0,024) :

| variante | H100 | Mac |
|---|---|---|
| fusion 5 membres, poids égaux | **0,952** | 0,958 |
| fusion 5 membres, poids réglés | 0,946 | 0,936 |
| LDA EEG + LDA battement + enc. respiration | 0,915 | 0,902 |
| 3 encodeurs, poids égaux | 0,894 | 0,891 |
| 3 encodeurs, poids réglés | 0,891 | 0,886 |
| LDA3 + enc. respiration | 0,870 | 0,861 |
| référence LDA3 (graine 0) | 0,827 [0,774-0,880] | 0,827 |

Par modèle, les écarts H100 - Mac vont de -0,024 à +0,029, toujours dans les
IC à 95 % (largeur ±0,03-0,05) ; la LDA seule est identique au chiffre près.
Les écarts viennent des encodeurs (calcul GPU non déterministe, tirages
différents). Le classement des variantes ne change pas.

**Lecture** : la plateforme est utilisable ; une expérience de cette taille
(3 graines x 5 plis x 3 encodeurs) tient dans un job avec 20 min de marge.

**Prochaine étape** : pré-entraînement « world model » de l'encodeur EEG sur
l'EEG des vidéos (seulement accessible sur le GPU).

## 2026-11-23 — Modèle final, étape 4 : pré-entraînement de l'encodeur EEG sur la vidéo (code)

**Objectif** : la vidéo contient ~13 fois plus d'EEG par séance que le repos
(segment continu de ~14 min : 36 extraits de 10 s et les notations ; 596
séances, 156 Go, ~140 h d'EEG contre ~15 h de repos). Apprendre d'abord ce
qu'est l'EEG sur cette masse, puis l'identité sur le repos.

**Ce qui a été fait** :
- `reid/final/video.py` + `reid_extract.py --video` : EEG du segment vidéo
  entier, prétraité comme le cache brut (référence moyenne, 1-45 Hz, 128 Hz,
  float16), lu et filtré par morceaux de 60 s avec 2 s de contexte filtré
  *et* rééchantillonné ; `.npy` mappé en mémoire (une copie en cache disque
  pour tous les processus) + `.json` (seuil de rejet, électrodes). Aucune
  étiquette lue (ni émotion ni note).
- `reid/final/pretrain.py`, 4 objectifs sur le même encodeur (jetons
  spectraux par électrode) :
  `mae` (modèle du monde spatial : spectre de la moitié des électrodes masquée
  prédit depuis les autres), `jepa` (modèle du monde temporel : prédire, avec
  le décalage, la représentation d'un extrait 4-60 s plus loin donnée par une
  copie EMA de l'encodeur), `session` (contraste d'instance sans étiquette :
  deux extraits de la même séance), `xday` (l'objectif d'affinage, même
  personne sur un autre jour, sur la vidéo).
- **Fuite** : le pré-entraînement d'un pli ne voit que les personnes
  d'entraînement *internes* (ni test, ni validation interne qui décide de
  l'arrêt et des poids de fusion) ; testé. Mémoïsé sur disque avec verrou :
  les graines d'un job partagent le pré-entraînement de chaque pli.
- `ContrastiveModel(pretrain=...)` part des poids pré-entraînés (normalisation
  d'entrée recalculée sur le repos). `val_top1_step0` : validation interne
  avant tout affinage, pour tous les modèles (réseau aléatoire = référence).
- Le runner enregistre la config *ajustée* de chaque pli (`fold_configs` :
  validation interne, pas d'arrêt...) : les choix se font dessus.
- Plateforme : `caches` par part (`raw`, `features`, `video`), RAM et disque
  dans `job.json`. Part `pt_screen` : graine 0, encodeur EEG sans
  pré-entraînement + 4 objectifs, 5 processus ; pré-entraînement plafonné à
  240 s par pli.

**Contrôles locaux** (6 séances vidéo téléchargées pour les tests) :
électrodes dans le même ordre que le repos ; pas de saut aux jonctions des
morceaux (7,8 µV contre 6,9 en moyenne, 99e centile 13,2) ; spectre relatif
vidéo jour 1 de P001 corrélé à 0,98 avec son repos du même jour et 0,98 avec
sa vidéo du jour 2, 0,86 avec la vidéo d'une autre personne. 2,5 s et ~1 Go
par séance à l'extraction. Un pli réel de bout en bout (pré-entraînement
court) passe. 64 tests.

**Critère de choix** : moyenne sur les 5 plis de la validation interne de
l'encodeur EEG seul (`fold_configs[*].val_top1`), jamais le test.

## 2026-11-23 — Pré-entraînement vidéo, criblage 1 (GPU, graine 0)

**Job** `20261123T164554-426e24` (part `pt_screen`, H100, 338 Go de RAM) :
extraction repos brut 590 + **vidéo 596 séances, aucun échec, en 164 s** ;
5 processus ; 52 min, `jepa` et `xday` arrêtés par la limite après 4 plis
(non enregistrés ; chiffres des 3 premiers plis relevés dans le log).
Pré-entraînement : ~410 séances vidéo de ~252 personnes par pli (personnes
d'entraînement internes seulement), 3000 pas en 100-175 s (`xday` plafonné
à 240 s).

**Résultats** (validation interne de l'encodeur EEG seul, moyenne des plis ;
« départ » = avant tout affinage ; test pour information) :

| encodeur EEG | validation | départ | test |
|---|---|---|---|
| sans pré-entraînement | 0,829 | 0,579 | 0,721 [0,663-0,784] |
| `mae` | **0,835** | **0,683** | 0,731 [0,673-0,788] |
| `session` | 0,787 | 0,640 | 0,702 [0,639-0,760] |
| `jepa` (3 plis) | 0,805 (témoin 0,786) | – | – |
| `xday` (3 plis) | 0,724 (témoin 0,786) | – | – |

**Lecture** :
- La vidéo apprend quelque chose d'utile : le point de départ passe de 0,58
  (réseau aléatoire) à 0,68 (`mae`) sans avoir vu une seule étiquette.
- Mais après affinage l'écart disparaît (+0,006, très en dessous du bruit :
  ~33 personnes de validation par pli). Les modèles pré-entraînés culminent
  très tôt (pas 50-150 contre 50-450) : l'affinage à lr 1e-3 efface
  probablement le pré-entraînement.
- `xday` (identité sur la vidéo) fait pire : l'écart vidéo / repos compte
  plus que la quantité de données. `jepa` : dispersion des représentations
  faible (`z_std` 0,055 pour ~0,125 attendu) : effondrement partiel.

**Suite** : affinage à lr 3e-4 (avec un témoin sans pré-entraînement au même
lr), `jepa` complété ; deux jobs plus légers (3 et 2 processus).

## 2026-11-23 — Modèle final, étape 5 : modèle joint (fusion apprise) — négatif

**Job** `20261123T165450-12a310` (part `joint`, 3 graines, 3 processus,
27 min, codes 0). Modèle joint = 3 encodeurs + tête de fusion entraînés
ensemble (`reid/final/joint.py`).

| modèle (moyenne 3 graines, test) | joint | encodeurs séparés (job du 23/11) |
|---|---|---|
| seul | 0,808 (0,788 / 0,798 / 0,837) | 3 encodeurs fusionnés : 0,891 réglés, 0,894 égaux |
| + LDA EEG + LDA battement, poids réglés | 0,915 | 5 membres : 0,946 |
| idem, poids égaux | 0,930 | 5 membres : 0,952 |

Par pli (graine 0), le joint est sous la fusion des encodeurs séparés sur les
5 plis (0,71-0,90 contre 0,86-0,95). Sa validation interne est pourtant haute
(0,909 en moyenne, graine 0) : l'arrêt précoce sur ~33 personnes est
optimiste pour tous les modèles (encodeur EEG seul : 0,829 en validation,
0,721 au test). La validation de la fusion des encodeurs séparés n'était pas
enregistrée dans l'ancien job (avant `fold_configs`) : elle est relancée
(`joint2`) pour comparer sur le bon critère.

**Hypothèses** : un seul pas d'arrêt pour les trois branches (séparés,
l'EEG, le battement et la respiration s'arrêtent chacun au meilleur pas) ;
poids des pertes par branche trop faible. Variantes `_bw1` (branches et
fusion à poids égal, 50 % des modalités masquées) et `_bw4` (branches
dominantes), graine 0, avec la fusion des encodeurs séparés comme témoin.

## 2026-11-23 — Pré-entraînement vidéo, criblage 2a et pré-entraînement long

**Job** `20261123T175444-844f6c` (part `pt_screen2a`, 3 processus) : témoin
sans pré-entraînement à lr 3e-4 complet ; `mae` à lr 3e-4 et `jepa` encore
arrêtés à 52 min après 4 plis (log). Validation interne, plis 1-4 :

| encodeur EEG | plis 1-4 | moyenne |
|---|---|---|
| sans pré-entraînement, lr 1e-3 | 0,727 0,812 0,818 0,909 | 0,817 |
| sans pré-entraînement, lr 3e-4 | 0,727 0,812 0,879 0,848 | 0,817 (5 plis : 0,829 ; test 0,750) |
| `mae`, lr 1e-3 | 0,758 0,844 0,848 0,879 | 0,832 |
| `mae`, lr 3e-4 | 0,758 0,844 0,848 0,909 | **0,840** |
| `jepa`, lr 1e-3 | 0,667 0,719 0,818 0,879 | 0,771 |

`mae` est au-dessus ou à égalité du témoin sur chaque pli (+0,02 à +0,03),
dans le bruit mais cohérent ; `jepa` en dessous. Le taux d'affinage change peu.

**Pourquoi les jobs débordaient** : un pli avec pré-entraînement prenait
540-760 s contre 170-450 s sans, alors que le pré-entraînement lui-même dure
100-170 s. En cause : la recherche des extraits vidéo propres (seuil
crête-à-crête sur des fenêtres de 2 s tous les 0,25 s, sur 410 séances de
14 min) refaite à chaque pli et dans chaque processus.

**Corrections** :
- les débuts d'extraits propres sont calculés une fois à l'extraction
  (`_starts.npy`, identiques à un calcul à la volée : vérifié) et mémoïsés en
  mémoire sinon ; durée de préparation journalisée (`prepare_s`) ;
- `scripts/reid_pretrain.py` + groupes `["pretrain", modèle, pli]` : les
  pré-entraînements des 5 plis tournent en parallèle en début de job ; les
  processus d'affinage les retrouvent dans le mémo disque (même pli, mêmes
  personnes internes, même configuration : vérifié sur les vraies données,
  `memo: True`) ou attendent le verrou.
- Part `pt_long` : `mae` 20 000 pas (au lieu de 3 000), ≤ 21 min par pli, 5
  plis en parallèle, affiné à lr 1e-3 et 3e-4 (même pré-entraînement).

## 2026-11-23 — Pré-entraînement vidéo, criblage 2b : `jepa` et `session` à lr 3e-4

**Job** `20261123T175444-b39f24` (part `pt_screen2b`, 2 processus, encore
lancé avant la correction de la préparation : `jepa` arrêté à 52 min après 4
plis). Validation interne (~33 personnes par pli, chance ≈ 0,03) :

| encodeur EEG, affiné à lr 3e-4 | plis 1-5 | moyenne |
|---|---|---|
| sans pré-entraînement | 0,727 0,812 0,879 0,848 0,879 | 0,829 (plis 1-4 : 0,817) |
| `mae` (criblage 2a) | 0,758 0,844 0,848 0,909 – | plis 1-4 : **0,840** |
| `session` | 0,697 0,844 0,727 0,848 0,879 | 0,799 (test 0,683 [0,620 ; 0,740]) |
| `jepa` | 0,667 0,750 0,818 0,879 – | plis 1-4 : 0,778 |

Au pas 0 (avant affinage), `session` sépare déjà mieux les personnes que
l'initialisation aléatoire (0,64 contre 0,58 en moyenne), mais après
affinage il finit sous le témoin : l'invariance apprise sur la vidéo (même
séance = même personne, sans contrainte entre jours) ne se transfère pas au
repos jour 1 → jour 2. `jepa` reste sous le témoin à lr 3e-4 comme à 1e-3.
Seul `mae` reste candidat ; `pt_long` (20 000 pas) dira si un
pré-entraînement plus long l'aide.

## 2026-11-23 — Modèle joint, variantes `joint2` : toujours sous la fusion des encodeurs séparés

**Job** `20261123T182227-b10659` (part `joint2`, 3 processus, 26 min, codes
0, graine 0). Validation interne (critère de choix, ~33 personnes par pli,
chance ≈ 0,03) et test (IC 95 %, chance 0,024) :

| modèle | validation, plis 1-5 | moyenne | test top-1 |
|---|---|---|---|
| joint, branches × 0,5 (job `joint`, 3 graines) | – | 0,892 | 0,808 |
| joint `_bw1` (branches × 1, 50 % masquées) | 0,758 0,906 0,909 0,879 0,909 | 0,872 | 0,774 [0,712 ; 0,827] |
| joint `_bw4` (branches × 4) | 0,848 0,906 0,939 0,879 0,939 | 0,902 | 0,846 [0,793 ; 0,894] |
| 3 encodeurs séparés, fusion à poids égaux | 0,848 0,906 0,970 0,909 0,939 | **0,914** | **0,909** [0,865 ; 0,942] |
| 3 encodeurs séparés, poids réglés | 0,879 0,938 0,970 0,970 0,970 | 0,945 (biaisé : poids choisis sur cette validation) | 0,899 [0,856 ; 0,938] |

Plus les pertes par branche pèsent, mieux le joint fait : il se rapproche des
encodeurs séparés sans les rattraper, ni en validation ni au test. La
validation du joint est plus optimiste que celle des encodeurs séparés
(écart validation-test 0,06 contre 0,005) : un seul arrêt précoce choisi sur
la fusion, avec ~33 personnes, sur-ajuste davantage.

**Conclusion de l'étape 5** : la fusion apprise de bout en bout n'apporte rien
ici (~250 personnes d'entraînement par pli) ; le modèle final reste la fusion
de scores de membres entraînés séparément (`fuse_all5`).

## 2026-11-23 — Pré-entraînement `mae` long (20 000 pas) : moins bon que court

**Job** `20261123T193123-445824` (part `pt_long`, 35 min, codes 0). Les 5
pré-entraînements en parallèle en début de job (611 s chacun, tous retrouvés
ensuite dans le mémo : `pretrain_memo: True`), puis l'affinage à deux taux.
Validation interne (~33 personnes par pli, chance ≈ 0,03) :

| encodeur EEG | validation, plis 1-5 | moyenne | pas 0 | test top-1 |
|---|---|---|---|---|
| sans pré-entraînement, lr 1e-3 | 0,727 0,812 0,818 0,909 0,879 | 0,829 | 0,579 | 0,721 |
| `mae` 3 000 pas, lr 1e-3 (criblage 1) | 0,758 0,844 0,848 0,879 0,848 | **0,835** | 0,683 | 0,731 |
| `mae` 20 000 pas, lr 1e-3 | 0,697 0,781 0,848 0,848 0,818 | 0,798 | 0,652 | 0,736 [0,678 ; 0,793] |
| `mae` 20 000 pas, lr 3e-4 | 0,727 0,781 0,848 0,879 0,879 | 0,823 | 0,652 | 0,688 [0,630 ; 0,750] |

Pré-entraîner plus longtemps fait baisser la séparation des personnes au
pas 0 (0,652 contre 0,683) et la validation après affinage : la
reconstruction d'électrodes masquées apprend au-delà de ce qui sert
l'identité. Bilan des criblages : seul `mae` 3 000 pas, lr 1e-3 est (à peine)
au-dessus du témoin en validation, +0,006, bien dans le bruit.

**Dernier test de l'étape 4** : remplacer l'encodeur EEG de `fuse_all5` par
cet encodeur pré-entraîné (membre `enc_eeg_pt`, fusions `fuse_all5_pt` et
`_pt_eq`), 3 graines, avec `fuse_all5` relancé dans le même job pour avoir sa
validation (part `pt_fuse`). Critère : validation interne de la fusion.

## 2026-11-23 — Fusion avec l'encodeur EEG pré-entraîné : aucun gain, étape 4 close (négatif)

**Job** `20261123T222317-55b902` (part `pt_fuse`, 39 min, 11 processus,
codes 0). `fuse_all5` et `fuse_all5_pt` (encodeur EEG pré-entraîné `mae`
3 000 pas sur l'EEG vidéo des personnes d'entraînement interne), 3 graines,
même job. Moyennes sur 3 graines ; validation interne = moyenne des 5 plis
(~33 personnes par pli) ; test : top-1 poolé, IC 95 % par graine en
annexe des JSON, chance 0,024.

| fusion | validation, poids égaux | validation, poids réglés* | test, poids égaux | test, poids réglés |
|---|---|---|---|---|
| `fuse_all5` (EEG sans pré-entraînement) | **0,941** | 0,971 | **0,950** (0,952 / 0,947 / 0,952) | 0,937 (0,952 / 0,913 / 0,947) |
| `fuse_all5_pt` (EEG pré-entraîné) | 0,939 | 0,972 | 0,949 (0,957 / 0,957 / 0,933) | 0,934 (0,938 / 0,942 / 0,923) |

\* biaisée vers le haut : les poids sont choisis sur cette même validation.

Écarts de 0,001-0,003, dans le bruit, dans les deux sens. Le
pré-entraînement de l'encodeur EEG sur ~410 séances vidéo de 14 min
n'améliore ni l'encodeur seul de façon nette (+0,006 en validation) ni la
fusion. `fuse_all5_s1` (poids réglés) donne 0,913 ici contre 0,942 au job du
23/11 : l'entraînement GPU n'est pas déterministe d'un job à l'autre, ce qui
rappelle que ±0,03 entre deux runs isolés n'est pas un signal.

**Bilan des étapes 4 et 5** : ni le pré-entraînement « world model » sur la
vidéo, ni la fusion apprise de bout en bout ne battent le modèle final
actuel, `fuse_all5_eq` (2 LDA + 3 encodeurs entraînés séparément, poids
égaux) : 0,950 en test sur 3 graines (chance 0,024). Jobs GPU mis en pause.

---

## 2026-11-24 — ECG de Tanasković et al. : protocole d'identification (code)

**Objectif** : reproduire l'identification par forêt aléatoire de Tanasković
et al. 2025 (arXiv 2510.19775) sur l'ECG du repos, d'abord dans leurs
conditions (un seul enregistrement par personne), puis entre deux jours.

**Ce qui a été fait** : `scripts/ecg_tanaskovic_eval.py`, lancé par le job
`ecg_tk_eval` (`reid_job.yaml`) après l'extraction de l'étape précédente
(un job ne lit pas la sortie d'un autre : l'extraction est refaite, ~2 min).
Seul un JSON agrégé sort (`out_dir/runs`), sans identifiant.

**Choix et pourquoi** :
- modèle du papier : `RandomForestClassifier` par défaut (pas de réglage,
  comme les auteurs), une classe par personne, caractéristiques brutes
  (intervalles corrigés par Bazett) ;
- A1 : split aléatoire stratifié 33 % (celui du papier, optimiste car des
  gabarits voisins tombent des deux côtés) ; A2 : dernier tiers de chaque
  bloc en test, un gabarit d'écart (contrôle de fuite) ; A3 : yeux fermés →
  yeux ouverts et inverse (analogue de leur test baseline → colère) ;
  chaque fois sur le jour 1 et sur le jour 2 séparément ;
- B : jour 1 → jour 2 et inverse (absent du papier), par gabarit et par
  séance (probabilités moyennées sur la séance, top-1/top-5/MRR, IC bootstrap
  sur les personnes) ; B42 : galeries aléatoires de 42 personnes, pour
  comparer au leaderboard (b1_ecg_beat 0,60, démographie 0,71) ;
- jeux de caractéristiques : les 16, le sous-ensemble de 8 du papier, et les
  16 avec amplitudes et pentes divisées par RQ_amp (garde-fou contre un gain
  d'électrode différent d'un jour à l'autre, variante à nous).

**Différences avec le papier à garder en tête** : leur dérivation II contre
notre dérivation sous-claviculaire (onde T souvent inversée) ; deux segments
de 2 min (18 gabarits par personne) contre 30 s + 60 s ici (~3 + 7) ; leurs
métriques ne précisent pas macro ou pondérée (macro ici, classes presque
équilibrées).

**Testé** : données synthétiques (60 personnes, deux jours) et job complet
en local sur `sample/` (une personne : évaluations sautées, JSON écrit).

**Prochaine étape** : job GPU `ecg_tk_eval`.

---

## 2026-11-24 — Viser au-delà de 0,95 : scores des membres enregistrés pour fusionner hors ligne

Toutes les pistes restantes pour dépasser `fuse_all5_eq` (0,950) sont des
façons de combiner les membres : ensemble de graines (la variation entre
graines, 0,91-0,95 au test, suggère qu'en moyenner plusieurs aide),
normalisation des scores, rangs plutôt que z-scores, autres jeux de membres
(LDA à 3 signaux, encodeur EEG pré-entraîné). Plutôt qu'un job GPU par
variante, `ScoreFusion` enregistre, si `REID_SCORES` est défini (dossier
`scores/` du job), les matrices de scores brutes de chaque membre en
validation interne et au test, avec l'indice de la bonne correspondance et
sans identifiant de participant (`<fusion>_<pli>_{val,test}.npz`, pli = hash
de l'ensemble d'entraînement, identique entre graines). Les variantes sont
ensuite comparées hors ligne, choisies sur la validation interne seule, et
le test n'est lu qu'une fois pour la variante retenue.

Parts `dump_a` (LDA EEG, LDA battement, LDA 3 signaux, 3 encodeurs ; 5
graines) et `dump_b` (encodeur EEG pré-entraîné `mae`, 5 graines).

## 2026-11-24 — Ensemble de graines : 0,966 au test (premier gain au-delà de 0,95)

**Job** `20261124T134720-d511ae` (part `dump_a`, 37 min, codes 0) : LDA EEG,
LDA battement, LDA 3 signaux et les 3 encodeurs pour 5 graines, scores
enregistrés (`results/gpu/<job>/scores/`, 1,7 Mo, sans identifiant).
Variantes comparées hors ligne (`scripts/reid_offline_fusion.py`,
tableau complet : `offline_fusion.json`). Validation interne poolée sur les
5 plis (165 personnes ; 1 personne = 0,006) ; test : 208 personnes, chance
0,024.

| fusion (poids égaux, z-score par sonde) | validation top-1 | MRR | test top-1 [IC 95 %] |
|---|---|---|---|
| `all5`, une graine (moyenne des 5 graines) | 0,945 | 0,963 | 0,954 (9-11 erreurs sur 208) |
| `all5`, encodeurs moyennés sur 3 graines | **0,957** | 0,971 | **0,966** [0,938 ; 0,986] (7 erreurs) |
| `all5`, encodeurs moyennés sur 5 graines | 0,951 | 0,969 | 0,966 [0,938 ; 0,986] |
| + LDA 3 signaux (6e membre), 5 graines | 0,927 | 0,955 | 0,966 |
| 3 encodeurs seuls, 5 graines | 0,939 | 0,958 | 0,933 |
| normalisation par rangs (au lieu du z-score) | 0,88-0,92 | – | 0,86-0,91 |

Choix sur la validation : ensemble de graines, poids égaux, z-score. Écart
apparié au test avec la moyenne des graines seules : +0,0125 [+0,005 ;
+0,021] (bootstrap sur les personnes) : petit mais net. La LDA 3 signaux
n'ajoute rien ; le rang perd l'information d'écart ; des poids réglés sur la
validation poolée y gagnent ~0,006-0,012 (biaisé) sans gain au test.

Normalisation « dual » (z-score aussi par entrée de galerie sur toutes les
sondes) : +0,006-0,009 en validation, même test ; transductive (elle utilise
les autres sondes), donc écartée du modèle principal, comme le Hungarian
(0,976-0,990, rapporté à part).

**Suite** : `dump_b` (encodeur EEG pré-entraîné, 5 graines) ajouté à
l'ensemble EEG, et un modèle enregistrable `fuse_all5_ens` (ensemble de
graines dans `ScoreFusion`).

## 2026-11-24 — Ensemble de graines : plafond à 0,966 ; l'encodeur pré-entraîné n'aide pas

**Jobs** `20261124T134720-dbc023` (`dump_b` : encodeur EEG pré-entraîné
`mae`, 5 graines, 29 min) et `20261124T143623-24b2b5` (`dump_c` : `dump_a`
pour les graines 5-9, 38 min), codes 0. Fusion hors ligne, poids égaux,
z-score ; validation interne poolée (165 personnes), test (208, chance 0,024) :

| fusion | validation | test top-1 [IC 95 %] |
|---|---|---|
| `all5`, une graine (moyenne de 10 graines) | 0,947 | 0,952 (0,942-0,962 selon la graine) |
| `all5`, ensemble de 3 graines | **0,957** | **0,966** [0,938 ; 0,986] |
| `all5`, ensemble de 5 graines | 0,951 | 0,966 |
| `all5`, ensemble de 10 graines | **0,957** | 0,966 |
| `all5`, 3 graines, EEG + EEG pré-entraîné dans le même membre | 0,945 | 0,971 [0,947 ; 0,990] |
| `all5`, 5 graines, EEG + EEG pré-entraîné | 0,945 | 0,966 |
| 3 encodeurs seuls, 10 graines | 0,939 | 0,947 |

Le gain de l'ensemble est acquis dès 3 graines et plafonne (7 erreurs sur
208 à 3, 5 et 10 graines) : la variance entre graines est absorbée, et les
erreurs restantes sont des personnes dont un ou deux signaux changent d'un
jour à l'autre (ex. : le bon candidat classé 38e/41 par les deux membres ECG
mais 1er par l'EEG et la respiration). Ajouter l'encodeur pré-entraîné baisse
la validation (0,945) : écarté (le 0,971 au test d'une variante non choisie
n'est pas retenu). Règles de fusion robustes (z-scores écrêtés, moyenne
tronquée, médiane) : rien sur l'ensemble, médiane nettement moins bonne.

**Modèle final retenu** : `all5` avec encodeurs moyennés sur les graines
(choix sur validation : 3 et 10 graines à égalité, 0,957 ; 10 graines
retenues, la plus stable), test **0,966** [0,938 ; 0,986], +0,014 sur une
graine seule. Reproductible hors ligne depuis les scores commités
(`results/gpu/20261124T*/scores`, `scripts/reid_offline_fusion.py`).

## 2026-11-24 — Données complémentaires : la vidéo des mêmes séances (code)

Autorisé : utiliser, pour identifier une séance de repos, les autres tâches
enregistrées le même jour. La tâche artefact n'existe presque pas au jour 2
(32 séances sur 276, contre 190 au jour 1) : inutile pour jour 1 → jour 2.
La vidéo existe aux deux jours pour presque tout le monde (292 / 276) et
dure ~14 min, contre ~1,5 min de repos.

- `reid/final/raw.py` : la tâche vidéo dans le cache brut, au même format
  que le repos (EEG, battements ECG, respiration), un seul segment `video` du
  début du premier extrait à la fin du dernier (notations comprises), EEG lu
  et filtré par tranches de 60 s. P001 jour 1 : 14,3 min, 1 243 battements,
  1,5 s d'extraction.
- `TaskView` (`reid/final/fusion.py`) : membre de fusion qui lit la vidéo de
  la même séance ; la fusion garde une ligne par séance de repos, donc les
  mêmes 208 sondes de test. Entraîné sur les vidéos des personnes
  d'entraînement avec les personnes de validation du découpage du repos
  (`inner_split(..., val_people)`), pour que sa validation soit alignée sur
  celle des autres membres ; une séance sans vidéo donne des scores
  manquants, neutres après `znorm` (qui ignore désormais les manquants au
  lieu de les compter comme 0).
- Poules d'extraits mémoïsées par processus (`_pool`), plateforme :
  `feature_tasks` pour n'extraire les caractéristiques LDA que du repos.
- Membres `enc_{eeg,ecg_beat,resp}_vid`, part `dump_v` (5 graines), fusion
  hors ligne avec les scores de repos de `dump_a` (mêmes plis, mêmes sondes).

## 2026-11-24 — Vidéo des mêmes séances : 0,976 au test

**Job** `20261124T223621-74a207` (part `dump_v`, 52 min ; extraction brute
repos + vidéo 240 s ; graine 3 arrêtée à 52 min après 4 plis, donc exclue).
Encodeurs vidéo seuls, validation interne moyenne par pli : EEG 0,70-0,84,
respiration 0,64-0,70 (au repos : ~0,45 ; 14 min de respiration au lieu de
1,5), battement 0,52-0,72. Aucune sonde de test sans vidéo.

Fusion hors ligne avec les scores de repos (`dump_a`, `dump_c`), poids
égaux, z-score ; validation poolée (165 personnes), test (208, chance 0,024) :

| fusion | validation | MRR | test top-1 [IC 95 %] |
|---|---|---|---|
| repos `all5`, ensemble de 10 graines (modèle précédent) | 0,957 | 0,972 | 0,966 [0,938 ; 0,986] |
| vidéo seule, 3 encodeurs, 4 graines | 0,927 | 0,957 | 0,947 [0,913 ; 0,971] |
| repos `all5` + EEG vidéo | 0,957 | 0,974 | 0,971 |
| repos et vidéo moyennés par signal (`all5 x vid`), 4-5 graines | **0,970** | 0,980 | 0,971 [0,947 ; 0,990] |
| repos `all5` + 3 encodeurs vidéo (8 membres), 4-5 graines | **0,970** | **0,981** | **0,976** [0,952 ; 0,995] |

Choix sur la validation (top-1 puis MRR) : 8 membres. Écart apparié avec le
modèle précédent : +0,0096 [0,000 ; +0,024], 2 erreurs corrigées, aucune
créée (5 erreurs sur 208). Hungarian 0,990.

## 2026-11-25 — LDA sur la vidéo ; plafond de la validation atteint (~0,97-0,98)

**Job** `20261124T234226-eb178c` (part `dump_w`, 52 min ; extraction
caractéristiques + brut, repos + vidéo : 552 s ; graine vidéo 3 de nouveau
arrêtée à 52 min, graines 5 et 6 complètes). LDA sur les caractéristiques
vidéo, validation interne par pli : EEG 0,76-0,94, battement 0,73-0,91
(14 min de battements contre 1,5 min), respiration 0,12-0,27 (statistiques de
respiration : faibles, comme au repos). LDA vidéo seules (3, poids égaux) :
0,933 [0,899 ; 0,962] au test.

Fusion hors ligne, poids égaux, z-score ; validation poolée (164 sondes) :

| fusion | validation | MRR | test top-1 [IC 95 %] |
|---|---|---|---|
| repos `all5`, 10 graines | 0,957 | 0,972 | 0,966 [0,938 ; 0,986] |
| repos + 3 encodeurs vidéo, 4-5 graines | 0,970 | 0,981 | 0,976 [0,952 ; 0,995] |
| vidéo seule : 3 encodeurs + 3 LDA | **0,976** | 0,9837 | 0,966 [0,938 ; 0,986] |
| repos + 3 encodeurs vidéo + 3 LDA vidéo (11 membres), 10 graines | **0,976** | 0,9837 | 0,971 [0,947 ; 0,990] |
| idem, 5 graines | **0,976** | 0,9835 | 0,976 [0,952 ; 0,995] |

La validation ne départage plus : 4 erreurs sur 164 pour toutes les
variantes avec la vidéo et ses LDA, écarts de MRR de 1e-4. Au test, ces
variantes à égalité donnent 0,966-0,976 (5 à 7 erreurs sur 208) : c'est la
résolution du protocole (une personne = 0,005), pas une différence de
modèle. Plutôt qu'un départage au bruit, le modèle retenu est fixé sans choix
parmi les égalités : **tous les membres, toutes les graines** (repos `all5`
+ 3 encodeurs vidéo + 3 LDA vidéo, 10 graines au repos et 6 en vidéo),
**0,971 [0,947 ; 0,990]** au test, +0,005 apparié sur le modèle repos seul
(1 erreur corrigée, aucune créée). Hungarian (appariement un à un,
transductif, rapporté à part) : 1,000.

**Bilan de la journée** : repos seul, une graine 0,952 → ensemble de graines
0,966 → + vidéo des mêmes séances 0,971-0,976. Les gains suivants ne sont plus
mesurables avec ~165 personnes de validation et 208 de test.

## 2026-11-25 — Personne absente au jour 1 (ensemble ouvert) ; figures pour les slides

**Question** : si la personne sondée au jour 2 n'a pas été enregistrée au
jour 1, voit-on qu'aucune personne de la galerie ne correspond ?

**Méthode** (`scripts/reid_open_set.py`, `tests/reid/test_open_set.py`) :
- *Simulation sur le modèle retenu* (11 membres, toutes les graines, scores
  commités) : chaque sonde est jouée deux fois, avec puis sans sa séance du
  jour 1 dans la galerie. Sans elle, la case est exclue de toutes les
  normalisations (membre et graines), comme si elle n'avait jamais été là.
  Statistique : meilleur score fusionné (z), écart entre les deux meilleurs,
  ou nombre de juges d'accord avec le choix final.
- Seuil fixé sur la validation interne (164 personnes), lu au test (208).
  DIR = présente, classée première et au-dessus du seuil ; FPIR = absente et
  au-dessus du seuil. IC par bootstrap sur les personnes.
- *Vraies personnes absentes* : les 61 personnes qui n'ont que le jour 2
  (distracteurs de leur pli) sondées contre la galerie jour 1 du pli, avec les
  deux LDA du repos (seuls membres calculables en local).

**Résultats** (test, 208 personnes ; `results/open_set.json`) :

| critère | AUC présente / absente | seuil « ≤ 1 % d'absents » (val.) : DIR / FPIR au test | seuil « ≤ 5 % » : DIR / FPIR |
|---|---|---|---|
| meilleur score | **0,972** [0,957 ; 0,985] | **0,865** [0,817 ; 0,914] / **0,019** [0,005 ; 0,038] | 0,913 / 0,082 |
| écart 1er - 2e | 0,965 | 0,726 / 0,005 | 0,851 / 0,063 |
| vote des juges | 0,966 | 0,755 / 0,014 (≥ 6 juges) | 0,933 / 0,154 (≥ 4) |

En ensemble fermé, le même modèle est à 0,971 : exiger un score au-dessus du
seuil coûte 0,05 à 0,10 de personnes présentes rejetées, pour 2 à 8 %
d'absents acceptés à tort. Chaque juge seul est bien plus faible (AUC
0,46-0,83) : la fusion sert aussi à détecter l'absence.

Vraies personnes absentes (LDA repos EEG + battement, top-1 fermé 0,870) :
meilleur score 1,77 ± 0,47 contre 1,75 ± 0,41 pour les absents simulés
(présents : 2,87 ± 0,78) ; AUC 0,873 (réels) contre 0,882 (simulés). La
simulation représente donc bien une vraie personne absente.

**Lecture** : oui, on voit en général qu'aucune personne ne correspond. Le
meilleur score fusionné suffit, sans modèle supplémentaire. Le seuil est un
compromis à choisir selon l'usage : à 2 % de fausses correspondances, 13 %
des personnes présentes sont déclarées « inconnues ». Les galeries ne font que
44 personnes ; avec une galerie plus grande, le meilleur score d'un absent
monte (plus d'occasions de ressemblance), donc le seuil serait à refixer.

**Figures pour les slides** (`scripts/reid_slide_figures.py`,
`results/figures/slides/`, données réelles, personnes nommées A/B/C, aucun
identifiant) :
- 01 : signaux de trois personnes aux deux jours ;
- 02 : fenêtres EEG avant / après LDA (t-SNE) ;
- 03 : schéma de l'entraînement contrastif, avec de vrais battements ;
- 04 : réseau EEG entraîné en local (CPU, pli 0, réglages du modèle final) :
  courbes de perte et de validation, matrices de similarité avant / après
  (28/41 → 34/41 au test du pli ; la validation plafonne dès le pas 50 alors
  que la perte continue de baisser : c'est l'arrêt précoce qui choisit le pas) ;
- 05 : matrices de scores de 4 juges et de la fusion (un pli de test) ;
- 06 : qui se trompe sur qui, et top-1 de chaque juge seul contre la fusion ;
- 07 : progression 0,952 → 0,966 → 0,971 ;
- 08 / 09 : personne absente (ci-dessus).

---

## 2026-11-24 — ECG de Tanasković : premiers résultats (GPU) et protocole corrigé

**Job** `20261124T100221-43af76` (part `ecg_tk_eval`, 4 min, commit
`5cdd8e1`). 7 362 gabarits avec points caractéristiques, 352 personnes,
203 avec les deux jours. Forêt aléatoire par défaut, 16 caractéristiques :

| protocole | jour 1 | jour 2 |
|---|---|---|
| A1 split aléatoire 33 % (papier) | 0,88 | 0,81 |
| A2 dernier tiers de chaque bloc | 0,85 | 0,80 |
| A3 yeux fermés → ouverts | 0,81 | 0,75 |
| B jour 1 → jour 2, séance, 203 personnes | 0,19 [0,13-0,24] | |
| B42 galeries de 42 | 0,31 | |

Sous-ensemble de 8 du papier : 0,83 en A1 (papier : 97 %). Amplitudes / RQ :
0,70 en A1, 0,20 en B.

**Lecture** : reproduction partielle sur un jour (0,88 contre 97-99 %) ;
effondrement entre deux jours, sous `b1_ecg_beat` (0,60) et la démographie
(0,71) à galerie égale.

**Défauts relevés dans le protocole et corrigés** :
- A2 découpait chaque bloc séparément : la fin du bloc yeux ouverts (test)
  précède le bloc yeux fermés (entraînement). Ajout d'`A2_strict` : dernier
  tiers de la séance en test, tout ce qui précède en entraînement, ordre
  vérifié dans le code (`check_forward`).
- A3 yeux fermés → ouverts et B jour 2 → jour 1 entraînent sur des données
  postérieures au test : marqués `backward`, gardés comme contrôle de
  symétrie ; ajout d'A3 yeux ouverts → fermés (`forward`).
- Égalités de scores comptées au rang moyen (un score constant ne donnait
  pas le hasard) : départage en espérance, comme `reid.eval`.

**Ajouts** : normalisation par jour (`*_zday`, z-score de chaque
caractéristique sur toutes les personnes d'un jour, sans étiquette ; un
z-score global ne change rien à une forêt aléatoire, vérifié) ; baselines
internes : étiquettes mélangées, RR seul, `B_folds` (galeries = plis de
`results/splits/folds.json`, comparables au leaderboard) et `LDA_folds`
(même recette que `b3_lda`, apprise sur les autres personnes).

**Ajouts (même jour, après discussion des hypothèses)** :
- second segment façon papier (baseline → colère) : `--task anger` de
  `scripts/ecg_tanaskovic_extract.py`, un gabarit par vidéo de colère
  (`emotion_label == "colere"` des `metadata.json`, 3 vidéos de 10 s par
  séance) : les 10 premiers battements dont le pic R tombe dans l'essai,
  essai ± 5 s lu seul (lecture paresseuse du BDF), seuil de Pan-Tompkins
  calculé sur ces 20 s. Moins de 10 battements (FC < ~60 bpm) : pas de
  gabarit. Le papier en a 9 par segment de 2 min ; ici 3 au mieux.
- protocoles C (un jour) : `C_pooled` (repos + colère, split aléatoire
  stratifié 33 %, le split du papier sur ses deux segments),
  `C_rest_to_anger`, `C_anger_to_rest` ;
- métriques pondérées (précision, rappel, F1) en plus des macro ;
- normalisation par rang dans chaque jour (`all16_qday`), pour B.
Testé sur données synthétiques et sur un faux enregistrement vidéo fait du
BDF de repos de P001.

---

## 2026-11-26 — ECG de Tanasković : colère, normalisations, et forme complète du battement (code)

**Job** `20261125T210820-71e09b` (part `ecg_tk_eval`, 13 min, commit
`5a5014d`), résultats dans `results/gpu/`. Colère : 2 208 gabarits valides,
547 séances. Forêt, 16 caractéristiques : A2_strict 0,87 (A1 0,88) ; repos +
colère mélangés 0,86 ; repos → colère 0,64 (jour 1) ; jour 1 → jour 2 sur
les plis du leaderboard 0,31 (forêt) et 0,31 (LDA) ; meilleure variante :
rangs par jour + LDA 0,41 [0,35-0,48] ; z-score par jour + forêt 0,06 ;
étiquettes mélangées 0,010 (hasard 0,005). Lecture : la perte entre jours
vient des caractéristiques, pas du classifieur ; l'effet de la colère est
confondu avec le temps écoulé et l'activité.

**Ajout** : la forme complète du gabarit (-250/+500 ms, 75 points, un toutes
les 10 ms) est maintenant écrite par l'extraction (`beat_00`..`beat_74`,
repos et colère), et évaluée avec la même forêt : `beat` (amplitudes
brutes), `beat_z` (chaque gabarit centré-réduit : la forme seule, comme
`b1_ecg_beat`), `beat_z_all16` (forme + 16 caractéristiques). Mêmes
protocoles A, C, B, B_folds, LDA_folds. Testé sur données synthétiques et
sur le faux enregistrement vidéo (P001).

---

## 2026-11-26 — ECG de Tanasković : forme complète du battement ; rang 5 partout (code)

**Job** `20261125T231620-25b3ce` (part `ecg_tk_eval`, 17 min, commit
`28a62c9`), résultats dans `results/gpu/`. Même forêt, mêmes gabarits :

| valeurs | A1 jour 1 | repos → colère j1 | forêt plis r1 / r5 | LDA plis r1 / r5 |
|---|---|---|---|---|
| 16 caractéristiques | 0,88 | 0,64 | 0,31 / 0,59 | 0,31 / 0,57 |
| forme, amplitudes réelles | 0,92 | 0,78 | 0,47 / 0,67 | 0,55 / 0,72 |
| forme seule (centrée-réduite) | 0,84 | 0,76 | 0,49 / 0,70 | 0,56 / 0,73 |
| forme seule + 16 | 0,93 | 0,80 | 0,51 / 0,70 | 0,60 / 0,73 |

Lecture : les 16 caractéristiques perdent une bonne part de l'identité
(environ un quart de l'importance de la forêt sur la forme est dans la zone
de l'onde P, non décrite par les 16) ; la LDA dépasse la forêt sur la forme ;
l'amplitude aide dans la séance mais pas entre deux jours. Meilleur résultat
(0,60) sous la démographie (0,71) et la LDA de la forme moyenne du
leaderboard (0,69).

**Ajout** : rang 1 et rang 5 par séance (`session_top1`, `session_top5`,
`chance_top5`) pour tous les protocoles, y compris sur un jour (A1-A3, C),
où la « séance testée » est l'ensemble des gabarits de test de la personne.

## 2026-12-01 — Figures des slides en anglais ; graphiques des slides baselines et modèle final

Le deck est en anglais : toutes les figures de `results/figures/slides/` sont
refaites en anglais (mêmes données, noms de fichiers anglais, les versions
françaises sont retirées). Ajouts, aux couleurs du deck :
- 10 : deux juges seuls (27/44 et 34/44) puis la moyenne des 11 juges (43/44),
  au format du cadre figure des slides méthode ;
- 11 : baselines, rang 1 / rang 5 (hasard 2,4 / 12,0 ; covariances 51,9 /
  80,3 ; spectres 65,9 / 86,1 ; âge + sexe 71,3 / 99,6 ; LDA EEG 78,4 / 90,9 ;
  LDA tous signaux 82,7 / 95,2) ;
- 12 : modèle final dans la même échelle (3 réseaux, un entraînement : 89,9 /
  97,0 ; 5 juges, un entraînement : 95,2 / 98,6 ; + 10 entraînements : 96,6 /
  98,6 ; 11 juges : 97,1 / 99,5).

Rangs 5 calculés sur les scores commités (mêmes 208 sondes, galeries de 40-44).

## 2026-12-06 — Papier court (4 pages) pour le rendu écrit

Consigne du hackathon : un PDF façon article (résumé, introduction, méthodes,
résultats, discussion, au moins deux figures). Rédigé en anglais, A4 sur deux
colonnes, 4 pages : `docs/paper/paper.pdf`, construit par
`docs/paper/build_paper.py` (reportlab + pyphen, hors `requirements.txt`, Times
New Roman de macOS). Place laissée pour les noms (`AUTHORS`), logo public
HABS × Paris-Saclay du site du hackathon.

- Figures : `scripts/reid_paper_figures.py` → `results/figures/paper/`
  (fig. 1 : schéma du modèle final avec le rang 1 de chaque juge seul ;
  fig. 2 : qui se trompe sur qui ; fig. 3 : toutes les méthodes sur le même
  test, taille de galerie, personne absente). Tous les chiffres calculés sont
  dans `numbers.json` (agrégats seuls).
- Correctif de comptage pour les juges seuls : une sonde sans score pour sa
  bonne correspondance (scores manquants) compte comme une erreur, ex æquo
  comptés à moitié. Réseau battement au repos 0,716 (et non 0,731 avec le
  comptage naïf), cohérent avec les slides.
- Courbe de taille de galerie du modèle final (sous-galeries tirées dans les
  plis de test) : 99,3 % à 5 personnes, 98,7 % à 10, 97,7 % à 25, 97,2 % à 40,
  contre 96 → 72 % pour le contrôle âge + sexe.
- Tableau 2 : les reproductions de l'équipe (régression logistique, Demuru &
  Fraschini, Benchetrit, Tanasković) avec leurs galeries (179-218 personnes),
  signalées comme non comparables aux galeries de 40-44.
- Réserve écrite dans le papier : le choix des poids égaux de la première
  fusion à 5 juges a été fait en voyant le test ; la variante réglée fixée
  d'avance donne 0,936.

## 2026-12-06 — Version LaTeX du papier pour Overleaf

- `docs/paper/overleaf/` : `main.tex` (pdfLaTeX, extarticle 9 pt, deux
  colonnes, Times via newtx) et `figures/` (fig. 1-3 et logo), même texte que
  `build_paper.py`, converti automatiquement puis relu (citations en `\cite`,
  renvois aux figures et tableaux en `\ref`).
- Pas de LaTeX sur la machine : non compilé localement, la compilation se fait
  sur Overleaf. LaTeX numérote les flottants dans l'ordre de placement, donc
  les numéros peuvent différer de la version reportlab (les renvois suivent).
- Désormais, `main.tex` est la source à modifier, `build_paper.py` n'est plus
  synchronisé.

## 2026-12-13 — Schéma des trois réseaux (slides)

- `scripts/reid_network_diagram.py` → `results/figures/slides/13_networks_en.png` :
  une ligne par réseau (EEG, battement, respiration), de l'entrée à l'empreinte
  de 64 valeurs, avec les couches et tailles de `reid.final.encoders` et
  `reid.final.crops` (réglages par défaut, ceux de tous les membres finaux).
- Paramètres comptés sur les modules : EEG 81k, battement 87k, respiration 73k.
- Les petites courbes dans les boîtes d'entrée sont dessinées, pas des données.
