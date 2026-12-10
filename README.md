# FBG_sim : Simulateur de banc optique à capteurs FBG (750-900 nm)

**Application en ligne :** https://fbgsim-s8wakcdb8zqujqyuhpaxk8.streamlit.app/

`FBG_sim` est l'outil de simulation et de dépouillement développé dans le cadre du projet ENSIL-ENSCI / Jeulin sur un banc pédagogique à réseaux de Bragg (FBG) fonctionnant autour de `850 nm` avec le spectromètre CCD silicium `SR75C-G08`.

Il regroupe :
- le calcul de la chaîne optique complète (source SLED, coupleurs, circulateur ou coupleur 50/50, matrices de transfert FBG, cascade WDM incohérente, convolution fente et bruit du détecteur 16 bits) ;
- le calcul mécanique sur quatre dispositifs (flexion 4 points, déformation imposée, vis micrométrique, poutre encastrée-libre) ;
- quatre méthodes de repérage du sommet du pic avec propagation des incertitudes ;
- une interface interactive **Streamlit** (`app.py`) utilisable pour le dimensionnement comme pour l'analyse de mesures réelles exportées depuis `JINSP_SPEC`.

---

## 1. Installation et lancement

Prérequis : **Python 3.12+** et `pip`.

```powershell
git clone https://github.com/Hidokun/FBG_sim.git
cd FBG_sim

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -q
streamlit run app.py
```

Sous Linux / macOS, activer l'environnement avec `source .venv/bin/activate`.

---

## 2. Utilisation de l'interface (`app.py`)

### Barre latérale

L'application s'ouvre directement sur la **configuration C1** retenue dans l'étude (fibre silice, réflexion par coupleur 50/50 terminé à `-60 dB`, flexion quatre points sur barreau aluminium `20 x 3 mm`, `a = 120 mm`, masse `m = 1,7584 kg` donnant `1 000,0 µε`, `t_int = 10 ms`, ajustement gaussien).

- **Cas d'étude prédéfini** : charge en un clic les cas **C1 à C6b** ainsi qu'un cas de poutre encastrée-libre présentant un gradient axial (`chirp`).
- **1. Paramètres principaux** : matériau (`Silice` ou `PMMA`), architecture optique, réseau de référence en température (`840 nm`), température ambiante, sollicitation mécanique, temps d'intégration et méthode de repérage du pic.
- **2. Paramètres détaillés** : cinq blocs repliables pour ajuster les réseaux, la SLED, les pertes passives, la géométrie mécanique (y compris la valeur de `m` à 4 décimales), le spectromètre et les incertitudes relatives sur `S_ε` et `S_T`.
- **Enregistrer une configuration** : permet de sauvegarder plusieurs jeux de paramètres ou une mesure importée pour les superposer dans l'onglet 2.

### Les cinq onglets

1. **1. Banc et spectres** : quatre indicateurs en unités physiques (`µε`, `pm`, `µW`/`mW`, `dBm`, `°C`, `MPa`), spectre avant et sous charge (fenêtre complète ou zoom capteur), puis schéma du montage et tableau détaillé des 35 grandeurs en panneaux repliables.
2. **2. Comparaison des configurations** : comparaison guidée sur 10 grandeurs clés (extensible à 35) selon quatre modes : silice vs PMMA et dérive thermique avec ou sans réseau de référence, trajets optiques (`coupleur 50/50`, `circulateur`, `transmission`), repérage du pic sur les pixels par les quatre méthodes, ou superposition de configurations enregistrées.
3. **3. Courbe d'étalonnage** : chargement par paliers (`5` à `30` points) pour tracer `Δλ_B(ε)` et comparer l'erreur absolue des quatre méthodes.
4. **4. Figures du rapport et exports** : génération en niveaux de gris (PNG 300 DPI, SVG, archive ZIP) des figures du rapport et de l'annexe B, bilan de puissance comparatif et exports CSV/Markdown/LaTeX.
5. **5. Dépouillement expérimental** : importation directe de spectres expérimentaux pour extraire le décalage spectral, la déformation et l'écart thermique éventuel.

---

## 3. Format des fichiers expérimentaux (`JINSP_SPEC`)

L'onglet 5 lit les fichiers `.csv`, `.txt` ou `.tsv` contenant **deux colonnes numériques** :
1. la longueur d'onde en nanomètres (`nm`) ;
2. l'intensité brute mesurée en coups.

Les lignes d'en-tête textuelles et les commentaires commençant par `#` sont ignorés, et les séparateurs `;`, `,`, tabulation ou espace (avec point ou virgule décimale) sont acceptés. Veiller à ne pas inclure de colonne d'index en première colonne.

---

## 4. Structure du dépôt et validation

```text
FBG_sim/
├── .github/workflows/ci.yml  # Vérification automatique sous Linux et Windows
├── .gitignore
├── LICENSE                   # Licence MIT
├── pyproject.toml
├── requirements.txt
├── README.md
├── app.py                    # Interface Streamlit (5 onglets)
├── core/                     # Physique (SLED, matériaux, passifs, FBG TMM, mécanique, thermique, spectromètre)
├── pipeline/                 # Chaîne complète Avant/Après, balayage et dépouillement expérimental
├── reporting/                # Graphes interactifs, figures du rapport/annexes et exports CSV/MD/LaTeX
└── tests/
    └── test_physique.py      # Suite pytest (32 tests physiques, exports et interface)
```

La commande `pytest -q` exécute les 32 tests de validation physique, d'intégrité des exports et de non-régression de l'interface Streamlit (`AppTest`).

Distribué sous licence **MIT** ([`LICENSE`](./LICENSE)).
