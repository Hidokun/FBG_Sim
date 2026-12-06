# FBG_sim : Simulateur d'un Banc Optique à Capteurs à Réseaux de Bragg (750–900 nm)

`FBG_sim` est un simulateur physique modulaire d'un banc didactique de capteurs à fibres optiques à réseaux de Bragg (FBG) fonctionnant dans le domaine proche visible / proche infrarouge (**750–900 nm**). Il combine un calcul vectorisé en Python pur (théorie des modes couplés par matrices de transfert, dispersion chromatique, thermomécanique, radiométrie d'un spectromètre CCD silicium (en particulier du **SR75C-G08** fourni), démodulation et propagation d'incertitudes GUM) avec une interface interactive **Streamlit** pour un usage plus aiser.

```text
Source SLED fibrée ──► Coupleur 90/10 ──┬─(10 %)─► Voie de référence (normalisation δ_P)
                                        │
                                        └─(90 %)─► Routage (Circulateur / 50-50 ou direct)
                                                         │
                                                         ▼
                                            [FBG Réf. T (ON/OFF)] ──► [FBG Capteur + Banc mécanique]
                                                         │
                                                         ▼
                                            Spectromètre CCD Silicium SR75C-G08 (747–901 nm)
                                                         │
                                                         ▼
                                            Démodulation (4 algorithmes) + Incertitudes GUM (ufloat)
```

---

## Sommaire

- [1. Installation et prise en main rapide](#1-installation-et-prise-en-main-rapide)
  - [1.1 Lancement de l'interface Streamlit](#11-lancement-de-linterface-streamlit)
  - [1.2 Utilisation en script Python (*headless*)](#12-utilisation-en-script-python-headless)
- [2. Guide d'utilisation de l'interface](#2-guide-dutilisation-de-linterface)
  - [2.1 Barre latérale : les 6 blocs de réglage](#21-barre-latérale--les-6-blocs-de-réglage)
  - [2.2 Les 4 onglets d'analyse](#22-les-4-onglets-danalyse)
  - [2.3 Manipulations types pour la prise en main](#23-manipulations-types-pour-la-prise-en-main)
- [3. Principes physiques, modélisation et justification des choix](#3-principes-physiques-modélisation-et-justification-des-choix)
  - [3.1 Choix de la bande 750–900 nm et modèle du spectromètre SR75C-G08](#31-choix-de-la-bande-750900-nm-et-modèle-du-spectromètre-sr75c-g08)
  - [3.2 Source SLED, coupleur 90/10 et cascade WDM incohérente](#32-source-sled-coupleur-9010-et-cascade-wdm-incohérente)
  - [3.3 Solveur TMM et analyse de la largeur spectrale à 850 nm](#33-solveur-tmm-et-analyse-de-la-largeur-spectrale-à-850-nm)
  - [3.4 Matériaux : Silice dopée GeO₂ vs Polymère PMMA](#34-matériaux--silice-dopée-geo₂-vs-polymère-pmma)
  - [3.5 Topologie de routage, bancs mécaniques et compensation thermique](#35-topologie-de-routage-bancs-mécaniques-et-compensation-thermique)
  - [3.6 Démodulation spectrale et propagation d'incertitudes GUM](#36-démodulation-spectrale-et-propagation-dincertitudes-gum)
- [4. Architecture logicielle et choix d'ingénierie](#4-architecture-logicielle-et-choix-dingénierie)
- [5. Validation automatique et limites du modèle](#5-validation-automatique-et-limites-du-modèle)
- [6. Bibliographie et références BibTeX](#6-bibliographie-et-références-bibtex)

---

## 1. Installation et prise en main rapide

Prérequis : **Python 3.12+** et `pip`.

### 1.1 Lancement de l'interface Streamlit

```bash
# 1. Cloner le dépôt et entrer dans le dossier du simulateur
git clone https://github.com/Hidokun/FBG_sim.git
cd FBG_sim

# 2. Créer et activer un environnement virtuel dédié
python -m venv .venv
# Sous Windows PowerShell :
.\.venv\Scripts\Activate.ps1
# Sous Linux / macOS :
# source .venv/bin/activate

# 3. Installer les dépendances (et le package en mode éditable optionnel)
pip install -r requirements.txt
pip install --no-deps -e .

# 4. Vérifier la suite de tests physiques
pytest -q

# 5. Lancer l'interface interactive
streamlit run app.py
```

Le projet est distribué sous licence **MIT** (voir [`LICENSE`](./LICENSE)).

### 1.2 Utilisation en script Python (*headless*)

Toute la physique est découplée de Streamlit, ce qui permet de lancer des campagnes paramétriques ou d'analyser des spectres expérimentaux en ligne de commande ou depuis un notebook :

```python
from core.types import ConfigBanc, ConfigMateriau, ConfigMecanique, ConfigThermique
from pipeline.bench import balayage_etalonnage, executer_banc
from pipeline.demodulation import (
    charger_spectre_experimental,
    demoduler_spectres_experimentaux,
    generer_csv_exemple_experimental,
)
from reporting.exports import construire_exports

cfg = ConfigBanc(
    materiau=ConfigMateriau(nom="Silice"),
    mecanique=ConfigMecanique(
        contrainte_active=True,
        methode="Poutre encastrée-libre (Cantilever)",
        fleche_mm=10.0,
    ),
    thermique=ConfigThermique(t0_c=20.0, t_c=35.0, ref_temp_active=True),
)

res = executer_banc(cfg)
print(f"ε vraie     = {res.eps_vraie_ue:.2f} µε")
print(f"ε compensée = {res.mesures.epsilon_comp} µε")
print(f"ΔT mesurée  = {res.mesures.delta_T_mes} °C")

# Démodulation d'un spectre expérimental CSV/TXT réel
csv_av, csv_ap = generer_csv_exemple_experimental(cfg)
spec_av = charger_spectre_experimental(csv_av)
spec_ap = charger_spectre_experimental(csv_ap)
res_exp = demoduler_spectres_experimentaux(spec_ap, cfg, spectre_avant=spec_av)

# Génération des exports CSV, Markdown, LaTeX et figures PNG/SVG
fichiers = construire_exports(res)
```

---

## 2. Guide d'utilisation de l'interface

### 2.1 Barre latérale à divulgation progressive & Scénarios

La barre latérale est structurée en deux niveaux afin de rester immédiatement lisible tout en gardant **100 % des paramètres physiques éditables** :

- **Scénarios rapides & Épinglage** : chargement en un clic de 5 montages types, réinitialisation complète et bouton **📌 Épingler** pour sauvegarder n'importe quelle configuration dans le Comparateur Universel.
- **1. Réglages essentiels** *(toujours visibles)* : matériau de la fibre (`Silice` ou `PMMA`), architecture optique (`Réflexion — Circulateur 3 ports`, `Réflexion — Coupleur 50/50`, `Transmission directe`), FBG de référence en température (`ON/OFF`), température ambiante $T$, dispositif mécanique (traction et compression $\varepsilon < 0$), temps d'exposition CCD et algorithme de lecture du pic.
- **2. Paramètres détaillés (mode avancé)** *(5 panneaux repliables)* : réglage fin de tous les paramètres sans valeur nominale figée (`λ_B0`, $T_0$, $L_g$, $\delta n_{\text{ac}}$, $\delta n_{\text{dc}}$, $\eta$, apodisation, $d_{\text{sep}}$, ratio du coupleur d'entrée $50\text{–}99\,\%$, pertes d'insertion/isolation, puissance SLED, cavité FP, géométrie mécanique complète, préréglage du spectromètre CCD silicium et incertitudes sur $S_\varepsilon$ / $S_T$).

### 2.2 Les 5 onglets et le référentiel unifié de 35 paramètres

- **Onglet 1 — `1. Banc & Résultats`** : affiche 6 cartes KPI bordées en grille $2\times 3$ (dont la puissance optique linéaire reçue en `mW`, le niveau en `ADU` et le RSB), le spectre **Avant / Après** (en `Puissance optique (mW)`, `Coups CCD (ADU)`, `Puissance normalisée` ou `DSP (dBm/nm)`, avec option réponse optique pure et courbe différence `Après − Avant`), le schéma synoptique Graphviz paramétré (`mW` et `dBm`) et le **tableau unifié de 35 paramètres atomiques** (1 grandeur par ligne, filtrable par famille).
- **Onglet 2 — `2. Comparateur Universel`** : compare côte à côte sur les **mêmes 35 paramètres unifiés** soit les configurations/mesures réelles épinglées, soit Silice vs PMMA (référence T active/inactive), soit Circulateur vs Coupleur 50/50 vs Transmission, soit les 4 algorithmes de lecture, avec export direct CSV/Markdown/LaTeX.
- **Onglet 3 — `3. Courbe d'Étalonnage`** : lance sur clic un balayage continu de $5$ à $30$ points (plage min/max configurable en traction et compression) pour la méthode mécanique active et trace l'étalonnage $\Delta\lambda_B(\varepsilon_{\text{vraie}})$, la linéarité $\varepsilon_{\text{mes}} \pm u_{\text{GUM}}$ vs $\varepsilon_{\text{vraie}}$ et l'erreur résiduelle comparée des 4 algorithmes.
- **Onglet 4 — `4. Bilan de Puissance & Exports`** : compare en barres groupées alignées le bilan étape par étape (`mW` et `dBm`) entre **Circulateur 3 ports** et **Coupleur 50/50**, et propose le téléchargement immédiat des CSV (incluant `Puissance Avant/Après (mW/px)`), tableaux Markdown/LaTeX échappés ainsi que des figures haute résolution (`PNG 300 DPI` et `SVG`) générées à la demande.
- **Onglet 5 — `5. Mesures Réelles (CSV / TXT)`** : importe des spectres mesurés sur un banc réel (`.csv`, `.txt`, `.tsv`, point ou virgule décimale) — ou charge un exemple SR75C-G08 — calcule les **35 paramètres unifiés**, permet d'**épingler la mesure réelle dans le Comparateur Universel** et exporte les résultats.

### 2.3 Manipulations types pour la prise en main

1. **Compensation thermique différentielle** : dans le bloc 4, passez $T$ de $20\,^\circ\text{C}$ à $35\,^\circ\text{C}$ ($\Delta T = +15\,^\circ\text{C}$) avec la référence `ON`, puis basculez-la sur `OFF`. On observe immédiatement l'apparition d'un biais systématique d'environ $+123{,}5\,\mu\varepsilon$ sur la silice lorsque la référence est coupée.
2. **Utilité de la voie 10 % sous dérive source** : passez en mode `Transmission`, réduisez $t_{\text{int}}$ à $1{,}0\,\text{ms}$, appliquez $\delta_P = +15\,\%$ dans le bloc 2 et décochez puis recochez *Normaliser par la voie 10 %*.
3. **Saturation CCD en Transmission à $10\,\text{ms}$** : basculez sur `Transmission` en laissant $t_{\text{int}} = 10\,\text{ms}$ pour visualiser la saturation réaliste à $65\,535\,\text{ADU}$ et l'alerte recommandant $t_{\text{int}} \approx 1{,}0\,\text{ms}$.
4. **Effet de gradient mécanique (*chirp*)** : sélectionnez la poutre *Cantilever*, placez $x_0 = 20\,\text{mm}$ avec une flèche $\delta = 25\,\text{mm}$ et une longueur de réseau $L_g = 25\,\text{mm}$, puis cochez l'affichage du spectre idéal optique pour observer l'élargissement asymétrique du pic.

---

## 3. Principes physiques, modélisation et justification des choix

### 3.1 Choix de la bande 750–900 nm et modèle du spectromètre SR75C-G08

Travailler autour de $850\,\text{nm}$ plutôt qu'aux longueurs d'onde télécoms ($1550\,\text{nm}$) répond à une contrainte économique et pédagogique : dans le proche infrarouge sous $900\,\text{nm}$, on peut exploiter un spectromètre compact à barrette CCD **silicium** beaucoup plus abordable qu'un analyseur de spectre optique ou qu'un détecteur InGaAs. Les paramètres instrumentaux du simulateur sont calés directement sur la fiche d'inspection du spectromètre **SR75C-G08** disponible pour le banc `[1]` :

- **Étalonnage en longueur d'onde** : sur les $N_{\text{pix}} = 4000$ pixels ($p = 0 \dots 3999$), on évalue le polynôme cubique d'étalonnage $\lambda(p) = A_3 + A_2 p + A_1 p^2 + A_0 p^3$ avec $A_3 = 747{,}301940917969$, $A_2 = 0{,}049108579755$, $A_1 = -1{,}537862\times 10^{-6}$ et $A_0 = -2{,}81\times 10^{-10}$, couvrant de façon croissante $747{,}302\,\text{nm}$ à $901{,}123\,\text{nm}$ `[1]`. Comme la dispersion angulaire du réseau Czerny-Turner rend ce pas non uniforme ($49{,}1\,\text{pm/pixel}$ à $p = 0$, $23{,}3\,\text{pm/pixel}$ à $p = 3999$, soit $38{,}5\,\text{pm}$ en moyenne), nous calculons le pas local par `np.gradient` au lieu d'utiliser une constante moyenne.
- **Fonction d'appareil et intégration par pixel** : la fente d'entrée de $10\,\mu\text{m}$ donne une résolution mesurée de $0{,}22\,\text{nm}$ à $772{,}43\,\text{nm}$, $0{,}24\,\text{nm}$ à $794{,}64\,\text{nm}$ et $0{,}25\,\text{nm}$ à $842{,}37\,\text{nm}$ `[1]`. Le spectre haute résolution est donc convolué par une fonction d'appareil gaussienne (LSF) de $\text{FWHM}_{\text{inst}} = 0{,}25\,\text{nm}$ via `scipy.signal.fftconvolve`, puis intégré exactement sur les bornes spectrales de chaque pixel par intégrale cumulative (`cumulative_trapezoid` + `np.interp`).
- **Radiométrie CCD silicium et bruit EMVA 1288** : le rendement quantique du silicium décroît de $\approx 0{,}72$ à $750\,\text{nm}$ vers $\approx 0{,}38$ à $900\,\text{nm}$. Le débit optique de fente ($\eta_{\text{opt}} = 2{,}38\times 10^{-5}$) et le gain de conversion ($0{,}10\,\text{ADU}/e^-$) sont calibrés de façon à ce que le pic réfléchi nominal ($P_0 = 10\,\text{mW}$, $t_{\text{int}} = 10\,\text{ms}$) atteigne $\sim 32\,000\,\text{ADU}$, en accord avec le seuil de sensibilité mesuré sur fiche ($21\,033\,\text{ADU}$ à $10\,\text{ms}$ pour une exigence $> 20\,000$) `[1]`. Le bruit réunit grenaille poissonnienne, courant d'obscurité échelonné à $1100 \pm 40\,\text{ADU}$ à $1\,\text{ms}$ `[1]` (enveloppe conservative incluant la dispersion pixel à pixel DSNU) et bruit de lecture de $15\,\text{ADU}$, avant écrêtage sur 16 bits ($[0, 65\,535]\,\text{ADU}$). Deux autres préréglages (`2048 px` et `4096 px`) permettent d'explorer l'impact de l'échantillonnage spectral.
- **Gestion assumée de la saturation en Transmission** : en mode Transmission, le continuum large bande de la SLED ($40\,\text{nm}$) arrive en simple traversée sur le capteur, soit un flux par pixel environ dix fois supérieur à celui d'un pic réfléchi. À $t_{\text{int}} = 10\,\text{ms}$, le CAN 16 bits sature donc physiquement. Nous avons fait le choix de conserver $t_{\text{int}} = 10\,\text{ms}$ par défaut sans abaisser ce réglage à l'insu de l'utilisateur, afin de reproduire le comportement réel du détecteur et de guider vers un réglage à $t_{\text{int}} \approx 1\,\text{ms}$ via une alerte dédiée.

### 3.2 Source SLED, coupleur 90/10 et cascade WDM incohérente

La source SLED est modélisée par une enveloppe super-gaussienne d'ordre $m$ modulée par l'ondulation résiduelle Fabry-Pérot de la cavité semiconductrice ($L_{\text{puce}} = 0{,}5\,\text{mm}$, $n_g = 3{,}6$), normalisée exactement à $P_0(1+\delta_P)\eta_{\text{inj}}$ par intégration numérique (`scipy.integrate.trapezoid`). La dérive $\delta_P$ n'est appliquée qu'à l'état « Après contrainte » : on met ainsi directement en évidence l'intérêt du coupleur 90/10 qui prélève $10\,\%$ du flux source pour normaliser la mesure malgré les fluctuations de la diode.

Concernant la mise en série du FBG de référence température et du FBG capteur (séparés de $d_{\text{sep}} = 0{,}2\,\text{m}$), la longueur de cohérence de la SLED vaut environ :

$$L_c \approx \frac{\lambda_0^2}{\Delta\lambda_{\text{FWHM}}} = \frac{(850\,\text{nm})^2}{40\,\text{nm}} \approx 18\,\mu\text{m} \ll d_{\text{sep}}$$

Comme $L_c$ est inférieur de quatre ordres de grandeur à la distance inter-réseaux, aucun terme d'interférence Fabry-Pérot stable ne peut s'établir entre les deux réseaux `[2, 4]`. Il est donc physiquement justifié de combiner les deux FBG de manière **incohérente en puissance** :

$$T_{\text{chaîne}}(\lambda) = T_{\text{réf}}(\lambda)\,T_{\text{capt}}(\lambda)\,L_{\text{sep}}, \qquad R_{\text{chaîne}}(\lambda) = R_{\text{réf}}(\lambda) + T_{\text{réf}}^2(\lambda)\,R_{\text{capt}}(\lambda)\,L_{\text{sep}}^2$$

où $L_{\text{sep}} = 10^{-\alpha_{\text{att}} d_{\text{sep}}/10}$ traduit l'atténuation de liaison entre les deux réseaux.

### 3.3 Solveur TMM et analyse de la largeur spectrale à 850 nm

Chaque réseau est discrétisé sur la grille spectrale haute résolution ($\lambda \in [745, 905]\,\text{nm}$, pas par défaut $\Delta\lambda_{\text{sim}} = 0{,}005\,\text{nm}$, soit $32\,001$ points) et résolu par la méthode des matrices de transfert par morceaux d'Erdogan `[3]` et Kashyap `[2]` en arithmétique complexe `complex128` vectorisée sur toute la grille spectrale. Pour éviter toute dérive numérique près de la frontière de bande interdite ($\gamma_k \to 0$), le rapport $\sinh(\gamma_k \Delta z)/\gamma_k$ est remplacé analytiquement par $\Delta z$ lorsque $|\gamma_k \Delta z| < 10^{-9}$, et la partie réelle de $\gamma_k \Delta z$ est bornée à $\pm 250$. Le solveur bascule automatiquement à $M = 1$ tronçon (équivalent exact de la solution analytique uniforme) lorsque l'apodisation et la déformation sont uniformes, et à $M = 50$ tronçons dès qu'une apodisation ou un gradient mécanique est présent.

Un point théorique mérite d'être souligné à $850\,\text{nm}$ : d'après la théorie des modes couplés (Kashyap, Éq. 4.6.14 `[2]`), la largeur entre les deux premiers zéros d'un FBG uniforme sans *chirp* s'écrit :

$$\Delta\lambda_0 = \frac{\lambda_{B0}^2}{\pi\,n_{\text{eff}}\,L_g}\sqrt{(\kappa L_g)^2 + \pi^2}, \qquad \kappa L_g = \frac{\pi\,\eta\,\delta n_{\text{ac}}\,L_g}{\lambda_{B0}}$$

Avec les paramètres nominaux ($\lambda_{B0} = 850\,\text{nm}$, $L_g = 10\,\text{mm}$, $\delta n_{\text{ac}} = 6{,}5\times 10^{-5}$, $\eta = 0{,}80$, $n_{\text{eff}} = 1{,}456$), on trouve $\kappa L_g = 1{,}922$ et une réflectivité crête $R_{\max} = \tanh^2(\kappa L_g) = 91{,}79\,\%$. En raison du facteur en $\lambda_{B0}^2$, la largeur entre zéros vaut alors $\Delta\lambda_0 = 0{,}0582\,\text{nm}$ et la largeur optique à mi-hauteur vaut **$\text{FWHM}_{\text{opt}} = 0{,}0432\,\text{nm}$** (alors qu'à $1550\,\text{nm}$, à $\kappa L_g$ identique, elle atteindrait $(1550/850)^2 \times 0{,}0432 \approx 0{,}144\,\text{nm}$). Nous avons choisi de conserver ces entrées physiques sans gonfler artificiellement $\delta n_{\text{ac}}$ : augmenter $\delta n_{\text{ac}}$ vers $2{,}6\times 10^{-4}$ pour élargir le pic à $0{,}13\,\text{nm}$ porterait $\kappa L_g$ à $\approx 7{,}7$ et saturerait $R_{\max}$ à $99{,}9999\,\%$ en créant un plateau carré *flat-top* défavorable à l'ajustement gaussien. De plus, après convolution par le spectromètre ($\text{FWHM}_{\text{inst}} = 0{,}25\,\text{nm}$), le pic mesuré sur le CCD présente une largeur réaliste $\text{FWHM}_{\text{mes}} \approx \sqrt{0{,}25^2 + 0{,}0432^2} \approx 0{,}254\,\text{nm}$ `[1, 2]`.

### 3.4 Matériaux : Silice dopée GeO₂ vs Polymère PMMA

La dispersion chromatique est interrogée en priorité via la bibliothèque `refractiveindex`, avec un repli analytique automatique hors-ligne (`SIMFBG_DISPERSION=analytique` ou timeout de $3\,\text{s}$) reposant sur l'équation de Sellmeier de Malitson (1965) pour la silice `[6]` (augmentée d'un décalage cœur $\Delta n_{\text{Ge}} = +0{,}0035$ donnant $n_{\text{eff}}(850\,\text{nm}) \approx 1{,}4560$) et sur les modèles de Sultanova (2009) `[7]` ou Tsuda (2018) `[8]` pour le PMMA. L'indice de groupe $n_g$ et la dispersion matériau $D_{\text{mat}}$ sont obtenus par différences centrées.

Les constantes élasto-optiques et thermo-optiques de référence proviennent de Hisham `[5]` :

| Grandeur à $850\,\text{nm}$ | Silice ($\text{SiO}_2$ dopée Ge) | Polymère PMMA (POF) |
| :--- | :---: | :---: |
| Indice effectif $n_{\text{eff}}$ | $1{,}4560$ `[6]` | $1{,}4835$ (Sultanova `[7]`) / $1{,}4800$ (Tsuda `[8]`) |
| Module d'Young $E_f$ | $71{,}3\,\text{GPa}$ `[5]` | $1{,}0\,\text{GPa}$ (réglable $1{,}0\text{–}3{,}2\,\text{GPa}$) `[5]` |
| Poisson $\nu_f$ & $(p_{11}, p_{12})$ | $0{,}17$ ; $(0{,}121,\; 0{,}270)$ `[5]` | $0{,}35$ ; $(0{,}300,\; 0{,}297)$ `[5]` |
| Photoélasticité $p_e$ et facteur $k_\varepsilon$ | $p_e = 0{,}2157$, $k_\varepsilon = 0{,}7843$ | $p_{e,\text{eff}} = 0{,}184$, $k_\varepsilon = 0{,}8160$ (bascule isotrope $\approx 0{,}097$ incluse) |
| Sensibilité mécanique $S_\varepsilon$ | $0{,}666\,\text{pm}/\mu\varepsilon$ | $0{,}694\,\text{pm}/\mu\varepsilon$ |
| Dilatation $\alpha$ & $dn/dT$ | $+0{,}55\times 10^{-6}\,\text{K}^{-1}$ ; $+8{,}6\times 10^{-6}\,\text{K}^{-1}$ `[5]` | $+70\times 10^{-6}\,\text{K}^{-1}$ ; $-130\times 10^{-6}\,\text{K}^{-1}$ `[5]` |
| Sensibilité thermique $S_T$ | $+5{,}49\,\text{pm/K}$ | $-14{,}97\,\text{pm/K}$ (option POF recuite $-35\,\text{pm/K}$) |
| Atténuation linéique $\alpha_{\text{att}}$ | $0{,}002\,\text{dB/m}$ | $0{,}20\,\text{dB/m}$ (réglable $0{,}1\text{–}1{,}0\,\text{dB/m}$) |
| Seuils (Service / Alerte / Rupture) | $5\,000$ / $10\,000$ / $12\,000\,\mu\varepsilon$ | $15\,000$ / $40\,000$ / $60\,000\,\mu\varepsilon$ |

Deux points méritent une attention particulière lors de l'interprétation : d'une part, avec un indice de gaine $n_g = 1{,}415$, une fibre PMMA standard possède une ouverture numérique $\text{ON} \approx 0{,}434$ et guide de nombreux modes à $850\,\text{nm}$ ; la TMM monomode reste donc une approximation indicative (signalée par un bandeau d'avertissement dans l'interface) sauf emploi d'une fibre microstructurée ou à cœur réduit. D'autre part, le simulateur modélise l'élongation axiale pure ; en cas de compression transversale ou de collage imparfait, une biréfringence et un dédoublement de pic apparaîtraient, comme l'ont analysé Urban et al. `[10]`.

### 3.5 Topologie de routage, bancs mécaniques et compensation thermique

- **Circulateur vs Coupleur 50/50** : dans la bande $750\text{–}900\,\text{nm}$, un circulateur optique coûte sensiblement plus cher qu'un coupleur 50/50. Le simulateur quantifie exactement le compromis : un coupleur 50/50 introduit $2 \times (3{,}01 + 0{,}30) = 6{,}62\,\text{dB}$ de perte aller-retour contre $2{,}00\,\text{dB}$ pour le circulateur ($1{,}0\,\text{dB}$ par passage), soit une pénalité nette de $4{,}62\,\text{dB}$ sur la puissance signal utile, à laquelle s'ajoute la rétro-réflexion de la branche inutilisée ($-60\,\text{dB}$ avec gel d'indice contre $-14{,}3\,\text{dB}$ pour un clivage droit à l'air).
- **Quatre bancs mécaniques continus** : le module mécanique calcule $\varepsilon_z(z_k)$ le long des $M$ tronçons pour une sollicitation directe, une traction par vis micrométrique ($\varepsilon_z = \eta_{\text{collage}}\Delta L/L_0$), une flexion à moment constant sur 4 points / 2 appuis ($\varepsilon_z = \eta_{\text{collage}}\frac{6Fa}{E_{\text{bar}}bh^2}$), et une poutre encastrée-libre (*cantilever*) inspirée de dispositifs expérimentaux sur lame métallique `[12]` :

  $$\varepsilon_z(z_k) = \eta_{\text{collage}}\,\frac{3\,h_{\text{cant}}\big(L_{\text{cant}} - (x_0 + z_k)\big)}{2\,L_{\text{cant}}^3}\,\delta$$

  Cette dernière produit un gradient spatial réel le long du réseau, générant un léger *chirp* visible sur le spectre optique. Au-delà du seuil de rupture, le capteur est considéré rompu ($R_{\text{capt}} = 0$, $T_{\text{capt}} = 0$) et seule une réflexion de Fresnel large bande subsiste sur la cassure.
- **Découplage thermique différentiel** : suivant le principe du capteur hybride libre/collé exposé par Ferdinand `[4]`, Her & Lin `[9]` et Li et al. `[11]`, un second FBG identique en matériau mais libre de contrainte ($\varepsilon_{\text{réf}} \equiv 0$) est interrogé en série. L'écart de Bragg de la référence permet de remonter à $\Delta T_{\text{mes}}$ puis d'extraire la déformation compensée :

  $$\varepsilon_{\text{comp}} = \frac{(\hat{\lambda}_{B,\text{capt}} - \hat{\lambda}_{B,\text{capt},0}) - \frac{\lambda_{B,\text{capt},0}}{\lambda_{B,\text{réf},0}}\big(\hat{\lambda}_{B,\text{réf}} - \hat{\lambda}_{B,\text{réf},0}\big)}{S_\varepsilon}$$

### 3.6 Démodulation spectrale et propagation d'incertitudes GUM

Sur la grille discrète du SR75C-G08, le pas pixel local atteint $\approx 49\,\text{pm}$ en début de barrette (soit une erreur de quantification d'environ $\pm 24\,\text{pm}$, soit près de $\pm 36\,\mu\varepsilon$ avec un simple `argmax`). Pour dépasser cette limite, quatre algorithmes sont implémentés : `Maximum brut`, `Interpolation parabolique` (3 points), `Centroïde pondéré` ($-3\,\text{dB}$) et `Ajustement Gaussien (lmfit)` (`GaussianModel + ConstantModel`). En cas de non-convergence, une chaîne déterministe bascule automatiquement sur `curve_fit`, puis `centroide`, `parabolique` et `argmax` en consignant le statut dans l'interface.

Les incertitudes combinées (incertitude statistique d'ajustement ou $\Delta\lambda_{\text{pix}}/\sqrt{12}$, gigue connecteur $\sigma_{\text{rep}}$ et incertitude relative configurable sur $k_\varepsilon$ et $k_T$) sont propagées analytiquement au premier ordre au sens du GUM `[13]` via la bibliothèque `uncertainties` (`ufloat`), en conservant les corrélations sur les mesures initiales $\hat{\lambda}_{B,\text{capt},0}$ et $\hat{\lambda}_{B,\text{réf},0}$.

---

## 4. Architecture logicielle et choix d'ingénierie

```text
FBG_sim/
├── LICENSE                   # Licence MIT
├── pyproject.toml            # Métadonnées PEP 621 (pip install -e .) et config pytest
├── requirements.txt          # Dépendances open-source figées
├── README.md                 # Présente documentation technique et scientifique
├── .github/workflows/ci.yml  # Intégration continue GitHub Actions (Linux & Windows)
├── app.py                    # Interface Streamlit (5 onglets, cache sur dicts sérialisables)
├── core/
│   ├── types.py              # Constantes, grille spectrale, dataclasses figées et valider_config
│   ├── materials.py          # Dispersion (refractiveindex + repli analytique) & Silice/PMMA
│   ├── source.py             # Modèle radiométrique SLED + pertes d'injection optionnelles
│   ├── passive_optics.py     # Coupleur 90/10, Circulateur, Coupleur 50/50, connecteurs
│   ├── fbg.py                # Solveur TMM vectorisé complex128 + cascade WDM incohérente
│   ├── mechanics.py          # 4 bancs mécaniques (traction/compression) + seuils de rupture
│   ├── thermal.py            # Écart ΔT et calcul du biais thermique non compensé
│   └── spectrometer.py       # Polynôme SR75C-G08 + préréglages, LSF, binning et bruit EMVA 1288
├── pipeline/
│   ├── bench.py              # Orchestrateur Avant/Après, bilan de puissance, balayage continu
│   └── demodulation.py       # 4 algorithmes + import CSV expérimental + chaîne de repli + ufloat GUM
├── reporting/
│   └── exports.py            # Plotly, Matplotlib (PNG 300 DPI / SVG), Graphviz DOT, CSV/MD/LaTeX
└── tests/
    └── test_physique.py      # Suite pytest de validation physique, métrologique et UI
```

Trois choix d'architecture structurent le code :
- **Séparation Physique / Interface** : aucun module de `core/`, `pipeline/` ou `reporting/` n'importe `streamlit`, ce qui permet l'exécution autonome en script et en tests unitaires.
- **Vectorisation sur les longueurs d'onde** : les opérations sur les $32\,001$ points spectraux sont exprimées en tableaux NumPy/SciPy ; la seule boucle Python porte sur les $M$ tronçons spatiaux de la TMM.
- **Autonomie des exports et du cache** : les configurations sont des `@dataclass(frozen=True)` sérialisables alimentant `@st.cache_data` par dictionnaires, et les formateurs Markdown/LaTeX de `reporting/exports.py` sont écrits en Python pur (sans exiger `jinja2` ni `tabulate`).

---

## 5. Validation automatique et limites du modèle

La commande `pytest -q` exécute `tests/test_physique.py` (`30` tests vérifiant : $|R + T - 1| < 10^{-12}$ pour réseaux uniformes, apodisés, *chirpés* par cantilever et en cascade WDM avec recouvrement ; normalisation $\int S_{\text{SLED}}\,d\lambda = P_0$ à $< 10^{-4}$ ; indices et sensibilités Silice/PMMA ; compensation thermique à $\Delta T = +15\,^\circ\text{C}$ et exactitude de $\Delta T_{\text{mes}}$ même sous grand écart WDM ; annulation en mode commun de la gigue connecteur dans $\varepsilon_{\text{comp}}$ ; déformation compressive négative ; saturation en mode Transmission à $10\,\text{ms}$, fonctionnement nominal à $1\,\text{ms}$ et alerte de saturation sur la voie moniteur $10\,\%$ ; polynôme SR75C-G08 et préréglages ; écart $\approx 4{,}62\,\text{dB}$ entre coupleur 50/50 et circulateur ; équivalence TMM $M=1$ / CMT analytique ; niveau nominal $25\,000\text{–}40\,000\,\text{ADU}$ ; absence d'import `streamlit` dans le cœur ; gestion sans exception de la rupture fibre ; validité des exports LaTeX sans Unicode brut ; import CSV expérimental et test UI `AppTest`).

**Limites à retenir lors des essais sur banc réel** :
1. Le solveur suppose une propagation **monomode** (indicative dans le cas d'une POF PMMA standard à $\text{ON} \approx 0{,}434$) et ne modélise pas le dédoublement de polarisation sous contrainte latérale asymétrique `[10]`.
2. La valeur d'atténuation PMMA de $0{,}20\,\text{dB/m}$ à $850\,\text{nm}$ reste optimiste et devra être recalée sur la fiche fournisseur de la fibre effectivement approvisionnée.
3. Le domaine $750\text{–}900\,\text{nm}$ appartient physiquement au proche infrarouge ; le terme « proche visible » est employé par convention d'usage autour du détecteur silicium.
4. La dérive source $\delta_P$ est volontairement appliquée au seul état « Après contrainte », et les terminaisons du capteur sont supposées adaptées hors cas de rupture.

---

## 6. Bibliographie et références BibTeX

### Sources et rôle dans la modélisation

- `[1]` **JINSP SR75C-G08 — Fiche technique et rapport d'inspection `BA0100000IS-01` (2025)** : utilisée pour les coefficients du polynôme d'étalonnage pixel $\to$ longueur d'onde, la plage spectrale ($747\text{–}901\,\text{nm}$), la résolution ($0{,}22\text{–}0{,}25\,\text{nm}$), le niveau d'obscurité ($1100 \pm 40\,\text{ADU}$ à $1\,\text{ms}$), la sensibilité ($21\,033\,\text{ADU}$ à $10\,\text{ms}$) et la répétabilité.
- `[2]` **Kashyap (2010)** : utilisée pour les équations de la théorie des modes couplés (CMT), la méthode des matrices de transfert, l'incohérence inter-réseaux et la formule analytique de largeur spectrale (Éq. 4.6.14) expliquant le facteur d'échelle en $\lambda_{B0}^2$ à $850\,\text{nm}$.
- `[3]` **Erdogan (1997)** : utilisée pour la formulation matricielle par morceaux des réseaux apodisés et non uniformes (`core/fbg.py`).
- `[4]` **Ferdinand (1999)** : utilisée pour le principe général d'interrogation FBG en réflexion/transmission, le multiplexage WDM incohérent et la compensation thermique différentielle.
- `[5]` **Hisham (2020)** : utilisée pour les constantes élasto-optiques, mécaniques et thermo-optiques de la silice et du polymère PMMA (Tableau 2.2 et Ch. 2–3).
- `[6]` **Malitson (1965)** : utilisée pour l'équation de Sellmeier analytique de la silice fondue (`core/materials.py`).
- `[7]` **Sultanova et al. (2009)** : utilisée pour le modèle de dispersion Sellmeier du PMMA dans le visible et le proche infrarouge (`core/materials.py`).
- `[8]` **Tsuda et al. (2018)** : utilisée pour le modèle alternatif de Cauchy à trois termes du PMMA (`core/materials.py`).
- `[9]` **Her & Lin (2020)** : utilisée pour le principe de découplage simultané déformation / température par double réseau (référence libre + capteur contraint).
- `[10]` **Urban et al. (2010)** : utilisée pour discuter les limites du modèle purement axial vis-à-vis de la biréfringence induite sous contrainte latérale.
- `[11]` **Li et al. (2019)** : utilisée pour l'analyse de compensation thermique et de sensibilité des capteurs FBG de déformation.
- `[12]` **Tahir et al. (2008)** : utilisée à titre qualitatif pour l'architecture expérimentale d'un banc de flexion sur poutre métallique encastrée-libre (*cantilever*).
- `[13]` **do Rosario & Mendes (2025)** : utilisée pour le cadre métrologique et la propagation d'incertitudes combinées au sens du GUM (`pipeline/demodulation.py`).

### Entrées BibTeX

```bibtex
@manual{jinsp_sr75c_2025,
  title        = {Fiche technique -- Spectrom{\`e}tre haute r{\'e}solution SR75C-G08, Rapport d'inspection et de calibration BA0100000IS-01},
  organization = {JINSP},
  year         = {2025},
  month        = jul,
  note         = {Num{\'e}ro de s{\'e}rie SR04250001, fente 10~$\mu$m, plage 747--901~nm}
}

@book{kashyap_fbg_2010,
  author    = {Kashyap, Raman},
  title     = {Fiber Bragg Gratings},
  edition   = {2nd},
  publisher = {Academic Press / Elsevier},
  year      = {2010},
  series    = {Optics and Photonics Series}
}

@article{erdogan_fiber_1997,
  author  = {Erdogan, Turan},
  title   = {Fiber grating spectra},
  journal = {Journal of Lightwave Technology},
  year    = {1997},
  month   = aug,
  volume  = {15},
  number  = {8},
  pages   = {1277--1294},
  doi     = {10.1109/50.618322}
}

@article{ferdinand_capteurs_1999,
  author  = {Ferdinand, Pierre},
  title   = {Capteurs {\`a} fibres optiques {\`a} r{\'e}seaux de Bragg},
  journal = {Techniques de l'Ing{\'e}nieur, trait{\'e} Mesures et Contr{\^o}le},
  year    = {1999},
  month   = dec,
  note    = {R{\'e}f. R6735}
}

@book{hisham_fbg_2020,
  author    = {Hisham, Hisham K.},
  title     = {Fiber Bragg Grating Sensors: Development and Applications},
  publisher = {CRC Press / Taylor \& Francis Group},
  address   = {Boca Raton, FL},
  year      = {2020},
  isbn      = {978-0-367-22485-1}
}

@article{malitson_silica_1965,
  author  = {Malitson, I. H.},
  title   = {Interspecimen comparison of the refractive index of fused silica},
  journal = {Journal of the Optical Society of America},
  year    = {1965},
  month   = oct,
  volume  = {55},
  number  = {10},
  pages   = {1205--1209},
  doi     = {10.1364/JOSA.55.001205}
}

@article{sultanova_polymers_2009,
  author  = {Sultanova, N. and Kasarova, S. and Nikolov, I.},
  title   = {Dispersion properties of optical polymers},
  journal = {Acta Physica Polonica A},
  year    = {2009},
  month   = oct,
  volume  = {116},
  number  = {4},
  pages   = {585--587},
  doi     = {10.12693/APhysPolA.116.585}
}

@article{tsuda_pmma_refractiveindex,
  author  = {Tsuda, S. and Yamaguchi, S. and Kanamori, Y. and Yugami, H.},
  title   = {Spectral and angular shaping of infrared radiation in a polymer resonator with molecular vibrational modes},
  journal = {Optics Express},
  year    = {2018},
  volume  = {26},
  pages   = {6899--6915},
  doi     = {10.1364/OE.26.006899}
}

@article{her_simultaneous_2020,
  author  = {Her, Shiuh-Chuan and Lin, Wei-Nan},
  title   = {Simultaneous Measurement of Temperature and Mechanical Strain Using a Fiber Bragg Grating Sensor},
  journal = {Sensors},
  year    = {2020},
  month   = aug,
  volume  = {20},
  number  = {15},
  pages   = {4223},
  doi     = {10.3390/s20154223}
}

@article{urban_design_2010,
  author  = {Urban, Frantisek and Kadlec, Jaroslav and Vlach, Radek and Kuchta, Radek},
  title   = {Design of a Pressure Sensor Based on Optical Fiber Bragg Grating Lateral Deformation},
  journal = {Sensors},
  year    = {2010},
  month   = dec,
  volume  = {10},
  number  = {12},
  pages   = {11212--11225},
  doi     = {10.3390/s101211212}
}

@article{li_investigation_2019,
  author  = {Li, Ruiya and Tan, Yuegang and Chen, Yiyang and Hong, Liu and Zhou, Zude},
  title   = {Investigation of sensitivity enhancing and temperature compensation for fiber Bragg grating (FBG)-based strain sensor},
  journal = {Optical Fiber Technology},
  year    = {2019},
  month   = mar,
  volume  = {48},
  pages   = {199--206},
  doi     = {10.1016/j.yofte.2019.01.009}
}

@article{tahir_study_2008,
  author  = {Tahir, B. A. and Ali, J. and Saktioto and Fadhali, M. and Rahman, R. A. and Ahmed, A.},
  title   = {A study of FBG sensor and electrical strain gauge for strain measurements},
  journal = {Journal of Optoelectronics and Advanced Materials},
  year    = {2008},
  month   = oct,
  volume  = {10},
  number  = {10},
  pages   = {2564--2568}
}

@book{rosario_metrology_2025,
  author    = {do Rosario, Pedro Paulo Novellino and Mendes, Alexandre},
  title     = {Metrology and Measurement Uncertainty: Concepts and Applications},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  year      = {2025},
  isbn      = {978-3-031-82302-2},
  doi       = {10.1007/978-3-031-82303-9}
}
```
