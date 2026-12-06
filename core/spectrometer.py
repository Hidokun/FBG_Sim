"""Modèle physique du spectromètre CCD silicium SR75C-G08 (747–901 nm).

Calibré sur le rapport d'inspection JINSP_SPEC BA0100000IS-01 (fente 10 µm,
barrette CCD silicium 4000 pixels, CAN 16 bits [0, 65 535] ADU) :
- Étalonnage cubique exact de 747,302 nm à 901,123 nm.
- Convolution LSF gaussienne vectorisée via ``scipy.signal.fftconvolve``.
- Intégration spectrale exacte par pixel via ``cumulative_trapezoid``.
- Radiométrie calibrée : ``η_opt = 2,38e-5`` et ``K_ADC = 0,10 ADU/e⁻``
  (10 e⁻/ADU), produisant ~32 000 ADU en réflexion nominale à 10 ms (dans
  la plage attendue 25 000–40 000 ADU, cohérente avec > 20 000 coups à 10 ms).
- Bruit détecteur EMVA 1288 (grenaille Poisson, ligne de base d'obscurité
  ``1000 + 100·t_ms`` soit 1100 ADU à 1 ms avec dispersion conservative
  ``40·√t_ms`` ADU intégrant la tolérance d'usine ±40 ADU à 1 ms, et bruit de
  lecture 15 ADU) reproductible par ``np.random.default_rng(seed)``.
- Prise en charge du modèle ``JINSP SR75C-G08`` par défaut ainsi que de
  deux préréglages de barrette CCD silicium (2048 px et 4096 px).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.signal import fftconvolve

from core.types import (
    C_M_S,
    ConfigSpectrometre,
    H_J_S,
    ModeleSpectrometre,
    ResultatSpectrometre,
    SignalOptique,
)

# Coefficients d'étalonnage du SR75C-G08 issus de la fiche technique (pixel -> longueur d'onde nm)
N_PIXELS_SR75C: int = 4000
COEFF_A3: float = 747.301940917969
COEFF_A2: float = 0.049108579755
COEFF_A1: float = -1.537862e-6
COEFF_A0: float = -2.81e-10

# Calibration radiométrique (fente 10 µm + rendement réseau + gain ADC 16 bits)
ETA_OPTIQUE_FENTE: float = 2.38e-5
GAIN_CONVERSION_ADU_PAR_E: float = 0.10
BRUIT_LECTURE_ADU: float = 15.0
SATURATION_ADU: float = 65535.0


def grille_pixels(
    modele: ModeleSpectrometre = "JINSP SR75C-G08",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calcule la grille d'étalonnage CCD silicium, le pas local et les bornes pixels.

    Paramètres
    ----------
    modele : ModeleSpectrometre, optionnel
        Préréglage du spectromètre (par défaut ``"JINSP SR75C-G08"``).

    Retourne
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ``(lambda_pixels_nm, pas_local_nm, bornes_pixels_nm)``.
    """
    if modele == "HR compact 750–900 nm (2048 px)":
        n_pixels = 2048
        p = np.arange(n_pixels, dtype=np.float64)
        lambda_pixels = 750.0 + 0.07625 * p - 1.46e-6 * (p**2)
    elif modele == "Haute résolution 800–880 nm (4096 px)":
        n_pixels = 4096
        p = np.arange(n_pixels, dtype=np.float64)
        lambda_pixels = 800.0 + 0.0205 * p - 2.36e-7 * (p**2)
    else:
        n_pixels = N_PIXELS_SR75C
        p = np.arange(n_pixels, dtype=np.float64)
        lambda_pixels = COEFF_A3 + COEFF_A2 * p + COEFF_A1 * (p**2) + COEFF_A0 * (p**3)

    pas_local = np.gradient(lambda_pixels)

    bornes = np.empty(n_pixels + 1, dtype=np.float64)
    bornes[1:-1] = 0.5 * (lambda_pixels[:-1] + lambda_pixels[1:])
    bornes[0] = lambda_pixels[0] - 0.5 * (lambda_pixels[1] - lambda_pixels[0])
    bornes[-1] = lambda_pixels[-1] + 0.5 * (lambda_pixels[-1] - lambda_pixels[-2])
    return lambda_pixels, pas_local, bornes


def qe_silicium(lambda_nm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rendement quantique lisse du détecteur CCD silicium entre 745 et 905 nm.

    Décroît de ≈ 0,72 à 750 nm vers ≈ 0,57 à 825 nm et ≈ 0,38 à 900 nm.
    """
    dl = np.asarray(lambda_nm, dtype=np.float64) - 750.0
    qe = 0.72 - 1.73333333e-3 * dl - 3.55555556e-6 * (dl**2)
    return np.clip(qe, 0.05, 0.95)


def courant_obscurite_moyen_adu(t_int_ms: float) -> float:
    """Ligne de base électronique + courant d'obscurité moyen en ADU (1100 ADU à 1 ms)."""
    return 1000.0 + 100.0 * float(t_int_ms)


def acquerir(
    signal: SignalOptique,
    cfg: ConfigSpectrometre,
    seed_offset: int = 0,
) -> ResultatSpectrometre:
    """Simule l'acquisition complète d'un spectre optique sur le SR75C-G08.

    Paramètres
    ----------
    signal : SignalOptique
        Signal incident sur la fente d'entrée du spectromètre (W/nm).
    cfg : ConfigSpectrometre
        Réglages du spectromètre et paramètres de bruit.
    seed_offset : int, optionnel
        Décalage déterministe de graine (ex. voie moniteur vs signal).
    """
    lambda_sim = signal.lambda_nm
    pas_sim = float(np.median(np.diff(lambda_sim)))

    # 1. Convolution par la fonction d'appareil gaussienne (LSF)
    sigma_inst = float(cfg.fwhm_inst_nm) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    demi_largeur_pts = max(int(math.ceil((5.0 * sigma_inst) / max(pas_sim, 1e-6))), 1)
    grille_noyau = np.arange(-demi_largeur_pts, demi_largeur_pts + 1, dtype=np.float64) * pas_sim
    noyau = np.exp(-0.5 * ((grille_noyau / max(sigma_inst, 1e-9)) ** 2))
    noyau /= float(np.sum(noyau))
    dsp_conv = fftconvolve(signal.dsp_w_par_nm, noyau, mode="same")
    dsp_conv = np.maximum(dsp_conv, 0.0)

    # 2. Grille pixel du spectromètre et éventuelle gigue de répétabilité connecteur
    lambda_pixels, pas_local, bornes = grille_pixels(cfg.modele)
    n_pixels = lambda_pixels.size
    rng = np.random.default_rng(int(cfg.seed) + int(seed_offset))
    decalage_rep_nm = 0.0
    if cfg.bruit_repetabilite_connecteur and cfg.sigma_rep_nm > 0.0:
        decalage_rep_nm = float(rng.normal(0.0, float(cfg.sigma_rep_nm)))

    # 3. Intégration exacte du flux sur la largeur spectrale de chaque pixel
    cumul_w = cumulative_trapezoid(dsp_conv, lambda_sim, initial=0.0)
    bornes_decalees = bornes + decalage_rep_nm
    cumul_bornes = np.interp(
        bornes_decalees,
        lambda_sim,
        cumul_w,
        left=0.0,
        right=float(cumul_w[-1]),
    )
    puissance_pixel_w = np.maximum(np.diff(cumul_bornes), 0.0)

    # 4. Conversion radiométrique CCD silicium (photons -> photoélectrons -> ADU)
    t_s = float(cfg.t_int_ms) * 1e-3
    energie_photon = (H_J_S * C_M_S) / (lambda_pixels * 1e-9)
    n_photons = (puissance_pixel_w * t_s) / energie_photon
    n_elec_moy = n_photons * qe_silicium(lambda_pixels) * ETA_OPTIQUE_FENTE

    fond_moy_adu = courant_obscurite_moyen_adu(cfg.t_int_ms)
    if cfg.bruit_actif:
        # Bruit de grenaille poissonnien (clip préventif pour stabilité Poisson)
        n_elec_pois = rng.poisson(np.clip(n_elec_moy, 0.0, 1e12)).astype(np.float64)
        # Bruit d'obscurité + bruit de lecture gaussien (modèle EMVA 1288)
        sigma_dark = 40.0 * math.sqrt(max(float(cfg.t_int_ms), 0.1))
        dark_adu = rng.normal(fond_moy_adu, sigma_dark, size=n_pixels)
        lecture_adu = rng.normal(0.0, BRUIT_LECTURE_ADU, size=n_pixels)
        adu_brut = n_elec_pois * GAIN_CONVERSION_ADU_PAR_E + dark_adu + lecture_adu
    else:
        adu_brut = n_elec_moy * GAIN_CONVERSION_ADU_PAR_E + fond_moy_adu

    adu = np.clip(np.rint(adu_brut), 0.0, SATURATION_ADU)

    # 5. Fenêtrage spectral (Centre ± Span/2)
    demi_span = 0.5 * float(cfg.span_nm)
    masque_fenetre = (lambda_pixels >= (cfg.lambda_centre_nm - demi_span)) & (
        lambda_pixels <= (cfg.lambda_centre_nm + demi_span)
    )
    if not np.any(masque_fenetre):
        masque_fenetre = np.ones(n_pixels, dtype=bool)

    saturation_detectee = bool(np.any(adu[masque_fenetre] >= SATURATION_ADU))

    return ResultatSpectrometre(
        lambda_pixels_nm=lambda_pixels,
        adu=adu,
        saturation_detectee=saturation_detectee,
        pas_local_nm=pas_local,
        puissance_pixel_w=puissance_pixel_w,
        masque_fenetre=masque_fenetre,
    )
