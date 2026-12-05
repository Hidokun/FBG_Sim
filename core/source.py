"""Modèle radiométrique de la source SLED fibrée (750–900 nm).

Génère le spectre super-gaussien d'une diode superluminescente modulé par
l'ondulation résiduelle Fabry-Pérot de la puce active, avec normalisation
stricte de puissance optique, dérive temporelle éventuelle et pertes
d'injection Fresnel + recouvrement modal optionnelles.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

from core.types import ConfigSLED, SignalOptique

ETA_RECOUVREMENT_MODAL: float = 0.92


def perte_injection_lin_et_db(cfg: ConfigSLED, n_coeur: float) -> tuple[float, float]:
    """Calcule le rendement d'injection Fresnel + recouvrement modal.

    Paramètres
    ----------
    cfg : ConfigSLED
        Configuration de la source SLED.
    n_coeur : float
        Indice effectif du cœur de la fibre à la longueur d'onde centrale.

    Retourne
    -------
    tuple[float, float]
        ``(eta_inj_lineaire, perte_injection_db)``.
    """
    if not cfg.inclure_pertes_injection:
        return 1.0, 0.0
    r_fresnel = ((n_coeur - 1.0) / (n_coeur + 1.0)) ** 2
    eta_inj = (1.0 - r_fresnel) * ETA_RECOUVREMENT_MODAL
    eta_inj = max(eta_inj, 1e-12)
    perte_db = -10.0 * math.log10(eta_inj)
    return eta_inj, perte_db


def spectre_sled(
    cfg: ConfigSLED,
    lambda_nm: NDArray[np.float64],
    n_coeur: float = 1.456,
    appliquer_derive: bool = True,
) -> SignalOptique:
    """Calcule la densité spectrale de puissance ``S_SLED(λ)`` en W/nm.

    La puissance intégrée sur ``lambda_nm`` égale exactement
    ``P_0 * (1 + δ_P) * η_inj`` (avec ``δ_P = 0`` si ``appliquer_derive=False``).
    """
    lam = np.asarray(lambda_nm, dtype=np.float64)
    argument = 2.0 * (lam - cfg.lambda0_nm) / max(cfg.fwhm_nm, 1e-6)
    enveloppe = np.exp(-math.log(2.0) * (np.abs(argument) ** (2.0 * cfg.ordre_m)))

    if cfg.ripple_db > 0.0:
        l_puce_nm = cfg.l_puce_mm * 1e6
        phase_fp = (4.0 * math.pi * cfg.ng_puce * l_puce_nm) / lam
        facteur_ripple = 10.0 ** ((cfg.ripple_db / 20.0) * np.cos(phase_fp))
        s_brut = enveloppe * facteur_ripple
    else:
        s_brut = enveloppe

    integrale = float(trapezoid(s_brut, lam))
    if integrale <= 0.0:
        integrale = 1.0

    derive_facteur = 1.0 + (cfg.derive_p_pct / 100.0 if appliquer_derive else 0.0)
    derive_facteur = max(derive_facteur, 0.0)
    eta_inj, _ = perte_injection_lin_et_db(cfg, n_coeur)
    puissance_eff_w = (cfg.p0_mw * 1e-3) * derive_facteur * eta_inj

    dsp = puissance_eff_w * (s_brut / integrale)
    return SignalOptique(lambda_nm=lam, dsp_w_par_nm=dsp)
