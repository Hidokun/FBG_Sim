"""Dispersion chromatique et constantes thermo-photoélastiques (Silice et PMMA).

Fournit les indices de réfraction ``n(λ)``, indices de groupe ``n_g(λ)``,
dispersions matériau ``D_mat(λ)`` et constantes mécaniques/photoélastiques
pour la fibre en silice dopée germanium et la fibre polymère PMMA (POF).
Utilise ``refractiveindex`` en priorité avec repli analytique automatique
(Sellmeier Malitson 1965, Sellmeier Sultanova 2009, Cauchy Tsuda 2018).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from core.types import (
    C_M_S,
    ConfigMateriau,
    ConstantesMateriau,
    ModeleDispersionPMMA,
    Materiau,
)

# Décalage d'indice effectif dû au dopage GeO2 du cœur en silice (n_eff(850 nm) ≈ 1,4560)
DELTA_N_DOPAGE_SILICE: float = 0.0035


def _indice_silice_analytique(lambda_nm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Formule de Sellmeier à 3 termes de Malitson (1965) pour la silice pure."""
    lam_um2 = (lambda_nm / 1000.0) ** 2
    n2_moins_1 = (
        0.6961663 * lam_um2 / (lam_um2 - 0.0684043**2)
        + 0.4079426 * lam_um2 / (lam_um2 - 0.1162414**2)
        + 0.8974794 * lam_um2 / (lam_um2 - 9.896161**2)
    )
    return np.sqrt(1.0 + n2_moins_1)


def _indice_pmma_analytique(
    lambda_nm: NDArray[np.float64],
    modele: ModeleDispersionPMMA,
) -> NDArray[np.float64]:
    """Formules empiriques de dispersion du PMMA (Sultanova 2009 ou Tsuda 2018)."""
    lam_um = lambda_nm / 1000.0
    if modele == "Tsuda":
        return 1.470000 + 0.008354 / (lam_um**2) - 0.0008309 / (lam_um**4)
    lam_um2 = lam_um**2
    n2_moins_1 = 1.1819 * lam_um2 / (lam_um2 - 0.011313)
    return np.sqrt(1.0 + n2_moins_1)


def _indice_analytique_brut(
    nom: Materiau,
    modele_pmma: ModeleDispersionPMMA,
    lambda_nm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Retourne l'indice de réfraction analytique brut (hors dopage cœur)."""
    if nom == "Silice":
        return _indice_silice_analytique(lambda_nm)
    return _indice_pmma_analytique(lambda_nm, modele_pmma)


@lru_cache(maxsize=8)
def _charger_spline_bibliotheque(
    nom: Materiau,
    modele_pmma: ModeleDispersionPMMA,
) -> tuple[CubicSpline | None, Literal["bibliothèque", "analytique"]]:
    """Interroge ``refractiveindex`` sous timeout et construit un spline cubique.

    Met en cache les succès comme les échecs afin d'éviter toute tentative
    répétée si la base hors-ligne/en-ligne est indisponible.
    """
    if os.environ.get("SIMFBG_DISPERSION", "").strip().lower() == "analytique":
        return None, "analytique"

    grille_1nm = np.linspace(745.0, 905.0, 161, dtype=np.float64)
    n_ana_850 = float(_indice_analytique_brut(nom, modele_pmma, np.array([850.0]))[0])

    def _requete() -> NDArray[np.float64]:
        from refractiveindex import RefractiveIndexMaterial  # type: ignore[import-untyped]

        if nom == "Silice":
            mat = RefractiveIndexMaterial(shelf="main", book="SiO2", page="Malitson")
        else:
            mat = RefractiveIndexMaterial(
                shelf="organic",
                book="poly_methyl_methacrylate",
                page=modele_pmma,
            )
        valeurs = mat.get_refractive_index(grille_1nm)
        return np.asarray(valeurs, dtype=np.float64)

    executeur = ThreadPoolExecutor(max_workers=1)
    try:
        futur = executeur.submit(_requete)
        n_lib = futur.result(timeout=3.0)
        if n_lib.shape != grille_1nm.shape or not np.all(np.isfinite(n_lib)):
            return None, "analytique"
        n_lib_850 = float(np.interp(850.0, grille_1nm, n_lib))
        if abs(n_lib_850 - n_ana_850) >= 5e-3:
            return None, "analytique"
        return CubicSpline(grille_1nm, n_lib), "bibliothèque"
    except Exception:
        return None, "analytique"
    finally:
        executeur.shutdown(wait=False, cancel_futures=True)


def source_dispersion_active(cfg: ConfigMateriau) -> Literal["bibliothèque", "analytique"]:
    """Indique si la dispersion provient de ``refractiveindex`` ou du repli analytique."""
    if not cfg.utiliser_bibliotheque:
        return "analytique"
    _, source = _charger_spline_bibliotheque(cfg.nom, cfg.modele_pmma)
    return source


def indice(cfg: ConfigMateriau, lambda_nm: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Calcule l'indice de réfraction matériau ``n(λ)`` (sans décalage de dopage Ge)."""
    lam = np.asarray(lambda_nm, dtype=np.float64)
    if cfg.utiliser_bibliotheque:
        spline, _ = _charger_spline_bibliotheque(cfg.nom, cfg.modele_pmma)
        if spline is not None:
            return np.asarray(spline(lam), dtype=np.float64)
    return _indice_analytique_brut(cfg.nom, cfg.modele_pmma, lam)


def indice_effectif(
    cfg: ConfigMateriau,
    lambda_nm: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Calcule l'indice effectif guidé ``n_eff(λ)`` (incluant Δn_Ge pour la silice)."""
    n_mat = indice(cfg, lambda_nm)
    if cfg.nom == "Silice":
        return n_mat + DELTA_N_DOPAGE_SILICE
    return n_mat


def dn_dlambda(
    cfg: ConfigMateriau,
    lambda_nm: NDArray[np.float64] | float,
    pas_h_nm: float = 0.5,
) -> NDArray[np.float64]:
    """Calcule la dérivée chromatique ``dn_eff / dλ`` en nm⁻¹ par différences centrées."""
    lam = np.asarray(lambda_nm, dtype=np.float64)
    return (indice_effectif(cfg, lam + pas_h_nm) - indice_effectif(cfg, lam - pas_h_nm)) / (
        2.0 * pas_h_nm
    )


def indice_groupe(
    cfg: ConfigMateriau,
    lambda_nm: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Calcule l'indice de groupe ``n_g(λ) = n_eff - λ · dn_eff/dλ``."""
    lam = np.asarray(lambda_nm, dtype=np.float64)
    return indice_effectif(cfg, lam) - lam * dn_dlambda(cfg, lam)


def dispersion_ps_nm_km(
    cfg: ConfigMateriau,
    lambda_nm: NDArray[np.float64] | float,
    pas_h_nm: float = 0.5,
) -> NDArray[np.float64]:
    """Calcule la dispersion chromatique matériau ``D_mat = -(λ/c) d²n/dλ²`` en ps/(nm·km)."""
    lam = np.asarray(lambda_nm, dtype=np.float64)
    n_plus = indice_effectif(cfg, lam + pas_h_nm)
    n_0 = indice_effectif(cfg, lam)
    n_moins = indice_effectif(cfg, lam - pas_h_nm)
    d2n_dlam2 = (n_plus - 2.0 * n_0 + n_moins) / (pas_h_nm**2)
    return -(lam / C_M_S) * d2n_dlam2 * 1e15


def constantes(cfg: ConfigMateriau, lambda_b0_nm: float = 850.0) -> ConstantesMateriau:
    """Retourne l'ensemble des constantes optiques et thermomécaniques du matériau actif.

    Paramètres
    ----------
    cfg : ConfigMateriau
        Configuration matériau choisie.
    lambda_b0_nm : float, optionnel
        Longueur d'onde de Bragg de référence pour évaluer les sensibilités
        ``S_ε`` (pm/µε) et ``S_T`` (pm/K), par défaut ``850.0`` nm.
    """
    src = source_dispersion_active(cfg)
    n_eff_b0 = float(indice_effectif(cfg, np.array([lambda_b0_nm]))[0])
    n_eff_850 = float(indice_effectif(cfg, np.array([850.0]))[0])

    if cfg.nom == "Silice":
        e_f_gpa = 71.3
        nu_f = 0.17
        p11 = 0.121
        p12 = 0.270
        pe = (n_eff_b0**2 / 2.0) * (p12 - nu_f * (p11 + p12))
        alpha_k = 0.55e-6
        dndt_k = 8.6e-6
        k_t_k = alpha_k + dndt_k / n_eff_b0
        att_db_m = 0.002
        n_gaine = 1.451
        seuils = (5000.0, 10000.0, 12000.0)
        modele_disp = "Malitson (1965) + Δn_Ge"
        s_t_pm_k = lambda_b0_nm * k_t_k * 1e3
    else:
        e_f_gpa = float(cfg.e_pmma_gpa)
        nu_f = 0.35
        p11 = 0.300
        p12 = 0.297
        if cfg.pe_pmma_isotrope:
            pe = (n_eff_b0**2 / 2.0) * (p12 - nu_f * (p11 + p12))
        else:
            pe = 0.184
        alpha_k = 70.0e-6
        dndt_k = float(cfg.dndt_pmma)
        if cfg.s_t_override_pm_k is not None:
            s_t_pm_k = float(cfg.s_t_override_pm_k)
            k_t_k = (s_t_pm_k * 1e-3) / lambda_b0_nm
        else:
            k_t_k = alpha_k + dndt_k / n_eff_b0
            s_t_pm_k = lambda_b0_nm * k_t_k * 1e3
        att_db_m = float(cfg.att_pmma_db_m)
        n_gaine = 1.415
        seuils = (15000.0, 40000.0, 60000.0)
        modele_disp = f"PMMA {cfg.modele_pmma}"

    k_eps = 1.0 - pe
    s_eps_pm_ue = lambda_b0_nm * k_eps * 1e-3

    on = math.sqrt(max(n_eff_850**2 - n_gaine**2, 0.0))
    theta_c_deg = math.degrees(math.asin(min(n_gaine / n_eff_850, 1.0)))
    theta_acc_deg = math.degrees(math.asin(min(on, 1.0)))

    return ConstantesMateriau(
        nom=cfg.nom,
        modele_dispersion=modele_disp,
        source_dispersion=src,
        n_eff_850=n_eff_850,
        e_f_gpa=e_f_gpa,
        nu_f=nu_f,
        p11=p11,
        p12=p12,
        pe=pe,
        k_eps=k_eps,
        alpha_k=alpha_k,
        dndt_k=dndt_k,
        k_t_k=k_t_k,
        s_eps_pm_ue=s_eps_pm_ue,
        s_t_pm_k=s_t_pm_k,
        att_db_m=att_db_m,
        n_gaine=n_gaine,
        ouverture_numerique=on,
        theta_c_deg=theta_c_deg,
        theta_acc_deg=theta_acc_deg,
        seuil_sur_ue=seuils[0],
        seuil_alerte_ue=seuils[1],
        seuil_rupture_ue=seuils[2],
    )
