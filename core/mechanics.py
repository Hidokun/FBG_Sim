"""Modèles mécaniques des 4 bancs de contrainte et garde-fous de rupture.

Calcule le profil axial de déformation ``ε_z(z_k)`` sur les tronçons du FBG,
la contrainte axiale dans la fibre ``σ_f``, la déformation transversale ``ε_⊥``,
les grandeurs d'effort et le statut mécanique par rapport aux seuils matériau.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from core.types import (
    ConfigMecanique,
    ConstantesMateriau,
    EtatMecanique,
    G_M_S2,
    MateriauBarreau,
)

PROPRIETES_BARREAUX: dict[MateriauBarreau, tuple[float, float]] = {
    "Aluminium": (69.0, 0.33),
    "Acier": (210.0, 0.30),
    "PMMA": (3.0, 0.35),
}


def proprietes_barreau(
    materiau: MateriauBarreau,
    e_perso_gpa: float = 69.0,
    nu_perso: float = 0.33,
) -> tuple[float, float]:
    """Retourne ``(E_bar_GPa, nu_bar)`` pour le matériau de barreau sélectionné."""
    if materiau in PROPRIETES_BARREAUX:
        return PROPRIETES_BARREAUX[materiau]
    return float(e_perso_gpa), float(nu_perso)


def calculer_etat_mecanique(
    cfg: ConfigMecanique,
    consts: ConstantesMateriau,
    z_m: NDArray[np.float64],
) -> tuple[EtatMecanique, list[str]]:
    """Calcule l'état mécanique complet le long du FBG capteur et les alertes associées.

    Paramètres
    ----------
    cfg : ConfigMecanique
        Configuration mécanique active.
    consts : ConstantesMateriau
        Constantes matériau de la fibre optique active.
    z_m : NDArray[np.float64]
        Abscisses locales des tronçons du FBG (m), centrées en ``0``.

    Retourne
    -------
    tuple[EtatMecanique, list[str]]
        ``(etat_mecanique, alertes)``.
    """
    alertes: list[str] = []
    n_pts = max(int(z_m.size), 1)

    if not cfg.contrainte_active:
        eps_z = np.zeros(n_pts, dtype=np.float64)
        return (
            EtatMecanique(
                eps_z=eps_z,
                eps_moy_ue=0.0,
                grad_eps_ue=0.0,
                sigma_f_mpa=0.0,
                eps_perp_ue=0.0,
                force_n=0.0,
                n_tours_vis=0.0,
                statut="Domaine élastique",
                marge_rupture_pct=100.0,
                uniforme=True,
                fibre_rompue=False,
            ),
            alertes,
        )

    eta = float(cfg.eta_collage)
    n_tours = 0.0
    force_n = 0.0
    uniforme = True

    if cfg.methode == "Déformation directe":
        eps_val = eta * float(cfg.eps_direct_ue) * 1e-6
        eps_z = np.full(n_pts, eps_val, dtype=np.float64)
        nu_trans = consts.nu_f
    elif cfg.methode == "Vis micrométrique":
        delta_l_m = float(cfg.delta_l_mm) * 1e-3
        l0_m = max(float(cfg.l0_mm) * 1e-3, 1e-6)
        n_tours = float(cfg.delta_l_mm) / max(float(cfg.pas_vis_mm), 1e-6)
        eps_val = eta * (delta_l_m / l0_m)
        eps_z = np.full(n_pts, eps_val, dtype=np.float64)
        nu_trans = consts.nu_f
    elif cfg.methode == "Flexion 4 points / 2 appuis":
        e_bar_gpa, nu_bar = proprietes_barreau(
            cfg.materiau_barreau, cfg.e_bar_gpa, cfg.nu_bar
        )
        e_bar_pa = e_bar_gpa * 1e9
        b_m = max(float(cfg.b_mm) * 1e-3, 1e-6)
        h_m = max(float(cfg.h_mm) * 1e-3, 1e-6)
        a_m = max(float(cfg.a_mm) * 1e-3, 0.0)
        force_n = float(cfg.masse_kg) * G_M_S2
        inertie = (b_m * (h_m**3)) / 12.0
        moment = force_n * a_m
        eps_val = eta * ((moment * (0.5 * h_m)) / (e_bar_pa * inertie))
        eps_z = np.full(n_pts, eps_val, dtype=np.float64)
        nu_trans = nu_bar
    else:
        # Poutre encastrée-libre (Cantilever) : produit un gradient axial réel sur z_k
        e_bar_gpa, nu_bar = proprietes_barreau(
            cfg.materiau_barreau, cfg.e_bar_gpa, cfg.nu_bar
        )
        e_bar_pa = e_bar_gpa * 1e9
        l_cant_m = max(float(cfg.l_cant_mm) * 1e-3, 1e-4)
        h_cant_m = max(float(cfg.h_cant_mm) * 1e-3, 1e-5)
        b_m = max(float(cfg.b_mm) * 1e-3, 1e-6)
        x0_m = float(cfg.x0_mm) * 1e-3
        delta_m = float(cfg.fleche_mm) * 1e-3
        inertie = (b_m * (h_cant_m**3)) / 12.0
        force_n = (3.0 * e_bar_pa * inertie * delta_m) / (l_cant_m**3)

        bras_levier = l_cant_m - (x0_m + z_m)
        if np.any(bras_levier < 0.0):
            alertes.append(
                "Géométrie cantilever : la position x₀ + L_g/2 dépasse la longueur L de la poutre ; "
                "tronçons hors poutre ramenés à ε = 0."
            )
            bras_levier = np.maximum(bras_levier, 0.0)
        eps_z = eta * ((3.0 * h_cant_m * bras_levier) / (2.0 * (l_cant_m**3))) * delta_m
        nu_trans = nu_bar
        uniforme = float(np.ptp(eps_z)) < 1e-15

    eps_moy = float(np.mean(eps_z))
    eps_moy_ue = eps_moy * 1e6
    grad_eps_ue = float(np.ptp(eps_z)) * 1e6
    eps_max_ue = float(np.max(np.abs(eps_z))) * 1e6
    sigma_f_mpa = consts.e_f_gpa * 1e3 * eps_moy
    eps_perp_ue = -nu_trans * eps_moy_ue

    marge_rupture_pct = max(
        0.0,
        (1.0 - eps_max_ue / max(consts.seuil_rupture_ue, 1.0)) * 100.0,
    )

    fibre_rompue = False
    if eps_max_ue <= consts.seuil_sur_ue:
        statut = "Domaine élastique"
    elif eps_max_ue <= consts.seuil_rupture_ue:
        statut = "Alerte limite élastique / viscoélastique"
        if eps_max_ue >= consts.seuil_alerte_ue:
            alertes.append(
                f"Alerte limite élastique / viscoélastique ({consts.nom}) : "
                f"ε_max = {eps_max_ue:.0f} µε approche la rupture ({consts.seuil_rupture_ue:.0f} µε)."
            )
        else:
            alertes.append(
                f"Sollicitation élevée ({consts.nom}) au-delà du seuil de service "
                f"({consts.seuil_sur_ue:.0f} µε) : {eps_max_ue:.0f} µε."
            )
    else:
        statut = "Rupture fibre dépassée"
        fibre_rompue = True
        alertes.append(
            f"RUPTURE FIBRE DÉPASSÉE ({consts.nom}) : ε_max = {eps_max_ue:.0f} µε "
            f"> seuil {consts.seuil_rupture_ue:.0f} µε. Signal de Bragg capteur perdu."
        )

    return (
        EtatMecanique(
            eps_z=eps_z,
            eps_moy_ue=eps_moy_ue,
            grad_eps_ue=grad_eps_ue,
            sigma_f_mpa=sigma_f_mpa,
            eps_perp_ue=eps_perp_ue,
            force_n=force_n,
            n_tours_vis=n_tours,
            statut=statut,
            marge_rupture_pct=marge_rupture_pct,
            uniforme=uniforme,
            fibre_rompue=fibre_rompue,
        ),
        alertes,
    )
