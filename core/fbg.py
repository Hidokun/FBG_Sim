"""Solveur FBG par Méthode des Matrices de Transfert (TMM) et cascade WDM.

Implémente la Théorie des Modes Couplés (CMT) par matrices de transfert par
morceaux (Erdogan 1997 ; Kashyap 2009) entièrement vectorisée en ``complex128``
sur la grille spectrale.

Note physique sur la largeur spectrale (Kashyap, 2e éd., Éq. 4.6.14, p. 156) :
La largeur entre premiers zéros d'un FBG uniforme varie en ``λ_B0²`` :
``Δλ_0 = (λ_B0² / (π n_eff L_g)) * sqrt((κ L_g)² + π²)``.
Avec ``λ_B0 = 850 nm``, ``L_g = 10 mm``, ``δn_ac = 6,5e-5`` et ``η = 0,80``,
on obtient ``κ L_g = 1,922`` et ``R_max = tanh²(κ L_g) = 91,79 %``, ce qui
fixe mathématiquement ``Δλ_0 = 0,0582 nm`` et ``FWHM_opt ≈ 0,0432 nm`` (soit
``~0,144 nm`` à 1550 nm par rapport de ``(1550/850)²``). Après convolution par
le spectromètre SR75C-G08 (``FWHM_inst = 0,25 nm``), la largeur mesurée sur
le CCD silicium vaut ``~0,254 nm``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from core.types import ConfigFBG, ProfilApodisation

N_TRONCONS_NON_UNIFORME: int = 50


def centres_troncons(longueur_mm: float, nb_troncons: int) -> NDArray[np.float64]:
    """Retourne les abscisses centrées ``z_k`` (en mètres) sur ``[-L_g/2, +L_g/2]``."""
    l_g_m = float(longueur_mm) * 1e-3
    dz = l_g_m / float(nb_troncons)
    return np.linspace(-0.5 * l_g_m + 0.5 * dz, 0.5 * l_g_m - 0.5 * dz, nb_troncons)


def nombre_troncons_optimal(
    apodisation: ProfilApodisation,
    eps_z: NDArray[np.float64],
) -> int:
    """Choisit ``M = 1`` (exact analytique) si uniforme, sinon ``M = 50`` tronçons."""
    if apodisation == "Uniforme" and (eps_z.size <= 1 or float(np.ptp(eps_z)) < 1e-15):
        return 1
    return N_TRONCONS_NON_UNIFORME


def profil_apodisation(
    nom: ProfilApodisation,
    z_m: NDArray[np.float64],
    l_g_m: float,
) -> NDArray[np.float64]:
    """Calcule la fonction d'apodisation ``f_apod(z_k)`` sur ``[-L_g/2, +L_g/2]``."""
    if nom == "Uniforme":
        return np.ones_like(z_m, dtype=np.float64)
    if nom == "Gaussienne":
        demi_l = max(0.5 * l_g_m, 1e-12)
        return np.exp(-4.0 * math.log(2.0) * ((z_m / demi_l) ** 2))
    # Cosinus surélevé
    return 0.5 * (1.0 + np.cos((2.0 * math.pi * z_m) / max(l_g_m, 1e-12)))


def reponse_tmm(
    cfg_fbg: ConfigFBG,
    lambda_nm: NDArray[np.float64],
    n_eff: NDArray[np.float64],
    eps_z: NDArray[np.float64],
    k_eps: float,
    k_t: float,
    delta_t: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Résout ``R(λ)`` et ``T(λ)`` d'un FBG par matrices de transfert vectorisées.

    Paramètres
    ----------
    cfg_fbg : ConfigFBG
        Paramètres géométriques et d'indice du réseau.
    lambda_nm : NDArray[np.float64]
        Grille spectrale en nanomètres.
    n_eff : NDArray[np.float64]
        Indice effectif dispersif ``n_eff(λ)`` évalué sur ``lambda_nm``.
    eps_z : NDArray[np.float64]
        Profil axial de déformation (sans dimension) par tronçon (ou scalaire 1D).
    k_eps : float
        Facteur de jauge ``1 - p_e``.
    k_t : float
        Sensibilité thermique relative ``α + (1/n_eff)(dn/dT)`` en K⁻¹.
    delta_t : float
        Écart de température ``T - T_0`` en K.

    Retourne
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], float]
        ``(R, T, ecart_energie_max)`` où ``ecart_energie_max = max|R + T - 1|``.
    """
    nb_troncons = nombre_troncons_optimal(cfg_fbg.apodisation, eps_z)
    l_g_m = cfg_fbg.longueur_mm * 1e-3
    dz = l_g_m / float(nb_troncons)
    z_m = centres_troncons(cfg_fbg.longueur_mm, nb_troncons)

    if eps_z.size == nb_troncons:
        eps_k = eps_z
    elif eps_z.size == 1:
        eps_k = np.full(nb_troncons, float(eps_z[0]), dtype=np.float64)
    else:
        z_src = centres_troncons(cfg_fbg.longueur_mm, eps_z.size)
        eps_k = np.interp(z_m, z_src, eps_z)

    f_apod = profil_apodisation(cfg_fbg.apodisation, z_m, l_g_m)
    lambda_b_k_nm = cfg_fbg.lambda_b0_nm * (1.0 + k_eps * eps_k + k_t * delta_t)
    lambda_b_k_m = lambda_b_k_nm * 1e-9

    lam_m = np.asarray(lambda_nm, dtype=np.float64) * 1e-9
    inv_lam_m = 1.0 / lam_m
    pi_eta_dn = math.pi * cfg_fbg.eta * cfg_fbg.dn_ac
    deux_pi_dn_dc = 2.0 * math.pi * cfg_fbg.dn_dc
    deux_pi_neff = 2.0 * math.pi * np.asarray(n_eff, dtype=np.float64)

    f11 = np.ones(lam_m.size, dtype=np.complex128)
    f12 = np.zeros(lam_m.size, dtype=np.complex128)
    f21 = np.zeros(lam_m.size, dtype=np.complex128)
    f22 = np.ones(lam_m.size, dtype=np.complex128)

    # Boucle uniquement sur les M tronçons spatiaux (zéro boucle sur les longueurs d'onde)
    for k in range(nb_troncons):
        apod_k = float(f_apod[k])
        kappa_k = (pi_eta_dn * apod_k) * inv_lam_m
        sigma_hat_k = (
            deux_pi_neff * (inv_lam_m - (1.0 / float(lambda_b_k_m[k])))
            + (deux_pi_dn_dc * apod_k) * inv_lam_m
        )

        gamma_k = np.sqrt((kappa_k**2 - sigma_hat_k**2).astype(np.complex128))
        x = gamma_k * dz
        # Garde-fou anti-débordement conservant la partie imaginaire oscillante
        x_borne = np.clip(x.real, -250.0, 250.0) + 1j * x.imag
        gamma_sur = np.where(np.abs(gamma_k) < 1e-18, 1.0 + 0.0j, gamma_k)
        sinhc_dz = np.where(np.abs(x) < 1e-9, dz + 0.0j, np.sinh(x_borne) / gamma_sur)
        cosh_x = np.cosh(x_borne)

        m11 = cosh_x - 1j * sigma_hat_k * sinhc_dz
        m12 = -1j * kappa_k * sinhc_dz
        m21 = 1j * kappa_k * sinhc_dz
        m22 = cosh_x + 1j * sigma_hat_k * sinhc_dz

        nf11 = m11 * f11 + m12 * f21
        nf12 = m11 * f12 + m12 * f22
        nf21 = m21 * f11 + m22 * f21
        nf22 = m21 * f12 + m22 * f22
        f11, f12, f21, f22 = nf11, nf12, nf21, nf22

    # Calcul indépendant de R et T pour contrôler rigoureusement |R + T - 1|
    r_amp = f21 / f11
    spectre_r = np.abs(r_amp) ** 2
    spectre_t = 1.0 / (np.abs(f11) ** 2)
    ecart_energie = float(np.max(np.abs(spectre_r + spectre_t - 1.0)))

    return spectre_r, spectre_t, ecart_energie


def cascade_wdm(
    r_ref: NDArray[np.float64],
    t_ref: NDArray[np.float64],
    r_capt: NDArray[np.float64],
    t_capt: NDArray[np.float64],
    alpha_att_db_m: float,
    d_sep_m: float,
    ref_active: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Combine en série deux FBG en régime incohérent (L_c ≈ 18 µm ≪ d_sep).

    Inclut le dénominateur d'Airy incohérent ``1 - R_réf · R_capt · L_sep²`` afin
    de préserver rigoureusement la conservation d'énergie même lorsque les deux
    bandes spectrales se recouvrent partiellement.
    """
    if not ref_active:
        return r_capt, t_capt
    l_sep = 10.0 ** (-float(alpha_att_db_m) * float(d_sep_m) / 10.0)
    denom = np.maximum(1.0 - r_ref * r_capt * (l_sep**2), 1e-15)
    t_chaine = (t_ref * t_capt * l_sep) / denom
    r_chaine = r_ref + ((t_ref**2) * r_capt * (l_sep**2)) / denom
    return r_chaine, t_chaine


def attenuation_fibre_lin_et_db(
    alpha_att_db_m: float,
    longueur_m: float,
) -> tuple[float, float]:
    """Calcule la transmission linéaire et la perte en dB d'un tronçon de fibre."""
    perte_db = float(alpha_att_db_m) * float(longueur_m)
    return 10.0 ** (-perte_db / 10.0), perte_db


def largeur_mi_hauteur_optique(
    lambda_nm: NDArray[np.float64],
    spectre_r: NDArray[np.float64],
) -> float:
    """Estime précisément la FWHM optique d'un spectre de réflectivité ``R(λ)``."""
    if spectre_r.size < 3:
        return float("nan")
    r_max = float(np.max(spectre_r))
    if r_max <= 0.0:
        return float("nan")
    seuil = 0.5 * r_max
    indices = np.where(spectre_r >= seuil)[0]
    if indices.size == 0:
        return float("nan")
    i_gauche = int(indices[0])
    i_droite = int(indices[-1])

    if i_gauche > 0:
        r0, r1 = float(spectre_r[i_gauche - 1]), float(spectre_r[i_gauche])
        frac = (seuil - r0) / max(r1 - r0, 1e-18)
        lam_g = float(lambda_nm[i_gauche - 1] + frac * (lambda_nm[i_gauche] - lambda_nm[i_gauche - 1]))
    else:
        lam_g = float(lambda_nm[i_gauche])

    if i_droite < spectre_r.size - 1:
        r0, r1 = float(spectre_r[i_droite]), float(spectre_r[i_droite + 1])
        frac = (seuil - r0) / min(r1 - r0, -1e-18) if r1 < r0 else 0.0
        lam_d = float(lambda_nm[i_droite] + frac * (lambda_nm[i_droite + 1] - lambda_nm[i_droite]))
    else:
        lam_d = float(lambda_nm[i_droite])

    return max(lam_d - lam_g, 0.0)
