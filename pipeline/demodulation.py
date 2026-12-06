"""Algorithmes de démodulation spectrale et propagation d'incertitudes GUM.

Implémente 4 méthodes de détection de pic (réflexion) et de creux (transmission) :
1. ``Maximum brut`` (argmax)
2. ``Interpolation parabolique`` (3 points)
3. ``Centroïde pondéré`` (-3 dB / mi-hauteur)
4. ``Ajustement Gaussien (lmfit)`` avec chaîne déterministe de repli
   (``lmfit`` -> ``curve_fit`` -> ``centroide`` -> ``parabolique`` -> ``argmax`` -> ``echec``).

Propage automatiquement les incertitudes combinées (ajustement + répétabilité
+ incertitude sur les sensibilités ``k_ε`` et ``k_T``) via ``uncertainties.ufloat``
en conservant les corrélations sur les longueurs d'onde de référence ``avant``.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import curve_fit
from uncertainties import ufloat

from core.materials import constantes
from core.spectrometer import (
    BRUIT_LECTURE_ADU,
    GAIN_CONVERSION_ADU_PAR_E,
    SATURATION_ADU,
    courant_obscurite_moyen_adu,
)
from core.types import (
    ConfigBanc,
    ConstantesMateriau,
    MesurePic,
    MethodeDemodulation,
    ModeInterrogation,
    ResultatDemodulation,
    ResultatSpectrometre,
    StatutAjustement,
)


def formater_ufloat_texte(val: object, nb_chiffres: int = 2) -> str:
    """Formate un ``ufloat`` avec le symbole ``±`` (ou renvoie ``NaN`` si invalide)."""
    try:
        nom = float(val.nominal_value)  # type: ignore[attr-defined]
        std = float(val.std_dev)  # type: ignore[attr-defined]
    except AttributeError:
        return f"{val}"
    if not np.isfinite(nom):
        return "NaN"
    if not np.isfinite(std) or std <= 0.0:
        return f"{nom:.{nb_chiffres}f}"
    return f"{nom:.{nb_chiffres}f} ± {std:.{nb_chiffres}f}"


def formater_ufloat_latex(val: object, nb_chiffres: int = 2) -> str:
    """Formate un ``ufloat`` pour LaTeX avec ``\\pm``."""
    try:
        nom = float(val.nominal_value)  # type: ignore[attr-defined]
        std = float(val.std_dev)  # type: ignore[attr-defined]
    except AttributeError:
        return f"{val}"
    if not np.isfinite(nom):
        return r"\text{NaN}"
    if not np.isfinite(std) or std <= 0.0:
        return f"{nom:.{nb_chiffres}f}"
    return f"{nom:.{nb_chiffres}f} \\pm {std:.{nb_chiffres}f}"


def _modele_gaussien(x: NDArray[np.float64], amp: float, mu: float, sigma: float, fond: float) -> NDArray[np.float64]:
    """Modèle gaussien + fond continu pour ``scipy.optimize.curve_fit``."""
    return amp * np.exp(-0.5 * (((x - mu) / sigma) ** 2)) + fond


def _calculer_r2(y_obs: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Calcule le coefficient de détermination ``R²``."""
    ss_res = float(np.sum((y_obs - y_pred) ** 2))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    if ss_tot <= 1e-18:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def _estimer_fond_local(y_win: NDArray[np.float64]) -> float:
    """Estime le fond local à partir des bords de la fenêtre."""
    n_bord = max(2, len(y_win) // 10)
    bords = np.concatenate([y_win[:n_bord], y_win[-n_bord:]])
    return float(np.median(bords))


def _pic_parabolique(
    x_win: NDArray[np.float64],
    y_win: NDArray[np.float64],
    idx_max: int,
    pas_local_max: float,
    fond_local: float,
    fwhm_est: float,
) -> Optional[MesurePic]:
    """Interpolation quadratique sur 3 points autour du pixel extrémal."""
    if idx_max <= 0 or idx_max >= len(x_win) - 1:
        return None
    x3 = x_win[idx_max - 1 : idx_max + 2]
    y3 = y_win[idx_max - 1 : idx_max + 2]
    dx = x3 - x3[1]
    coeffs = np.polyfit(dx, y3, 2)
    a, b, _ = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    if a >= -1e-18:
        return None
    sommet_dx = -b / (2.0 * a)
    if abs(sommet_dx) > float(max(abs(dx[0]), abs(dx[2]))):
        return None
    lam_sommet = float(x3[1] + sommet_dx)
    amp = float(y_win[idx_max]) - fond_local
    return MesurePic(
        lambda_nm=lam_sommet,
        fwhm_nm=fwhm_est,
        amplitude=amp,
        r2=1.0,
        stderr_nm=pas_local_max / math.sqrt(12.0),
        statut_ajustement="parabolique",
    )


def _pic_centroide(
    x_win: NDArray[np.float64],
    y_win: NDArray[np.float64],
    idx_max: int,
    pas_local_max: float,
    fond_local: float,
    fwhm_inst_nm: float,
) -> Optional[MesurePic]:
    """Centroïde pondéré par l'intensité au-dessus du seuil à mi-hauteur (-3 dB)."""
    y_net = y_win - fond_local
    amp = float(y_net[idx_max])
    if amp <= 0.0:
        return None
    demi_fen = max(3.5 * fwhm_inst_nm, 0.8)
    lam_max = float(x_win[idx_max])
    masque_loc = (x_win >= lam_max - demi_fen) & (x_win <= lam_max + demi_fen)
    x_loc = x_win[masque_loc]
    y_loc = y_net[masque_loc]
    seuil = 0.5 * amp
    masque_3db = y_loc >= seuil
    if int(np.sum(masque_3db)) < 2:
        return None
    poids = np.maximum(y_loc[masque_3db] - seuil, 0.0)
    if float(np.sum(poids)) <= 1e-18:
        poids = np.maximum(y_loc[masque_3db], 0.0)
    if float(np.sum(poids)) <= 1e-18:
        return None
    lam_c = float(np.sum(x_loc[masque_3db] * poids) / np.sum(poids))
    fwhm = float(x_loc[masque_3db][-1] - x_loc[masque_3db][0])
    fwhm = max(fwhm, pas_local_max)
    return MesurePic(
        lambda_nm=lam_c,
        fwhm_nm=fwhm,
        amplitude=amp,
        r2=1.0,
        stderr_nm=pas_local_max / math.sqrt(12.0),
        statut_ajustement="centroide",
    )


def _pic_gaussien_lmfit(
    x_loc: NDArray[np.float64],
    y_loc: NDArray[np.float64],
    lam_max: float,
    amp_0: float,
    fond_0: float,
    fwhm_inst_nm: float,
) -> Optional[MesurePic]:
    """Ajustement gaussien via ``lmfit`` (``GaussianModel + ConstantModel``)."""
    try:
        from lmfit.models import ConstantModel, GaussianModel  # type: ignore[import-untyped]

        sigma_0 = max(fwhm_inst_nm / 2.354820045, 0.05)
        modele = GaussianModel(prefix="fbg_") + ConstantModel(prefix="fond_")
        params = modele.make_params()
        params["fbg_center"].set(value=lam_max, min=float(x_loc[0]), max=float(x_loc[-1]))
        params["fbg_sigma"].set(value=sigma_0, min=0.015, max=max(0.5 * float(x_loc[-1] - x_loc[0]), 0.5))
        params["fbg_amplitude"].set(value=max(amp_0, 1e-9) * sigma_0 * math.sqrt(2.0 * math.pi), min=0.0)
        params["fond_c"].set(value=fond_0)

        res = modele.fit(y_loc, params, x=x_loc)
        if not res.success:
            return None
        r2 = _calculer_r2(y_loc, res.best_fit)
        if not np.isfinite(r2) or r2 < 0.5:
            return None
        mu = float(res.params["fbg_center"].value)
        sigma = float(res.params["fbg_sigma"].value)
        fwhm = 2.354820045 * sigma
        hauteur = float(res.params["fbg_amplitude"].value) / max(sigma * math.sqrt(2.0 * math.pi), 1e-12)
        stderr = res.params["fbg_center"].stderr
        if stderr is None or not np.isfinite(float(stderr)) or float(stderr) <= 0.0:
            pas_moy = float(np.mean(np.diff(x_loc))) if x_loc.size > 1 else 0.04
            stderr_val = pas_moy / math.sqrt(12.0)
        else:
            stderr_val = float(stderr)
        return MesurePic(
            lambda_nm=mu,
            fwhm_nm=fwhm,
            amplitude=hauteur,
            r2=r2,
            stderr_nm=stderr_val,
            statut_ajustement="lmfit",
        )
    except Exception:
        return None


def _pic_gaussien_curve_fit(
    x_loc: NDArray[np.float64],
    y_loc: NDArray[np.float64],
    lam_max: float,
    amp_0: float,
    fond_0: float,
    fwhm_inst_nm: float,
) -> Optional[MesurePic]:
    """Ajustement gaussien de secours via ``scipy.optimize.curve_fit``."""
    try:
        sigma_0 = max(fwhm_inst_nm / 2.354820045, 0.05)
        demi_span = max(0.5 * float(x_loc[-1] - x_loc[0]), 0.5)
        p0 = [max(amp_0, 1e-6), lam_max, sigma_0, fond_0]
        bornes_inf = [0.0, float(x_loc[0]), 0.015, -np.inf]
        bornes_sup = [np.inf, float(x_loc[-1]), demi_span, np.inf]
        popt, pcov = curve_fit(
            _modele_gaussien,
            x_loc,
            y_loc,
            p0=p0,
            bounds=(bornes_inf, bornes_sup),
            maxfev=4000,
        )
        y_pred = _modele_gaussien(x_loc, *popt)
        r2 = _calculer_r2(y_loc, y_pred)
        if not np.isfinite(r2) or r2 < 0.5:
            return None
        mu = float(popt[1])
        sigma = float(popt[2])
        stderr_val = float(np.sqrt(max(pcov[1, 1], 0.0))) if pcov is not None else 0.0
        if not np.isfinite(stderr_val) or stderr_val <= 0.0:
            pas_moy = float(np.mean(np.diff(x_loc))) if x_loc.size > 1 else 0.04
            stderr_val = pas_moy / math.sqrt(12.0)
        return MesurePic(
            lambda_nm=mu,
            fwhm_nm=2.354820045 * sigma,
            amplitude=float(popt[0]),
            r2=r2,
            stderr_nm=stderr_val,
            statut_ajustement="curve_fit",
        )
    except Exception:
        return None


def detecter_pic(
    lambda_nm: NDArray[np.float64],
    y: NDArray[np.float64],
    pas_local_nm: NDArray[np.float64],
    bornes: tuple[float, float],
    methode: MethodeDemodulation,
    fwhm_inst_nm: float = 0.25,
    seuil_prominence: float = 0.0,
) -> MesurePic:
    """Détecte un pic spectral dans ``[bornes[0], bornes[1]]`` avec chaîne de repli.

    Paramètres
    ----------
    lambda_nm : NDArray[np.float64]
        Longueurs d'onde des pixels (nm).
    y : NDArray[np.float64]
        Signal positif (ADU nets en réflexion ou ``1 - T_norm`` en transmission).
    pas_local_nm : NDArray[np.float64]
        Pas local par pixel issu de ``np.gradient``.
    bornes : tuple[float, float]
        Intervalle de recherche ``(λ_min, λ_max)`` en nm.
    methode : MethodeDemodulation
        Méthode demandée parmi les 4 algorithmes implémentés.
    fwhm_inst_nm : float, optionnel
        Résolution instrumentale pour dimensionner la fenêtre d'ajustement.
    seuil_prominence : float, optionnel
        Amplitude minimale requise au-dessus du fond local pour valider le pic.
    """
    masque = (lambda_nm >= bornes[0]) & (lambda_nm <= bornes[1]) & np.isfinite(y)
    if int(np.sum(masque)) < 3:
        return MesurePic(float("nan"), float("nan"), 0.0, 0.0, float("nan"), "echec")

    x_win = lambda_nm[masque]
    y_win = y[masque]
    pas_win = pas_local_nm[masque]

    idx_max = int(np.argmax(y_win))
    lam_max = float(x_win[idx_max])
    pas_max = float(pas_win[idx_max])
    fond_local = _estimer_fond_local(y_win)
    amp_pic = float(y_win[idx_max]) - fond_local

    # Exclut les spectres plats, saturés ou purement large bande (ex. cassure Fresnel)
    seuil_fond = 0.25 * max(fond_local, 0.0) if seuil_prominence > 1.0 else 0.0
    if (
        not np.isfinite(amp_pic)
        or amp_pic <= max(seuil_prominence, seuil_fond, 1e-9)
        or float(np.ptp(y_win)) <= 1e-12
    ):
        return MesurePic(float("nan"), float("nan"), max(amp_pic, 0.0), 0.0, float("nan"), "echec")

    # Estimation simple de FWHM par comptage de points au-dessus de mi-hauteur
    au_dessus = x_win[(y_win - fond_local) >= 0.5 * amp_pic]
    fwhm_est = float(au_dessus[-1] - au_dessus[0]) if au_dessus.size >= 2 else float(fwhm_inst_nm)
    fwhm_est = max(fwhm_est, pas_max)
    if fwhm_est > max(5.0 * float(fwhm_inst_nm), 3.0):
        return MesurePic(float("nan"), float("nan"), amp_pic, 0.0, float("nan"), "echec")

    if methode == "Maximum brut":
        return MesurePic(lam_max, fwhm_est, amp_pic, 1.0, pas_max / math.sqrt(12.0), "argmax")

    if methode == "Interpolation parabolique":
        res = _pic_parabolique(x_win, y_win, idx_max, pas_max, fond_local, fwhm_est)
        if res is not None:
            return res
        return MesurePic(lam_max, fwhm_est, amp_pic, 1.0, pas_max / math.sqrt(12.0), "argmax")

    if methode == "Centroïde pondéré":
        res = _pic_centroide(x_win, y_win, idx_max, pas_max, fond_local, fwhm_inst_nm)
        if res is not None:
            return res
        res_p = _pic_parabolique(x_win, y_win, idx_max, pas_max, fond_local, fwhm_est)
        if res_p is not None:
            return res_p
        return MesurePic(lam_max, fwhm_est, amp_pic, 1.0, pas_max / math.sqrt(12.0), "argmax")

    # Ajustement Gaussien (lmfit) + chaîne complète de repli
    demi_fen = max(4.0 * float(fwhm_inst_nm), 0.8)
    m_loc = (x_win >= lam_max - demi_fen) & (x_win <= lam_max + demi_fen)
    if int(np.sum(m_loc)) >= 5:
        x_loc = x_win[m_loc]
        y_loc = y_win[m_loc]
        res_lm = _pic_gaussien_lmfit(x_loc, y_loc, lam_max, amp_pic, fond_local, fwhm_inst_nm)
        if res_lm is not None:
            return res_lm
        res_cf = _pic_gaussien_curve_fit(x_loc, y_loc, lam_max, amp_pic, fond_local, fwhm_inst_nm)
        if res_cf is not None:
            return res_cf

    res_c = _pic_centroide(x_win, y_win, idx_max, pas_max, fond_local, fwhm_inst_nm)
    if res_c is not None:
        return res_c
    res_p = _pic_parabolique(x_win, y_win, idx_max, pas_max, fond_local, fwhm_est)
    if res_p is not None:
        return res_p
    return MesurePic(lam_max, fwhm_est, amp_pic, 1.0, pas_max / math.sqrt(12.0), "argmax")


def _signal_detection_et_seuil(
    spectre: ResultatSpectrometre,
    t_norm_pixels: Optional[NDArray[np.float64]],
    mode: ModeInterrogation,
    t_int_ms: float,
    moniteur: Optional[ResultatSpectrometre] = None,
) -> tuple[NDArray[np.float64], float, float]:
    """Prépare le signal de détection, son bruit théorique et le seuil."""
    if mode == "Transmission" and t_norm_pixels is not None:
        y = 1.0 - t_norm_pixels
        fond_obsc = courant_obscurite_moyen_adu(t_int_ms)
        sigma_dark = 40.0 * math.sqrt(max(t_int_ms, 0.1))
        fen = spectre.masque_fenetre
        s_trans_net = np.maximum(spectre.adu[fen] - fond_obsc, 0.0)
        s_cont = float(np.percentile(s_trans_net, 90)) if s_trans_net.size > 0 else 0.0

        sigma_bruit = 0.02
        if moniteur is not None and s_cont > 100.0:
            s_mon_net = np.maximum(moniteur.adu[fen] - fond_obsc, 0.0)
            s_mon_cont = float(np.percentile(s_mon_net, 90)) if s_mon_net.size > 0 else 0.0
            if s_mon_cont > 50.0:
                sig_tr = math.sqrt(
                    BRUIT_LECTURE_ADU**2 + sigma_dark**2 + s_cont * GAIN_CONVERSION_ADU_PAR_E
                )
                sig_mo = math.sqrt(
                    BRUIT_LECTURE_ADU**2 + sigma_dark**2 + s_mon_cont * GAIN_CONVERSION_ADU_PAR_E
                )
                sigma_bruit = math.sqrt((sig_tr / s_cont) ** 2 + (sig_mo / s_mon_cont) ** 2)

        seuil_prom = max(4.0 * sigma_bruit, 0.05)
        return y, sigma_bruit, seuil_prom

    fond_obsc = courant_obscurite_moyen_adu(t_int_ms)
    # Ne pas tronquer sous zéro pour conserver un bruit de fond centré sans biais positif
    y = spectre.adu - fond_obsc
    sigma_dark = 40.0 * math.sqrt(max(t_int_ms, 0.1))
    sigma_bruit = math.sqrt(BRUIT_LECTURE_ADU**2 + sigma_dark**2)
    seuil_prom = max(4.0 * sigma_bruit, 25.0)
    return y, sigma_bruit, seuil_prom


def _bornes_fenetres_wdm(
    lam_pix: NDArray[np.float64],
    masque_fenetre: NDArray[np.bool_],
    config: ConfigBanc,
    etat_apres: bool,
) -> tuple[Optional[tuple[float, float]], tuple[float, float]]:
    """Détermine les bornes spectrales de recherche référence et capteur."""
    lam_fen = lam_pix[masque_fenetre]
    f_min, f_max = float(lam_fen[0]), float(lam_fen[-1])
    if not config.thermique.ref_temp_active:
        return None, (f_min, f_max)

    lb_ref0 = float(config.fbg_reference.lambda_b0_nm)
    lb_capt0 = float(config.fbg_capteur.lambda_b0_nm)
    milieu = 0.5 * (lb_ref0 + lb_capt0)

    if lb_ref0 < lb_capt0:
        b_ref_sup = min(milieu, lb_ref0 + 2.5) if etat_apres else milieu
        b_ref = (max(f_min, lb_ref0 - 2.5), min(f_max, b_ref_sup))
        b_capt = (max(f_min, b_ref[1]), f_max)
    else:
        b_ref_inf = max(milieu, lb_ref0 - 2.5) if etat_apres else milieu
        b_ref = (max(f_min, b_ref_inf), min(f_max, lb_ref0 + 2.5))
        b_capt = (f_min, min(f_max, b_ref[0]))

    return b_ref, b_capt


def _statut_pire(s1: StatutAjustement, s2: StatutAjustement) -> StatutAjustement:
    """Retourne le statut le plus dégradé entre deux détections de pics."""
    ordre: dict[StatutAjustement, int] = {
        "lmfit": 0,
        "curve_fit": 1,
        "centroide": 2,
        "parabolique": 3,
        "argmax": 4,
        "echec": 5,
    }
    return s1 if ordre[s1] >= ordre[s2] else s2


def demoduler(
    spectre_apres: ResultatSpectrometre,
    methode: MethodeDemodulation,
    *,
    spectre_avant: ResultatSpectrometre,
    config: ConfigBanc,
    consts: ConstantesMateriau,
    mode: ModeInterrogation,
    t_norm_avant: Optional[NDArray[np.float64]] = None,
    t_norm_apres: Optional[NDArray[np.float64]] = None,
    eps_vraie_ue: float = 0.0,
    moniteur_avant: Optional[ResultatSpectrometre] = None,
    moniteur_apres: Optional[ResultatSpectrometre] = None,
) -> ResultatDemodulation:
    """Démodule les spectres avant/après et propage les incertitudes GUM (``UFloat``)."""
    alertes: list[str] = []
    t_int_ms = config.spectrometre.t_int_ms
    fwhm_inst = config.spectrometre.fwhm_inst_nm
    sigma_rep = (
        float(config.spectrometre.sigma_rep_nm)
        if config.spectrometre.bruit_repetabilite_connecteur
        else 0.0
    )

    y_av, sigma_bruit_av, seuil_av = _signal_detection_et_seuil(
        spectre_avant, t_norm_avant, mode, t_int_ms, moniteur=moniteur_avant
    )
    y_ap, sigma_bruit_ap, seuil_ap = _signal_detection_et_seuil(
        spectre_apres, t_norm_apres, mode, t_int_ms, moniteur=moniteur_apres
    )

    lam_pix_av = spectre_avant.lambda_pixels_nm
    pas_loc_av = spectre_avant.pas_local_nm
    lam_pix_ap = spectre_apres.lambda_pixels_nm
    pas_loc_ap = spectre_apres.pas_local_nm
    fen_av = spectre_avant.masque_fenetre
    fen_ap = spectre_apres.masque_fenetre

    b_ref_av, b_capt_av = _bornes_fenetres_wdm(lam_pix_av, fen_av, config, etat_apres=False)
    b_ref_ap, b_capt_ap = _bornes_fenetres_wdm(lam_pix_ap, fen_ap, config, etat_apres=True)

    pic_capt0 = detecter_pic(
        lam_pix_av, y_av, pas_loc_av, b_capt_av, methode, fwhm_inst, seuil_av
    )
    pic_capt1 = detecter_pic(
        lam_pix_ap, y_ap, pas_loc_ap, b_capt_ap, methode, fwhm_inst, seuil_ap
    )

    pic_ref0: Optional[MesurePic] = None
    pic_ref1: Optional[MesurePic] = None
    if config.thermique.ref_temp_active and b_ref_av is not None and b_ref_ap is not None:
        pic_ref0 = detecter_pic(
            lam_pix_av, y_av, pas_loc_av, b_ref_av, methode, fwhm_inst, seuil_av
        )
        pic_ref1 = detecter_pic(
            lam_pix_ap, y_ap, pas_loc_ap, b_ref_ap, methode, fwhm_inst, seuil_ap
        )

    # Vérification de recouvrement spectral WDM
    if (
        pic_ref1 is not None
        and np.isfinite(pic_ref1.lambda_nm)
        and np.isfinite(pic_capt1.lambda_nm)
        and abs(pic_capt1.lambda_nm - pic_ref1.lambda_nm) < 1.5 * fwhm_inst
    ):
        alertes.append(
            f"Risque de recouvrement spectral WDM : |λ_capt - λ_réf| = "
            f"{abs(pic_capt1.lambda_nm - pic_ref1.lambda_nm):.3f} nm < 1,5 × FWHM_inst."
        )

    if pic_capt1.statut_ajustement == "echec" or pic_capt0.statut_ajustement == "echec":
        alertes.append(
            f"Échec de détection du pic capteur ({methode}) : pic absent, hors fenêtre ou masqué."
        )
    elif methode == "Ajustement Gaussien (lmfit)" and pic_capt1.statut_ajustement != "lmfit":
        alertes.append(
            f"Ajustement lmfit non convergé : repli automatique activé sur '{pic_capt1.statut_ajustement}'."
        )

    if pic_ref1 is not None and (
        pic_ref1.statut_ajustement == "echec" or (pic_ref0 is not None and pic_ref0.statut_ajustement == "echec")
    ):
        alertes.append(
            f"Échec de détection du pic de référence température ({methode}) : compensation impossible."
        )

    # Construction des grandeurs GUM (ufloat) :
    # - corrélations conservées sur l'état initial 'avant'
    # - gigue connecteur partagée en mode commun entre capteur et référence lors d'une même acquisition
    gigue_av_u = ufloat(0.0, sigma_rep, tag="gigue_av") if sigma_rep > 0.0 else 0.0
    gigue_ap_u = ufloat(0.0, sigma_rep, tag="gigue_ap") if sigma_rep > 0.0 else 0.0

    def _en_ufloat(pic: MesurePic, gigue_commune: object) -> object:
        if not np.isfinite(pic.lambda_nm):
            return ufloat(float("nan"), float("nan"))
        u_meth = pic.stderr_nm if np.isfinite(pic.stderr_nm) else 0.0
        return ufloat(pic.lambda_nm, u_meth) + gigue_commune  # type: ignore[operator]

    lam_capt0_u = _en_ufloat(pic_capt0, gigue_av_u)
    lam_capt1_u = _en_ufloat(pic_capt1, gigue_ap_u)

    s_eps_nm_par_ue = ufloat(
        consts.s_eps_pm_ue * 1e-3,
        abs(consts.s_eps_pm_ue * 1e-3) * config.demod.incert_rel_keps,
    )
    # Sensibilité thermique S_T évaluée à la longueur d'onde du FBG de référence
    ratio_ref_capt = config.fbg_reference.lambda_b0_nm / max(config.fbg_capteur.lambda_b0_nm, 1.0)
    s_t_ref_nom = (consts.s_t_pm_k * 1e-3) * ratio_ref_capt
    s_t_nm_par_k = ufloat(
        s_t_ref_nom,
        abs(s_t_ref_nom) * config.demod.incert_rel_kt,
    )

    if np.isfinite(pic_capt0.lambda_nm) and np.isfinite(pic_capt1.lambda_nm):
        dl_capt_u = lam_capt1_u - lam_capt0_u  # type: ignore[operator]
        eps_brute_u = dl_capt_u / s_eps_nm_par_ue
        delta_lambda_pm = (pic_capt1.lambda_nm - pic_capt0.lambda_nm) * 1e3
    else:
        dl_capt_u = None
        eps_brute_u = ufloat(float("nan"), float("nan"))
        delta_lambda_pm = float("nan")

    lam_ref0_u: Optional[object] = None
    lam_ref1_u: Optional[object] = None
    delta_t_mes_u: Optional[object] = None
    eps_comp_u: Optional[object] = None
    num_comp_u: Optional[object] = None

    if pic_ref0 is not None and pic_ref1 is not None:
        lam_ref0_u = _en_ufloat(pic_ref0, gigue_av_u)
        lam_ref1_u = _en_ufloat(pic_ref1, gigue_ap_u)
        if np.isfinite(pic_ref0.lambda_nm) and np.isfinite(pic_ref1.lambda_nm):
            dl_ref_u = lam_ref1_u - lam_ref0_u  # type: ignore[operator]
            delta_t_mes_u = dl_ref_u / s_t_nm_par_k
            if np.isfinite(pic_capt0.lambda_nm) and np.isfinite(pic_capt1.lambda_nm):
                ratio_lb = config.fbg_capteur.lambda_b0_nm / max(config.fbg_reference.lambda_b0_nm, 1.0)
                num_comp_u = (lam_capt1_u - lam_capt0_u) - ratio_lb * dl_ref_u  # type: ignore[operator]
                eps_comp_u = num_comp_u / s_eps_nm_par_ue
            else:
                eps_comp_u = ufloat(float("nan"), float("nan"))
        else:
            delta_t_mes_u = ufloat(float("nan"), float("nan"))
            eps_comp_u = ufloat(float("nan"), float("nan"))

    # SNR optique cohérent (10 log10 en puissance optique) et déformation minimale détectable
    amp_ap = pic_capt1.amplitude
    if mode == "Transmission" and t_norm_apres is not None:
        snr_db = (
            10.0 * math.log10(max(amp_ap, 1e-6) / max(sigma_bruit_ap, 1e-6))
            if np.isfinite(amp_ap) and amp_ap > 0
            else float("nan")
        )
    else:
        sigma_shot = math.sqrt(max(amp_ap, 0.0) * GAIN_CONVERSION_ADU_PAR_E)
        sigma_tot = math.sqrt(sigma_bruit_ap**2 + sigma_shot**2)
        snr_db = (
            10.0 * math.log10(max(amp_ap, 1e-6) / max(sigma_tot, 1e-6))
            if np.isfinite(amp_ap) and amp_ap > 0
            else float("nan")
        )

    num_ref = num_comp_u if num_comp_u is not None else dl_capt_u
    if num_ref is not None and np.isfinite(float(num_ref.std_dev)):  # type: ignore[attr-defined]
        eps_min_ue = float(num_ref.std_dev) / max(consts.s_eps_pm_ue * 1e-3, 1e-12)  # type: ignore[attr-defined]
    else:
        eps_min_ue = float("nan")

    statut_global = pic_capt1.statut_ajustement
    if pic_ref1 is not None:
        statut_global = _statut_pire(statut_global, pic_ref1.statut_ajustement)

    val_mes_u = eps_comp_u if eps_comp_u is not None else eps_brute_u
    val_mes = float(val_mes_u.nominal_value)  # type: ignore[attr-defined]
    if np.isfinite(val_mes):
        erreur_abs = val_mes - eps_vraie_ue
        erreur_rel = (abs(erreur_abs) / abs(eps_vraie_ue) * 100.0) if abs(eps_vraie_ue) > 1e-6 else 0.0
    else:
        erreur_abs = float("nan")
        erreur_rel = float("nan")

    return ResultatDemodulation(
        lambda_capteur_nm=lam_capt1_u,
        lambda_ref_nm=lam_ref1_u,
        lambda_capteur0_nm=lam_capt0_u,
        lambda_ref0_nm=lam_ref0_u,
        fwhm_nm=pic_capt1.fwhm_nm,
        r2=pic_capt1.r2,
        stderr_nm=pic_capt1.stderr_nm,
        statut_ajustement=statut_global,
        epsilon_brute=eps_brute_u,
        epsilon_comp=eps_comp_u,
        delta_T_mes=delta_t_mes_u,
        delta_lambda_pm=delta_lambda_pm,
        snr_db=snr_db,
        epsilon_min_ue=eps_min_ue,
        erreur_abs_ue=erreur_abs,
        erreur_rel_pct=erreur_rel,
        alertes=alertes,
    )


# ---------------------------------------------------------------------------
# Importation et démodulation de spectres expérimentaux (CSV / TXT / TSV)
# ---------------------------------------------------------------------------


def _normaliser_nombre_csv(jeton: str) -> float:
    """Convertit une chaîne numérique (point ou virgule décimale) en flottant."""
    nettoye = jeton.strip().strip('"').strip("'").replace(" ", "")
    if "," in nettoye and "." not in nettoye:
        nettoye = nettoye.replace(",", ".")
    return float(nettoye)


def charger_spectre_experimental(
    contenu: bytes | str,
    lambda_centre_nm: float = 845.0,
    span_nm: float = 154.0,
) -> ResultatSpectrometre:
    """Parse un fichier spectre expérimental (CSV/TXT/TSV à 2 colonnes λ, intensité).

    Accepte les séparateurs ``;``, ``\\t``, ``,`` ou espaces ainsi que la virgule
    décimale française, ignore les en-têtes textuels et retourne un objet
    ``ResultatSpectrometre`` directement exploitable par la démodulation.
    """
    if isinstance(contenu, bytes):
        try:
            texte = contenu.decode("utf-8-sig")
        except UnicodeDecodeError:
            texte = contenu.decode("latin-1")
    else:
        texte = contenu

    paires: list[tuple[float, float]] = []
    for ligne in texte.splitlines():
        s = ligne.strip()
        if not s or s.startswith("#"):
            continue
        if ";" in s:
            morceaux = [m for m in s.split(";") if m.strip()]
        elif "\t" in s:
            morceaux = [m for m in s.split("\t") if m.strip()]
        elif "," in s:
            morceaux = [m for m in s.split(",") if m.strip()]
            # Gère le cas où la virgule sert de séparateur décimal sur 2 colonnes séparées par espaces
            if len(morceaux) == 2 and re.search(r"\d,\d+\s+\d", s):
                morceaux = s.split()
        else:
            morceaux = s.split()

        if len(morceaux) < 2:
            continue
        try:
            lam = _normaliser_nombre_csv(morceaux[0])
            intensite = _normaliser_nombre_csv(morceaux[1])
        except ValueError:
            continue
        if math.isfinite(lam) and math.isfinite(intensite):
            paires.append((lam, intensite))

    if len(paires) < 10:
        raise ValueError(
            "Le fichier spectre doit contenir au moins 10 lignes numériques valides "
            "(colonnes : longueur d'onde en nm, intensité)."
        )

    donnees = np.array(paires, dtype=np.float64)
    ordre = np.argsort(donnees[:, 0])
    lam_brut = donnees[ordre, 0]
    adu_brut = donnees[ordre, 1]

    lam_uniq, idx_uniq = np.unique(lam_brut, return_index=True)
    adu_uniq = adu_brut[idx_uniq]
    if lam_uniq.size < 10 or float(np.ptp(lam_uniq)) <= 0.0:
        raise ValueError("Grille de longueurs d'onde insuffisante ou dégénérée.")

    pas_loc = np.gradient(lam_uniq)
    demi_span = 0.5 * float(span_nm)
    masque_fen = (lam_uniq >= (lambda_centre_nm - demi_span)) & (
        lam_uniq <= (lambda_centre_nm + demi_span)
    )
    if int(np.sum(masque_fen)) < 5:
        masque_fen = np.ones(lam_uniq.size, dtype=bool)

    return ResultatSpectrometre(
        lambda_pixels_nm=lam_uniq,
        adu=adu_uniq,
        saturation_detectee=bool(np.any(adu_uniq[masque_fen] >= SATURATION_ADU)),
        pas_local_nm=pas_loc,
        puissance_pixel_w=np.zeros_like(adu_uniq),
        masque_fenetre=masque_fen,
    )


def generer_csv_exemple_experimental(config: Optional[ConfigBanc] = None) -> tuple[bytes, bytes]:
    """Génère deux fichiers CSV exemples réalistes (Avant et Après contrainte)."""
    from pipeline.bench import executer_banc

    cfg = config if config is not None else ConfigBanc()
    res = executer_banc(cfg)
    lignes_av = ["Longueur_onde_nm;Intensite_ADU"]
    lignes_ap = ["Longueur_onde_nm;Intensite_ADU"]
    for lam, y_av, y_ap in zip(
        res.avant.mesure.lambda_pixels_nm,
        res.avant.mesure.adu,
        res.apres.mesure.adu,
    ):
        lignes_av.append(f"{lam:.6f};{y_av:.1f}")
        lignes_ap.append(f"{lam:.6f};{y_ap:.1f}")
    return (
        "\n".join(lignes_av).encode("utf-8-sig"),
        "\n".join(lignes_ap).encode("utf-8-sig"),
    )


def demoduler_spectres_experimentaux(
    spectre_apres: ResultatSpectrometre,
    config: ConfigBanc,
    spectre_avant: Optional[ResultatSpectrometre] = None,
) -> dict[str, ResultatDemodulation]:
    """Exécute les 4 algorithmes de démodulation sur un spectre expérimental importé."""
    consts = constantes(config.materiau, lambda_b0_nm=config.fbg_capteur.lambda_b0_nm)
    mode = config.optique.mode

    def _preparer_transmission(spec: ResultatSpectrometre) -> Optional[NDArray[np.float64]]:
        if mode != "Transmission":
            return None
        fen = spec.masque_fenetre
        vals = spec.adu[fen] if np.any(fen) else spec.adu
        cont = float(np.percentile(vals, 95)) if vals.size > 0 else 1.0
        cont = max(cont, 1e-12)
        return np.clip(spec.adu / cont, 0.0, 2.5)

    def _mettre_echelle_si_normalise(spec: ResultatSpectrometre) -> tuple[ResultatSpectrometre, bool]:
        if mode == "Réflexion" and float(np.max(spec.adu)) <= 5.0:
            return replace(spec, adu=spec.adu * 30_000.0 + courant_obscurite_moyen_adu(config.spectrometre.t_int_ms)), True
        return spec, False

    spec_ap_eff, norm_ap = _mettre_echelle_si_normalise(spectre_apres)

    if spectre_avant is None:
        # Référence synthétique à ε=0, ΔT=0 si l'utilisateur ne fournit que le spectre contraint
        from core.fbg import cascade_wdm, reponse_tmm
        from core.materials import indice_effectif
        from core.source import spectre_sled
        from core.spectrometer import acquerir
        from core.types import grille_spectrale

        lam_grid = grille_spectrale(config.pas_nm)
        n_eff = indice_effectif(config.materiau, lam_grid)
        r_c, t_c, _ = reponse_tmm(
            config.fbg_capteur, lam_grid, n_eff, np.zeros(1), consts.k_eps, consts.k_t_k, 0.0
        )
        if config.thermique.ref_temp_active:
            r_r, t_r, _ = reponse_tmm(
                config.fbg_reference, lam_grid, n_eff, np.zeros(1), consts.k_eps, consts.k_t_k, 0.0
            )
        else:
            r_r = np.zeros_like(lam_grid)
            t_r = np.ones_like(lam_grid)
        r_ch, t_ch = cascade_wdm(
            r_r, t_r, r_c, t_c, consts.att_db_m, config.optique.d_sep_m, config.thermique.ref_temp_active
        )
        sig = spectre_sled(config.sled, lam_grid, n_coeur=consts.n_eff_850, appliquer_derive=False)
        sig_etat = sig.multiplier(r_ch if mode == "Réflexion" else t_ch)
        cfg_spec = replace(config.spectrometre, bruit_actif=False)
        spec_av_eff = acquerir(sig_etat, cfg_spec)
        norm_av = False
    else:
        spec_av_eff, norm_av = _mettre_echelle_si_normalise(spectre_avant)

    t_norm_av = _preparer_transmission(spec_av_eff)
    t_norm_ap = _preparer_transmission(spec_ap_eff)

    methodes: tuple[MethodeDemodulation, ...] = (
        "Maximum brut",
        "Interpolation parabolique",
        "Centroïde pondéré",
        "Ajustement Gaussien (lmfit)",
    )
    resultats: dict[str, ResultatDemodulation] = {}
    for meth in methodes:
        res_m = demoduler(
            spec_ap_eff,
            meth,
            spectre_avant=spec_av_eff,
            config=config,
            consts=consts,
            mode=mode,
            t_norm_avant=t_norm_av,
            t_norm_apres=t_norm_ap,
            eps_vraie_ue=0.0,
        )
        if norm_ap or norm_av:
            alertes_maj = list(res_m.alertes) + [
                "Spectre normalisé détecté (max ≤ 5) : mise à l'échelle automatique appliquée pour la démodulation."
            ]
            res_m = replace(res_m, alertes=alertes_maj)
        resultats[meth] = res_m
    return resultats
