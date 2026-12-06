"""Orchestrateur du banc optique FBG et balayage d'étalonnage paramétrique.

Assemble tous les sous-systèmes physiques (source SLED, coupleur 90/10,
circulateur ou coupleur 50/50, connectique, fibre, cascade WDM FBG référence
+ capteur, banc mécanique, environnement thermique et spectromètre SR75C-G08)
pour exécuter systématiquement les états « Avant contrainte » et « Après
contrainte », dresser le bilan de puissance étape par étape et démoduler les
4 algorithmes de mesure.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.fbg import (
    attenuation_fibre_lin_et_db,
    cascade_wdm,
    centres_troncons,
    largeur_mi_hauteur_optique,
    nombre_troncons_optimal,
    reponse_tmm,
)
from core.materials import (
    constantes,
    dispersion_ps_nm_km,
    indice_effectif,
    indice_groupe,
)
from core.mechanics import calculer_etat_mecanique
from core.passive_optics import (
    Circulateur,
    Coupleur5050,
    Coupleur9010,
    PertesConnecteurs,
)
from core.source import perte_injection_lin_et_db, spectre_sled
from core.spectrometer import acquerir, courant_obscurite_moyen_adu
from core.thermal import delta_temperature, verifier_alerte_thermique
from core.types import (
    ConfigBanc,
    ConstantesMateriau,
    EtapeBilan,
    EtatMecanique,
    Materiau,
    MethodeDemodulation,
    ResultatBanc,
    ResultatDemodulation,
    ResultatSpectrometre,
    SignalOptique,
    SpectresEtat,
    grille_spectrale,
    valider_config,
)
from pipeline.demodulation import demoduler

METHODES_DEMODULATION: tuple[MethodeDemodulation, ...] = (
    "Maximum brut",
    "Interpolation parabolique",
    "Centroïde pondéré",
    "Ajustement Gaussien (lmfit)",
)


def _normaliser_transmission(
    trans: ResultatSpectrometre,
    mon: ResultatSpectrometre,
    k_cal: float,
    t_int_ms: float,
) -> NDArray[np.float64]:
    """Calcule ``T_mes(λ) = S_trans(λ) / (K_cal · S_mon(λ))`` après soustraction d'obscurité."""
    fond = courant_obscurite_moyen_adu(t_int_ms)
    s_trans_net = np.maximum(trans.adu - fond, 0.0)
    s_mon_net = np.maximum(mon.adu - fond, 0.0)
    t_norm = np.ones_like(s_trans_net, dtype=np.float64)
    valide = s_mon_net > 50.0
    t_norm[valide] = s_trans_net[valide] / (max(k_cal, 1e-12) * s_mon_net[valide])
    return np.clip(t_norm, 0.0, 2.5)


def _executer_etat(
    cfg: ConfigBanc,
    consts: ConstantesMateriau,
    lambda_nm: NDArray[np.float64],
    n_eff: NDArray[np.float64],
    eps_z: NDArray[np.float64],
    delta_t: float,
    appliquer_derive: bool,
    fibre_rompue: bool,
    seed_offset_sig: int,
    seed_offset_mon: int,
    construire_bilan: bool = False,
) -> tuple[
    SpectresEtat,
    list[EtapeBilan],
    float,
    float,
    float,
    float,
]:
    """Simule un état complet du banc (``avant`` ou ``après``) et son bilan éventuel."""
    n_c_lambda0 = float(indice_effectif(cfg.materiau, np.array([cfg.sled.lambda0_nm]))[0])
    sig_sled = spectre_sled(cfg.sled, lambda_nm, n_coeur=n_c_lambda0, appliquer_derive=appliquer_derive)

    c9010 = Coupleur9010(cfg.optique.ratio_9010, cfg.optique.el_9010_db)
    circ = Circulateur(cfg.optique.il12_db, cfg.optique.il23_db, cfg.optique.iso13_db)
    c5050 = Coupleur5050(cfg.optique.el_5050_db, cfg.optique.terminaison)
    conn = PertesConnecteurs(cfg.optique.n_conn, cfg.optique.il_conn_db)
    t_fib, perte_fib_db = attenuation_fibre_lin_et_db(consts.att_db_m, cfg.fbg_capteur.l_fibre_m)

    # Réponse des réseaux de Bragg (TMM vectorisée)
    if fibre_rompue:
        r_fresnel_cassure = ((consts.n_eff_850 - 1.0) / (consts.n_eff_850 + 1.0)) ** 2
        r_capt = np.full_like(lambda_nm, r_fresnel_cassure, dtype=np.float64)
        t_capt = np.zeros_like(lambda_nm, dtype=np.float64)
        ecart_capt = 0.0
    else:
        r_capt, t_capt, ecart_capt = reponse_tmm(
            cfg.fbg_capteur, lambda_nm, n_eff, eps_z, consts.k_eps, consts.k_t_k, delta_t
        )

    fwhm_opt_nm = largeur_mi_hauteur_optique(lambda_nm, r_capt) if not fibre_rompue else float("nan")
    r_max_fbg = float(np.max(r_capt)) if not fibre_rompue else 0.0

    if cfg.thermique.ref_temp_active:
        r_ref, t_ref, ecart_ref = reponse_tmm(
            cfg.fbg_reference,
            lambda_nm,
            n_eff,
            np.zeros(1, dtype=np.float64),
            consts.k_eps,
            consts.k_t_k,
            delta_t,
        )
    else:
        r_ref = np.zeros_like(lambda_nm, dtype=np.float64)
        t_ref = np.ones_like(lambda_nm, dtype=np.float64)
        ecart_ref = 0.0

    ecart_energie = max(ecart_capt, ecart_ref)
    r_chaine, t_chaine = cascade_wdm(
        r_ref,
        t_ref,
        r_capt,
        t_capt,
        consts.att_db_m,
        cfg.optique.d_sep_m,
        ref_active=cfg.thermique.ref_temp_active,
    )

    bilan: list[EtapeBilan] = []

    def _ajouter_bilan(nom: str, perte_db: float, sig: SignalOptique) -> None:
        if construire_bilan:
            p_w = sig.puissance_totale_w()
            bilan.append(
                EtapeBilan(
                    nom_etape=nom,
                    perte_db=perte_db,
                    puissance_mw=p_w * 1e3,
                    puissance_dbm=sig.puissance_totale_dbm(),
                )
            )

    _, perte_inj_db = perte_injection_lin_et_db(cfg.sled, n_c_lambda0)
    _ajouter_bilan("Sortie SLED fibrée", perte_inj_db, sig_sled)

    sig_90 = c9010.appliquer_voie_principale(sig_sled)
    _ajouter_bilan("Coupleur 90/10 (voie 90 %)", c9010.perte_voie_principale_db, sig_90)

    sig_mon_opt = c9010.appliquer_voie_moniteur(sig_sled)
    spec_mon = acquerir(sig_mon_opt, cfg.spectrometre, seed_offset=seed_offset_mon)

    if cfg.optique.mode == "Réflexion":
        if cfg.optique.routage == "Circulateur 3 ports":
            sig_aller_rout = circ.appliquer_aller(sig_90)
            _ajouter_bilan("Circulateur (Port 1 → 2)", circ.perte_12_db, sig_aller_rout)
        else:
            sig_aller_rout = c5050.appliquer_traversee(sig_90)
            _ajouter_bilan("Coupleur 50/50 (aller)", c5050.perte_traversee_db, sig_aller_rout)

        sig_aller_conn = conn.appliquer(sig_aller_rout)
        _ajouter_bilan(f"Connecteurs aller ({cfg.optique.n_conn}×)", conn.perte_db, sig_aller_conn)

        sig_aller_fib = sig_aller_conn.mise_a_echelle(t_fib)
        _ajouter_bilan(f"Fibre liaison aller ({cfg.fbg_capteur.l_fibre_m:.1f} m)", perte_fib_db, sig_aller_fib)

        sig_apres_fbg = sig_aller_fib.multiplier(r_chaine)
        p_in_fbg = sig_aller_fib.puissance_totale_w()
        p_out_fbg = sig_apres_fbg.puissance_totale_w()
        perte_fbg_db = -10.0 * math.log10(max(p_out_fbg / max(p_in_fbg, 1e-23), 1e-23))
        _ajouter_bilan("Réflexion chaîne FBG", perte_fbg_db, sig_apres_fbg)

        sig_ret_fib = sig_apres_fbg.mise_a_echelle(t_fib)
        _ajouter_bilan("Fibre liaison retour", perte_fib_db, sig_ret_fib)

        sig_ret_conn = conn.appliquer(sig_ret_fib)
        _ajouter_bilan("Connecteurs retour", conn.perte_db, sig_ret_conn)

        if cfg.optique.routage == "Circulateur 3 ports":
            sig_utile = circ.appliquer_retour(sig_ret_conn)
            _ajouter_bilan("Circulateur (Port 2 → 3)", circ.perte_23_db, sig_utile)
            sig_parasite = sig_90.mise_a_echelle(circ.fuite_13_lin)
            nom_parasite = f"Fond de fuite circulateur (ISO {cfg.optique.iso13_db:.0f} dB)"
            perte_para_db = cfg.optique.iso13_db
            k_cal = (
                c9010.transmission_principale_lin
                * circ.transmission_12_lin
                * (conn.transmission_lin**2)
                * (t_fib**2)
                * circ.transmission_23_lin
            ) / max(c9010.transmission_moniteur_lin, 1e-12)
        else:
            sig_utile = c5050.appliquer_traversee(sig_ret_conn)
            _ajouter_bilan("Coupleur 50/50 (retour)", c5050.perte_traversee_db, sig_utile)
            sig_parasite = sig_90.mise_a_echelle(c5050.retroreflexion_lin)
            nom_parasite = f"Rétro-réflexion branche libre ({cfg.optique.terminaison})"
            perte_para_db = c5050.perte_aller_retour_db + c5050.return_loss_db
            k_cal = (
                c9010.transmission_principale_lin
                * (c5050.transmission_traversee_lin**2)
                * (conn.transmission_lin**2)
                * (t_fib**2)
            ) / max(c9010.transmission_moniteur_lin, 1e-12)

        _ajouter_bilan("Entrée spectromètre (signal)", 0.0, sig_utile)
        _ajouter_bilan(nom_parasite, perte_para_db, sig_parasite)
        sig_total = SignalOptique(
            lambda_nm=lambda_nm,
            dsp_w_par_nm=sig_utile.dsp_w_par_nm + sig_parasite.dsp_w_par_nm,
        )
        _ajouter_bilan("Total reçu spectromètre", 0.0, sig_total)
        _ajouter_bilan("Voie 10 % (moniteur référence)", c9010.perte_voie_moniteur_db, sig_mon_opt)
    else:
        sig_conn = conn.appliquer(sig_90)
        _ajouter_bilan(f"Connecteurs ({cfg.optique.n_conn}×)", conn.perte_db, sig_conn)

        sig_fib = sig_conn.mise_a_echelle(t_fib)
        _ajouter_bilan(f"Fibre liaison ({cfg.fbg_capteur.l_fibre_m:.1f} m)", perte_fib_db, sig_fib)

        sig_utile = sig_fib.multiplier(t_chaine)
        p_in_fbg = sig_fib.puissance_totale_w()
        p_out_fbg = sig_utile.puissance_totale_w()
        perte_fbg_db = -10.0 * math.log10(max(p_out_fbg / max(p_in_fbg, 1e-23), 1e-23))
        _ajouter_bilan("Transmission chaîne FBG", perte_fbg_db, sig_utile)
        _ajouter_bilan("Entrée spectromètre (signal)", 0.0, sig_utile)
        _ajouter_bilan("Voie 10 % (moniteur référence)", c9010.perte_voie_moniteur_db, sig_mon_opt)

        sig_total = sig_utile
        k_cal = (
            c9010.transmission_principale_lin * conn.transmission_lin * t_fib
        ) / max(c9010.transmission_moniteur_lin, 1e-12)

    spec_sig = acquerir(sig_total, cfg.spectrometre, seed_offset=seed_offset_sig)
    etat = SpectresEtat(
        ideal=sig_total,
        mesure=spec_sig,
        moniteur=spec_mon,
        t_norm_pixels=None,
    )
    return etat, bilan, k_cal, fwhm_opt_nm, r_max_fbg, ecart_energie


def executer_banc(config: ConfigBanc) -> ResultatBanc:
    """Exécute la simulation complète du banc FBG (états Avant et Après contrainte)."""
    cfg, alertes_val = valider_config(config)
    alertes: list[str] = list(alertes_val)

    lambda_nm = grille_spectrale(cfg.pas_nm)
    consts = constantes(cfg.materiau, lambda_b0_nm=cfg.fbg_capteur.lambda_b0_nm)
    n_eff = indice_effectif(cfg.materiau, lambda_nm)

    # Avertissement physique : hypothèse monomode de la TMM face à l'ON élevée d'une POF PMMA
    if cfg.materiau.nom == "PMMA":
        alertes.append(
            "Modèle monomode appliqué à une fibre polymère potentiellement multimode : résultats indicatifs."
        )

    # Grille spatiale mécanique cohérente avec le nombre de tronçons
    m_max = 50
    z_m_meca = centres_troncons(cfg.fbg_capteur.longueur_mm, m_max)
    etat_meca, alertes_meca = calculer_etat_mecanique(cfg.mecanique, consts, z_m_meca)
    alertes.extend(alertes_meca)

    # Si l'apodisation et la déformation sont uniformes, réduire à M = 1 tronçon
    nb_t = nombre_troncons_optimal(cfg.fbg_capteur.apodisation, etat_meca.eps_z)
    if nb_t == 1:
        eps_eff = np.array([float(np.mean(etat_meca.eps_z))], dtype=np.float64)
    else:
        eps_eff = etat_meca.eps_z

    d_t = delta_temperature(cfg.thermique)
    alertes.extend(verifier_alerte_thermique(cfg.thermique, consts))

    # État 1 : Avant contrainte (ε = 0, ΔT = 0, δ_P = 0)
    avant_brut, _, k_cal, fwhm_opt_av, r_max_av, ecart_av = _executer_etat(
        cfg,
        consts,
        lambda_nm,
        n_eff,
        np.zeros(1, dtype=np.float64),
        delta_t=0.0,
        appliquer_derive=False,
        fibre_rompue=False,
        seed_offset_sig=0,
        seed_offset_mon=101,
        construire_bilan=False,
    )

    # État 2 : Après contrainte (ε actif, ΔT actif, dérive δ_P active)
    apres_brut, bilan, _, fwhm_opt_ap, r_max_ap, ecart_ap = _executer_etat(
        cfg,
        consts,
        lambda_nm,
        n_eff,
        eps_eff,
        delta_t=d_t,
        appliquer_derive=True,
        fibre_rompue=etat_meca.fibre_rompue,
        seed_offset_sig=1,
        seed_offset_mon=102,
        construire_bilan=True,
    )

    fwhm_opt_nm = fwhm_opt_ap if np.isfinite(fwhm_opt_ap) else fwhm_opt_av
    r_max_fbg = r_max_ap if not etat_meca.fibre_rompue else r_max_av

    ecart_energie = max(ecart_av, ecart_ap)
    if ecart_energie > 1e-10:
        alertes.append(f"Écart de conservation d'énergie TMM inhabituel : {ecart_energie:.2e}.")

    # Normalisation par voie 10 % (moniteur simultané ou référence initiale si case décochée)
    mon_ref_avant = avant_brut.moniteur
    mon_pour_apres = (
        apres_brut.moniteur if cfg.optique.normaliser_voie10 else avant_brut.moniteur
    )
    assert mon_ref_avant is not None and mon_pour_apres is not None

    t_norm_av = _normaliser_transmission(
        avant_brut.mesure, mon_ref_avant, k_cal, cfg.spectrometre.t_int_ms
    )
    t_norm_ap = _normaliser_transmission(
        apres_brut.mesure, mon_pour_apres, k_cal, cfg.spectrometre.t_int_ms
    )

    avant = replace(avant_brut, t_norm_pixels=t_norm_av)
    apres = replace(apres_brut, t_norm_pixels=t_norm_ap)

    if avant.mesure.saturation_detectee or apres.mesure.saturation_detectee:
        if cfg.optique.mode == "Transmission":
            alertes.append(
                "Saturation CCD détectée (65 535 ADU) en mode Transmission : "
                "réduire le temps d'intégration t_int (≈ 1,0 ms recommandé en transmission)."
            )
        else:
            alertes.append(
                "Saturation CCD détectée (65 535 ADU) : réduire P₀ ou le temps d'intégration t_int."
            )

    if (avant.moniteur is not None and avant.moniteur.saturation_detectee) or (
        apres.moniteur is not None and apres.moniteur.saturation_detectee
    ):
        alertes.append(
            "Saturation CCD détectée sur la voie moniteur 10 % (65 535 ADU) : "
            "la normalisation de puissance est faussée ; réduire P₀ ou le temps d'intégration t_int."
        )

    # Exécution des 4 méthodes de démodulation
    mesures_par_methode: dict[str, ResultatDemodulation] = {}
    for meth in METHODES_DEMODULATION:
        mesures_par_methode[meth] = demoduler(
            apres.mesure,
            meth,
            spectre_avant=avant.mesure,
            config=cfg,
            consts=consts,
            mode=cfg.optique.mode,
            t_norm_avant=t_norm_av,
            t_norm_apres=t_norm_ap,
            eps_vraie_ue=etat_meca.eps_moy_ue,
            moniteur_avant=mon_ref_avant,
            moniteur_apres=mon_pour_apres,
        )

    mesures = mesures_par_methode[cfg.demod.methode]
    for al in mesures.alertes:
        if al not in alertes:
            alertes.append(al)

    return ResultatBanc(
        config=cfg,
        avant=avant,
        apres=apres,
        bilan_puissance=bilan,
        alertes=alertes,
        etat_mecanique=etat_meca,
        mesures=mesures,
        mesures_par_methode=mesures_par_methode,
        constantes_materiau=consts,
        eps_vraie_ue=etat_meca.eps_moy_ue,
        delta_T_vrai_c=d_t,
        fwhm_opt_nm=fwhm_opt_nm,
        r_max_fbg=r_max_fbg,
        ecart_energie_tmm=ecart_energie,
        fwhm_opt_avant_nm=fwhm_opt_av,
        r_max_fbg_avant=r_max_av,
    )


def comparer_routages_bilan(config: ConfigBanc) -> tuple[list[EtapeBilan], list[EtapeBilan]]:
    """Calcule les bilans de puissance Circulateur vs Coupleur 50/50 pour comparaison."""
    cfg_circ = replace(config, optique=replace(config.optique, mode="Réflexion", routage="Circulateur 3 ports"))
    cfg_c50 = replace(config, optique=replace(config.optique, mode="Réflexion", routage="Coupleur 50/50"))
    return executer_banc(cfg_circ).bilan_puissance, executer_banc(cfg_c50).bilan_puissance


def balayage_etalonnage(
    config: ConfigBanc,
    nb_points: int = 12,
    val_max: Optional[float] = None,
    materiaux: tuple[Materiau, ...] = ("Silice", "PMMA"),
    val_min: float = 0.0,
) -> pd.DataFrame:
    """Effectue un balayage paramétrique continu et compare les 4 algorithmes.

    Compromis résolution / temps de calcul : n'utilise le pas rapide
    ``0,01 nm`` que si la FWHM optique du réseau est couverte par au moins 8 points.
    """
    nb_pts = max(int(nb_points), 5)
    meth_meca = config.mecanique.methode

    if val_max is None:
        if meth_meca == "Déformation directe":
            vmax = 4000.0
        elif meth_meca == "Vis micrométrique":
            vmax = 1.0
        elif meth_meca == "Flexion 4 points / 2 appuis":
            vmax = 5.0
        else:
            vmax = 20.0
    else:
        vmax = float(val_max)

    vmin = float(val_min)
    if vmin > vmax:
        vmin, vmax = vmax, vmin
    valeurs = np.linspace(vmin, vmax, nb_pts, dtype=np.float64)

    # Critère d'échantillonnage spectral minimal (au moins 8 points dans la FWHM optique)
    res_test = executer_banc(replace(config, pas_nm=0.005))
    pas_balayage = 0.01 if (np.isfinite(res_test.fwhm_opt_nm) and res_test.fwhm_opt_nm / 0.01 >= 8.0) else 0.005

    lignes: list[dict[str, float | str]] = []
    lambda_nm = grille_spectrale(pas_balayage)
    z_m_meca = centres_troncons(config.fbg_capteur.longueur_mm, 50)

    for mat_nom in materiaux:
        cfg_mat = replace(
            config,
            materiau=replace(config.materiau, nom=mat_nom),
            mecanique=replace(config.mecanique, contrainte_active=True),
            pas_nm=pas_balayage,
        )
        cfg_mat, _ = valider_config(cfg_mat)
        consts = constantes(cfg_mat.materiau, lambda_b0_nm=cfg_mat.fbg_capteur.lambda_b0_nm)
        n_eff = indice_effectif(cfg_mat.materiau, lambda_nm)
        d_t = delta_temperature(cfg_mat.thermique)

        # État Avant pré-calculé une seule fois par matériau
        avant_brut, _, k_cal, _, _, _ = _executer_etat(
            cfg_mat,
            consts,
            lambda_nm,
            n_eff,
            np.zeros(1, dtype=np.float64),
            delta_t=0.0,
            appliquer_derive=False,
            fibre_rompue=False,
            seed_offset_sig=0,
            seed_offset_mon=101,
            construire_bilan=False,
        )
        assert avant_brut.moniteur is not None
        t_norm_av = _normaliser_transmission(
            avant_brut.mesure, avant_brut.moniteur, k_cal, cfg_mat.spectrometre.t_int_ms
        )

        for idx_pt, val in enumerate(valeurs):
            if meth_meca == "Déformation directe":
                meca_pt = replace(cfg_mat.mecanique, eps_direct_ue=float(val))
            elif meth_meca == "Vis micrométrique":
                meca_pt = replace(cfg_mat.mecanique, delta_l_mm=float(val))
            elif meth_meca == "Flexion 4 points / 2 appuis":
                meca_pt = replace(cfg_mat.mecanique, masse_kg=float(val))
            else:
                meca_pt = replace(cfg_mat.mecanique, fleche_mm=float(val))

            etat_meca, _ = calculer_etat_mecanique(meca_pt, consts, z_m_meca)
            nb_t = nombre_troncons_optimal(cfg_mat.fbg_capteur.apodisation, etat_meca.eps_z)
            eps_eff = (
                np.array([float(np.mean(etat_meca.eps_z))], dtype=np.float64)
                if nb_t == 1
                else etat_meca.eps_z
            )
            cfg_pt = replace(cfg_mat, mecanique=meca_pt)
            apres_brut, _, _, _, _, _ = _executer_etat(
                cfg_pt,
                consts,
                lambda_nm,
                n_eff,
                eps_eff,
                delta_t=d_t,
                appliquer_derive=True,
                fibre_rompue=etat_meca.fibre_rompue,
                seed_offset_sig=10 + idx_pt,
                seed_offset_mon=200 + idx_pt,
                construire_bilan=False,
            )
            assert apres_brut.moniteur is not None
            mon_pour_ap = (
                apres_brut.moniteur if cfg_pt.optique.normaliser_voie10 else avant_brut.moniteur
            )
            t_norm_ap = _normaliser_transmission(
                apres_brut.mesure, mon_pour_ap, k_cal, cfg_pt.spectrometre.t_int_ms
            )

            for meth in METHODES_DEMODULATION:
                dem = demoduler(
                    apres_brut.mesure,
                    meth,
                    spectre_avant=avant_brut.mesure,
                    config=cfg_pt,
                    consts=consts,
                    mode=cfg_pt.optique.mode,
                    t_norm_avant=t_norm_av,
                    t_norm_apres=t_norm_ap,
                    eps_vraie_ue=etat_meca.eps_moy_ue,
                    moniteur_avant=avant_brut.moniteur,
                    moniteur_apres=mon_pour_ap,
                )
                eps_u = dem.epsilon_comp if dem.epsilon_comp is not None else dem.epsilon_brute
                eps_mes = float(eps_u.nominal_value)  # type: ignore[attr-defined]
                u_eps = float(eps_u.std_dev)  # type: ignore[attr-defined]
                u_lam_pm = float(dem.lambda_capteur_nm.std_dev) * 1e3  # type: ignore[attr-defined]
                lignes.append(
                    {
                        "Matériau": mat_nom,
                        "Paramètre": float(val),
                        "Méthode mécanique": meth_meca,
                        "Algorithme": meth,
                        "ε_vraie (µε)": etat_meca.eps_moy_ue,
                        "ε_mesurée (µε)": eps_mes,
                        "Incertitude u_ε (µε)": u_eps,
                        "Δλ_B (pm)": dem.delta_lambda_pm,
                        "Incertitude u_λ (pm)": u_lam_pm,
                        "Erreur absolue (µε)": abs(eps_mes - etat_meca.eps_moy_ue)
                        if np.isfinite(eps_mes)
                        else float("nan"),
                    }
                )

    return pd.DataFrame(lignes)


def proprietes_dispersion_resume(config: ConfigBanc) -> dict[str, float]:
    """Calcule ``n_eff``, ``n_g`` et ``D_mat`` à ``λ_B0`` du capteur."""
    lam_b0 = np.array([config.fbg_capteur.lambda_b0_nm], dtype=np.float64)
    return {
        "n_eff_b0": float(indice_effectif(config.materiau, lam_b0)[0]),
        "n_g_b0": float(indice_groupe(config.materiau, lam_b0)[0]),
        "D_mat_ps_nm_km": float(dispersion_ps_nm_km(config.materiau, lam_b0)[0]),
    }
