"""Génération des figures du rapport et de l'annexe B au format ENSIL-ENSCI.

Module autonome sans dépendance Streamlit, conçu pour produire à la demande
les six figures en niveaux de gris (sans jaune, typographie serif) intégrées
dans le rapport et l'annexe B, sur la configuration nominale C1 ou sur la
configuration active de la barre latérale.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.fbg import centres_troncons, largeur_mi_hauteur_optique, reponse_tmm
from core.materials import indice_effectif
from core.mechanics import calculer_etat_mecanique
from core.spectrometer import courant_obscurite_moyen_adu
from core.types import (
    ConfigBanc,
    ConfigDemodulation,
    ConfigFBG,
    ConfigMateriau,
    ConfigMecanique,
    ConfigOptique,
    ConfigSLED,
    ConfigSpectrometre,
    ConfigThermique,
    G_M_S2,
    ResultatBanc,
    grille_spectrale,
)
from pipeline.bench import (
    METHODES_DEMODULATION,
    balayage_etalonnage,
    comparer_routages_bilan,
    executer_banc,
)
from reporting.exports import _aligner_bilans_routage

_STYLE_RAPPORT_RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#111827",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#9ca3af",
    "legend.framealpha": 0.95,
}

CATALOGUE_FIGURES_MANUSCRIT: dict[str, dict[str, str]] = {
    "fig02": {
        "titre": "Fig. 2 du rapport : Réponse TMM pure, élargissement par la fente et fenêtre WDM",
        "fichier_png": "fig02_spectre_optique_vs_ccd_convolution.png",
        "fichier_svg": "fig02_spectre_optique_vs_ccd_convolution.svg",
        "description": (
            "Compare le spectre optique TMM haute résolution au signal échantillonné par le "
            "spectromètre CCD (panel a), puis affiche la fenêtre WDM complète avec le réseau "
            "de référence et le réseau capteur (panel b)."
        ),
    },
    "fig03": {
        "titre": "Fig. 3 du rapport : Dynamique CCD en réflexion et en transmission (10 ms et 1 ms)",
        "fichier_png": "fig03_reflexion_vs_transmission_saturation.png",
        "fichier_svg": "fig03_reflexion_vs_transmission_saturation.svg",
        "description": (
            "Met en évidence la saturation 16 bits en transmission à temps d'exposition élevé, "
            "le fonctionnement nominal à 1,0 ms et le creux de transmission normalisé."
        ),
    },
    "fig04": {
        "titre": "Fig. 4 du rapport : Routage en réflexion (Circulateur vs 50/50) et niveau CCD selon P0",
        "fichier_png": "fig04_bilan_puissance_circulateur_vs_5050.png",
        "fichier_svg": "fig04_bilan_puissance_circulateur_vs_5050.svg",
        "description": (
            "Compare les puissances aux noeuds entre circulateur et coupleur 50/50 (panel a) "
            "et l'effet de la terminaison du port 4 selon la puissance source P0 (panel b)."
        ),
    },
    "fig05": {
        "titre": "Fig. 5 du rapport : Dimensionnement en flexion 4 points, butée et effet de chirp",
        "fichier_png": "fig05_dimensionnement_mecanique_et_securite.png",
        "fichier_svg": "fig05_dimensionnement_mecanique_et_securite.svg",
        "description": (
            "Trace la déformation en flexion 4 points selon la masse et l'épaisseur du barreau "
            "avec le seuil de butée (panel a), et l'effet d'un gradient axial sur R(λ) (panel b)."
        ),
    },
    "fig08": {
        "titre": "Fig. 6 du rapport : Dérive thermique et compensation par le réseau de référence",
        "fichier_png": "fig08_compensation_thermique_et_montecarlo.png",
        "fichier_svg": "fig08_compensation_thermique_et_montecarlo.svg",
        "description": (
            "Compare la déformation restituée en silice et en PMMA entre -5 °C et +15 °C d'écart "
            "thermique, avec et sans soustraction du réseau de référence."
        ),
    },
    "fig07": {
        "titre": "Fig. B.1 de l'annexe B : Droite d'étalonnage et erreur des quatre algorithmes",
        "fichier_png": "fig07_etalonnage_linearite_4_algorithmes.png",
        "fichier_svg": "fig07_etalonnage_linearite_4_algorithmes.svg",
        "description": (
            "Trace le glissement de Bragg Δλ_B ± u_λ en fonction de la déformation (panel a) "
            "et l'erreur absolue des quatre algorithmes de pointé en silice (panel b)."
        ),
    },
}


def _fr(val: float, fmt: str) -> str:
    """Formate un réel avec virgule décimale française."""
    if not np.isfinite(val):
        return "NaN"
    return format(val, fmt).replace(".", ",")


def config_nominale_c1() -> ConfigBanc:
    """Retourne la configuration nominale C1 retenue dans le rapport (1 000 µε)."""
    masse_1000ue = (1000e-6 * 69e9 * 0.020 * (0.003**2)) / (6.0 * G_M_S2 * 0.120)
    return ConfigBanc(
        sled=ConfigSLED(
            lambda0_nm=850.0,
            fwhm_nm=40.0,
            p0_mw=10.0,
            inclure_pertes_injection=False,
        ),
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=True),
        fbg_capteur=ConfigFBG(
            lambda_b0_nm=850.0,
            longueur_mm=10.0,
            dn_ac=6.5e-5,
            eta=0.80,
            l_fibre_m=2.0,
        ),
        fbg_reference=ConfigFBG(
            lambda_b0_nm=840.0,
            longueur_mm=10.0,
            dn_ac=6.5e-5,
            eta=0.80,
            l_fibre_m=2.0,
        ),
        optique=ConfigOptique(
            mode="Réflexion",
            routage="Coupleur 50/50",
            terminaison="Adaptée (-60 dB)",
            ratio_9010=0.90,
            el_9010_db=0.20,
            normaliser_voie10=True,
            el_5050_db=0.30,
            n_conn=2,
            il_conn_db=0.30,
            d_sep_m=0.20,
        ),
        mecanique=ConfigMecanique(
            contrainte_active=True,
            methode="Flexion 4 points / 2 appuis",
            eta_collage=1.0,
            materiau_barreau="Aluminium",
            b_mm=20.0,
            h_mm=3.0,
            a_mm=120.0,
            masse_kg=masse_1000ue,
        ),
        thermique=ConfigThermique(t0_c=20.0, t_c=20.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(
            modele="JINSP SR75C-G08",
            fwhm_inst_nm=0.25,
            t_int_ms=10.0,
            bruit_actif=True,
            seed=42,
            lambda_centre_nm=845.0,
            span_nm=30.0,
        ),
        demod=ConfigDemodulation(
            methode="Ajustement Gaussien (lmfit)",
            incert_rel_keps=0.01,
            incert_rel_kt=0.01,
        ),
    )


def _styler_axes(ax: plt.Axes) -> None:
    """Applique grille pointillée et bordures sobres aux axes."""
    ax.grid(True, ls=":", lw=0.6, color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#111827")


def _construire_fig02(cfg: ConfigBanc) -> plt.Figure:
    res = executer_banc(cfg)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)

    lam_id = res.avant.ideal.lambda_nm
    dsp_av = res.avant.ideal.dsp_w_par_nm
    dsp_ap = res.apres.ideal.dsp_w_par_nm

    lam_b0 = cfg.fbg_capteur.lambda_b0_nm
    lam_c_raw = float(res.mesures.lambda_capteur_nm.nominal_value)
    lam_c = lam_c_raw if np.isfinite(lam_c_raw) else lam_b0
    z_min = min(lam_b0, lam_c) - 0.60
    z_max = max(lam_b0, lam_c) + 0.65

    m_zoom = (lam_id >= z_min) & (lam_id <= z_max)
    norm_id = max(float(np.max(dsp_av[m_zoom])) if np.any(m_zoom) else 1e-18, 1e-18)

    pix_x = res.avant.mesure.lambda_pixels_nm
    m_pix = (pix_x >= z_min) & (pix_x <= z_max)
    fond = courant_obscurite_moyen_adu(cfg.spectrometre.t_int_ms)
    denom_raw = float(np.max(res.avant.mesure.adu[m_pix] - fond)) if np.any(m_pix) else 1.0
    denom = max(denom_raw, 1.0)
    adu_av_norm = (res.avant.mesure.adu[m_pix] - fond) / denom
    adu_ap_norm = (res.apres.mesure.adu[m_pix] - fond) / denom

    fwhm_opt = _fr(float(res.fwhm_opt_nm), ".4f")
    fwhm_ccd = _fr(float(res.mesures.fwhm_nm), ".3f")
    dl_nm = _fr(float(res.mesures.delta_lambda_pm) / 1000.0, "+.3f")

    ax1.plot(
        lam_id[m_zoom],
        dsp_av[m_zoom] / norm_id,
        color="#3f3f46",
        lw=1.2,
        ls="--",
        label=f"TMM pure avant (FWHM = {fwhm_opt} nm)",
    )
    ax1.plot(
        lam_id[m_zoom],
        dsp_ap[m_zoom] / norm_id,
        color="#6b7280",
        lw=1.2,
        ls=":",
        label=f"TMM pure après ({res.eps_vraie_ue:.0f} µε)",
    )
    ax1.plot(
        pix_x[m_pix],
        adu_av_norm,
        "o-",
        ms=3.5,
        lw=1.6,
        color="#000000",
        mfc="#000000",
        label=f"Signal CCD avant (FWHM = {fwhm_ccd} nm)",
    )
    ax1.plot(
        pix_x[m_pix],
        adu_ap_norm,
        "s--",
        ms=3.5,
        lw=1.5,
        color="#3f3f46",
        mfc="white",
        mec="#3f3f46",
        label=f"Signal CCD après (Δλ_B = {dl_nm} nm)",
    )
    ax1.set_xlabel("Longueur d'onde λ (nm)")
    ax1.set_ylabel("Intensité normalisée (u.a.)")
    ax1.set_title("(a) Réponse TMM et élargissement par la fente")
    ax1.set_ylim(-0.08, 1.48)
    _styler_axes(ax1)
    ax1.legend(loc="upper right", fontsize=7.1)

    m_full = res.apres.mesure.masque_fenetre
    ax2.plot(
        pix_x[m_full],
        res.avant.mesure.adu[m_full],
        color="#6b7280",
        ls="--",
        lw=1.2,
        label="Avant sollicitation (0 µε)",
    )
    ax2.plot(
        pix_x[m_full],
        res.apres.mesure.adu[m_full],
        color="#000000",
        ls="-",
        lw=1.5,
        label=f"Après sollicitation ({res.eps_vraie_ue:.0f} µε)",
    )
    if res.mesures.lambda_ref_nm is not None:
        lam_r = float(res.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_r):
            ax2.axvline(lam_r, color="#3f3f46", ls="-.", lw=0.9, label=f"Pic référence : {_fr(lam_r, '.3f')} nm")
    if np.isfinite(lam_c_raw):
        ax2.axvline(lam_c_raw, color="#000000", ls=":", lw=1.0, label=f"Pic capteur : {_fr(lam_c_raw, '.3f')} nm")
    ax2.axhline(fond, color="#6b7280", ls=":", lw=0.9, label=f"Fond d'obscurité ({int(round(fond))} ADU)")
    ax2.set_xlabel("Longueur d'onde λ (nm)")
    ax2.set_ylabel("Intensité CCD mesurée (ADU)")
    if cfg.spectrometre.lambda_centre_nm == 845.0 and cfg.spectrometre.span_nm == 30.0:
        w_min, w_max = 835.0, 855.0
    else:
        w_min = float(np.min(pix_x[m_full]))
        w_max = float(np.max(pix_x[m_full]))
    ax2.set_title(f"(b) Fenêtre WDM ({w_min:.0f} à {w_max:.0f} nm)")
    ax2.set_xlim(w_min, w_max)
    y_hi = max(float(np.max(res.apres.mesure.adu[m_full])) * 1.12, 14500.0)
    ax2.set_ylim(max(0.0, fond * 0.6), min(68000.0, y_hi))
    _styler_axes(ax2)
    ax2.legend(loc="upper center", fontsize=7.2)

    return fig


def _construire_fig03(cfg: ConfigBanc) -> plt.Figure:
    t_long = max(float(cfg.spectrometre.t_int_ms), 10.0)
    cfg_refl = replace(cfg, optique=replace(cfg.optique, mode="Réflexion"))
    cfg_c3 = replace(
        cfg,
        optique=replace(cfg.optique, mode="Transmission"),
        spectrometre=replace(cfg.spectrometre, t_int_ms=t_long),
    )
    cfg_c4 = replace(
        cfg,
        optique=replace(cfg.optique, mode="Transmission"),
        spectrometre=replace(cfg.spectrometre, t_int_ms=1.0),
    )
    res_refl = executer_banc(cfg_refl)
    res_c3 = executer_banc(cfg_c3)
    res_c4 = executer_banc(cfg_c4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)

    for res, lbl, col, ls, lw in (
        (res_c3, f"Transmission {t_long:g} ms (saturée à 65 535 ADU)", "#6b7280", "-.", 1.4),
        (res_c4, "Transmission 1,0 ms (non saturée)", "#3f3f46", "--", 1.5),
        (res_refl, f"Réflexion à {cfg.spectrometre.t_int_ms:g} ms (fond noir)", "#000000", "-", 1.6),
    ):
        m = res.apres.mesure.masque_fenetre
        ax1.plot(res.apres.mesure.lambda_pixels_nm[m], res.apres.mesure.adu[m], color=col, ls=ls, lw=lw, label=lbl)
    ax1.axhline(65535.0, color="#000000", ls=":", lw=0.9, label="Plafond CAN 16 bits (65 535 ADU)")
    ax1.set_xlabel("Longueur d'onde λ (nm)")
    ax1.set_ylabel("Intensité CCD brute (ADU)")
    ax1.set_title("(a) Dynamique brute sur le CCD")
    x_fen = res_refl.apres.mesure.lambda_pixels_nm[res_refl.apres.mesure.masque_fenetre]
    if cfg.spectrometre.lambda_centre_nm == 845.0 and cfg.spectrometre.span_nm == 30.0:
        ax1.set_xlim(835.0, 855.0)
    else:
        ax1.set_xlim(float(np.min(x_fen)), float(np.max(x_fen)))
    ax1.set_ylim(0, 72500)
    _styler_axes(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88), fontsize=7.1)

    lam_ap_nom = float(res_refl.mesures.lambda_capteur_nm.nominal_value)
    centre_zoom = lam_ap_nom if np.isfinite(lam_ap_nom) else cfg.fbg_capteur.lambda_b0_nm
    if abs(centre_zoom - 850.666) < 0.2:
        z2_min, z2_max = 848.5, 852.0
    else:
        z2_min, z2_max = centre_zoom - 2.15, centre_zoom + 1.35

    for res, lbl, col, ls, lw in (
        (res_c3, f"Transm. normalisée {t_long:g} ms (saturée)", "#6b7280", "--", 1.4),
        (res_c4, "Transm. normalisée 1,0 ms (CCD)", "#000000", "-", 1.6),
    ):
        if res.apres.t_norm_pixels is not None:
            x = res.apres.mesure.lambda_pixels_nm
            m = (x >= z2_min) & (x <= z2_max)
            ax2.plot(x[m], res.apres.t_norm_pixels[m], color=col, ls=ls, lw=lw, label=lbl)

    lam_id = res_c4.apres.ideal.lambda_nm
    m_id = (lam_id >= z2_min) & (lam_id <= z2_max)
    consts = res_c4.constantes_materiau
    n_eff = indice_effectif(res_c4.config.materiau, lam_id)
    _, t_pur, _ = reponse_tmm(
        res_c4.config.fbg_capteur,
        lam_id,
        n_eff,
        np.array([res_c4.eps_vraie_ue * 1e-6]),
        consts.k_eps,
        consts.k_t_k,
        res_c4.delta_T_vrai_c,
    )
    t_min_pct = _fr(float(np.min(t_pur[m_id])) * 100.0, ".1f")
    ax2.plot(
        lam_id[m_id],
        t_pur[m_id],
        ":",
        color="#3f3f46",
        lw=1.2,
        label=f"Transm. optique pure TMM (min = {t_min_pct} %)",
    )
    ax2.set_xlabel("Longueur d'onde λ (nm)")
    ax2.set_ylabel("Transmission normalisée T(λ) (u.a.)")
    ax2.set_title(f"(b) Creux de transmission normalisé autour de {_fr(centre_zoom, '.2f')} nm")
    ax2.set_ylim(0.0, 1.15)
    _styler_axes(ax2)
    ax2.legend(loc="lower right", fontsize=7.2)

    return fig


def _construire_fig04(cfg: ConfigBanc) -> plt.Figure:
    bilan_circ, bilan_c50 = comparer_routages_bilan(cfg)

    p_sweep_rows = []
    for p_mw in (1.0, 2.0, 5.0, 7.5, 10.0, 12.5, 15.0):
        for lbl_r, opt in (
            ("Circulateur 3 ports", replace(cfg.optique, mode="Réflexion", routage="Circulateur 3 ports")),
            (
                "Coupleur 50/50 (APC -60 dB)",
                replace(cfg.optique, mode="Réflexion", routage="Coupleur 50/50", terminaison="Adaptée (-60 dB)"),
            ),
            (
                "Coupleur 50/50 (Clivée air -14,3 dB)",
                replace(cfg.optique, mode="Réflexion", routage="Coupleur 50/50", terminaison="Clivée air (-14.3 dB)"),
            ),
        ):
            r_p = executer_banc(replace(cfg, sled=replace(cfg.sled, p0_mw=float(p_mw)), optique=opt))
            fen = r_p.apres.mesure.masque_fenetre
            p_sweep_rows.append(
                {
                    "Configuration": lbl_r,
                    "P0 (mW)": float(p_mw),
                    "I_max (ADU)": float(np.max(r_p.apres.mesure.adu[fen])),
                    "Fond (ADU)": float(np.percentile(r_p.apres.mesure.adu[fen], 10)),
                }
            )
    df_p_sweep = pd.DataFrame(p_sweep_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)

    etapes, y_circ, y_c50 = _aligner_bilans_routage(bilan_circ, bilan_c50)
    x = np.arange(len(etapes))
    w = 0.38
    ax1.bar(
        x - w / 2,
        y_circ,
        width=w,
        facecolor="white",
        edgecolor="#000000",
        hatch="///",
        lw=0.8,
        label=f"Circulateur (IL = {cfg.optique.il12_db + cfg.optique.il23_db:.1f} dB A/R)",
    )
    perte_5050_ar = 2.0 * (3.0103 + cfg.optique.el_5050_db)
    ax1.bar(
        x + w / 2,
        y_c50,
        width=w,
        facecolor="#4b5563",
        edgecolor="#000000",
        lw=0.8,
        label=f"Coupleur 50/50 (perte {perte_5050_ar:.2f} dB A/R)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(etapes, rotation=32, ha="right", fontsize=7.4)
    ax1.set_ylabel("Niveau de puissance (dBm)")
    ax1.set_title(f"(a) Bilan de puissance aux noeuds (P0 = {_fr(cfg.sled.p0_mw, '.1f')} mW)")
    ax1.grid(True, axis="y", ls=":", lw=0.6, color="#cbd5e1")
    for spine in ax1.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#111827")
    ax1.legend(loc="lower left", fontsize=7.2)

    sub_circ = df_p_sweep[df_p_sweep["Configuration"] == "Circulateur 3 ports"].sort_values("P0 (mW)")
    sub_c50 = df_p_sweep[df_p_sweep["Configuration"] == "Coupleur 50/50 (APC -60 dB)"].sort_values("P0 (mW)")
    sub_air = df_p_sweep[df_p_sweep["Configuration"] == "Coupleur 50/50 (Clivée air -14,3 dB)"].sort_values("P0 (mW)")

    ax2.plot(
        sub_circ["P0 (mW)"],
        sub_circ["I_max (ADU)"],
        "o--",
        ms=3.5,
        mfc="white",
        mec="#3f3f46",
        color="#3f3f46",
        lw=1.5,
        label="Circulateur : pic",
    )
    ax2.plot(
        sub_c50["P0 (mW)"],
        sub_c50["I_max (ADU)"],
        "s-",
        ms=3.5,
        mfc="#000000",
        mec="#000000",
        color="#000000",
        lw=1.7,
        label="Coupleur 50/50 (port 4 terminé) : pic",
    )
    ax2.plot(
        sub_air["P0 (mW)"],
        sub_air["Fond (ADU)"],
        "^-.",
        ms=3.5,
        mfc="white",
        mec="#6b7280",
        color="#6b7280",
        lw=1.3,
        label="Coupleur 50/50 (port 4 clivé air) : fond",
    )
    ax2.plot(
        sub_c50["P0 (mW)"],
        sub_c50["Fond (ADU)"],
        ":",
        color="#52525b",
        lw=1.2,
        label="Coupleur 50/50 (port 4 terminé) : fond",
    )
    ax2.axhline(65535.0, color="#000000", ls=":", lw=0.9, label="Plafond saturation CCD (65 535 ADU)")
    ax2.set_xlabel("Puissance optique nominale SLED P0 (mW)")
    ax2.set_ylabel(f"Signal CCD (ADU) à t_int = {cfg.spectrometre.t_int_ms:g} ms")
    ax2.set_title(f"(b) Niveau crête et fond selon P0 (t_int = {cfg.spectrometre.t_int_ms:g} ms)")
    ax2.set_ylim(0, 72000)
    _styler_axes(ax2)
    ax2.legend(loc="upper left", fontsize=7.0)

    return fig


def _construire_fig05(cfg: ConfigBanc) -> plt.Figure:
    res = executer_banc(cfg)
    consts = res.constantes_materiau
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)

    z_m = centres_troncons(cfg.fbg_capteur.longueur_mm, 50)
    masses = np.linspace(0.0, 5.0, 51)
    h_base = float(cfg.mecanique.h_mm)
    h_min = max(0.5, round(h_base - 0.5, 1))
    h_max = round(h_base + 1.0, 1)

    for h_mm, col, ls, lw in (
        (h_min, "#6b7280", "--", 1.4),
        (h_base, "#000000", "-", 1.9),
        (h_max, "#3f3f46", "-.", 1.5),
    ):
        eps_vals = []
        for mk in masses:
            meca = ConfigMecanique(
                contrainte_active=True,
                methode="Flexion 4 points / 2 appuis",
                eta_collage=cfg.mecanique.eta_collage,
                materiau_barreau=cfg.mecanique.materiau_barreau,
                e_bar_gpa=cfg.mecanique.e_bar_gpa,
                nu_bar=cfg.mecanique.nu_bar,
                b_mm=cfg.mecanique.b_mm,
                h_mm=h_mm,
                a_mm=cfg.mecanique.a_mm,
                masse_kg=float(mk),
            )
            em, _ = calculer_etat_mecanique(meca, consts, z_m)
            eps_vals.append(em.eps_moy_ue)
        ax1.plot(masses, eps_vals, color=col, ls=ls, lw=lw, label=f"Barreau {cfg.mecanique.materiau_barreau[:2]} h = {_fr(h_mm, '.1f')} mm")

    ax1.axhline(2500.0, color="#000000", ls=":", lw=1.2, label="Butée mécanique prévue (2 500 µε)")
    ax1.set_xlabel("Masse appliquée par bras de levier m (kg)")
    ax1.set_ylabel("Déformation longitudinale ε (µε)")
    ax1.set_title(
        f"(a) Flexion 4 points (b = {cfg.mecanique.b_mm:.0f} mm, a = {cfg.mecanique.a_mm:.0f} mm)"
    )
    ax1.set_ylim(0, 4500)
    _styler_axes(ax1)
    ax1.legend(loc="upper left", fontsize=7.2)

    lam = grille_spectrale(0.005)
    n_eff = indice_effectif(cfg.materiau, lam)
    fbg_unif = replace(cfg.fbg_capteur)
    fbg_long = replace(cfg.fbg_capteur, longueur_mm=max(15.0, cfg.fbg_capteur.longueur_mm))

    em_act, _ = calculer_etat_mecanique(cfg.mecanique, consts, centres_troncons(fbg_unif.longueur_mm, 50))
    r_act, _, _ = reponse_tmm(fbg_unif, lam, n_eff, em_act.eps_z, consts.k_eps, consts.k_t_k, 0.0)
    fwhm_act = largeur_mi_hauteur_optique(lam, r_act)

    meca_cd = ConfigMecanique(
        contrainte_active=True,
        methode="Poutre encastrée-libre (Cantilever)",
        materiau_barreau="Aluminium",
        b_mm=30.0,
        l_cant_mm=300.0,
        h_cant_mm=2.0,
        x0_mm=50.0,
        fleche_mm=12.0,
    )
    em_cd, _ = calculer_etat_mecanique(meca_cd, consts, centres_troncons(fbg_unif.longueur_mm, 50))
    r_cd, _, _ = reponse_tmm(fbg_unif, lam, n_eff, em_cd.eps_z, consts.k_eps, consts.k_t_k, 0.0)
    fwhm_cd = largeur_mi_hauteur_optique(lam, r_cd)

    meca_cf = ConfigMecanique(
        contrainte_active=True,
        methode="Poutre encastrée-libre (Cantilever)",
        materiau_barreau="Aluminium",
        b_mm=30.0,
        l_cant_mm=90.0,
        h_cant_mm=4.0,
        x0_mm=25.0,
        fleche_mm=1.2,
    )
    em_cf, _ = calculer_etat_mecanique(meca_cf, consts, centres_troncons(fbg_long.longueur_mm, 50))
    r_cf, _, _ = reponse_tmm(fbg_long, lam, n_eff, em_cf.eps_z, consts.k_eps, consts.k_t_k, 0.0)
    fwhm_cf = largeur_mi_hauteur_optique(lam, r_cf)

    lb0 = cfg.fbg_capteur.lambda_b0_nm
    ax2.plot(
        lam,
        r_act * 100.0,
        color="#000000",
        ls="-",
        lw=1.7,
        label=f"Montage actif (Δε_grad = {em_act.grad_eps_ue:.0f} µε, FWHM = {_fr(fwhm_act, '.4f')} nm)",
    )
    ax2.plot(
        lam,
        r_cd * 100.0,
        color="#6b7280",
        ls=":",
        lw=1.3,
        label=f"Cantilever L=300 mm (Δε_grad = {em_cd.grad_eps_ue:.0f} µε, FWHM = {_fr(fwhm_cd, '.4f')} nm)",
    )
    ax2.plot(
        lam,
        r_cf * 100.0,
        color="#3f3f46",
        ls="--",
        lw=1.5,
        label=f"Cantilever court L=90 mm (Δε_grad = {em_cf.grad_eps_ue:.0f} µε, FWHM = {_fr(fwhm_cf, '.4f')} nm)",
    )
    ax2.set_xlabel("Longueur d'onde λ (nm)")
    ax2.set_ylabel("Réflectivité optique R(λ) (%)")
    ax2.set_title("(b) Effet d'un gradient axial (chirp) sur R(λ)")
    x_right = max(lb0 + 1.35, lb0 + 0.001 * max(em_act.eps_moy_ue, 0.0) + 0.65)
    ax2.set_xlim(lb0 - 0.15, x_right)
    ax2.set_ylim(-3.0, 125.0)
    _styler_axes(ax2)
    ax2.legend(loc="upper right", fontsize=7.0)

    return fig


def _construire_fig07(cfg: ConfigBanc) -> plt.Figure:
    cfg_bal = replace(
        cfg,
        mecanique=replace(cfg.mecanique, contrainte_active=True, methode="Déformation directe"),
    )
    df_bal = balayage_etalonnage(
        cfg_bal,
        nb_points=21,
        val_min=-1500.0,
        val_max=2500.0,
        materiaux=("Silice", "PMMA"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)

    df_lm = df_bal[df_bal["Algorithme"] == cfg.demod.methode]
    if df_lm.empty:
        df_lm = df_bal[df_bal["Algorithme"] == "Ajustement Gaussien (lmfit)"]
    styles_mat = (
        ("Silice", "#000000", "o", "-", "#000000"),
        ("PMMA", "#3f3f46", "s", "--", "white"),
    )
    for mat, col, mk, ls, mfc in styles_mat:
        sub = df_lm[df_lm["Matériau"] == mat].sort_values("ε_vraie (µε)")
        ax1.errorbar(
            sub["ε_vraie (µε)"],
            sub["Δλ_B (pm)"],
            yerr=sub["Incertitude u_λ (pm)"].fillna(0.0),
            fmt=f"{mk}{ls}",
            color=col,
            mfc=mfc,
            mec=col,
            lw=1.5,
            ms=3.6,
            capsize=2.2,
            label=f"{mat} (Δλ_B ± u_λ)",
        )
    ax1.axhline(0.0, color="#6b7280", lw=0.7)
    ax1.axvline(0.0, color="#6b7280", lw=0.7)
    ax1.set_xlabel("Déformation appliquée ε (µε)")
    ax1.set_ylabel("Décalage de Bragg mesuré Δλ_B (pm)")
    ax1.set_title("(a) Droite d'étalonnage (-1 500 à +2 500 µε)")
    _styler_axes(ax1)
    ax1.legend(loc="upper left", fontsize=7.6)

    df_s = df_bal[df_bal["Matériau"] == "Silice"]
    styles_algo = {
        "Maximum brut": ("#6b7280", ":", "x", "#6b7280", 1.2),
        "Interpolation parabolique": ("#3f3f46", "--", "^", "white", 1.3),
        "Centroïde pondéré": ("#4b5563", "-.", "d", "white", 1.4),
        "Ajustement Gaussien (lmfit)": ("#000000", "-", "o", "#000000", 1.6),
    }
    lbl_algo = {
        "Maximum brut": "Maximum brut (argmax)",
        "Interpolation parabolique": "Interpolation parabolique",
        "Centroïde pondéré": "Centroïde pondéré",
        "Ajustement Gaussien (lmfit)": "Ajustement gaussien (lmfit)",
    }
    for algo in METHODES_DEMODULATION:
        sub = df_s[df_s["Algorithme"] == algo].sort_values("ε_vraie (µε)")
        col, ls, mk, mfc, lw = styles_algo[algo]
        ax2.plot(
            sub["ε_vraie (µε)"],
            sub["Erreur absolue (µε)"],
            color=col,
            ls=ls,
            marker=mk,
            ms=3.6,
            mfc=mfc,
            mec=col,
            lw=lw,
            label=lbl_algo[algo],
        )
    ax2.set_xlabel("Déformation appliquée ε (µε)")
    ax2.set_ylabel("Erreur absolue |ε_mes - ε_vraie| (µε)")
    ax2.set_title("(b) Erreur absolue des quatre algorithmes (Silice)")
    ax2.set_ylim(0, 50)
    _styler_axes(ax2)
    ax2.legend(loc="upper right", fontsize=7.2)

    return fig


def _construire_fig08(cfg: ConfigBanc) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.4, 3.25), constrained_layout=True)

    dts = np.linspace(-5.0, 15.0, 11)
    sil_no, sil_yes, pm_no, pm_yes = [], [], [], []
    cfg_sil_base = replace(cfg, materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=cfg.materiau.utiliser_bibliotheque))
    cfg_pm_base = replace(cfg, materiau=ConfigMateriau(nom="PMMA", utiliser_bibliotheque=cfg.materiau.utiliser_bibliotheque))
    t0 = float(cfg.thermique.t0_c)

    cible_eps = 1000.0
    for dt in dts:
        t_c = t0 + float(dt)
        r_sn = executer_banc(replace(cfg_sil_base, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=False)))
        r_sy = executer_banc(replace(cfg_sil_base, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=True)))
        r_pn = executer_banc(replace(cfg_pm_base, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=False)))
        r_py = executer_banc(replace(cfg_pm_base, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=True)))
        cible_eps = float(r_sy.eps_vraie_ue)
        sil_no.append(float(r_sn.mesures.epsilon_brute.nominal_value))
        sil_yes.append(float(r_sy.mesures.epsilon_comp.nominal_value) if r_sy.mesures.epsilon_comp is not None else np.nan)
        pm_no.append(float(r_pn.mesures.epsilon_brute.nominal_value))
        pm_yes.append(float(r_py.mesures.epsilon_comp.nominal_value) if r_py.mesures.epsilon_comp is not None else np.nan)

    lam_ref_lbl = f"{cfg.fbg_reference.lambda_b0_nm:.0f} nm"
    ax.plot(
        dts,
        sil_yes,
        "o-",
        ms=3.8,
        mfc="#000000",
        mec="#000000",
        color="#000000",
        lw=1.8,
        label=f"Silice avec FBG de référence {lam_ref_lbl}",
    )
    ax.plot(
        dts,
        sil_no,
        "o--",
        ms=3.8,
        mfc="white",
        mec="#3f3f46",
        color="#3f3f46",
        lw=1.4,
        label="Silice sans référence (+8,23 µε/K)",
    )
    ax.plot(
        dts,
        pm_no,
        "s:",
        ms=3.6,
        mfc="white",
        mec="#6b7280",
        color="#6b7280",
        lw=1.4,
        label="PMMA sans référence (-21,61 µε/K)",
    )
    ax.plot(
        dts,
        pm_yes,
        "^-.",
        ms=3.8,
        mfc="white",
        mec="#4b5563",
        color="#4b5563",
        lw=1.4,
        label=f"PMMA avec FBG de référence {lam_ref_lbl}",
    )
    ax.axhline(cible_eps, color="#111827", ls=":", lw=0.9, label=f"Déformation appliquée ({cible_eps:.0f} µε)")
    ax.set_xlabel("Variation de température ΔT = T - T0 (°C)")
    ax.set_ylabel("Déformation restituée ε_mes (µε)")
    ax.set_title(f"Déformation restituée à {cible_eps:.0f} µε selon ΔT (-5 à +15 °C)")
    _styler_axes(ax)
    ax.legend(loc="lower left", fontsize=7.3)

    return fig


def rendre_figure_manuscrit(cle_fig: str, cfg: ConfigBanc) -> tuple[bytes, bytes]:
    """Construit une figure du rapport/annexe au format PNG (300 DPI) et SVG."""
    constructeurs = {
        "fig02": _construire_fig02,
        "fig03": _construire_fig03,
        "fig04": _construire_fig04,
        "fig05": _construire_fig05,
        "fig07": _construire_fig07,
        "fig08": _construire_fig08,
    }
    if cle_fig not in constructeurs:
        raise KeyError(f"Figure manuscrit inconnue : {cle_fig}")

    with plt.rc_context(_STYLE_RAPPORT_RC):
        fig = constructeurs[cle_fig](cfg)
        tampon_png = io.BytesIO()
        fig.savefig(tampon_png, format="png", dpi=300, bbox_inches="tight")
        tampon_svg = io.BytesIO()
        fig.savefig(tampon_svg, format="svg", bbox_inches="tight")
        plt.close(fig)

    return tampon_png.getvalue(), tampon_svg.getvalue()


def construire_archive_figures_manuscrit(cfg: ConfigBanc) -> bytes:
    """Empaquette les six figures du rapport et de l'annexe B (PNG 300 DPI + SVG) en ZIP."""
    tampon_zip = io.BytesIO()
    with zipfile.ZipFile(tampon_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cle, meta in CATALOGUE_FIGURES_MANUSCRIT.items():
            png_bytes, svg_bytes = rendre_figure_manuscrit(cle, cfg)
            zf.writestr(meta["fichier_png"], png_bytes)
            zf.writestr(meta["fichier_svg"], svg_bytes)
    return tampon_zip.getvalue()
