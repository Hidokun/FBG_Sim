"""Interface Streamlit du simulateur de banc optique à capteurs FBG (750-900 nm).

Outil interactif de dimensionnement et de dépouillement associé au rapport
ENSIL-ENSCI : démarrage sur la configuration retenue C1, accès direct aux
cas C1 à C6b du rapport, unités physiques usuelles et explications intégrées.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

# Assure l'autonomie du package quel que soit le répertoire de lancement
RACINE_PKG = Path(__file__).resolve().parent
if str(RACINE_PKG) not in sys.path:
    sys.path.insert(0, str(RACINE_PKG))

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="FBG_sim : simulateur de banc FBG (750-900 nm)",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.materials import constantes
from core.mechanics import calculer_etat_mecanique, proprietes_barreau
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
    EchelleSpectre,
    G_M_S2,
    Materiau,
    MateriauBarreau,
    MethodeDemodulation,
    MethodeMecanique,
    ModeInterrogation,
    ModeleDispersionPMMA,
    ModeleSpectrometre,
    ProfilApodisation,
    ResultatBanc,
    RoutageOptique,
    TerminaisonCoupleur,
)
from pipeline.bench import (
    balayage_etalonnage,
    comparer_routages_bilan,
    executer_banc,
)
from pipeline.demodulation import (
    charger_spectre_experimental,
    demoduler_spectres_experimentaux,
    formater_ufloat_texte,
    generer_csv_exemple_experimental,
)
from reporting.exports import (
    PLOTLY_DISPONIBLE,
    _extraire_ordonnees,
    _puissance_etape_valeurs,
    construire_exports_tabulaires,
    construire_schema_dot,
    construire_tableau_comparatif_unifie,
    df_vers_latex,
    df_vers_markdown,
    extraire_parametres_unifies,
    extraire_parametres_unifies_experimental,
    figure_bilan_mpl,
    figure_bilan_plotly,
    figure_comparaison_materiaux_plotly,
    figure_comparaison_methodes_plotly,
    figure_comparaison_spectres_multiples_plotly,
    figure_derive_thermique_comparative_plotly,
    figure_spectre_experimental_plotly,
    figure_spectres_mpl,
    figure_spectres_plotly,
    figures_etalonnage_plotly,
    filtrer_parametres_synthese,
    tableau_bilan_puissance,
    tableau_comparaison_materiaux,
    tableau_comparaison_methodes,
)
from reporting.figures_rapport import (
    CATALOGUE_FIGURES_MANUSCRIT,
    config_nominale_c1,
    construire_archive_figures_manuscrit,
    rendre_figure_manuscrit,
)

# ---------------------------------------------------------------------------
# Paramètres initiaux (Configuration C1) et cas d'étude C1 à C6b du rapport
# ---------------------------------------------------------------------------

_MASSE_C1_KG: float = round(
    (1000e-6 * 69e9 * 0.020 * (0.003**2)) / (6.0 * G_M_S2 * 0.120),
    4,
)

_DEFAUTS_WIDGETS: dict[str, Any] = {
    "topo_fibre": "Silice (SiO2)",
    "topo_archi": "Coupleur 50/50 en réflexion",
    "topo_modele_pmma": "Sultanova",
    "topo_e_pmma": 1.0,
    "topo_dndt_pmma": -130.0,
    "topo_att_pmma": 0.20,
    "topo_pe_iso": False,
    "topo_st_recuit": False,
    "topo_terminaison": "Adaptée (-60 dB)",
    "topo_el9010": 0.20,
    "topo_norm10": True,
    "topo_nconn": 2,
    "topo_ilconn": 0.30,
    "opt_ratio_pct": 90,
    "opt_il12": 1.0,
    "opt_il23": 1.0,
    "opt_iso13": 45.0,
    "opt_el5050": 0.30,
    "opt_dsep": 0.20,
    "sled_lam0": 850.0,
    "sled_fwhm": 40.0,
    "sled_p0": 10.0,
    "sled_m": 1.0,
    "sled_ripple": 0.15,
    "sled_lpuce": 0.50,
    "sled_ngpuce": 3.60,
    "sled_derive": 0.0,
    "sled_inj": False,
    "fbg_lb0": 850.0,
    "fbg_lg": 10.0,
    "fbg_dnac": 6.5,
    "fbg_dndc": 0.0,
    "fbg_eta": 0.80,
    "fbg_apod": "Uniforme",
    "fbg_lfib": 2.0,
    "therm_ref_on": True,
    "therm_lb_ref": 840.0,
    "therm_t0": 20.0,
    "therm_tc": 20.0,
    "meca_active": True,
    "meca_methode": "Flexion 4 points / 2 appuis",
    "meca_collage_pct": 100,
    "meca_eps_direct_val": 1000.0,
    "meca_eps_slider": 1000.0,
    "meca_eps_fine": 1000.0,
    "meca_vis_l0": 100.0,
    "meca_vis_pas": 0.5,
    "meca_vis_dl": 0.10,
    "meca_flex_mat": "Aluminium",
    "meca_flex_e": 69.0,
    "meca_flex_nu": 0.33,
    "meca_flex_b": 20.0,
    "meca_flex_h": 3.0,
    "meca_flex_a": 120.0,
    "meca_flex_m": 1.8,
    "meca_flex_m_fine": _MASSE_C1_KG,
    "meca_flex_m_val": _MASSE_C1_KG,
    "meca_cant_mat": "Aluminium",
    "meca_cant_e": 69.0,
    "meca_cant_nu": 0.33,
    "meca_cant_l": 300.0,
    "meca_cant_b": 30.0,
    "meca_cant_h": 2.0,
    "meca_cant_x0": 50.0,
    "meca_cant_delta": 5.0,
    "spec_modele": "JINSP SR75C-G08",
    "spec_fwhm": 0.25,
    "spec_centre": 845.0,
    "spec_span": 30.0,
    "spec_tint": 10.0,
    "spec_bruit": True,
    "spec_seed": 42,
    "spec_rep": False,
    "spec_sigrep": 0.01,
    "demod_algo": "Ajustement Gaussien (lmfit)",
    "demod_u_keps": 1.0,
    "demod_u_kt": 1.0,
}

_SCENARIOS: dict[str, dict[str, Any]] = {
    "C1 : montage retenu (silice, coupleur 50/50, flexion 4 points)": {},
    "C2 : réflexion avec circulateur 3 ports": {
        "topo_archi": "Circulateur 3 ports en réflexion",
    },
    "C3 : transmission à 10 ms (saturation du détecteur)": {
        "topo_archi": "Transmission directe",
        "spec_tint": 10.0,
    },
    "C4 : transmission à 1 ms (sans saturation)": {
        "topo_archi": "Transmission directe",
        "spec_tint": 1.0,
    },
    "C5 : fibre polymère PMMA au même point de charge": {
        "topo_fibre": "Polymère (PMMA)",
    },
    "C6 : échauffement +5 °C sans réseau de référence": {
        "therm_ref_on": False,
        "therm_tc": 25.0,
    },
    "C6b : échauffement +5 °C avec réseau de référence": {
        "therm_ref_on": True,
        "therm_tc": 25.0,
    },
    "Poutre encastrée-libre : effet d'un gradient (chirp)": {
        "meca_methode": "Poutre encastrée-libre (Cantilever)",
        "fbg_lg": 15.0,
        "meca_cant_b": 30.0,
        "meca_cant_l": 90.0,
        "meca_cant_h": 4.0,
        "meca_cant_x0": 25.0,
        "meca_cant_delta": 1.2,
    },
}

_LABELS_METHODE_PIC: dict[str, str] = {
    "Ajustement Gaussien (lmfit)": "Ajustement gaussien (courbe sur tout le pic)",
    "Centroïde pondéré": "Centroïde (moyenne pondérée du sommet)",
    "Interpolation parabolique": "Parabole sur 3 pixels",
    "Maximum brut": "Pixel le plus haut (sans interpolation)",
}

_LABELS_ECHELLE: dict[str, str] = {
    "Puissance optique (mW)": "Puissance optique par pixel (mW)",
    "Puissance normalisée": "Puissance normalisée (sans unité)",
    "DSP (dBm/nm)": "Densité spectrale de puissance (dBm/nm)",
    "Coups CCD (ADU)": "Signal du convertisseur 16 bits (coups)",
}


def _init_session_state() -> None:
    """Initialise les états de session Streamlit sans écraser les saisies."""
    for cle, val in _DEFAUTS_WIDGETS.items():
        if cle not in st.session_state:
            st.session_state[cle] = val
    extras: dict[str, Any] = {
        "balayage_df": None,
        "balayage_methode": "Ajustement Gaussien (lmfit)",
        "exp_exemple_avant": None,
        "exp_exemple_apres": None,
        "configs_epinglees": {},
        "scenario_choisi": "C1 : montage retenu (silice, coupleur 50/50, flexion 4 points)",
    }
    for cle, val in extras.items():
        if cle not in st.session_state:
            st.session_state[cle] = val


def _appliquer_scenario() -> None:
    """Applique immédiatement le cas d'étude sélectionné."""
    nom = str(st.session_state.get("scenario_choisi", ""))
    for cle, val in _DEFAUTS_WIDGETS.items():
        st.session_state[cle] = val
    for cle, val in _SCENARIOS.get(nom, {}).items():
        st.session_state[cle] = val


def _reinitialiser_reglages() -> None:
    """Rétablit tous les paramètres sur la configuration C1."""
    for cle, val in _DEFAUTS_WIDGETS.items():
        st.session_state[cle] = val
    st.session_state["scenario_choisi"] = "C1 : montage retenu (silice, coupleur 50/50, flexion 4 points)"


def _sync_depuis_slider() -> None:
    """Synchronise la saisie numérique de déformation avec le curseur."""
    val = float(st.session_state["meca_eps_slider"])
    st.session_state["meca_eps_fine"] = val
    st.session_state["meca_eps_direct_val"] = val


def _sync_depuis_fine() -> None:
    """Synchronise le curseur de déformation avec la saisie numérique."""
    val = float(st.session_state["meca_eps_fine"])
    st.session_state["meca_eps_direct_val"] = val
    st.session_state["meca_eps_slider"] = max(-25000.0, min(val, 25000.0))


def _sync_masse_depuis_slider() -> None:
    """Synchronise la masse avec le curseur de flexion au pas de 0,1 kg."""
    val = float(st.session_state["meca_flex_m"])
    st.session_state["meca_flex_m_val"] = val
    st.session_state["meca_flex_m_fine"] = val


def _sync_masse_depuis_fine() -> None:
    """Synchronise le curseur avec la valeur numérique de masse (ex. 1,7584 kg)."""
    val = float(st.session_state["meca_flex_m_fine"])
    st.session_state["meca_flex_m_val"] = val
    st.session_state["meca_flex_m"] = max(-5.0, min(round(val, 1), 5.0))


@st.cache_data(show_spinner=False)
def _executer_banc_cache(cfg_dict: dict[str, Any]) -> ResultatBanc:
    """Exécute la simulation physique mise en cache sur dictionnaire sérialisable."""
    return executer_banc(ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _comparer_routages_cache(cfg_dict: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """Compare en cache Circulateur 3 ports et Coupleur 50/50."""
    return comparer_routages_bilan(ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _calculer_derive_thermique_comparative_cache(
    cfg_base_dict: dict[str, Any],
) -> tuple[list[float], list[float], list[float], list[float], list[float], float]:
    """Calcule la dérive thermique comparée Silice vs PMMA (avec/sans référence)."""
    cfg_base = ConfigBanc.depuis_dict(cfg_base_dict)
    dts = np.linspace(-5.0, 15.0, 9)
    t0 = float(cfg_base.thermique.t0_c)
    cfg_sil = replace(cfg_base, materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=True))
    cfg_pmm = replace(cfg_base, materiau=ConfigMateriau(nom="PMMA", utiliser_bibliotheque=True))

    sil_avec, sil_sans, pm_avec, pm_sans = [], [], [], []
    eps_cible = 1000.0
    for dt in dts:
        t_c = t0 + float(dt)
        r_sa = executer_banc(replace(cfg_sil, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=True)))
        r_ss = executer_banc(replace(cfg_sil, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=False)))
        r_pa = executer_banc(replace(cfg_pmm, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=True)))
        r_ps = executer_banc(replace(cfg_pmm, thermique=ConfigThermique(t0_c=t0, t_c=t_c, ref_temp_active=False)))
        eps_cible = float(r_sa.eps_vraie_ue)
        sil_avec.append(float(r_sa.mesures.epsilon_comp.nominal_value) if r_sa.mesures.epsilon_comp is not None else np.nan)
        sil_sans.append(float(r_ss.mesures.epsilon_brute.nominal_value))
        pm_avec.append(float(r_pa.mesures.epsilon_comp.nominal_value) if r_pa.mesures.epsilon_comp is not None else np.nan)
        pm_sans.append(float(r_ps.mesures.epsilon_brute.nominal_value))
    return [float(x) for x in dts], sil_avec, sil_sans, pm_avec, pm_sans, eps_cible


@st.cache_data(show_spinner=False)
def _generer_exports_hd_cache(cfg_dict: dict[str, Any]) -> dict[str, bytes]:
    """Génère en cache les exports haute résolution de la configuration active."""
    from reporting.exports import construire_exports

    cfg = ConfigBanc.depuis_dict(cfg_dict)
    res = executer_banc(cfg)
    b_circ, b_c50 = comparer_routages_bilan(cfg)
    return construire_exports(res, bilan_circ=b_circ, bilan_c5050=b_c50)


@st.cache_data(show_spinner=False)
def _rendre_fig_manuscrit_cache(cle_fig: str, cfg_dict: dict[str, Any]) -> tuple[bytes, bytes]:
    """Génère en cache une figure du rapport ou de l'annexe B (PNG 300 DPI et SVG)."""
    return rendre_figure_manuscrit(cle_fig, ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _construire_zip_figures_cache(cfg_dict: dict[str, Any]) -> bytes:
    """Construit en cache l'archive ZIP des six figures du rapport et de l'annexe B."""
    return construire_archive_figures_manuscrit(ConfigBanc.depuis_dict(cfg_dict))


def _construire_config_depuis_sidebar() -> ConfigBanc:
    """Construit la configuration courante à partir des réglages de la barre latérale."""
    with st.sidebar:
        st.title("Banc optique FBG")
        st.caption("Bande 750 à 900 nm (configuration C1 au démarrage)")

        st.selectbox(
            "Cas d'étude prédéfini",
            list(_SCENARIOS.keys()),
            key="scenario_choisi",
            on_change=_appliquer_scenario,
            help="Charge les paramètres d'une des configurations C1 à C6b comparées dans le rapport.",
        )
        st.button(
            "Réinitialiser sur C1",
            on_click=_reinitialiser_reglages,
            width="stretch",
            key="btn_reset_defaut",
        )

        st.divider()
        st.subheader("1. Paramètres principaux")

        lib_mat = st.selectbox(
            "Matériau de la fibre",
            ["Silice (SiO2)", "Polymère (PMMA)"],
            key="topo_fibre",
            help="La silice offre une bonne tenue mécanique ; le PMMA supporte plus d'allongement mais dérive fortement en température.",
        )
        materiau_nom: Materiau = "Silice" if lib_mat.startswith("Silice") else "PMMA"

        archi = st.selectbox(
            "Architecture optique du banc",
            [
                "Coupleur 50/50 en réflexion",
                "Circulateur 3 ports en réflexion",
                "Transmission directe",
            ],
            key="topo_archi",
            help="Réflexion (coupleur 50/50 retenu en C1 ou circulateur) ou Transmission directe (~1 ms requis).",
        )
        if archi == "Transmission directe":
            mode: ModeInterrogation = "Transmission"
            routage: RoutageOptique = "Circulateur 3 ports"
        elif archi == "Coupleur 50/50 en réflexion":
            mode = "Réflexion"
            routage = "Coupleur 50/50"
        else:
            mode = "Réflexion"
            routage = "Circulateur 3 ports"

        ref_temp_active = st.toggle(
            "Réseau de référence en température (840 nm)",
            key="therm_ref_on",
            help="Second réseau laissé libre pour mesurer la température et corriger la dérive du capteur.",
        )
        t_c = st.slider(
            "Température du banc T (°C)",
            0.0,
            70.0,
            step=0.5,
            key="therm_tc",
            help="Température d'essai autour de la température initiale T0.",
        )

        contrainte_active = st.toggle(
            "Appliquer une charge mécanique",
            key="meca_active",
            help="Active ou coupe la sollicitation mécanique dans l'état sous charge.",
        )
        methode_meca: MethodeMecanique = st.selectbox(
            "Banc mécanique",
            [
                "Flexion 4 points / 2 appuis",
                "Déformation directe",
                "Vis micrométrique",
                "Poutre encastrée-libre (Cantilever)",
            ],
            disabled=not contrainte_active,
            key="meca_methode",
            help="Dispositif utilisé pour solliciter le barreau et la fibre.",
        )

        if methode_meca == "Déformation directe":
            max_slider = 6000.0 if materiau_nom == "Silice" else 25000.0
            ancien_s = float(st.session_state["meca_eps_slider"])
            if ancien_s > max_slider or ancien_s < -max_slider:
                borne_s = max(-max_slider, min(ancien_s, max_slider))
                st.session_state["meca_eps_slider"] = borne_s
                if abs(float(st.session_state["meca_eps_fine"]) - ancien_s) < 1e-6:
                    st.session_state["meca_eps_fine"] = borne_s
                    st.session_state["meca_eps_direct_val"] = borne_s
            st.slider(
                "Déformation appliquée (µε, <0 = compression)",
                -max_slider,
                max_slider,
                step=50.0,
                disabled=not contrainte_active,
                key="meca_eps_slider",
                on_change=_sync_depuis_slider,
                help="1 000 µε correspond à un allongement relatif de 0,1 %.",
            )
            eps_direct = float(st.session_state["meca_eps_fine"])
        elif methode_meca == "Vis micrométrique":
            eps_direct = float(st.session_state["meca_eps_fine"])
            st.slider(
                "Déplacement de la vis ΔL (mm)",
                -2.0,
                2.0,
                step=0.01,
                disabled=not contrainte_active,
                key="meca_vis_dl",
                help="Allongement entre les deux mors espacés de L0.",
            )
        elif methode_meca == "Flexion 4 points / 2 appuis":
            eps_direct = float(st.session_state["meca_eps_fine"])
            st.slider(
                "Masse par côté m (kg)",
                -5.0,
                5.0,
                step=0.1,
                disabled=not contrainte_active,
                key="meca_flex_m",
                on_change=_sync_masse_depuis_slider,
                help="Réglage par pas de 0,1 kg (champ à 4 décimales disponible dans Géométrie mécanique, ex. 1,7584 kg pour 1 000 µε).",
            )
        else:
            eps_direct = float(st.session_state["meca_eps_fine"])
            st.slider(
                "Flèche en bout de poutre δ (mm)",
                -30.0,
                30.0,
                step=0.5,
                disabled=not contrainte_active,
                key="meca_cant_delta",
                help="Déplacement vertical en bout libre créant un gradient le long du réseau.",
            )

        t_int_ms = st.slider(
            "Temps d'intégration du spectromètre (ms)",
            1.0,
            100.0,
            step=0.5,
            key="spec_tint",
            help="Durée de pose du capteur SR75C-G08 (10 ms en réflexion, ~1 ms en transmission).",
        )
        methode_demod: MethodeDemodulation = st.selectbox(
            "Méthode de repérage du pic",
            [
                "Ajustement Gaussien (lmfit)",
                "Centroïde pondéré",
                "Interpolation parabolique",
                "Maximum brut",
            ],
            format_func=lambda k: _LABELS_METHODE_PIC.get(str(k), str(k)),
            key="demod_algo",
            help="Comment l'algorithme détermine le sommet entre les pixels du spectromètre.",
        )

        st.divider()
        st.subheader("2. Paramètres détaillés")

        with st.expander("Réseaux FBG et fibre", expanded=False):
            lambda_b0 = st.slider("Longueur d'onde capteur λ_B0 (nm)", 760.0, 890.0, step=0.5, key="fbg_lb0")
            lambda_b_ref = st.slider(
                "Longueur d'onde FBG de référence T (nm)",
                760.0,
                890.0,
                step=0.5,
                disabled=not ref_temp_active,
                key="therm_lb_ref",
            )
            t0_c = st.number_input("Température initiale T0 (°C)", -20.0, 50.0, step=1.0, key="therm_t0")
            longueur_mm = st.slider("Longueur du réseau L_g (mm)", 2.0, 30.0, step=1.0, key="fbg_lg")
            dn_ac_e5 = st.slider("Modulation d'indice δn_ac (×10⁻⁵)", 1.0, 50.0, step=0.5, key="fbg_dnac")
            dn_dc_e5 = st.slider("Décalage moyen d'indice δn_dc (×10⁻⁵)", 0.0, 50.0, step=0.5, key="fbg_dndc")
            eta_conf = st.slider("Confinement modal dans le coeur η", 0.30, 1.00, step=0.05, key="fbg_eta")
            apodisation: ProfilApodisation = st.selectbox(
                "Profil d'apodisation",
                ["Uniforme", "Gaussienne", "Cosinus surélevé"],
                key="fbg_apod",
            )
            l_fibre_m = st.slider("Longueur de fibre de liaison (m)", 0.2, 20.0, step=0.2, key="fbg_lfib")
            d_sep_m = st.number_input("Distance entre référence T et capteur (m)", 0.01, 10.0, step=0.05, key="opt_dsep")

            modele_pmma: ModeleDispersionPMMA = "Sultanova"
            pe_pmma_isotrope = False
            e_pmma_gpa = 1.0
            dndt_pmma = -130.0
            att_pmma = 0.20
            s_t_override: float | None = None
            if materiau_nom == "PMMA":
                st.markdown("**Propriétés du polymère PMMA**")
                modele_pmma = st.selectbox("Modèle d'indice PMMA", ["Sultanova", "Tsuda"], key="topo_modele_pmma")
                e_pmma_gpa = st.slider("Module d'Young PMMA (GPa)", 1.0, 3.2, step=0.1, key="topo_e_pmma")
                dndt_pmma = st.slider("dn/dT PMMA (10⁻⁶ /K)", -160.0, -100.0, step=5.0, key="topo_dndt_pmma")
                att_pmma = st.slider("Atténuation PMMA à 850 nm (dB/m)", 0.10, 1.00, step=0.05, key="topo_att_pmma")
                pe_pmma_isotrope = st.checkbox("Coefficient photoélastique isotrope (0,097)", key="topo_pe_iso")
                if st.checkbox("Sensibilité thermique POF recuite (-35 pm/K)", key="topo_st_recuit"):
                    s_t_override = -35.0

        with st.expander("Source lumineuse (SLED)", expanded=False):
            lambda0_sled = st.slider("Longueur d'onde centrale SLED (nm)", 780.0, 880.0, step=1.0, key="sled_lam0")
            fwhm_sled = st.slider("Largeur spectrale FWHM (nm)", 15.0, 80.0, step=1.0, key="sled_fwhm")
            p0_sled = st.slider("Puissance optique émise (mW)", 0.05, 25.0, step=0.25, key="sled_p0")
            derive_p_pct = st.slider(
                "Variation de puissance Avant vers Après (%)",
                -20.0,
                20.0,
                step=1.0,
                key="sled_derive",
                help="Simule une dérive de puissance de la source entre les deux relevés.",
            )
            ordre_m = st.slider("Ordre super-gaussien m", 1.0, 3.0, step=0.1, key="sled_m")
            ripple_db = st.slider("Ondulation de cavité (dB)", 0.0, 1.0, step=0.05, key="sled_ripple")
            l_puce_mm = st.number_input("Longueur de cavité SLED (mm)", 0.05, 5.0, step=0.05, key="sled_lpuce")
            ng_puce = st.number_input("Indice de groupe puce SLED", 1.5, 5.0, step=0.1, key="sled_ngpuce")
            pertes_inj = st.checkbox("Inclure pertes d'injection", key="sled_inj")

        with st.expander("Coupleurs, circulateur et connecteurs", expanded=False):
            ratio_pct = st.slider(
                "Part de puissance vers le banc (%)",
                50,
                99,
                step=1,
                key="opt_ratio_pct",
                help="Répartition du coupleur d'entrée (90 % vers le banc, 10 % vers la voie de suivi).",
            )
            normaliser_voie10 = st.checkbox("Corriger les dérives source via la voie 10 %", key="topo_norm10")
            el_9010 = st.slider("Perte interne coupleur d'entrée (dB)", 0.0, 2.0, step=0.05, key="topo_el9010")
            n_conn = st.slider("Nombre de connecteurs / épissures", 0, 10, step=1, key="topo_nconn")
            il_conn = st.slider("Perte par connecteur (dB)", 0.0, 2.0, step=0.05, key="topo_ilconn")

            if routage == "Circulateur 3 ports" and mode == "Réflexion":
                il12_db = st.number_input("Perte d'insertion Port 1 vers 2 (dB)", 0.5, 2.5, step=0.1, key="opt_il12")
                il23_db = st.number_input("Perte d'insertion Port 2 vers 3 (dB)", 0.5, 2.5, step=0.1, key="opt_il23")
                iso13_db = st.number_input("Isolation Port 1 vers 3 (dB)", 30.0, 60.0, step=1.0, key="opt_iso13")
                el_5050_db = float(st.session_state["opt_el5050"])
                terminaison: TerminaisonCoupleur = st.session_state["topo_terminaison"]
            elif routage == "Coupleur 50/50" and mode == "Réflexion":
                terminaison = st.selectbox(
                    "Terminaison du port 4 inutilisé",
                    ["Adaptée (-60 dB)", "Clivée air (-14.3 dB)"],
                    key="topo_terminaison",
                )
                el_5050_db = st.slider("Perte d'excès coupleur 50/50 (dB)", 0.0, 2.0, step=0.05, key="opt_el5050")
                il12_db = float(st.session_state["opt_il12"])
                il23_db = float(st.session_state["opt_il23"])
                iso13_db = float(st.session_state["opt_iso13"])
            else:
                il12_db = float(st.session_state["opt_il12"])
                il23_db = float(st.session_state["opt_il23"])
                iso13_db = float(st.session_state["opt_iso13"])
                el_5050_db = float(st.session_state["opt_el5050"])
                terminaison = st.session_state["topo_terminaison"]

        with st.expander("Géométrie mécanique et collage", expanded=False):
            collage_pct = st.slider(
                "Rendement de transfert du collage (%)",
                50,
                100,
                step=2,
                disabled=not contrainte_active,
                key="meca_collage_pct",
            )
            eta_collage = float(collage_pct) / 100.0

            if methode_meca == "Déformation directe":
                st.number_input(
                    "Valeur de déformation (µε)",
                    min_value=-70000.0,
                    max_value=70000.0,
                    step=25.0,
                    disabled=not contrainte_active,
                    key="meca_eps_fine",
                    on_change=_sync_depuis_fine,
                )
                eps_direct = float(st.session_state["meca_eps_fine"])
                st.session_state["meca_eps_direct_val"] = eps_direct
            elif methode_meca == "Vis micrométrique":
                st.number_input("Longueur entre mors L0 (mm)", 5.0, 1000.0, step=5.0, key="meca_vis_l0")
                st.number_input("Pas de vis (mm/tour)", 0.05, 5.0, step=0.1, key="meca_vis_pas")
            elif methode_meca == "Flexion 4 points / 2 appuis":
                st.number_input(
                    "Valeur de la masse m (kg)",
                    min_value=-10.0,
                    max_value=10.0,
                    step=0.05,
                    format="%.4f",
                    disabled=not contrainte_active,
                    key="meca_flex_m_fine",
                    on_change=_sync_masse_depuis_fine,
                    help="1,7584 kg donne 1 000,0 µε sur le barreau Al 20 x 3 mm (a = 120 mm).",
                )
                mat_bar_f: MateriauBarreau = st.selectbox(
                    "Matériau du barreau", ["Aluminium", "Acier", "PMMA", "Personnalisé"], key="meca_flex_mat"
                )
                if mat_bar_f == "Personnalisé":
                    st.number_input("Module E barreau (GPa)", 0.5, 400.0, step=1.0, key="meca_flex_e")
                    st.number_input("Poisson ν barreau", 0.10, 0.49, step=0.01, key="meca_flex_nu")
                st.number_input("Largeur b (mm)", 2.0, 200.0, step=1.0, key="meca_flex_b")
                st.number_input("Épaisseur h (mm)", 0.5, 50.0, step=0.5, key="meca_flex_h")
                st.number_input("Porte-à-faux a (mm)", 5.0, 500.0, step=5.0, key="meca_flex_a")
            else:
                mat_bar_c: MateriauBarreau = st.selectbox(
                    "Matériau de la poutre", ["Aluminium", "Acier", "PMMA", "Personnalisé"], key="meca_cant_mat"
                )
                if mat_bar_c == "Personnalisé":
                    st.number_input("Module E poutre (GPa)", 0.5, 400.0, step=1.0, key="meca_cant_e")
                    st.number_input("Poisson ν poutre", 0.10, 0.49, step=0.01, key="meca_cant_nu")
                st.number_input("Longueur poutre L (mm)", 20.0, 1000.0, step=10.0, key="meca_cant_l")
                st.number_input("Largeur poutre b (mm)", 2.0, 200.0, step=1.0, key="meca_cant_b")
                st.number_input("Épaisseur h (mm)", 0.2, 30.0, step=0.2, key="meca_cant_h")
                st.number_input("Position centre FBG x0 (mm)", 0.0, 900.0, step=5.0, key="meca_cant_x0")

        with st.expander("Spectromètre et incertitudes", expanded=False):
            modele_spec: ModeleSpectrometre = st.selectbox(
                "Modèle de spectromètre",
                [
                    "JINSP SR75C-G08",
                    "HR compact 750–900 nm (2048 px)",
                    "Haute résolution 800–880 nm (4096 px)",
                ],
                format_func=lambda s: str(s).replace("–", "-"),
                key="spec_modele",
            )
            fwhm_inst = st.slider("Résolution optique de la fente (nm)", 0.05, 1.00, step=0.01, key="spec_fwhm")
            lambda_centre = st.slider("Centre de la fenêtre affichée (nm)", 750.0, 900.0, step=1.0, key="spec_centre")
            span_nm = st.slider("Largeur de la fenêtre affichée (nm)", 2.0, 154.0, step=1.0, key="spec_span")
            bruit_actif = st.checkbox("Inclure le bruit du détecteur", key="spec_bruit")
            seed = int(st.number_input("Graine aléatoire (seed)", 0, 99999, step=1, key="spec_seed"))
            bruit_rep = st.checkbox("Dispersion de rebranchement connecteur", key="spec_rep")
            sigma_rep = (
                st.slider("Écart-type connecteur σ_rep (nm)", 0.0, 0.03, step=0.002, key="spec_sigrep")
                if bruit_rep
                else 0.0
            )
            u_keps_pct = st.slider("Incertitude relative sur S_ε (%)", 0.0, 10.0, step=0.5, key="demod_u_keps")
            u_kt_pct = st.slider("Incertitude relative sur S_T (%)", 0.0, 10.0, step=0.5, key="demod_u_kt")

    if methode_meca == "Flexion 4 points / 2 appuis":
        mat_bar: MateriauBarreau = st.session_state["meca_flex_mat"]
        if mat_bar == "Personnalisé":
            e_bar_gpa = float(st.session_state["meca_flex_e"])
            nu_bar = float(st.session_state["meca_flex_nu"])
        else:
            e_bar_gpa, nu_bar = proprietes_barreau(mat_bar)
        b_mm = float(st.session_state["meca_flex_b"])
    else:
        mat_bar = st.session_state["meca_cant_mat"]
        if mat_bar == "Personnalisé":
            e_bar_gpa = float(st.session_state["meca_cant_e"])
            nu_bar = float(st.session_state["meca_cant_nu"])
        else:
            e_bar_gpa, nu_bar = proprietes_barreau(mat_bar)
        b_mm = float(st.session_state["meca_cant_b"])

    cfg = ConfigBanc(
        sled=ConfigSLED(
            lambda0_nm=float(lambda0_sled),
            fwhm_nm=float(fwhm_sled),
            p0_mw=float(p0_sled),
            ordre_m=float(ordre_m),
            ripple_db=float(ripple_db),
            l_puce_mm=float(l_puce_mm),
            ng_puce=float(ng_puce),
            derive_p_pct=float(derive_p_pct),
            inclure_pertes_injection=bool(pertes_inj),
        ),
        materiau=ConfigMateriau(
            nom=materiau_nom,
            modele_pmma=modele_pmma,
            pe_pmma_isotrope=pe_pmma_isotrope,
            e_pmma_gpa=float(e_pmma_gpa),
            dndt_pmma=float(dndt_pmma) * 1e-6,
            att_pmma_db_m=float(att_pmma),
            s_t_override_pm_k=s_t_override,
        ),
        fbg_capteur=ConfigFBG(
            lambda_b0_nm=float(lambda_b0),
            longueur_mm=float(longueur_mm),
            dn_ac=float(dn_ac_e5) * 1e-5,
            dn_dc=float(dn_dc_e5) * 1e-5,
            eta=float(eta_conf),
            apodisation=apodisation,
            l_fibre_m=float(l_fibre_m),
        ),
        fbg_reference=ConfigFBG(
            lambda_b0_nm=float(lambda_b_ref),
            longueur_mm=float(longueur_mm),
            dn_ac=float(dn_ac_e5) * 1e-5,
            dn_dc=float(dn_dc_e5) * 1e-5,
            eta=float(eta_conf),
            apodisation=apodisation,
            l_fibre_m=float(l_fibre_m),
        ),
        optique=ConfigOptique(
            mode=mode,
            routage=routage,
            terminaison=terminaison,
            ratio_9010=float(ratio_pct) / 100.0,
            el_9010_db=float(el_9010),
            normaliser_voie10=bool(normaliser_voie10),
            il12_db=il12_db,
            il23_db=il23_db,
            iso13_db=iso13_db,
            el_5050_db=el_5050_db,
            n_conn=int(n_conn),
            il_conn_db=float(il_conn),
            d_sep_m=float(d_sep_m),
        ),
        mecanique=ConfigMecanique(
            contrainte_active=bool(contrainte_active),
            methode=methode_meca,
            eta_collage=eta_collage,
            eps_direct_ue=float(eps_direct),
            l0_mm=float(st.session_state["meca_vis_l0"]),
            pas_vis_mm=float(st.session_state["meca_vis_pas"]),
            delta_l_mm=float(st.session_state["meca_vis_dl"]),
            materiau_barreau=mat_bar,
            e_bar_gpa=e_bar_gpa,
            nu_bar=nu_bar,
            b_mm=b_mm,
            h_mm=float(st.session_state["meca_flex_h"]),
            a_mm=float(st.session_state["meca_flex_a"]),
            masse_kg=float(st.session_state["meca_flex_m_val"]),
            l_cant_mm=float(st.session_state["meca_cant_l"]),
            h_cant_mm=float(st.session_state["meca_cant_h"]),
            x0_mm=float(st.session_state["meca_cant_x0"]),
            fleche_mm=float(st.session_state["meca_cant_delta"]),
        ),
        thermique=ConfigThermique(
            t0_c=float(t0_c),
            t_c=float(t_c),
            ref_temp_active=bool(ref_temp_active),
        ),
        spectrometre=ConfigSpectrometre(
            fwhm_inst_nm=float(fwhm_inst),
            t_int_ms=float(t_int_ms),
            bruit_actif=bool(bruit_actif),
            seed=seed,
            bruit_repetabilite_connecteur=bool(bruit_rep),
            sigma_rep_nm=float(sigma_rep),
            lambda_centre_nm=float(lambda_centre),
            span_nm=float(span_nm),
            modele=modele_spec,
        ),
        demod=ConfigDemodulation(
            methode=methode_demod,
            incert_rel_keps=float(u_keps_pct) / 100.0,
            incert_rel_kt=float(u_kt_pct) / 100.0,
        ),
    )

    consts_apercu = constantes(replace(cfg.materiau, utiliser_bibliotheque=False), cfg.fbg_capteur.lambda_b0_nm)
    em_apercu, _ = calculer_etat_mecanique(cfg.mecanique, consts_apercu, np.zeros(1, dtype=np.float64))
    with st.sidebar:
        st.caption(f"Déformation appliquée au capteur : {em_apercu.eps_moy_ue:.1f} µε")

    return cfg


def _afficher_alertes(resultat: ResultatBanc) -> None:
    """Affiche les alertes physiques éventuelles sans icône."""
    for alerte in resultat.alertes:
        alerte_propre = str(alerte).replace("—", "-")
        if "RUPTURE" in alerte_propre or "Saturation CCD" in alerte_propre or "Échec" in alerte_propre:
            st.error(alerte_propre)
        else:
            st.warning(alerte_propre)


def _filtrer_tableau_unifie(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Filtre par famille le tableau complet des 35 grandeurs."""
    categories = ["Toutes les catégories"] + list(dict.fromkeys(df["Catégorie"].tolist()))
    choix = st.selectbox("Filtrer par famille de grandeurs", categories, key=key)
    if choix == "Toutes les catégories":
        return df
    return df[df["Catégorie"] == choix].reset_index(drop=True)


def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    _init_session_state()

    st.title("Simulateur de banc optique à capteurs FBG (750-900 nm)")
    st.caption(
        "Dimensionnement du banc C1, comparaison des solutions, génération des figures du rapport et dépouillement de spectres"
    )

    cfg = _construire_config_depuis_sidebar()
    resultat = _executer_banc_cache(cfg.vers_dict())
    df_unifie_courant = extraire_parametres_unifies(resultat)

    with st.sidebar:
        st.divider()
        with st.expander("Enregistrer une configuration", expanded=False):
            nom_epingle = st.text_input(
                "Nom de la configuration",
                value=f"{cfg.materiau.nom} | {cfg.optique.mode[:4]} | {resultat.eps_vraie_ue:.0f} µε",
                key="sidebar_nom_epingle",
            )
            c_ep1, c_ep2 = st.columns([2, 1])
            with c_ep1:
                if st.button("Enregistrer", width="stretch", key="btn_epingler_cfg"):
                    echelle_ep: EchelleSpectre = (
                        "Puissance normalisée" if cfg.optique.mode == "Transmission" else "Puissance optique (mW)"
                    )
                    x_ep, y_ep, _ = _extraire_ordonnees(resultat.apres, echelle_ep, cfg.optique.mode)
                    nom_effectif = nom_epingle.strip() or f"Config #{len(st.session_state['configs_epinglees']) + 1}"
                    st.session_state["configs_epinglees"][nom_effectif] = {
                        "df": df_unifie_courant,
                        "x": x_ep,
                        "y": y_ep,
                    }
            with c_ep2:
                if st.button("Vider", width="stretch", key="btn_vider_epingles"):
                    st.session_state["configs_epinglees"] = {}
            nb_ep = len(st.session_state["configs_epinglees"])
            if nb_ep > 0:
                st.caption(f"{nb_ep} configuration(s) enregistrée(s) pour l'onglet 2.")

    onglet1, onglet2, onglet3, onglet4, onglet5 = st.tabs(
        [
            "1. Banc et spectres",
            "2. Comparaison des configurations",
            "3. Courbe d'étalonnage",
            "4. Figures du rapport et exports",
            "5. Dépouillement expérimental",
        ]
    )

    # ── Onglet 1 : Banc et spectres ──────────────────────────────────────────
    with onglet1:
        _afficher_alertes(resultat)

        m = resultat.mesures
        eps_aff = m.epsilon_comp if m.epsilon_comp is not None else m.epsilon_brute
        p_spec_mw, p_spec_dbm = _puissance_etape_valeurs(resultat.bilan_puissance, "Entrée spectromètre")

        st.caption(
            "Le réseau collé sur le barreau (850 nm par défaut) se décale vers les grandes longueurs d'onde sous traction ; "
            "le second réseau (840 nm, laissé libre) sert de repère en température."
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            with st.container(border=True):
                st.metric(
                    "Déformation mesurée",
                    f"{formater_ufloat_texte(eps_aff, 1)} µε",
                    delta=(
                        f"Appliquée : {resultat.eps_vraie_ue:.0f} µε (écart {m.erreur_abs_ue:+.1f} µε)"
                        if np.isfinite(m.erreur_abs_ue)
                        else "Non mesurable"
                    ),
                    delta_color="off",
                )
        with k2:
            with st.container(border=True):
                st.metric(
                    "Décalage spectral du capteur",
                    f"{m.delta_lambda_pm:+.1f} pm" if np.isfinite(m.delta_lambda_pm) else "NaN",
                    delta=f"Pic sous charge : {formater_ufloat_texte(m.lambda_capteur_nm, 3)} nm",
                    delta_color="off",
                )
        with k3:
            with st.container(border=True):
                if np.isfinite(p_spec_mw):
                    p_str = f"{p_spec_mw * 1e3:.2f} µW" if p_spec_mw < 1.0 else f"{p_spec_mw:.2f} mW"
                else:
                    p_str = "Indisponible"
                if resultat.apres.mesure.saturation_detectee:
                    sub_p = "Convertisseur saturé (65 535 coups)"
                else:
                    rsb_txt = f"RSB = {m.snr_db:.1f} dB" if np.isfinite(m.snr_db) else "RSB indisponible"
                    sub_p = f"Niveau : {p_spec_dbm:.1f} dBm, {rsb_txt}"
                st.metric(
                    "Puissance reçue au détecteur",
                    p_str,
                    delta=sub_p,
                    delta_color="off",
                )
        with k4:
            with st.container(border=True):
                dt_txt = (
                    f"ΔT = {formater_ufloat_texte(m.delta_T_mes, 2)} °C"
                    if m.delta_T_mes is not None
                    else "Sans référence T"
                )
                st.metric(
                    "Température et contrainte fibre",
                    dt_txt,
                    delta=f"Contrainte : {resultat.etat_mecanique.sigma_f_mpa:.1f} MPa (marge {resultat.etat_mecanique.marge_rupture_pct:.1f} %)",
                    delta_color="off",
                )

        c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([2.0, 2.0, 1.3, 1.3])
        with c_ctrl1:
            echelle: EchelleSpectre = st.selectbox(
                "Ordonnée du graphe",
                ["Puissance optique (mW)", "Puissance normalisée", "DSP (dBm/nm)", "Coups CCD (ADU)"],
                format_func=lambda k: _LABELS_ECHELLE.get(str(k), str(k)),
                key="ong1_echelle",
            )
        with c_ctrl2:
            vue_spec = st.selectbox(
                "Vue spectrale",
                [
                    "Fenêtre complète (référence 840 nm et capteur 850 nm)",
                    "Zoom sur le pic du capteur",
                ],
                key="ong1_vue",
            )
        with c_ctrl3:
            st.write("")
            superposer_ideal = st.checkbox(
                "Spectre optique (avant fente)",
                value=False,
                key="ong1_ideal",
            )
        with c_ctrl4:
            st.write("")
            afficher_diff = st.checkbox(
                "Différence (Après - Avant)",
                value=False,
                key="ong1_diff",
            )

        fig_p = figure_spectres_plotly(
            resultat,
            echelle=echelle,
            superposer_ideal=superposer_ideal,
            afficher_difference=afficher_diff,
            zoom_capteur=vue_spec.startswith("Zoom"),
        )
        if fig_p is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_p, width="stretch")
        else:
            st.pyplot(figure_spectres_mpl(resultat, echelle=echelle, superposer_ideal=superposer_ideal))

        with st.expander("Schéma du montage et bilan aux noeuds", expanded=False):
            st.graphviz_chart(construire_schema_dot(resultat), width="stretch")

        with st.expander("Tableau détaillé des 35 grandeurs", expanded=False):
            df_filtre_t1 = _filtrer_tableau_unifie(df_unifie_courant, key="ong1_filtre_cat")
            st.dataframe(df_filtre_t1, width="stretch", hide_index=True)

    # ── Onglet 2 : Comparaison des configurations ────────────────────────────
    with onglet2:
        st.subheader("Comparaison guidée des choix techniques")
        mode_cmp = st.selectbox(
            "Question étudiée",
            [
                "1. Fibre en silice ou polymère PMMA : effet de la température et du réseau de référence",
                "2. Trajet optique : coupleur 50/50, circulateur 3 ports ou transmission directe",
                "3. Méthodes de repérage du sommet du pic sur les pixels du spectromètre",
                "4. Comparaison libre de configurations enregistrées",
            ],
            key="ong2_mode_cmp",
        )

        df_cmp_export = df_unifie_courant
        if mode_cmp.startswith("1."):
            st.info(
                "Un réseau de Bragg glisse avec la déformation mais aussi avec la température. "
                "Le second réseau (840 nm), laissé libre sur le barreau, ne subit que la température et permet "
                "de retrancher la dérive thermique : environ +8,2 µε/°C en silice contre -21,6 µε/°C en PMMA."
            )
            cfg_silice = replace(
                cfg,
                materiau=replace(cfg.materiau, nom="Silice"),
                thermique=replace(cfg.thermique, ref_temp_active=True),
            )
            cfg_pmma = replace(
                cfg,
                materiau=replace(cfg.materiau, nom="PMMA"),
                thermique=replace(cfg.thermique, ref_temp_active=True),
            )
            cfg_silice_off = replace(cfg_silice, thermique=replace(cfg_silice.thermique, ref_temp_active=False))
            cfg_pmma_off = replace(cfg_pmma, thermique=replace(cfg_pmma.thermique, ref_temp_active=False))

            res_s = _executer_banc_cache(cfg_silice.vers_dict())
            res_p = _executer_banc_cache(cfg_pmma.vers_dict())
            res_s_off = _executer_banc_cache(cfg_silice_off.vers_dict())
            res_p_off = _executer_banc_cache(cfg_pmma_off.vers_dict())

            echelle_cmp: EchelleSpectre = (
                "Puissance normalisée" if cfg.optique.mode == "Transmission" else "Puissance optique (mW)"
            )
            fig_cmp = figure_comparaison_materiaux_plotly(res_s, res_p, echelle=echelle_cmp)
            if fig_cmp is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_cmp, width="stretch")

            cfg_thm_key = replace(
                cfg,
                thermique=ConfigThermique(t0_c=cfg.thermique.t0_c, t_c=cfg.thermique.t0_c, ref_temp_active=True),
            )
            dts, s_av, s_sa, p_av, p_sa, eps_cible = _calculer_derive_thermique_comparative_cache(cfg_thm_key.vers_dict())
            fig_thm = figure_derive_thermique_comparative_plotly(
                np.array(dts, dtype=np.float64),
                s_av,
                s_sa,
                p_av,
                p_sa,
                eps_cible,
                dt_actif=float(cfg.thermique.t_c - cfg.thermique.t0_c),
            )
            if fig_thm is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_thm, width="stretch")

            df_cmp = tableau_comparaison_materiaux(res_s, res_p, res_s_off, res_p_off)
            df_cmp_export = df_cmp

            afficher_tout_cmp = st.checkbox(
                "Afficher les 35 grandeurs (par défaut : 10 grandeurs principales)",
                value=False,
                key="ong2_tout",
            )
            df_cmp_affiche = (
                _filtrer_tableau_unifie(df_cmp, key="ong2_filtre_cat")
                if afficher_tout_cmp
                else filtrer_parametres_synthese(df_cmp)
            )
            st.dataframe(df_cmp_affiche, width="stretch", hide_index=True)

        elif mode_cmp.startswith("2."):
            st.info(
                "En transmission, tout le flux de la source frappe directement le capteur (risque de saturation à 10 ms, "
                "réglable en passant à 1 ms). En réflexion sur fond noir, le circulateur renvoie 2,9 fois plus de puissance "
                "que le coupleur 50/50 (+4,62 dB), mais coûte environ dix fois plus cher dans la bande 850 nm."
            )
            cfg_circ = replace(cfg, optique=replace(cfg.optique, mode="Réflexion", routage="Circulateur 3 ports"))
            cfg_c50 = replace(cfg, optique=replace(cfg.optique, mode="Réflexion", routage="Coupleur 50/50"))
            cfg_tr = replace(cfg, optique=replace(cfg.optique, mode="Transmission"))

            res_circ = _executer_banc_cache(cfg_circ.vers_dict())
            res_c50 = _executer_banc_cache(cfg_c50.vers_dict())
            res_tr = _executer_banc_cache(cfg_tr.vers_dict())

            x_c, y_c, ylab_r = _extraire_ordonnees(res_circ.apres, "Puissance optique (mW)", "Réflexion")
            x_5, y_5, _ = _extraire_ordonnees(res_c50.apres, "Puissance optique (mW)", "Réflexion")
            fig_r = figure_comparaison_spectres_multiples_plotly(
                [("Circulateur 3 ports (C2)", x_c, y_c), ("Coupleur 50/50 (C1)", x_5, y_5)],
                titre="Spectres réfléchis : circulateur 3 ports vs coupleur 50/50",
                ylab=ylab_r,
            )
            if fig_r is not None and PLOTLY_DISPONIBLE:
                lam_zoom = float(res_c50.mesures.lambda_capteur_nm.nominal_value)
                if np.isfinite(lam_zoom):
                    fig_r.update_xaxes(range=[lam_zoom - 1.5, lam_zoom + 1.5])
                st.plotly_chart(fig_r, width="stretch")

            df_cmp = construire_tableau_comparatif_unifie(
                {
                    "Coupleur 50/50 (C1)": extraire_parametres_unifies(res_c50),
                    "Circulateur 3 ports (C2)": extraire_parametres_unifies(res_circ),
                    "Transmission directe": extraire_parametres_unifies(res_tr),
                }
            )
            df_cmp_export = df_cmp
            afficher_tout_cmp = st.checkbox(
                "Afficher les 35 grandeurs (par défaut : 10 grandeurs principales)",
                value=False,
                key="ong2_tout",
            )
            df_cmp_affiche = (
                _filtrer_tableau_unifie(df_cmp, key="ong2_filtre_cat")
                if afficher_tout_cmp
                else filtrer_parametres_synthese(df_cmp)
            )
            st.dataframe(df_cmp_affiche, width="stretch", hide_index=True)

        elif mode_cmp.startswith("3."):
            st.info(
                "Le spectromètre découpe le spectre en pixels espacés d'environ 38 pm (soit près de 57 µε par pas). "
                "Pour mesurer à quelques µε près, il faut estimer le sommet du pic entre deux pixels :\n"
                "- **Pixel le plus haut** : lit simplement le pixel maximal (erreur en escalier jusqu'à ±30 µε).\n"
                "- **Parabole sur 3 pixels** : trace une parabole passant par le maximum et ses deux voisins.\n"
                "- **Centroïde du sommet** : calcule le centre de gravité des pixels du haut du pic.\n"
                "- **Ajustement gaussien** : ajuste une courbe en cloche sur tout le pic (méthode retenue dans C1)."
            )
            fig_meth = figure_comparaison_methodes_plotly(resultat)
            if fig_meth is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_meth, width="stretch")

            df_meth = tableau_comparaison_methodes(resultat)
            df_cmp_export = df_meth
            st.dataframe(df_meth, width="stretch", hide_index=True)

            if st.checkbox("Afficher aussi le tableau complet des 35 grandeurs", value=False, key="ong2_tout_meth"):
                tableaux_algos: dict[str, pd.DataFrame] = {}
                for meth_a, mes_a in resultat.mesures_par_methode.items():
                    tableaux_algos[meth_a] = extraire_parametres_unifies(replace(resultat, mesures=mes_a))
                df_35_algos = construire_tableau_comparatif_unifie(tableaux_algos)
                df_cmp_export = df_35_algos
                st.dataframe(_filtrer_tableau_unifie(df_35_algos, key="ong2_filtre_cat"), width="stretch", hide_index=True)

        else:
            st.info(
                "Enregistrez plusieurs réglages depuis le panneau Enregistrer une configuration de la barre latérale "
                "(ou une mesure réelle dans l'onglet 5) pour superposer leurs spectres et comparer leurs résultats."
            )
            epingles: dict[str, dict[str, Any]] = dict(st.session_state["configs_epinglees"])
            tableaux_cmp: dict[str, pd.DataFrame] = {"Configuration active": df_unifie_courant}
            echelle_act: EchelleSpectre = (
                "Puissance normalisée" if cfg.optique.mode == "Transmission" else "Puissance optique (mW)"
            )
            x_act, y_act, ylab_act = _extraire_ordonnees(resultat.apres, echelle_act, cfg.optique.mode)
            courbes: list[tuple[str, Any, Any]] = [("Configuration active", x_act, y_act)]

            for nom_ep, bloc in epingles.items():
                if nom_ep not in tableaux_cmp:
                    tableaux_cmp[nom_ep] = bloc["df"]
                    courbes.append((nom_ep, bloc["x"], bloc["y"]))

            fig_ep = figure_comparaison_spectres_multiples_plotly(
                courbes,
                titre="Superposition spectrale des configurations comparées",
                ylab=ylab_act,
            )
            if fig_ep is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_ep, width="stretch")

            df_cmp = construire_tableau_comparatif_unifie(tableaux_cmp)
            df_cmp_export = df_cmp
            afficher_tout_cmp = st.checkbox(
                "Afficher les 35 grandeurs (par défaut : 10 grandeurs principales)",
                value=False,
                key="ong2_tout",
            )
            df_cmp_affiche = (
                _filtrer_tableau_unifie(df_cmp, key="ong2_filtre_cat")
                if afficher_tout_cmp
                else filtrer_parametres_synthese(df_cmp)
            )
            st.dataframe(df_cmp_affiche, width="stretch", hide_index=True)

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            st.download_button(
                "Exporter le tableau (CSV)",
                data=df_cmp_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name="comparaison_fbg.csv",
                mime="text/csv",
                width="stretch",
                key="ong2_dl_csv",
            )
        with cc2:
            st.download_button(
                "Exporter le tableau (Markdown)",
                data=df_vers_markdown(df_cmp_export).encode("utf-8"),
                file_name="comparaison_fbg.md",
                mime="text/markdown",
                width="stretch",
                key="ong2_dl_md",
            )
        with cc3:
            st.download_button(
                "Exporter le tableau (LaTeX)",
                data=df_vers_latex(df_cmp_export, legende="Comparaison des configurations FBG").encode("utf-8"),
                file_name="comparaison_fbg.tex",
                mime="application/x-tex",
                width="stretch",
                key="ong2_dl_tex",
            )

    # ── Onglet 3 : Courbe d'étalonnage ───────────────────────────────────────
    with onglet3:
        meth_m = cfg.mecanique.methode
        st.subheader(f"Courbe d'étalonnage en charge progressive : {meth_m}")
        st.caption(
            "Simule une série de paliers de chargement pour tracer le glissement Δλ_B en fonction de la déformation "
            "et vérifier la linéarité obtenue avec chaque méthode de repérage du pic."
        )
        c_b1, c_b2, c_b3, c_b4, c_b5 = st.columns([1.2, 1, 1, 1, 1.1])
        with c_b1:
            nb_pts = st.slider("Nombre de paliers", 5, 30, 15, 1, key="ong3_n")

        if meth_m == "Déformation directe":
            val_min_def, val_max_def = -1500.0, 2500.0
            lbl_min, lbl_max = "Déformation min (µε)", "Déformation max (µε)"
            borne_inf, borne_sup = -25000.0, 25000.0
        elif meth_m == "Vis micrométrique":
            val_min_def, val_max_def = 0.0, 1.0
            lbl_min, lbl_max = "Déplacement min ΔL (mm)", "Déplacement max ΔL (mm)"
            borne_inf, borne_sup = -2.0, 2.0
        elif meth_m == "Flexion 4 points / 2 appuis":
            val_min_def, val_max_def = 0.0, 4.4
            lbl_min, lbl_max = "Masse min m (kg)", "Masse max m (kg)"
            borne_inf, borne_sup = -5.0, 5.0
        else:
            val_min_def, val_max_def = 0.0, 20.0
            lbl_min, lbl_max = "Flèche min δ (mm)", "Flèche max δ (mm)"
            borne_inf, borne_sup = -30.0, 30.0

        with c_b2:
            val_min = st.number_input(lbl_min, borne_inf, borne_sup, val_min_def, key=f"ong3_vmin_{meth_m}")
        with c_b3:
            val_max = st.number_input(lbl_max, borne_inf, borne_sup, val_max_def, key=f"ong3_vmax_{meth_m}")
        with c_b4:
            st.write("")
            inclure_pmma = st.checkbox("Comparer silice et PMMA", value=True, key="ong3_pmma")
        with c_b5:
            st.write("")
            if st.button("Tracer l'étalonnage", type="primary", width="stretch", key="ong3_run"):
                mats_bal = ("Silice", "PMMA") if inclure_pmma else ("Silice",)
                with st.spinner("Calcul des paliers d'étalonnage..."):
                    df_bal = balayage_etalonnage(
                        cfg,
                        nb_points=nb_pts,
                        val_min=float(val_min),
                        val_max=float(val_max),
                        materiaux=mats_bal,
                    )
                    st.session_state["balayage_df"] = df_bal
                    st.session_state["balayage_methode"] = cfg.demod.methode

        df_bal = st.session_state.get("balayage_df")
        if df_bal is not None and not df_bal.empty:
            fig_cal, fig_lin, fig_err = figures_etalonnage_plotly(df_bal, cfg.demod.methode)
            if PLOTLY_DISPONIBLE and fig_cal is not None:
                c_g1, c_g2 = st.columns(2)
                with c_g1:
                    st.plotly_chart(fig_cal, width="stretch")
                with c_g2:
                    st.plotly_chart(fig_err, width="stretch")
            with st.expander("Courbe de linéarité et tableau complet des paliers", expanded=False):
                if PLOTLY_DISPONIBLE and fig_lin is not None:
                    st.plotly_chart(fig_lin, width="stretch")
                st.dataframe(df_bal, width="stretch", hide_index=True)
        else:
            st.info(
                "Cliquez sur Tracer l'étalonnage pour obtenir la droite Δλ_B(ε) et comparer l'erreur des quatre méthodes de pointé."
            )

    # ── Onglet 4 : Figures du rapport et exports ─────────────────────────────
    with onglet4:
        st.subheader("Figures du rapport et de l'annexe B (niveaux de gris ENSIL)")
        st.caption(
            "Ces six figures respectent le style sobre en niveaux de gris (sans jaune, imprimable en noir et blanc) "
            "utilisé dans le rapport et l'annexe B. Vous pouvez les recalculer sur la configuration C1 du rapport ou "
            "avec vos réglages de la barre latérale."
        )

        c_fig1, c_fig2 = st.columns([2, 1.4])
        with c_fig1:
            cle_fig = st.selectbox(
                "Figure à générer",
                list(CATALOGUE_FIGURES_MANUSCRIT.keys()),
                format_func=lambda k: CATALOGUE_FIGURES_MANUSCRIT[k]["titre"],
                key="ong4_fig_manuscrit",
            )
        with c_fig2:
            source_fig = st.radio(
                "Jeu de paramètres",
                ["Réglages actuels de la barre latérale", "Configuration C1 du rapport"],
                key="ong4_fig_source",
            )

        cfg_fig = cfg if source_fig.startswith("Réglages actuels") else config_nominale_c1()
        meta_fig = CATALOGUE_FIGURES_MANUSCRIT[cle_fig]
        png_bytes, svg_bytes = _rendre_fig_manuscrit_cache(cle_fig, cfg_fig.vers_dict())

        st.image(png_bytes, width="stretch")
        st.caption(meta_fig["description"])

        c_dlf1, c_dlf2, c_dlf3 = st.columns(3)
        with c_dlf1:
            st.download_button(
                "Télécharger cette figure (PNG 300 DPI)",
                data=png_bytes,
                file_name=meta_fig["fichier_png"],
                mime="image/png",
                width="stretch",
                key="ong4_dl_fig_png",
            )
        with c_dlf2:
            st.download_button(
                "Télécharger cette figure (SVG vectoriel)",
                data=svg_bytes,
                file_name=meta_fig["fichier_svg"],
                mime="image/svg+xml",
                width="stretch",
                key="ong4_dl_fig_svg",
            )
        with c_dlf3:
            preparer_zip = st.toggle(
                "Préparer l'archive ZIP des 6 figures",
                value=False,
                key="ong4_zip_toggle",
            )
            if preparer_zip:
                zip_bytes = _construire_zip_figures_cache(cfg_fig.vers_dict())
                st.download_button(
                    "Télécharger l'archive ZIP (PNG et SVG)",
                    data=zip_bytes,
                    file_name="figures_rapport_annexes_fbg.zip",
                    mime="application/zip",
                    width="stretch",
                    key="ong4_dl_zip",
                )

        st.divider()
        st.subheader("Bilan de puissance optique et exports numériques")
        bilan_circ, bilan_c5050 = _comparer_routages_cache(cfg.vers_dict())
        fig_bil = figure_bilan_plotly(bilan_circ, bilan_c5050)
        if fig_bil is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_bil, width="stretch")
        else:
            st.pyplot(figure_bilan_mpl(bilan_circ, bilan_c5050))

        with st.expander("Tableau détaillé du bilan de puissance", expanded=False):
            st.dataframe(tableau_bilan_puissance(resultat.bilan_puissance), width="stretch", hide_index=True)

        exports_tab = construire_exports_tabulaires(resultat)
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.download_button(
                "Spectres Avant/Après (CSV)",
                data=exports_tab["spectres_avant_apres.csv"],
                file_name="spectres_avant_apres.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Bilan de puissance (CSV)",
                data=exports_tab["bilan_puissance.csv"],
                file_name="bilan_puissance.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                "35 grandeurs (CSV)",
                data=exports_tab["valeurs_importantes.csv"],
                file_name="valeurs_importantes.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "35 grandeurs (Markdown)",
                data=exports_tab["valeurs_importantes.md"],
                file_name="valeurs_importantes.md",
                mime="text/markdown",
                width="stretch",
            )
        with col_d3:
            st.download_button(
                "35 grandeurs (LaTeX)",
                data=exports_tab["valeurs_importantes.tex"],
                file_name="valeurs_importantes.tex",
                mime="application/x-tex",
                width="stretch",
            )
            generer_hd = st.toggle(
                "Figure simple des spectres actifs (PNG)",
                value=False,
                key="ong4_gen_hd",
            )
            if generer_hd:
                exports_hd = _generer_exports_hd_cache(cfg.vers_dict())
                st.download_button(
                    "Spectres actifs (PNG 300 DPI)",
                    data=exports_hd["figure_spectres.png"],
                    file_name="figure_spectres.png",
                    mime="image/png",
                    width="stretch",
                )

    # ── Onglet 5 : Dépouillement expérimental ────────────────────────────────
    with onglet5:
        st.subheader("Dépouillement de spectres enregistrés sur le banc réel")
        st.caption(
            "Le logiciel JINSP_SPEC exporte des fichiers à 2 colonnes (longueur d'onde en nm et intensité brute en coups). "
            "Avant d'analyser un relevé réel, vérifiez que b, h, a, les longueurs d'onde au repos λ_B0 et t_int "
            "dans la barre latérale correspondent au montage."
        )

        col_up1, col_up2 = st.columns(2)
        with col_up1:
            fich_ap = st.file_uploader(
                "Spectre sous charge (obligatoire)",
                type=["csv", "txt", "tsv"],
                key="ong5_up_ap",
            )
        with col_up2:
            fich_av = st.file_uploader(
                "Spectre à vide / avant charge (recommandé)",
                type=["csv", "txt", "tsv"],
                key="ong5_up_av",
            )

        ex_av_bytes, ex_ap_bytes = generer_csv_exemple_experimental(cfg)
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        with col_ex1:
            if st.button("Charger un exemple de relevé SR75C-G08", type="secondary", width="stretch", key="ong5_btn_ex"):
                st.session_state["exp_exemple_avant"] = ex_av_bytes
                st.session_state["exp_exemple_apres"] = ex_ap_bytes
        with col_ex2:
            st.download_button(
                "Télécharger exemple Avant (CSV)",
                data=ex_av_bytes,
                file_name="exemple_spectre_avant.csv",
                mime="text/csv",
                width="stretch",
                key="ong5_dl_ex_av",
            )
        with col_ex3:
            st.download_button(
                "Télécharger exemple Après (CSV)",
                data=ex_ap_bytes,
                file_name="exemple_spectre_apres.csv",
                mime="text/csv",
                width="stretch",
                key="ong5_dl_ex_ap",
            )

        contenu_ap = fich_ap.getvalue() if fich_ap is not None else st.session_state.get("exp_exemple_apres")
        contenu_av = fich_av.getvalue() if fich_av is not None else st.session_state.get("exp_exemple_avant")

        if contenu_ap is not None:
            try:
                spec_ap_exp = charger_spectre_experimental(
                    contenu_ap,
                    lambda_centre_nm=cfg.spectrometre.lambda_centre_nm,
                    span_nm=cfg.spectrometre.span_nm,
                )
                spec_av_exp = (
                    charger_spectre_experimental(
                        contenu_av,
                        lambda_centre_nm=cfg.spectrometre.lambda_centre_nm,
                        span_nm=cfg.spectrometre.span_nm,
                    )
                    if contenu_av is not None
                    else None
                )
                res_exp = demoduler_spectres_experimentaux(spec_ap_exp, cfg, spectre_avant=spec_av_exp)
                res_act = res_exp[cfg.demod.methode]
                for al in res_act.alertes:
                    st.warning(str(al).replace("—", "-"))

                eps_exp_ret = res_act.epsilon_comp if res_act.epsilon_comp is not None else res_act.epsilon_brute
                ek1, ek2, ek3, ek4 = st.columns(4)
                with ek1:
                    with st.container(border=True):
                        st.metric("Déformation mesurée", f"{formater_ufloat_texte(eps_exp_ret, 1)} µε")
                with ek2:
                    with st.container(border=True):
                        st.metric(
                            "Glissement Δλ_B",
                            f"{res_act.delta_lambda_pm:+.1f} pm" if np.isfinite(res_act.delta_lambda_pm) else "NaN",
                        )
                with ek3:
                    with st.container(border=True):
                        st.metric(
                            "Qualité d'ajustement R²",
                            f"{res_act.r2:.4f}" if np.isfinite(res_act.r2) else "NaN",
                        )
                with ek4:
                    with st.container(border=True):
                        dt_exp_txt = (
                            f"{formater_ufloat_texte(res_act.delta_T_mes, 2)} °C"
                            if res_act.delta_T_mes is not None
                            else "Sans référence T"
                        )
                        st.metric("Écart thermique ΔT", dt_exp_txt)

                fig_exp = figure_spectre_experimental_plotly(spec_ap_exp, res_act, spec_avant=spec_av_exp)
                if fig_exp is not None and PLOTLY_DISPONIBLE:
                    st.plotly_chart(fig_exp, width="stretch")

                st.markdown("#### Comparaison des quatre méthodes de repérage sur le relevé importé")
                lignes_algos = []
                for algo, d in res_exp.items():
                    lignes_algos.append(
                        {
                            "Méthode": algo,
                            "Pic capteur (nm)": formater_ufloat_texte(d.lambda_capteur_nm, 4),
                            "Δλ_B (pm)": f"{d.delta_lambda_pm:+.2f}" if np.isfinite(d.delta_lambda_pm) else "NaN",
                            "ε brute (µε)": formater_ufloat_texte(d.epsilon_brute, 2),
                            "ε compensée (µε)": formater_ufloat_texte(d.epsilon_comp, 2) if d.epsilon_comp is not None else "N/A",
                            "ΔT mesurée (°C)": formater_ufloat_texte(d.delta_T_mes, 2) if d.delta_T_mes is not None else "N/A",
                            "FWHM (nm)": f"{d.fwhm_nm:.4f}" if np.isfinite(d.fwhm_nm) else "NaN",
                            "R²": f"{d.r2:.4f}",
                            "Statut": d.statut_ajustement,
                        }
                    )
                st.dataframe(pd.DataFrame(lignes_algos), width="stretch", hide_index=True)

                with st.expander("Options de comparaison, tableau des 35 grandeurs et exports", expanded=False):
                    c_ref1, c_ref2 = st.columns(2)
                    with c_ref1:
                        utiliser_ref_exp = st.checkbox(
                            "Renseigner une charge ou température connue",
                            value=False,
                            key="ong5_use_ref",
                        )
                    with c_ref2:
                        nom_ep_exp = st.text_input(
                            "Nom de la mesure pour l'onglet 2",
                            value="Mesure réelle importée",
                            key="ong5_nom_ep",
                        )
                    eps_ref_exp: float | None = None
                    dt_ref_exp: float | None = None
                    if utiliser_ref_exp:
                        cr_a, cr_b = st.columns(2)
                        with cr_a:
                            eps_ref_exp = st.number_input(
                                "Déformation de consigne (µε)",
                                -70000.0,
                                70000.0,
                                1000.0,
                                25.0,
                                key="ong5_eps_ref",
                            )
                        with cr_b:
                            dt_ref_exp = st.number_input(
                                "Écart de température ΔT (°C)",
                                -50.0,
                                100.0,
                                0.0,
                                0.5,
                                key="ong5_dt_ref",
                            )

                    df_exp_unifie = extraire_parametres_unifies_experimental(
                        spec_ap_exp,
                        res_act,
                        cfg,
                        spec_avant=spec_av_exp,
                        eps_ref_ue=eps_ref_exp,
                        delta_t_ref_c=dt_ref_exp,
                    )

                    if st.button("Enregistrer cette mesure pour l'onglet 2", key="ong5_btn_ep"):
                        m_fen = spec_ap_exp.masque_fenetre
                        st.session_state["configs_epinglees"][nom_ep_exp.strip() or "Mesure réelle"] = {
                            "df": df_exp_unifie,
                            "x": spec_ap_exp.lambda_pixels_nm[m_fen],
                            "y": spec_ap_exp.adu[m_fen],
                        }
                        st.success("Mesure ajoutée dans l'onglet 2.")

                    st.dataframe(
                        _filtrer_tableau_unifie(df_exp_unifie, key="ong5_filtre_cat"),
                        width="stretch",
                        hide_index=True,
                    )

                    ce1, ce2, ce3 = st.columns(3)
                    with ce1:
                        st.download_button(
                            "Exporter (CSV)",
                            data=df_exp_unifie.to_csv(index=False, sep=";").encode("utf-8-sig"),
                            file_name="mesure_reelle_unifiee.csv",
                            mime="text/csv",
                            width="stretch",
                            key="ong5_dl_csv",
                        )
                    with ce2:
                        st.download_button(
                            "Exporter (Markdown)",
                            data=df_vers_markdown(df_exp_unifie).encode("utf-8"),
                            file_name="mesure_reelle_unifiee.md",
                            mime="text/markdown",
                            width="stretch",
                            key="ong5_dl_md",
                        )
                    with ce3:
                        st.download_button(
                            "Exporter (LaTeX)",
                            data=df_vers_latex(df_exp_unifie, legende="Résultats de la mesure réelle").encode("utf-8"),
                            file_name="mesure_reelle_unifiee.tex",
                            mime="application/x-tex",
                            width="stretch",
                            key="ong5_dl_tex",
                        )
            except ValueError as err:
                st.error(f"Erreur de lecture du spectre expérimental : {err}")
        else:
            st.info(
                "Déposez un fichier CSV/TXT ci-dessus ou cliquez sur Charger un exemple de relevé SR75C-G08."
            )


if __name__ == "__main__":
    main()
