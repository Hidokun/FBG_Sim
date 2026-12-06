"""Application interactive Streamlit du banc optique à capteurs FBG (750–900 nm).

Interface scientifique 100 % en français conçue selon les bonnes pratiques
d'ergonomie (divulgation progressive des réglages, cartes KPI aérées, schéma
synoptique 100 % paramétré sans valeurs nominales figées, référentiel unifié
de 35 paramètres comparables entre toutes les configurations et mesures réelles).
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

import pandas as pd
import streamlit as st

# Premier appel Streamlit obligatoire
st.set_page_config(
    page_title="Simulateur de banc FBG 750–900 nm",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.mechanics import proprietes_barreau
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
    construire_exports,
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
    figure_comparaison_spectres_multiples_plotly,
    figure_spectre_experimental_plotly,
    figure_spectres_mpl,
    figure_spectres_plotly,
    figures_etalonnage_plotly,
    tableau_bilan_puissance,
    tableau_comparaison_materiaux,
)

# ---------------------------------------------------------------------------
# Valeurs initiales & Scénarios pédagogiques prêts à l'emploi
# ---------------------------------------------------------------------------

_DEFAUTS_WIDGETS: dict[str, Any] = {
    "topo_fibre": "Silice (SiO₂)",
    "topo_archi": "Réflexion — Circulateur 3 ports",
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
    "meca_methode": "Déformation directe",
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
    "meca_flex_b": 30.0,
    "meca_flex_h": 4.0,
    "meca_flex_a": 100.0,
    "meca_flex_m": 1.0,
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
    "Mesure standard (Silice, Réflexion compensée)": {},
    "Dérive thermique (+15 °C sans référence T)": {
        "therm_ref_on": False,
        "therm_tc": 35.0,
        "meca_eps_direct_val": 1000.0,
        "meca_eps_slider": 1000.0,
        "meca_eps_fine": 1000.0,
    },
    "Poutre Cantilever (gradient & chirp spectral)": {
        "meca_methode": "Poutre encastrée-libre (Cantilever)",
        "fbg_lg": 25.0,
        "meca_cant_x0": 20.0,
        "meca_cant_delta": 22.0,
    },
    "Polymère PMMA grande déformation (8 000 µε)": {
        "topo_fibre": "Polymère (PMMA)",
        "meca_eps_direct_val": 8000.0,
        "meca_eps_slider": 8000.0,
        "meca_eps_fine": 8000.0,
        "spec_span": 40.0,
    },
    "Transmission directe (1 ms sans saturation)": {
        "topo_archi": "Transmission directe",
        "spec_tint": 1.0,
        "sled_derive": 15.0,
    },
}


def _init_session_state() -> None:
    """Initialise de manière idempotente tous les états de session Streamlit."""
    for cle, val in _DEFAUTS_WIDGETS.items():
        if cle not in st.session_state:
            st.session_state[cle] = val
    extras: dict[str, Any] = {
        "balayage_df": None,
        "balayage_methode": "Ajustement Gaussien (lmfit)",
        "exp_exemple_avant": None,
        "exp_exemple_apres": None,
        "configs_epinglees": {},
        "scenario_choisi": "Mesure standard (Silice, Réflexion compensée)",
    }
    for cle, val in extras.items():
        if cle not in st.session_state:
            st.session_state[cle] = val


def _appliquer_scenario() -> None:
    """Charge un scénario type dans ``st.session_state`` avant le rendu des widgets."""
    nom = str(st.session_state.get("scenario_choisi", ""))
    for cle, val in _DEFAUTS_WIDGETS.items():
        st.session_state[cle] = val
    for cle, val in _SCENARIOS.get(nom, {}).items():
        st.session_state[cle] = val


def _reinitialiser_reglages() -> None:
    """Rétablit tous les paramètres à leurs valeurs initiales par défaut."""
    for cle, val in _DEFAUTS_WIDGETS.items():
        st.session_state[cle] = val
    st.session_state["scenario_choisi"] = "Mesure standard (Silice, Réflexion compensée)"


def _sync_depuis_slider() -> None:
    """Synchronise la saisie fine avec la valeur du curseur de déformation."""
    val = float(st.session_state["meca_eps_slider"])
    st.session_state["meca_eps_fine"] = val
    st.session_state["meca_eps_direct_val"] = val


def _sync_depuis_fine() -> None:
    """Synchronise le curseur avec la saisie numérique fine (traction et compression)."""
    val = float(st.session_state["meca_eps_fine"])
    st.session_state["meca_eps_direct_val"] = val
    st.session_state["meca_eps_slider"] = max(-25000.0, min(val, 25000.0))


@st.cache_data(show_spinner=False)
def _executer_banc_cache(cfg_dict: dict[str, Any]) -> ResultatBanc:
    """Exécute la simulation physique mise en cache sur dictionnaire sérialisable."""
    return executer_banc(ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _comparer_routages_cache(cfg_dict: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """Compare en cache Circulateur 3 ports vs Coupleur 50/50."""
    return comparer_routages_bilan(ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _generer_exports_hd_cache(cfg_dict: dict[str, Any]) -> dict[str, bytes]:
    """Génère en cache les figures haute résolution PNG 300 DPI et SVG."""
    cfg = ConfigBanc.depuis_dict(cfg_dict)
    res = executer_banc(cfg)
    b_circ, b_c50 = comparer_routages_bilan(cfg)
    return construire_exports(res, bilan_circ=b_circ, bilan_c5050=b_c50)


def _construire_config_depuis_sidebar() -> ConfigBanc:
    """Construit la configuration immuable via une barre latérale à divulgation progressive."""
    with st.sidebar:
        st.title("Banc Optique FBG")
        st.caption("Configuration complète (750–900 nm) — tous paramètres éditables")

        # ── Préréglages & Réinitialisation rapide ────────────────────────────
        st.selectbox(
            "Scénario rapide de prise en main",
            list(_SCENARIOS.keys()),
            key="scenario_choisi",
            help="Prépare un montage pédagogique typique en un clic.",
        )
        c_sc1, c_sc2 = st.columns(2)
        with c_sc1:
            st.button(
                "Charger",
                on_click=_appliquer_scenario,
                width="stretch",
                key="btn_charger_scenario",
            )
        with c_sc2:
            st.button(
                "↺ Défaut",
                on_click=_reinitialiser_reglages,
                width="stretch",
                key="btn_reset_defaut",
            )

        st.divider()
        st.subheader("1. Réglages essentiels")

        lib_mat = st.selectbox(
            "Matériau de la fibre",
            ["Silice (SiO₂)", "Polymère (PMMA)"],
            key="topo_fibre",
            help="La silice est rigide et précise ; le PMMA supporte de très grandes déformations mais est sensible à la température.",
        )
        materiau_nom: Materiau = "Silice" if lib_mat.startswith("Silice") else "PMMA"

        archi = st.selectbox(
            "Architecture optique du banc",
            [
                "Réflexion — Circulateur 3 ports",
                "Réflexion — Coupleur 50/50",
                "Transmission directe",
            ],
            key="topo_archi",
            help="Réflexion (pic réfléchi par le FBG) ou Transmission (creux dans le spectre source ; prévoir ~1 ms d'exposition).",
        )
        if archi == "Transmission directe":
            mode: ModeInterrogation = "Transmission"
            routage: RoutageOptique = "Circulateur 3 ports"
        elif archi == "Réflexion — Coupleur 50/50":
            mode = "Réflexion"
            routage = "Coupleur 50/50"
        else:
            mode = "Réflexion"
            routage = "Circulateur 3 ports"

        ref_temp_active = st.toggle(
            "FBG de référence thermique (2ᵉ FBG libre)",
            key="therm_ref_on",
            help="Un second réseau FBG non contraint mesure la température pour compenser la dérive thermique du capteur.",
        )
        t_c = st.slider(
            "Température ambiante T (°C)",
            0.0,
            70.0,
            step=0.5,
            key="therm_tc",
            help="Température actuelle du banc autour de la température initiale T₀.",
        )

        contrainte_active = st.toggle(
            "Activer la sollicitation mécanique",
            key="meca_active",
            help="Active ou coupe l'effort appliqué au FBG capteur dans l'état « Après ».",
        )
        methode_meca: MethodeMecanique = st.selectbox(
            "Dispositif mécanique",
            [
                "Déformation directe",
                "Vis micrométrique",
                "Flexion 4 points / 2 appuis",
                "Poutre encastrée-libre (Cantilever)",
            ],
            disabled=not contrainte_active,
            key="meca_methode",
            help="Choisissez comment la contrainte mécanique est appliquée à la fibre.",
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
                "Déformation imposée (µε, <0 = compression)",
                -max_slider,
                max_slider,
                step=50.0,
                disabled=not contrainte_active,
                key="meca_eps_slider",
                on_change=_sync_depuis_slider,
                help="1 000 µε correspond à un allongement relatif de 0,1 % (1 mm/m).",
            )
            eps_direct = float(st.session_state["meca_eps_fine"])
        elif methode_meca == "Vis micrométrique":
            st.slider(
                "Déplacement de la vis ΔL (mm, <0 = compression)",
                -2.0,
                2.0,
                step=0.01,
                disabled=not contrainte_active,
                key="meca_vis_dl",
                help="Allongement ou raccourcissement appliqué entre les deux mors espacés de L₀.",
            )
        elif methode_meca == "Flexion 4 points / 2 appuis":
            st.slider(
                "Masse suspendue par appui m (kg)",
                -5.0,
                5.0,
                step=0.1,
                disabled=not contrainte_active,
                key="meca_flex_m",
                help="Charge créant une déformation uniforme en flexion pure sur le barreau.",
            )
        else:
            st.slider(
                "Flèche en bout de poutre δ (mm)",
                -30.0,
                30.0,
                step=0.5,
                disabled=not contrainte_active,
                key="meca_cant_delta",
                help="Déplacement vertical en bout libre ; génère un gradient de contrainte (chirp).",
            )

        t_int_ms = st.slider(
            "Temps d'exposition du capteur CCD (ms)",
            1.0,
            100.0,
            step=0.5,
            key="spec_tint",
            help="Durée d'intégration de la caméra CCD. Réduire vers ~1 ms en Transmission pour éviter la saturation.",
        )
        methode_demod: MethodeDemodulation = st.selectbox(
            "Algorithme de lecture du pic",
            [
                "Ajustement Gaussien (lmfit)",
                "Centroïde pondéré",
                "Interpolation parabolique",
                "Maximum brut",
            ],
            key="demod_algo",
            help="Ajustement d'une gaussienne sous-pixel (écart-type de répétabilité ~1 pm pour un pas pixel d'environ 40 pm).",
        )

        # ── Tier 2 : Paramétrage avancé par sous-système ─────────────────────
        st.divider()
        st.subheader("2. Paramètres détaillés (mode avancé)")

        with st.expander("⚙️ Réseaux FBG & Fibre", expanded=False):
            lambda_b0 = st.slider("Longueur d'onde capteur λ_B0 (nm)", 760.0, 890.0, step=0.5, key="fbg_lb0")
            lambda_b_ref = st.slider(
                "Longueur d'onde FBG de référence T (nm)",
                760.0,
                890.0,
                step=0.5,
                disabled=not ref_temp_active,
                key="therm_lb_ref",
            )
            t0_c = st.number_input("Température initiale de référence T₀ (°C)", -20.0, 50.0, step=1.0, key="therm_t0")
            longueur_mm = st.slider("Longueur du réseau L_g (mm)", 2.0, 30.0, step=1.0, key="fbg_lg")
            dn_ac_e5 = st.slider("Modulation d'indice δn_ac (×10⁻⁵)", 1.0, 50.0, step=0.5, key="fbg_dnac")
            dn_dc_e5 = st.slider("Décalage moyen d'indice δn_dc (×10⁻⁵)", 0.0, 50.0, step=0.5, key="fbg_dndc")
            eta_conf = st.slider("Confinement modal dans le cœur η", 0.30, 1.00, step=0.05, key="fbg_eta")
            apodisation: ProfilApodisation = st.selectbox(
                "Profil d'apodisation",
                ["Uniforme", "Gaussienne", "Cosinus surélevé"],
                key="fbg_apod",
            )
            l_fibre_m = st.slider("Longueur totale de fibre de liaison (m)", 0.2, 20.0, step=0.2, key="fbg_lfib")
            d_sep_m = st.number_input("Distance entre FBG de référence T et capteur (m)", 0.01, 10.0, step=0.05, key="opt_dsep")

            modele_pmma: ModeleDispersionPMMA = "Sultanova"
            pe_pmma_isotrope = False
            e_pmma_gpa = 1.0
            dndt_pmma = -130.0
            att_pmma = 0.20
            s_t_override: float | None = None
            if materiau_nom == "PMMA":
                st.markdown("**Propriétés spécifiques PMMA (POF)**")
                modele_pmma = st.selectbox("Modèle de dispersion PMMA", ["Sultanova", "Tsuda"], key="topo_modele_pmma")
                e_pmma_gpa = st.slider("Module d'Young PMMA (GPa)", 1.0, 3.2, step=0.1, key="topo_e_pmma")
                dndt_pmma = st.slider("dn/dT PMMA (10⁻⁶ /K)", -160.0, -100.0, step=5.0, key="topo_dndt_pmma")
                att_pmma = st.slider("Atténuation PMMA à 850 nm (dB/m)", 0.10, 1.00, step=0.05, key="topo_att_pmma")
                pe_pmma_isotrope = st.checkbox("Formule photoélastique isotrope pure (~0,097)", key="topo_pe_iso")
                if st.checkbox("Sensibilité thermique POF recuite (-35 pm/K)", key="topo_st_recuit"):
                    s_t_override = -35.0

        with st.expander("💡 Source lumineuse (SLED)", expanded=False):
            lambda0_sled = st.slider("Longueur d'onde centrale SLED (nm)", 780.0, 880.0, step=1.0, key="sled_lam0")
            fwhm_sled = st.slider("Largeur spectrale FWHM (nm)", 15.0, 80.0, step=1.0, key="sled_fwhm")
            p0_sled = st.slider("Puissance optique émise (mW)", 0.05, 25.0, step=0.25, key="sled_p0")
            derive_p_pct = st.slider(
                "Variation de puissance Avant → Après (%)",
                -20.0,
                20.0,
                step=1.0,
                key="sled_derive",
                help="Simule une dérive d'intensité de la diode entre les deux mesures.",
            )
            ordre_m = st.slider("Ordre super-gaussien m", 1.0, 3.0, step=0.1, key="sled_m")
            ripple_db = st.slider("Ondulation parasite de cavité (dB)", 0.0, 1.0, step=0.05, key="sled_ripple")
            l_puce_mm = st.number_input("Longueur de cavité SLED (mm)", 0.05, 5.0, step=0.05, key="sled_lpuce")
            ng_puce = st.number_input("Indice de groupe puce SLED", 1.5, 5.0, step=0.1, key="sled_ngpuce")
            pertes_inj = st.checkbox("Inclure pertes d'injection (Fresnel + mode)", key="sled_inj")

        with st.expander("🔀 Coupleurs, Circulateur & Connecteurs", expanded=False):
            ratio_pct = st.slider(
                "Part de puissance vers le banc (%)",
                50,
                99,
                step=1,
                key="opt_ratio_pct",
                help="Répartition du coupleur d'entrée (ex. 90 % vers le banc, 10 % vers la voie de référence de puissance).",
            )
            normaliser_voie10 = st.checkbox("Compenser les variations source via la voie de référence", key="topo_norm10")
            el_9010 = st.slider("Perte interne coupleur d'entrée (dB)", 0.0, 2.0, step=0.05, key="topo_el9010")
            n_conn = st.slider("Nombre de connecteurs / épissures", 0, 10, step=1, key="topo_nconn")
            il_conn = st.slider("Perte par connecteur (dB)", 0.0, 2.0, step=0.05, key="topo_ilconn")

            if routage == "Circulateur 3 ports" and mode == "Réflexion":
                il12_db = st.number_input("Perte d'insertion Port 1 → 2 (dB)", 0.5, 2.5, step=0.1, key="opt_il12")
                il23_db = st.number_input("Perte d'insertion Port 2 → 3 (dB)", 0.5, 2.5, step=0.1, key="opt_il23")
                iso13_db = st.number_input("Isolation fuite Port 1 → 3 (dB)", 30.0, 60.0, step=1.0, key="opt_iso13")
                el_5050_db = float(st.session_state["opt_el5050"])
                terminaison: TerminaisonCoupleur = st.session_state["topo_terminaison"]
            elif routage == "Coupleur 50/50" and mode == "Réflexion":
                terminaison = st.selectbox(
                    "Terminaison de la branche inutilisée",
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

        with st.expander("🔧 Géométrie mécanique & Collage", expanded=False):
            collage_pct = st.slider(
                "Efficacité de transfert du collage (%)",
                50,
                100,
                step=2,
                disabled=not contrainte_active,
                key="meca_collage_pct",
            )
            eta_collage = float(collage_pct) / 100.0

            if methode_meca == "Déformation directe":
                st.number_input(
                    "Saisie numérique exacte (µε)",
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
                st.number_input("Longueur pincée L₀ (mm)", 5.0, 1000.0, step=5.0, key="meca_vis_l0")
                st.number_input("Pas de vis (mm/tour)", 0.05, 5.0, step=0.1, key="meca_vis_pas")
            elif methode_meca == "Flexion 4 points / 2 appuis":
                mat_bar_f: MateriauBarreau = st.selectbox(
                    "Matériau du barreau", ["Aluminium", "Acier", "PMMA", "Personnalisé"], key="meca_flex_mat"
                )
                if mat_bar_f == "Personnalisé":
                    st.number_input("Module E barreau (GPa)", 0.5, 400.0, step=1.0, key="meca_flex_e")
                    st.number_input("Poisson ν barreau", 0.10, 0.49, step=0.01, key="meca_flex_nu")
                st.number_input("Largeur b (mm)", 2.0, 200.0, step=1.0, key="meca_flex_b")
                st.number_input("Hauteur h (mm)", 0.5, 50.0, step=0.5, key="meca_flex_h")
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
                st.number_input("Position centre FBG x₀ (mm)", 0.0, 900.0, step=5.0, key="meca_cant_x0")

        with st.expander("📷 Spectromètre CCD & Incertitudes GUM", expanded=False):
            modele_spec: ModeleSpectrometre = st.selectbox(
                "Modèle de spectromètre CCD silicium",
                [
                    "JINSP SR75C-G08",
                    "HR compact 750–900 nm (2048 px)",
                    "Haute résolution 800–880 nm (4096 px)",
                ],
                key="spec_modele",
            )
            fwhm_inst = st.slider("Limite de résolution optique FWHM_inst (nm)", 0.05, 1.00, step=0.01, key="spec_fwhm")
            lambda_centre = st.slider("Centre de la fenêtre affichée (nm)", 750.0, 900.0, step=1.0, key="spec_centre")
            span_nm = st.slider("Largeur de la fenêtre affichée (nm)", 2.0, 154.0, step=1.0, key="spec_span")
            bruit_actif = st.checkbox("Simuler le bruit réaliste du détecteur", key="spec_bruit")
            seed = int(st.number_input("Graine aléatoire (seed)", 0, 99999, step=1, key="spec_seed"))
            bruit_rep = st.checkbox("Défaut de répétabilité connecteur", key="spec_rep")
            sigma_rep = st.slider("Dispersion répétabilité σ_rep (nm)", 0.0, 0.03, step=0.002, key="spec_sigrep") if bruit_rep else 0.0
            u_keps_pct = st.slider("Incertitude sur la sensibilité S_ε (%)", 0.0, 10.0, step=0.5, key="demod_u_keps")
            u_kt_pct = st.slider("Incertitude sur la sensibilité S_T (%)", 0.0, 10.0, step=0.5, key="demod_u_kt")

    # Résolution des grandeurs mécaniques depuis session_state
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

    return ConfigBanc(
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
            masse_kg=float(st.session_state["meca_flex_m"]),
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


def _afficher_alertes(resultat: ResultatBanc) -> None:
    """Affiche le bandeau d'alertes physiques avec sévérité adaptée."""
    for alerte in resultat.alertes:
        if "RUPTURE" in alerte or "Saturation CCD" in alerte or "Échec" in alerte:
            st.error(alerte, icon="🚨")
        else:
            st.warning(alerte, icon="⚠️")


def _filtrer_tableau_unifie(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Ajoute un filtre ergonomique par catégorie sur le tableau de 35 paramètres."""
    categories = ["Toutes les catégories"] + list(dict.fromkeys(df["Catégorie"].tolist()))
    choix = st.selectbox("Filtrer par famille de grandeurs", categories, key=key)
    if choix == "Toutes les catégories":
        return df
    return df[df["Catégorie"] == choix].reset_index(drop=True)


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    _init_session_state()

    st.title("Simulateur de Banc Optique à Capteurs FBG (750–900 nm)")
    st.caption(
        "Jumeau numérique paramétrable et outil de dépouillement métrologique (TMM, spectrométrie CCD silicium, incertitudes GUM)"
    )

    with st.expander("🧭 Prise en main rapide (3 étapes)", expanded=False):
        st.markdown(
            "1. **Configurez votre montage à gauche** : choisissez un scénario rapide ou réglez librement fibre, source, coupleurs, mécanique et spectromètre dans *Réglages essentiels* puis *Paramètres détaillés*.\n"
            "2. **Inspectez les spectres et les 35 paramètres unifiés** dans l'onglet **1. Banc & Résultats** (chaque grandeur occupe sa propre ligne avec symbole, valeur, incertitude GUM et unité).\n"
            "3. **Épinglez plusieurs configurations (ou une mesure CSV réelle de l'onglet 5)** puis comparez-les côte à côte sur les mêmes 35 grandeurs dans **2. Comparateur Universel**."
        )

    cfg = _construire_config_depuis_sidebar()
    resultat = _executer_banc_cache(cfg.vers_dict())
    df_unifie_courant = extraire_parametres_unifies(resultat)

    # Boîte d'épinglage dans la barre latérale (hors des widgets de configuration)
    with st.sidebar:
        st.divider()
        st.subheader("📌 Comparateur multi-configurations")
        nom_epingle = st.text_input(
            "Nom de l'instantané",
            value=f"{cfg.materiau.nom} | {cfg.optique.mode[:4]} | {resultat.eps_vraie_ue:.0f} µε",
            key="sidebar_nom_epingle",
        )
        c_ep1, c_ep2 = st.columns([2, 1])
        with c_ep1:
            if st.button("📌 Épingler", width="stretch", key="btn_epingler_cfg"):
                echelle_ep: EchelleSpectre = (
                    "Puissance normalisée" if cfg.optique.mode == "Transmission" else "Puissance optique (mW)"
                )
                x_ep, y_ep, ylab_ep = _extraire_ordonnees(resultat.apres, echelle_ep, cfg.optique.mode)
                nom_effectif = nom_epingle.strip() or f"Config #{len(st.session_state['configs_epinglees']) + 1}"
                st.session_state["configs_epinglees"][nom_effectif] = {
                    "df": df_unifie_courant,
                    "x": x_ep,
                    "y": y_ep,
                    "ylab": ylab_ep,
                }
        with c_ep2:
            if st.button("Vider", width="stretch", key="btn_vider_epingles"):
                st.session_state["configs_epinglees"] = {}
        nb_ep = len(st.session_state["configs_epinglees"])
        if nb_ep > 0:
            st.caption(f"{nb_ep} configuration(s) épinglée(s) dans l'onglet **2. Comparateur Universel**.")

    onglet1, onglet2, onglet3, onglet4, onglet5 = st.tabs(
        [
            "1. Banc & Résultats",
            "2. Comparateur Universel",
            "3. Courbe d'Étalonnage",
            "4. Bilan de Puissance & Exports",
            "5. Mesures Réelles (CSV / TXT)",
        ]
    )

    # ── Onglet 1 : Banc & Résultats ──────────────────────────────────────────
    with onglet1:
        _afficher_alertes(resultat)

        m = resultat.mesures
        eps_aff = m.epsilon_comp if m.epsilon_comp is not None else m.epsilon_brute
        fen_ap = resultat.apres.mesure.masque_fenetre
        i_max_adu = float(resultat.apres.mesure.adu[fen_ap].max())
        p_spec_mw, _ = _puissance_etape_valeurs(resultat.bilan_puissance, "Entrée spectromètre")

        # 2 rangées de 3 cartes KPI bordées et aérées (zéro entassement)
        r1 = st.columns(3)
        with r1[0]:
            with st.container(border=True):
                st.metric(
                    "Déformation mesurée (retenue)",
                    f"{formater_ufloat_texte(eps_aff, 1)} µε",
                    delta=f"Écart {m.erreur_abs_ue:+.1f} µε vs {resultat.eps_vraie_ue:.0f} µε"
                    if m.erreur_abs_ue == m.erreur_abs_ue
                    else "Non mesurable",
                    delta_color="off",
                )
        with r1[1]:
            with st.container(border=True):
                dt_txt = (
                    f"{formater_ufloat_texte(m.delta_T_mes, 2)} °C"
                    if m.delta_T_mes is not None
                    else "Référence T désactivée"
                )
                st.metric(
                    "Température mesurée (ΔT)",
                    dt_txt,
                    delta=f"Réelle : {resultat.delta_T_vrai_c:+.1f} °C ({cfg.thermique.t0_c:.0f}→{cfg.thermique.t_c:.0f} °C)",
                    delta_color="off",
                )
        with r1[2]:
            with st.container(border=True):
                st.metric(
                    "État mécanique de la fibre",
                    resultat.etat_mecanique.statut,
                    delta=f"σ_f = {resultat.etat_mecanique.sigma_f_mpa:.1f} MPa • Marge {resultat.etat_mecanique.marge_rupture_pct:.1f} %",
                    delta_color="off",
                )

        r2 = st.columns(3)
        with r2[0]:
            with st.container(border=True):
                st.metric(
                    "Glissement de Bragg (Δλ_B)",
                    f"{m.delta_lambda_pm:+.1f} pm" if m.delta_lambda_pm == m.delta_lambda_pm else "NaN",
                    delta=f"λ_B = {formater_ufloat_texte(m.lambda_capteur_nm, 3)} nm",
                    delta_color="off",
                )
        with r2[1]:
            with st.container(border=True):
                p_txt = f"{p_spec_mw:.4g} mW" if p_spec_mw == p_spec_mw else f"{i_max_adu:.0f} ADU"
                rsb_txt = f"RSB = {m.snr_db:.1f} dB" if m.snr_db == m.snr_db else "RSB indisponible"
                st.metric(
                    "Puissance & niveau détecteur",
                    p_txt,
                    delta=f"{i_max_adu:.0f} ADU • {rsb_txt} ({cfg.spectrometre.t_int_ms:.1f} ms)",
                    delta_color="off",
                )
        with r2[2]:
            with st.container(border=True):
                st.metric(
                    "Largeur optique / CCD",
                    f"{m.fwhm_nm:.3f} nm (CCD)" if m.fwhm_nm == m.fwhm_nm else "NaN",
                    delta=f"Optique TMM = {resultat.fwhm_opt_nm:.4f} nm • R²={m.r2:.4f}",
                    delta_color="off",
                )

        st.subheader("Spectres Avant vs Après sollicitation")
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 2, 2])
        with c_ctrl1:
            echelle: EchelleSpectre = st.radio(
                "Grandeur affichée en ordonnée",
                ["Puissance optique (mW)", "Coups CCD (ADU)", "Puissance normalisée", "DSP (dBm/nm)"],
                horizontal=True,
                key="ong1_echelle",
            )
        with c_ctrl2:
            superposer_ideal = st.checkbox(
                "Superposer la réponse optique pure (avant spectromètre)",
                value=False,
                key="ong1_ideal",
            )
        with c_ctrl3:
            afficher_diff = st.checkbox(
                "Afficher la courbe différence (Après − Avant)",
                value=False,
                key="ong1_diff",
            )

        fig_p = figure_spectres_plotly(
            resultat,
            echelle=echelle,
            superposer_ideal=superposer_ideal,
            afficher_difference=afficher_diff,
        )
        if fig_p is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_p, width="stretch")
        else:
            st.pyplot(figure_spectres_mpl(resultat, echelle=echelle, superposer_ideal=superposer_ideal))

        with st.expander("🗺️ Schéma synoptique du montage actuellement paramétré", expanded=True):
            st.graphviz_chart(construire_schema_dot(resultat), width="stretch")

        st.subheader("Paramètres de résultats unifiés (35 grandeurs atomiques)")
        df_filtre_t1 = _filtrer_tableau_unifie(df_unifie_courant, key="ong1_filtre_cat")
        st.dataframe(df_filtre_t1, width="stretch", hide_index=True)

    # ── Onglet 2 : Comparateur Universel ─────────────────────────────────────
    with onglet2:
        st.subheader("Comparateur multi-configurations sur le référentiel unifié (35 grandeurs)")
        mode_cmp = st.radio(
            "Jeu de configurations à comparer",
            [
                "Silice (SiO₂) vs Polymère (PMMA) — avec et sans référence T",
                "Configurations & mesures épinglées (+ configuration actuelle)",
                "Circulateur 3 ports vs Coupleur 50/50 vs Transmission directe",
                "Comparaison des 4 algorithmes de lecture sur le banc actuel",
            ],
            horizontal=True,
            key="ong2_mode_cmp",
        )

        if mode_cmp.startswith("Silice"):
            st.warning(
                "Modèle monomode appliqué à une fibre polymère potentiellement multimode (ON ≈ 0,434) : résultats PMMA indicatifs.",
                icon="⚠️",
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

            df_cmp = tableau_comparaison_materiaux(res_s, res_p, res_s_off, res_p_off)

        elif mode_cmp.startswith("Configurations"):
            epingles: dict[str, dict[str, Any]] = dict(st.session_state["configs_epinglees"])
            tableaux_cmp: dict[str, pd.DataFrame] = {"Configuration actuelle": df_unifie_courant}
            echelle_act: EchelleSpectre = (
                "Puissance normalisée" if cfg.optique.mode == "Transmission" else "Puissance optique (mW)"
            )
            x_act, y_act, ylab_act = _extraire_ordonnees(resultat.apres, echelle_act, cfg.optique.mode)
            courbes: list[tuple[str, Any, Any]] = [("Configuration actuelle", x_act, y_act)]

            for nom_ep, bloc in epingles.items():
                if nom_ep not in tableaux_cmp:
                    tableaux_cmp[nom_ep] = bloc["df"]
                    courbes.append((nom_ep, bloc["x"], bloc["y"]))

            if len(tableaux_cmp) == 1:
                st.info(
                    "Aucune configuration épinglée pour l'instant : cliquez sur **📌 Épingler** dans la barre latérale "
                    "(ou dans l'onglet 5 pour une mesure réelle) afin de comparer plusieurs montages côte à côte."
                )

            fig_ep = figure_comparaison_spectres_multiples_plotly(
                courbes,
                titre="Superposition spectrale des configurations comparées",
                ylab=ylab_act,
            )
            if fig_ep is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_ep, width="stretch")

            df_cmp = construire_tableau_comparatif_unifie(tableaux_cmp)

        elif mode_cmp.startswith("Circulateur"):
            cfg_circ = replace(cfg, optique=replace(cfg.optique, mode="Réflexion", routage="Circulateur 3 ports"))
            cfg_c50 = replace(cfg, optique=replace(cfg.optique, mode="Réflexion", routage="Coupleur 50/50"))
            cfg_tr = replace(cfg, optique=replace(cfg.optique, mode="Transmission"))

            res_circ = _executer_banc_cache(cfg_circ.vers_dict())
            res_c50 = _executer_banc_cache(cfg_c50.vers_dict())
            res_tr = _executer_banc_cache(cfg_tr.vers_dict())

            x_c, y_c, ylab_r = _extraire_ordonnees(res_circ.apres, "Puissance optique (mW)", "Réflexion")
            x_5, y_5, _ = _extraire_ordonnees(res_c50.apres, "Puissance optique (mW)", "Réflexion")
            fig_r = figure_comparaison_spectres_multiples_plotly(
                [("Circulateur 3 ports", x_c, y_c), ("Coupleur 50/50", x_5, y_5)],
                titre="Comparaison spectrale en réflexion : Circulateur vs Coupleur 50/50",
                ylab=ylab_r,
            )
            if fig_r is not None and PLOTLY_DISPONIBLE:
                st.plotly_chart(fig_r, width="stretch")

            df_cmp = construire_tableau_comparatif_unifie(
                {
                    "Circulateur 3 ports": extraire_parametres_unifies(res_circ),
                    "Coupleur 50/50": extraire_parametres_unifies(res_c50),
                    "Transmission directe": extraire_parametres_unifies(res_tr),
                }
            )

        else:
            tableaux_algos: dict[str, pd.DataFrame] = {}
            for meth_a, mes_a in resultat.mesures_par_methode.items():
                res_a = replace(resultat, mesures=mes_a)
                tableaux_algos[meth_a] = extraire_parametres_unifies(res_a)
            df_cmp = construire_tableau_comparatif_unifie(tableaux_algos)

        df_cmp_filtre = _filtrer_tableau_unifie(df_cmp, key="ong2_filtre_cat")
        st.dataframe(df_cmp_filtre, width="stretch", hide_index=True)

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            st.download_button(
                "Exporter la comparaison (CSV)",
                data=df_cmp.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name="comparaison_unifiee.csv",
                mime="text/csv",
                width="stretch",
                key="ong2_dl_csv",
            )
        with cc2:
            st.download_button(
                "Exporter la comparaison (Markdown)",
                data=df_vers_markdown(df_cmp).encode("utf-8"),
                file_name="comparaison_unifiee.md",
                mime="text/markdown",
                width="stretch",
                key="ong2_dl_md",
            )
        with cc3:
            st.download_button(
                "Exporter la comparaison (LaTeX)",
                data=df_vers_latex(df_cmp, legende="Comparaison unifiée des configurations FBG").encode("utf-8"),
                file_name="comparaison_unifiee.tex",
                mime="application/x-tex",
                width="stretch",
                key="ong2_dl_tex",
            )

    # ── Onglet 3 : Courbe d'Étalonnage ───────────────────────────────────────
    with onglet3:
        meth_m = cfg.mecanique.methode
        st.subheader(f"Balayage paramétrique continu — {meth_m}")
        c_b1, c_b2, c_b3, c_b4 = st.columns([1, 1, 1, 1])
        with c_b1:
            nb_pts = st.slider("Nombre de points du balayage", 5, 30, 12, 1, key="ong3_n")

        if meth_m == "Déformation directe":
            val_min_def, val_max_def = 0.0, 4000.0
            lbl_min, lbl_max = "Déformation min (µε)", "Déformation max (µε)"
            borne_inf, borne_sup = -25000.0, 25000.0
        elif meth_m == "Vis micrométrique":
            val_min_def, val_max_def = 0.0, 1.0
            lbl_min, lbl_max = "Déplacement min ΔL (mm)", "Déplacement max ΔL (mm)"
            borne_inf, borne_sup = -2.0, 2.0
        elif meth_m == "Flexion 4 points / 2 appuis":
            val_min_def, val_max_def = 0.0, 5.0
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
            st.write("")
            if st.button("Lancer le balayage", type="primary", width="stretch", key="ong3_run"):
                with st.spinner("Exécution du balayage Silice & PMMA sur les 4 algorithmes..."):
                    df_bal = balayage_etalonnage(
                        cfg, nb_points=nb_pts, val_min=float(val_min), val_max=float(val_max)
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
                    st.plotly_chart(fig_lin, width="stretch")
                st.plotly_chart(fig_err, width="stretch")
            st.dataframe(df_bal, width="stretch", hide_index=True)
        else:
            st.info("Cliquez sur **Lancer le balayage** pour générer les courbes d'étalonnage, de linéarité (± u_GUM) et l'erreur des 4 algorithmes.")

    # ── Onglet 4 : Bilan de Puissance & Exports ──────────────────────────────
    with onglet4:
        st.subheader("Bilan de puissance optique & comparaison Circulateur vs Coupleur 50/50")
        bilan_circ, bilan_c5050 = _comparer_routages_cache(cfg.vers_dict())

        fig_bil = figure_bilan_plotly(bilan_circ, bilan_c5050)
        if fig_bil is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_bil, width="stretch")
        else:
            st.pyplot(figure_bilan_mpl(bilan_circ, bilan_c5050))

        st.markdown("#### Bilan détaillé de la configuration active")
        st.dataframe(tableau_bilan_puissance(resultat.bilan_puissance), width="stretch", hide_index=True)

        st.subheader("Téléchargements directs pour rapport d'ingénierie")
        exports_tab = construire_exports_tabulaires(resultat)
        generer_hd = st.toggle(
            "Générer les figures haute résolution (PNG 300 DPI & SVG)",
            value=False,
            help="Active le rendu Matplotlib haute résolution à la demande sans ralentir les interactions courantes.",
            key="ong4_gen_hd",
        )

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
            st.download_button(
                "35 paramètres unifiés (CSV)",
                data=exports_tab["valeurs_importantes.csv"],
                file_name="valeurs_importantes.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                "35 paramètres unifiés (Markdown)",
                data=exports_tab["valeurs_importantes.md"],
                file_name="valeurs_importantes.md",
                mime="text/markdown",
                width="stretch",
            )
            st.download_button(
                "35 paramètres unifiés (LaTeX)",
                data=exports_tab["valeurs_importantes.tex"],
                file_name="valeurs_importantes.tex",
                mime="application/x-tex",
                width="stretch",
            )
        with col_d3:
            if generer_hd:
                exports_hd = _generer_exports_hd_cache(cfg.vers_dict())
                st.download_button(
                    "Figure Spectres (PNG 300 DPI)",
                    data=exports_hd["figure_spectres.png"],
                    file_name="figure_spectres.png",
                    mime="image/png",
                    width="stretch",
                )
                st.download_button(
                    "Figure Spectres (SVG vectoriel)",
                    data=exports_hd["figure_spectres.svg"],
                    file_name="figure_spectres.svg",
                    mime="image/svg+xml",
                    width="stretch",
                )
                st.download_button(
                    "Figure Bilan Puissance (PNG 300 DPI)",
                    data=exports_hd["figure_bilan.png"],
                    file_name="figure_bilan.png",
                    mime="image/png",
                    width="stretch",
                )
                st.download_button(
                    "Figure Bilan Puissance (SVG)",
                    data=exports_hd["figure_bilan.svg"],
                    file_name="figure_bilan.svg",
                    mime="image/svg+xml",
                    width="stretch",
                )
            else:
                st.info("Activez le bouton ci-dessus pour générer les figures PNG (300 DPI) et SVG.")

    # ── Onglet 5 : Mesures Réelles (CSV / TXT) ───────────────────────────────
    with onglet5:
        st.subheader("Dépouillement de spectres expérimentaux sur le référentiel unifié")
        st.caption(
            "Importez vos mesures réelles (.csv, .txt, .tsv — séparateurs ';', ',', tabulation ou espace). "
            "Les résultats utilisent les mêmes 35 paramètres unifiés que la simulation pour être comparés directement."
        )

        col_up1, col_up2 = st.columns(2)
        with col_up1:
            fich_ap = st.file_uploader(
                "Spectre Après sollicitation (obligatoire)",
                type=["csv", "txt", "tsv"],
                key="ong5_up_ap",
            )
        with col_up2:
            fich_av = st.file_uploader(
                "Spectre Avant sollicitation (optionnel — sinon référence théorique ε=0)",
                type=["csv", "txt", "tsv"],
                key="ong5_up_av",
            )

        c_ref1, c_ref2 = st.columns(2)
        with c_ref1:
            utiliser_ref_exp = st.checkbox(
                "Renseigner une déformation / température de référence connue",
                value=False,
                key="ong5_use_ref",
            )
        with c_ref2:
            nom_ep_exp = st.text_input(
                "Nom de la mesure (pour l'épingler dans le Comparateur)",
                value="Mesure réelle importée",
                key="ong5_nom_ep",
            )
        eps_ref_exp: float | None = None
        dt_ref_exp: float | None = None
        if utiliser_ref_exp:
            cr_a, cr_b = st.columns(2)
            with cr_a:
                eps_ref_exp = st.number_input("Déformation de référence connue (µε)", -70000.0, 70000.0, 1000.0, 25.0, key="ong5_eps_ref")
            with cr_b:
                dt_ref_exp = st.number_input("Écart de température connu ΔT (°C)", -50.0, 100.0, 0.0, 0.5, key="ong5_dt_ref")

        ex_av_bytes, ex_ap_bytes = generer_csv_exemple_experimental(cfg)
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        with col_ex1:
            if st.button("Charger l'exemple de mesure courant", type="secondary", width="stretch", key="ong5_btn_ex"):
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
                    st.warning(al, icon="⚠️")

                df_exp_unifie = extraire_parametres_unifies_experimental(
                    spec_ap_exp,
                    res_act,
                    cfg,
                    spec_avant=spec_av_exp,
                    eps_ref_ue=eps_ref_exp,
                    delta_t_ref_c=dt_ref_exp,
                )

                if st.button("📌 Épingler cette mesure réelle dans le Comparateur Universel", key="ong5_btn_ep"):
                    m_fen = spec_ap_exp.masque_fenetre
                    st.session_state["configs_epinglees"][nom_ep_exp.strip() or "Mesure réelle"] = {
                        "df": df_exp_unifie,
                        "x": spec_ap_exp.lambda_pixels_nm[m_fen],
                        "y": spec_ap_exp.adu[m_fen],
                        "ylab": "Signal mesuré (ADU ou u.a.)",
                    }
                    st.success("Mesure épinglée dans l'onglet **2. Comparateur Universel**.")

                fig_exp = figure_spectre_experimental_plotly(spec_ap_exp, res_act, spec_avant=spec_av_exp)
                if fig_exp is not None and PLOTLY_DISPONIBLE:
                    st.plotly_chart(fig_exp, width="stretch")

                st.markdown("#### Paramètres de résultats unifiés (mesure réelle)")
                st.dataframe(_filtrer_tableau_unifie(df_exp_unifie, key="ong5_filtre_cat"), width="stretch", hide_index=True)

                st.markdown("#### Synthèse comparative des 4 algorithmes sur la mesure importée")
                lignes_algos = []
                for algo, d in res_exp.items():
                    lignes_algos.append(
                        {
                            "Algorithme": algo,
                            "λ_B capteur (nm)": formater_ufloat_texte(d.lambda_capteur_nm, 4),
                            "Δλ_B (pm)": f"{d.delta_lambda_pm:+.2f}" if d.delta_lambda_pm == d.delta_lambda_pm else "NaN",
                            "ε_brute (µε)": formater_ufloat_texte(d.epsilon_brute, 2),
                            "ε_comp (µε)": formater_ufloat_texte(d.epsilon_comp, 2) if d.epsilon_comp is not None else "N/A",
                            "ΔT_mes (°C)": formater_ufloat_texte(d.delta_T_mes, 2) if d.delta_T_mes is not None else "N/A",
                            "FWHM (nm)": f"{d.fwhm_nm:.4f}" if d.fwhm_nm == d.fwhm_nm else "NaN",
                            "R²": f"{d.r2:.4f}",
                            "Statut": d.statut_ajustement,
                        }
                    )
                df_algos = pd.DataFrame(lignes_algos)
                st.dataframe(df_algos, width="stretch", hide_index=True)

                ce1, ce2, ce3 = st.columns(3)
                with ce1:
                    st.download_button(
                        "35 paramètres mesure réelle (CSV)",
                        data=df_exp_unifie.to_csv(index=False, sep=";").encode("utf-8-sig"),
                        file_name="mesure_reelle_unifiee.csv",
                        mime="text/csv",
                        width="stretch",
                        key="ong5_dl_csv",
                    )
                with ce2:
                    st.download_button(
                        "35 paramètres mesure réelle (Markdown)",
                        data=df_vers_markdown(df_exp_unifie).encode("utf-8"),
                        file_name="mesure_reelle_unifiee.md",
                        mime="text/markdown",
                        width="stretch",
                        key="ong5_dl_md",
                    )
                with ce3:
                    st.download_button(
                        "35 paramètres mesure réelle (LaTeX)",
                        data=df_vers_latex(df_exp_unifie, legende="Résultats unifiés de la mesure réelle").encode("utf-8"),
                        file_name="mesure_reelle_unifiee.tex",
                        mime="application/x-tex",
                        width="stretch",
                        key="ong5_dl_tex",
                    )
            except ValueError as err:
                st.error(f"Erreur de lecture du spectre expérimental : {err}")
        else:
            st.info(
                "Déposez un fichier CSV/TXT ci-dessus ou cliquez sur **Charger l'exemple de mesure courant** "
                "pour tester la démodulation sur données réelles."
            )


if __name__ == "__main__":
    main()
