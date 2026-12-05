"""Application interactive Streamlit du banc optique à capteurs FBG (750–900 nm).

Interface 100 % en français structurée en 4 onglets principaux :
1. Banc Optique & Spectres (Avant / Après) avec schéma Graphviz dynamique.
2. Comparaison Silice (SiO₂) vs Polymère (PMMA).
3. Étude Paramétrique & Courbe d'Étalonnage (continuum et 4 algorithmes).
4. Bilan de Puissance & Exports Rapport (CSV, Markdown, LaTeX, PNG 300 DPI, SVG).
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
from pipeline.demodulation import formater_ufloat_texte
from reporting.exports import (
    PLOTLY_DISPONIBLE,
    construire_exports,
    construire_schema_dot,
    figure_bilan_mpl,
    figure_bilan_plotly,
    figure_comparaison_materiaux_plotly,
    figure_spectres_mpl,
    figure_spectres_plotly,
    figures_etalonnage_plotly,
    tableau_bilan_puissance,
    tableau_comparaison_materiaux,
    tableau_valeurs_importantes,
)


def _init_session_state() -> None:
    """Initialise de manière idempotente l'état de session Streamlit."""
    defauts: dict[str, Any] = {
        "balayage_df": None,
        "balayage_methode": "Ajustement Gaussien (lmfit)",
        "meca_eps_direct_val": 1000.0,
        "meca_eps_slider": 1000.0,
        "meca_eps_fine": 1000.0,
    }
    for cle, val in defauts.items():
        if cle not in st.session_state:
            st.session_state[cle] = val


def _sync_depuis_slider() -> None:
    """Synchronise la saisie fine avec la valeur du curseur de déformation."""
    val = float(st.session_state["meca_eps_slider"])
    st.session_state["meca_eps_fine"] = val
    st.session_state["meca_eps_direct_val"] = val


def _sync_depuis_fine() -> None:
    """Synchronise le curseur avec la saisie numérique fine."""
    val = float(st.session_state["meca_eps_fine"])
    st.session_state["meca_eps_direct_val"] = val
    st.session_state["meca_eps_slider"] = min(val, 25000.0)


@st.cache_data(show_spinner=False)
def _executer_banc_cache(cfg_dict: dict[str, Any]) -> ResultatBanc:
    """Exécute la simulation physique mise en cache sur dictionnaire sérialisable."""
    return executer_banc(ConfigBanc.depuis_dict(cfg_dict))


@st.cache_data(show_spinner=False)
def _comparer_routages_cache(cfg_dict: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """Compare en cache Circulateur 3 ports vs Coupleur 50/50."""
    return comparer_routages_bilan(ConfigBanc.depuis_dict(cfg_dict))


def _construire_config_depuis_sidebar() -> ConfigBanc:
    """Construit la configuration immuable à partir des 6 blocs de barre latérale."""
    with st.sidebar:
        st.title("Banc Optique FBG")
        st.caption("Domaine spectral 750–900 nm • Spectromètre SR75C-G08")

        # 1. Topologie du banc
        with st.expander("1. Topologie du banc", expanded=True):
            lib_mat = st.selectbox(
                "Type de fibre",
                ["Silice (SiO2)", "Polymère (PMMA)"],
                index=0,
                key="topo_fibre",
            )
            materiau_nom: Materiau = "Silice" if lib_mat.startswith("Silice") else "PMMA"

            modele_pmma: ModeleDispersionPMMA = "Sultanova"
            pe_pmma_isotrope = False
            e_pmma_gpa = 1.0
            dndt_pmma = -130.0
            att_pmma = 0.20
            s_t_override: float | None = None

            if materiau_nom == "PMMA":
                modele_pmma = st.selectbox(
                    "Modèle de dispersion PMMA",
                    ["Sultanova", "Tsuda"],
                    index=0,
                    key="topo_modele_pmma",
                )
                e_pmma_gpa = st.slider(
                    "Module d'Young PMMA (GPa)",
                    1.0,
                    3.2,
                    1.0,
                    0.1,
                    key="topo_e_pmma",
                )
                dndt_pmma = st.slider(
                    "dn/dT PMMA (10⁻⁶ /K)",
                    -160.0,
                    -100.0,
                    -130.0,
                    5.0,
                    key="topo_dndt_pmma",
                )
                att_pmma = st.slider(
                    "Atténuation PMMA à 850 nm (dB/m)",
                    0.10,
                    1.00,
                    0.20,
                    0.05,
                    help="À confirmer par fiche fournisseur selon la qualité POF.",
                    key="topo_att_pmma",
                )
                pe_pmma_isotrope = st.checkbox(
                    "Calculer p_e PMMA par formule isotrope pure (~0,097)",
                    value=False,
                    key="topo_pe_iso",
                )
                utiliser_st_recuit = st.checkbox(
                    "Override sensibilité thermique POF recuite (-35 pm/K)",
                    value=False,
                    key="topo_st_recuit",
                )
                if utiliser_st_recuit:
                    s_t_override = -35.0

            mode: ModeInterrogation = st.radio(
                "Mode d'interrogation",
                ["Réflexion", "Transmission"],
                index=0,
                horizontal=True,
                key="topo_mode",
            )
            routage: RoutageOptique = "Circulateur 3 ports"
            terminaison: TerminaisonCoupleur = "Adaptée (-60 dB)"
            if mode == "Réflexion":
                routage = st.selectbox(
                    "Composant de routage",
                    ["Circulateur 3 ports", "Coupleur 50/50"],
                    index=0,
                    key="topo_routage",
                )
                if routage == "Coupleur 50/50":
                    terminaison = st.selectbox(
                        "Terminaison branche libre",
                        ["Adaptée (-60 dB)", "Clivée air (-14.3 dB)"],
                        index=0,
                        key="topo_terminaison",
                    )

            el_9010 = st.slider(
                "Perte d'excès coupleur 90/10 (dB)",
                0.0,
                1.5,
                0.20,
                0.05,
                key="topo_el9010",
            )
            normaliser_voie10 = st.checkbox(
                "Normaliser par la voie 10 %",
                value=True,
                key="topo_norm10",
            )
            n_conn = st.slider("Nombre de connecteurs/épissures", 0, 8, 2, 1, key="topo_nconn")
            il_conn = st.slider("Perte unitaire connecteur (dB)", 0.0, 1.5, 0.30, 0.05, key="topo_ilconn")

        # 2. Source SLED fibrée
        with st.expander("2. Source SLED fibrée", expanded=False):
            lambda0_sled = st.slider("λ₀ centrale SLED (nm)", 780.0, 880.0, 850.0, 1.0, key="sled_lam0")
            fwhm_sled = st.slider("Largeur spectrale FWHM (nm)", 15.0, 80.0, 40.0, 1.0, key="sled_fwhm")
            p0_sled = st.slider("Puissance nominale P₀ (mW)", 0.05, 25.0, 10.0, 0.25, key="sled_p0")
            ordre_m = st.slider("Ordre super-gaussien m", 1.0, 3.0, 1.0, 0.1, key="sled_m")
            ripple_db = st.slider("Ondulation Fabry-Pérot (dB)", 0.0, 1.0, 0.15, 0.05, key="sled_ripple")
            derive_p_pct = st.slider(
                "Dérive de puissance source δ_P (%)",
                -20.0,
                20.0,
                0.0,
                1.0,
                help="Appliquée à l'état Après contrainte pour illustrer la normalisation 90/10.",
                key="sled_derive",
            )
            pertes_inj = st.checkbox(
                "Inclure pertes d'injection (Fresnel + recouvrement modal)",
                value=False,
                key="sled_inj",
            )

        # 3. Réseau(x) de Bragg (FBG)
        with st.expander("3. Réseau(x) de Bragg (FBG)", expanded=False):
            lambda_b0 = st.slider("λ_B0 FBG capteur (nm)", 760.0, 890.0, 850.0, 0.5, key="fbg_lb0")
            longueur_mm = st.slider("Longueur du réseau L_g (mm)", 2.0, 30.0, 10.0, 1.0, key="fbg_lg")
            dn_ac_e5 = st.slider(
                "Modulation d'indice δn_ac (×10⁻⁵)",
                1.0,
                50.0,
                6.5,
                0.5,
                key="fbg_dnac",
            )
            eta_conf = st.slider("Confinement modal η", 0.30, 1.00, 0.80, 0.05, key="fbg_eta")
            apodisation: ProfilApodisation = st.selectbox(
                "Profil d'apodisation",
                ["Uniforme", "Gaussienne", "Cosinus surélevé"],
                index=0,
                key="fbg_apod",
            )
            l_fibre_m = st.slider("Longueur fibre de liaison (m)", 0.2, 20.0, 2.0, 0.2, key="fbg_lfib")

        # 4. Référence Température & Environnement
        with st.expander("4. Référence Température & Environnement", expanded=True):
            ref_temp_active = st.toggle(
                "Référence de température (FBG série)",
                value=True,
                key="therm_ref_on",
            )
            lambda_b_ref = st.slider(
                "λ_B0 FBG référence (nm)",
                760.0,
                890.0,
                840.0,
                0.5,
                disabled=not ref_temp_active,
                key="therm_lb_ref",
            )
            t_c = st.slider(
                "Température ambiante T (°C)",
                0.0,
                70.0,
                20.0,
                0.5,
                key="therm_tc",
            )
            st.caption("Température de référence initiale fixée à T₀ = 20,0 °C.")

        # 5. Système de Contrainte Mécanique
        with st.expander("5. Système de Contrainte Mécanique", expanded=True):
            contrainte_active = st.toggle(
                "Contrainte mécanique d'élongation",
                value=True,
                key="meca_active",
            )
            methode_meca: MethodeMecanique = st.selectbox(
                "Méthode mécanique",
                [
                    "Déformation directe",
                    "Vis micrométrique",
                    "Flexion 4 points / 2 appuis",
                    "Poutre encastrée-libre (Cantilever)",
                ],
                index=0,
                disabled=not contrainte_active,
                key="meca_methode",
            )
            eta_collage = st.slider(
                "Efficacité de collage / transfert η_collage",
                0.50,
                1.00,
                1.00,
                0.02,
                disabled=not contrainte_active,
                key="meca_collage",
            )

            eps_direct = float(st.session_state["meca_eps_direct_val"])
            l0_mm, pas_vis_mm, delta_l_mm = 100.0, 0.5, 0.1
            mat_bar: MateriauBarreau = "Aluminium"
            e_bar_gpa, nu_bar = 69.0, 0.33
            b_mm, h_mm, a_mm, masse_kg = 30.0, 4.0, 100.0, 1.0
            l_cant_mm, h_cant_mm, x0_mm, fleche_mm = 300.0, 2.0, 50.0, 5.0

            if methode_meca == "Déformation directe":
                max_slider = 6000.0 if materiau_nom == "Silice" else 25000.0
                if float(st.session_state["meca_eps_slider"]) > max_slider:
                    ancien_s = float(st.session_state["meca_eps_slider"])
                    st.session_state["meca_eps_slider"] = max_slider
                    if abs(float(st.session_state["meca_eps_fine"]) - ancien_s) < 1e-6:
                        st.session_state["meca_eps_fine"] = max_slider
                        st.session_state["meca_eps_direct_val"] = max_slider
                st.slider(
                    "Déformation directe (µε)",
                    0.0,
                    max_slider,
                    step=50.0,
                    disabled=not contrainte_active,
                    key="meca_eps_slider",
                    on_change=_sync_depuis_slider,
                )
                st.number_input(
                    "Saisie numérique fine (µε)",
                    min_value=0.0,
                    max_value=70000.0,
                    step=25.0,
                    disabled=not contrainte_active,
                    key="meca_eps_fine",
                    on_change=_sync_depuis_fine,
                )
                eps_direct = float(st.session_state["meca_eps_fine"])
                st.session_state["meca_eps_direct_val"] = eps_direct
            elif methode_meca == "Vis micrométrique":
                l0_mm = st.number_input("Longueur pincée L₀ (mm)", 10.0, 500.0, 100.0, 5.0, key="meca_vis_l0")
                pas_vis_mm = st.number_input("Pas de vis (mm/tour)", 0.1, 2.0, 0.5, 0.1, key="meca_vis_pas")
                delta_l_mm = st.slider(
                    "Déplacement ΔL (mm)",
                    0.0,
                    2.0,
                    0.10,
                    0.01,
                    disabled=not contrainte_active,
                    key="meca_vis_dl",
                )
            elif methode_meca == "Flexion 4 points / 2 appuis":
                mat_bar = st.selectbox(
                    "Matériau du barreau",
                    ["Aluminium", "Acier", "PMMA", "Personnalisé"],
                    index=0,
                    key="meca_flex_mat",
                )
                if mat_bar == "Personnalisé":
                    e_bar_gpa = st.number_input("Module E barreau (GPa)", 0.5, 400.0, 69.0, 1.0, key="meca_flex_e")
                    nu_bar = st.number_input("Poisson ν barreau", 0.10, 0.49, 0.33, 0.01, key="meca_flex_nu")
                else:
                    e_bar_gpa, nu_bar = proprietes_barreau(mat_bar)
                b_mm = st.number_input("Largeur b (mm)", 5.0, 100.0, 30.0, 1.0, key="meca_flex_b")
                h_mm = st.number_input("Hauteur h (mm)", 1.0, 20.0, 4.0, 0.5, key="meca_flex_h")
                a_mm = st.number_input("Porte-à-faux a (mm)", 10.0, 300.0, 100.0, 5.0, key="meca_flex_a")
                masse_kg = st.slider(
                    "Masse par extrémité m (kg)",
                    0.0,
                    5.0,
                    1.0,
                    0.1,
                    disabled=not contrainte_active,
                    key="meca_flex_m",
                )
            else:
                mat_bar = st.selectbox(
                    "Matériau de la poutre",
                    ["Aluminium", "Acier", "PMMA", "Personnalisé"],
                    index=0,
                    key="meca_cant_mat",
                )
                if mat_bar == "Personnalisé":
                    e_bar_gpa = st.number_input("Module E poutre (GPa)", 0.5, 400.0, 69.0, 1.0, key="meca_cant_e")
                    nu_bar = st.number_input("Poisson ν poutre", 0.10, 0.49, 0.33, 0.01, key="meca_cant_nu")
                else:
                    e_bar_gpa, nu_bar = proprietes_barreau(mat_bar)
                l_cant_mm = st.number_input("Longueur poutre L (mm)", 50.0, 800.0, 300.0, 10.0, key="meca_cant_l")
                h_cant_mm = st.number_input("Épaisseur h (mm)", 0.5, 20.0, 2.0, 0.2, key="meca_cant_h")
                x0_mm = st.number_input("Position centre FBG x₀ (mm)", 0.0, 500.0, 50.0, 5.0, key="meca_cant_x0")
                fleche_mm = st.slider(
                    "Flèche en bout libre δ (mm)",
                    0.0,
                    30.0,
                    5.0,
                    0.5,
                    disabled=not contrainte_active,
                    key="meca_cant_delta",
                )

        # 6. Spectromètre SR75C-G08 & Démodulation
        with st.expander("6. Spectromètre SR75C-G08 & Démodulation", expanded=False):
            fwhm_inst = st.slider("Résolution FWHM_inst (nm)", 0.05, 1.00, 0.25, 0.01, key="spec_fwhm")
            lambda_centre = st.slider("Longueur d'onde centrale (nm)", 760.0, 895.0, 845.0, 1.0, key="spec_centre")
            span_nm = st.slider("Span de visualisation (nm)", 2.0, 154.0, 30.0, 1.0, key="spec_span")
            t_int_ms = st.slider("Temps d'intégration t_int (ms)", 1.0, 100.0, 10.0, 0.5, key="spec_tint")
            bruit_actif = st.checkbox("Bruit détecteur EMVA 1288 actif", value=True, key="spec_bruit")
            seed = int(st.number_input("Graine aléatoire (seed)", 0, 99999, 42, 1, key="spec_seed"))
            bruit_rep = st.checkbox("Gigue de répétabilité connecteur", value=False, key="spec_rep")
            sigma_rep = (
                st.slider("σ_rep (nm)", 0.0, 0.03, 0.01, 0.002, key="spec_sigrep")
                if bruit_rep
                else 0.0
            )
            methode_demod: MethodeDemodulation = st.selectbox(
                "Algorithme de démodulation",
                [
                    "Ajustement Gaussien (lmfit)",
                    "Centroïde pondéré",
                    "Interpolation parabolique",
                    "Maximum brut",
                ],
                index=0,
                key="demod_algo",
            )

    return ConfigBanc(
        sled=ConfigSLED(
            lambda0_nm=lambda0_sled,
            fwhm_nm=fwhm_sled,
            p0_mw=p0_sled,
            ordre_m=ordre_m,
            ripple_db=ripple_db,
            derive_p_pct=derive_p_pct,
            inclure_pertes_injection=pertes_inj,
        ),
        materiau=ConfigMateriau(
            nom=materiau_nom,
            modele_pmma=modele_pmma,
            pe_pmma_isotrope=pe_pmma_isotrope,
            e_pmma_gpa=e_pmma_gpa,
            dndt_pmma=dndt_pmma * 1e-6,
            att_pmma_db_m=att_pmma,
            s_t_override_pm_k=s_t_override,
        ),
        fbg_capteur=ConfigFBG(
            lambda_b0_nm=lambda_b0,
            longueur_mm=longueur_mm,
            dn_ac=dn_ac_e5 * 1e-5,
            eta=eta_conf,
            apodisation=apodisation,
            l_fibre_m=l_fibre_m,
        ),
        fbg_reference=ConfigFBG(
            lambda_b0_nm=lambda_b_ref,
            longueur_mm=longueur_mm,
            dn_ac=dn_ac_e5 * 1e-5,
            eta=eta_conf,
            apodisation=apodisation,
            l_fibre_m=l_fibre_m,
        ),
        optique=ConfigOptique(
            mode=mode,
            routage=routage,
            terminaison=terminaison,
            el_9010_db=el_9010,
            normaliser_voie10=normaliser_voie10,
            n_conn=int(n_conn),
            il_conn_db=il_conn,
        ),
        mecanique=ConfigMecanique(
            contrainte_active=contrainte_active,
            methode=methode_meca,
            eta_collage=eta_collage,
            eps_direct_ue=eps_direct,
            l0_mm=l0_mm,
            pas_vis_mm=pas_vis_mm,
            delta_l_mm=delta_l_mm,
            materiau_barreau=mat_bar,
            e_bar_gpa=e_bar_gpa,
            nu_bar=nu_bar,
            b_mm=b_mm,
            h_mm=h_mm,
            a_mm=a_mm,
            masse_kg=masse_kg,
            l_cant_mm=l_cant_mm,
            h_cant_mm=h_cant_mm,
            x0_mm=x0_mm,
            fleche_mm=fleche_mm,
        ),
        thermique=ConfigThermique(t0_c=20.0, t_c=t_c, ref_temp_active=ref_temp_active),
        spectrometre=ConfigSpectrometre(
            fwhm_inst_nm=fwhm_inst,
            t_int_ms=t_int_ms,
            bruit_actif=bruit_actif,
            seed=seed,
            bruit_repetabilite_connecteur=bruit_rep,
            sigma_rep_nm=sigma_rep,
            lambda_centre_nm=lambda_centre,
            span_nm=span_nm,
        ),
        demod=ConfigDemodulation(methode=methode_demod),
    )


def _afficher_alertes(resultat: ResultatBanc) -> None:
    """Affiche le bandeau d'alertes physiques avec sévérité adaptée."""
    for alerte in resultat.alertes:
        if "RUPTURE" in alerte or "Saturation CCD" in alerte or "Échec" in alerte:
            st.error(alerte, icon="🚨")
        else:
            st.warning(alerte, icon="⚠️")


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    _init_session_state()

    st.title("Simulateur Modulaire d'un Banc Optique à Capteurs FBG (750–900 nm)")
    st.caption(
        "Modélisation physique vectorisée (TMM, cascade WDM incohérente, CCD silicium SR75C-G08, démodulation GUM)"
    )

    cfg = _construire_config_depuis_sidebar()
    resultat = _executer_banc_cache(cfg.vers_dict())

    onglet1, onglet2, onglet3, onglet4 = st.tabs(
        [
            "Banc Optique & Spectres (Avant / Après)",
            "Comparaison Silice vs PMMA",
            "Étude Paramétrique & Courbe d'Étalonnage",
            "Bilan de Puissance & Exports Rapport",
        ]
    )

    # ── Onglet 1 : Banc Optique & Spectres ───────────────────────────────────
    with onglet1:
        _afficher_alertes(resultat)

        st.subheader("Schéma synoptique dynamique du banc")
        st.graphviz_chart(construire_schema_dot(resultat), width="stretch")

        m = resultat.mesures
        eps_aff = m.epsilon_comp if m.epsilon_comp is not None else m.epsilon_brute
        cols = st.columns(6)
        cols[0].metric("Déformation vraie", f"{resultat.eps_vraie_ue:.1f} µε")
        cols[1].metric("Déformation mesurée", f"{formater_ufloat_texte(eps_aff, 1)} µε")
        cols[2].metric(
            "Erreur absolue / rel.",
            f"{m.erreur_abs_ue:+.1f} µε" if m.erreur_abs_ue == m.erreur_abs_ue else "NaN",
            delta=f"{m.erreur_rel_pct:.2f} %" if m.erreur_rel_pct == m.erreur_rel_pct else None,
        )
        cols[3].metric(
            "Décalage Δλ_B",
            f"{m.delta_lambda_pm:+.1f} pm" if m.delta_lambda_pm == m.delta_lambda_pm else "NaN",
        )
        cols[4].metric(
            "RSB (SNR)",
            f"{m.snr_db:.1f} dB" if m.snr_db == m.snr_db else "NaN",
        )
        cols[5].metric("Statut mécanique", resultat.etat_mecanique.statut)

        c_ctrl1, c_ctrl2 = st.columns([2, 2])
        with c_ctrl1:
            echelle: EchelleSpectre = st.selectbox(
                "Échelle du spectre",
                ["Coups CCD (ADU)", "Puissance normalisée", "DSP (dBm/nm)"],
                index=0,
                key="ong1_echelle",
            )
        with c_ctrl2:
            superposer_ideal = st.checkbox(
                "Superposer le spectre optique idéal (haute résolution avant convolution)",
                value=False,
                key="ong1_ideal",
            )

        fig_p = figure_spectres_plotly(resultat, echelle=echelle, superposer_ideal=superposer_ideal)
        if fig_p is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_p, width="stretch")
        else:
            st.pyplot(figure_spectres_mpl(resultat, echelle=echelle, superposer_ideal=superposer_ideal))

        st.subheader("Tableau de synthèse des grandeurs importantes")
        st.dataframe(tableau_valeurs_importantes(resultat), width="stretch", hide_index=True)

    # ── Onglet 2 : Comparaison Silice vs PMMA ────────────────────────────────
    with onglet2:
        st.subheader("Exécution simultanée Silice (SiO₂) vs Polymère (PMMA)")
        st.warning(
            "Modèle monomode appliqué à une fibre polymère potentiellement multimode (ON ≈ 0,434) : "
            "résultats PMMA indicatifs.",
            icon="⚠️",
        )
        cfg_silice = replace(cfg, materiau=replace(cfg.materiau, nom="Silice"))
        cfg_pmma = replace(cfg, materiau=replace(cfg.materiau, nom="PMMA"))
        cfg_silice_off = replace(cfg_silice, thermique=replace(cfg_silice.thermique, ref_temp_active=False))
        cfg_pmma_off = replace(cfg_pmma, thermique=replace(cfg_pmma.thermique, ref_temp_active=False))

        res_s = _executer_banc_cache(cfg_silice.vers_dict())
        res_p = _executer_banc_cache(cfg_pmma.vers_dict())
        res_s_off = _executer_banc_cache(cfg_silice_off.vers_dict())
        res_p_off = _executer_banc_cache(cfg_pmma_off.vers_dict())

        fig_cmp = figure_comparaison_materiaux_plotly(res_s, res_p)
        if fig_cmp is not None and PLOTLY_DISPONIBLE:
            st.plotly_chart(fig_cmp, width="stretch")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(figure_spectres_mpl(res_s))
            with c2:
                st.pyplot(figure_spectres_mpl(res_p))

        st.dataframe(
            tableau_comparaison_materiaux(res_s, res_p, res_s_off, res_p_off),
            width="stretch",
            hide_index=True,
        )

    # ── Onglet 3 : Étude Paramétrique & Courbe d'Étalonnage ──────────────────
    with onglet3:
        st.subheader(f"Balayage paramétrique continu — {cfg.mecanique.methode}")
        c_b1, c_b2, c_b3 = st.columns([1, 1, 1])
        with c_b1:
            nb_pts = st.slider("Nombre de points du balayage", 5, 30, 12, 1, key="ong3_n")
        with c_b2:
            if cfg.mecanique.methode == "Déformation directe":
                val_max_def = 4000.0
                lbl_max = "Déformation max balayage (µε)"
                borne_sup = 25000.0
            elif cfg.mecanique.methode == "Vis micrométrique":
                val_max_def = 1.0
                lbl_max = "Déplacement max ΔL (mm)"
                borne_sup = 2.0
            elif cfg.mecanique.methode == "Flexion 4 points / 2 appuis":
                val_max_def = 5.0
                lbl_max = "Masse max m (kg)"
                borne_sup = 5.0
            else:
                val_max_def = 20.0
                lbl_max = "Flèche max δ (mm)"
                borne_sup = 30.0
            val_max = st.number_input(lbl_max, 0.1, borne_sup, val_max_def, key="ong3_vmax")
        with c_b3:
            st.write("")
            st.write("")
            if st.button("Lancer le balayage", type="primary", width="stretch", key="ong3_run"):
                with st.spinner("Exécution du balayage Silice & PMMA sur les 4 algorithmes..."):
                    df_bal = balayage_etalonnage(cfg, nb_points=nb_pts, val_max=float(val_max))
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
            st.info("Cliquez sur **Lancer le balayage** pour générer les courbes d'étalonnage, de linéarité et l'erreur des 4 algorithmes.")

    # ── Onglet 4 : Bilan de Puissance & Exports Rapport ──────────────────────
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
        exports = construire_exports(resultat, bilan_circ=bilan_circ, bilan_c5050=bilan_c5050)

        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.download_button(
                "Spectres Avant/Après (CSV)",
                data=exports["spectres_avant_apres.csv"],
                file_name="spectres_avant_apres.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Bilan de puissance (CSV)",
                data=exports["bilan_puissance.csv"],
                file_name="bilan_puissance.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Valeurs importantes (CSV)",
                data=exports["valeurs_importantes.csv"],
                file_name="valeurs_importantes.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                "Tableau valeurs (Markdown)",
                data=exports["valeurs_importantes.md"],
                file_name="valeurs_importantes.md",
                mime="text/markdown",
                width="stretch",
            )
            st.download_button(
                "Tableau valeurs (LaTeX)",
                data=exports["valeurs_importantes.tex"],
                file_name="valeurs_importantes.tex",
                mime="application/x-tex",
                width="stretch",
            )
        with col_d3:
            st.download_button(
                "Figure Spectres (PNG 300 DPI)",
                data=exports["figure_spectres.png"],
                file_name="figure_spectres.png",
                mime="image/png",
                width="stretch",
            )
            st.download_button(
                "Figure Spectres (SVG vectoriel)",
                data=exports["figure_spectres.svg"],
                file_name="figure_spectres.svg",
                mime="image/svg+xml",
                width="stretch",
            )
            st.download_button(
                "Figure Bilan Puissance (PNG 300 DPI)",
                data=exports["figure_bilan.png"],
                file_name="figure_bilan.png",
                mime="image/png",
                width="stretch",
            )
            st.download_button(
                "Figure Bilan Puissance (SVG)",
                data=exports["figure_bilan.svg"],
                file_name="figure_bilan.svg",
                mime="image/svg+xml",
                width="stretch",
            )


if __name__ == "__main__":
    main()
