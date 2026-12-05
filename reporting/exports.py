"""Visualisations interactives, figures d'ingénierie et exports de rapport.

Ce module reste strictement indépendant de Streamlit. Il fournit :
- Les figures interactives Plotly (avec repli Matplotlib si Plotly manque).
- Les figures haute résolution Matplotlib (PNG 300 DPI et vectoriel SVG).
- Le schéma synoptique dynamique Graphviz DOT annoté en dBm.
- Les tableaux structurés et exports CSV (``;``, UTF-8 BOM), Markdown et LaTeX.
"""

from __future__ import annotations

import io
import math
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.types import EchelleSpectre, EtapeBilan, ResultatBanc, SpectresEtat
from pipeline.demodulation import formater_ufloat_latex, formater_ufloat_texte

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PLOTLY_DISPONIBLE = True
except ImportError:
    go = None  # type: ignore[assignment]
    make_subplots = None  # type: ignore[assignment]
    PLOTLY_DISPONIBLE = False


# ---------------------------------------------------------------------------
# Utilitaires d'échappement et de mise en forme pure Python
# ---------------------------------------------------------------------------


def _echapper_latex(texte: object) -> str:
    """Échappe proprement les caractères spéciaux LaTeX sans dépendre de ``jinja2``."""
    s = str(texte)
    remplacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("µ", r"$\mu$"),
        ("±", r"$\pm$"),
        ("°", r"$^\circ$"),
        ("λ", r"$\lambda$"),
        ("Δ", r"$\Delta$"),
        ("ε", r"$\varepsilon$"),
        ("σ", r"$\sigma$"),
        ("α", r"$\alpha$"),
        ("η", r"$\eta$"),
        ("θ", r"$\theta$"),
        ("×", r"$\times$"),
        ("→", r"$\rightarrow$"),
    )
    for ancien, nouveau in remplacements:
        if ancien == "\\":
            # Ne pas double-échapper les séquences ajoutées ensuite
            continue
        s = s.replace(ancien, nouveau)
    return s


def df_vers_markdown(df: pd.DataFrame) -> str:
    """Convertit un DataFrame en tableau Markdown sans dépendance ``tabulate``."""
    colonnes = [str(c) for c in df.columns]
    entete = "| " + " | ".join(colonnes) + " |"
    separateur = "| " + " | ".join(["---"] * len(colonnes)) + " |"
    lignes = [entete, separateur]
    for _, row in df.iterrows():
        valeurs = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lignes.append("| " + " | ".join(valeurs) + " |")
    return "\n".join(lignes) + "\n"


def df_vers_latex(df: pd.DataFrame, legende: str = "Synthèse métrologique du banc FBG") -> str:
    """Convertit un DataFrame en environnement ``table``/``tabular`` LaTeX prêt à coller."""
    n_cols = len(df.columns)
    spec_cols = "l" + "r" * max(n_cols - 1, 0)
    entete = " & ".join(_echapper_latex(c) for c in df.columns) + r" \\"
    lignes_corps = []
    for _, row in df.iterrows():
        ligne = " & ".join(_echapper_latex(row[c]) for c in df.columns) + r" \\"
        lignes_corps.append(ligne)

    bloc = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{_echapper_latex(legende)}}}",
        rf"\begin{{tabular}}{{{spec_cols}}}",
        r"\hline",
        entete,
        r"\hline",
        *lignes_corps,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(bloc) + "\n"


def _df_vers_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode un DataFrame en CSV français (``;``, UTF-8 avec BOM)."""
    return df.to_csv(index=False, sep=";").encode("utf-8-sig")


# ---------------------------------------------------------------------------
# Extraction des courbes selon l'échelle demandée
# ---------------------------------------------------------------------------


def _extraire_ordonnees(
    etat: SpectresEtat,
    echelle: EchelleSpectre,
    mode: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], str]:
    """Retourne ``(x_nm, y_valeurs, label_axe_y)`` pour un état du banc."""
    masque = etat.mesure.masque_fenetre
    x_pix = etat.mesure.lambda_pixels_nm[masque]

    if echelle == "Coups CCD (ADU)":
        return x_pix, etat.mesure.adu[masque], "Intensité CCD (ADU)"

    if echelle == "Puissance normalisée":
        if mode == "Transmission" and etat.t_norm_pixels is not None:
            return x_pix, etat.t_norm_pixels[masque], "Transmission normalisée (u.a.)"
        if etat.t_norm_pixels is not None:
            y = etat.t_norm_pixels[masque]
        else:
            adu_w = etat.mesure.adu[masque]
            y = adu_w / max(float(np.max(adu_w)), 1.0)
        return x_pix, y, "Puissance normalisée par voie 10 % (u.a.)"

    # DSP (dBm/nm) échantillonnée par pixel
    pas = np.maximum(etat.mesure.pas_local_nm[masque], 1e-6)
    dsp_mw_nm = (etat.mesure.puissance_pixel_w[masque] * 1e3) / pas
    dsp_dbm_nm = 10.0 * np.log10(np.maximum(dsp_mw_nm, 1e-18))
    return x_pix, dsp_dbm_nm, "DSP mesurée (dBm/nm)"


def _extraire_ideal(
    etat: SpectresEtat,
    echelle: EchelleSpectre,
    x_min: float,
    x_max: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extrait la courbe optique haute résolution sur la fenêtre active."""
    lam = etat.ideal.lambda_nm
    masque = (lam >= x_min) & (lam <= x_max)
    x_id = lam[masque]
    dsp_w = etat.ideal.dsp_w_par_nm[masque]

    if echelle == "DSP (dBm/nm)":
        y_id = 10.0 * np.log10(np.maximum(dsp_w * 1e3, 1e-18))
        return x_id, y_id

    max_dsp = max(float(np.max(dsp_w)), 1e-18)
    y_norm = dsp_w / max_dsp
    if echelle == "Coups CCD (ADU)":
        max_adu = float(np.max(etat.mesure.adu[etat.mesure.masque_fenetre]))
        return x_id, y_norm * max_adu
    return x_id, y_norm


# ---------------------------------------------------------------------------
# Schéma synoptique Graphviz DOT dynamique
# ---------------------------------------------------------------------------


def _puissance_etape(bilan: list[EtapeBilan], prefixe: str) -> str:
    """Recherche le libellé dBm d'une étape du bilan de puissance."""
    for etape in bilan:
        if etape.nom_etape.startswith(prefixe):
            return f"{etape.puissance_dbm:.2f} dBm"
    return "—"


def construire_schema_dot(resultat: ResultatBanc) -> str:
    """Construit la description Graphviz DOT du routage optique actif et des puissances."""
    cfg = resultat.config
    bilan = resultat.bilan_puissance
    p_sled = _puissance_etape(bilan, "Sortie SLED")
    p_90 = _puissance_etape(bilan, "Coupleur 90/10")
    p_mon = _puissance_etape(bilan, "Voie 10 %")
    p_spec = _puissance_etape(bilan, "Entrée spectromètre")

    ref_on = cfg.thermique.ref_temp_active
    meca_on = cfg.mecanique.contrainte_active
    mode = cfg.optique.mode

    col_ref = "#0ea5e9" if ref_on else "#94a3b8"
    style_ref = "filled" if ref_on else "dashed,filled"
    fill_ref = "#e0f2fe" if ref_on else "#f1f5f9"
    lbl_ref = (
        f"FBG Référence (ON)\\nλ={cfg.fbg_reference.lambda_b0_nm:.1f} nm\\nΔT={resultat.delta_T_vrai_c:+.1f} °C"
        if ref_on
        else "FBG Référence (OFF)"
    )

    col_meca = "#16a34a" if not resultat.etat_mecanique.fibre_rompue else "#dc2626"
    if not meca_on:
        col_meca = "#94a3b8"
    lbl_meca = (
        f"Banc Mécanique (ON)\\n{cfg.mecanique.methode}\\nε={resultat.eps_vraie_ue:.0f} µε"
        if meca_on
        else "Banc Mécanique (OFF)\\nε = 0 µε"
    )

    lignes = [
        "digraph BancFBG {",
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9, color="#334155"];',
        f'  sled [label="Source SLED\\nλ₀={cfg.sled.lambda0_nm:.0f} nm | {cfg.sled.p0_mw:.2f} mW", fillcolor="#fef3c7", color="#d97706"];',
        '  c9010 [label="Coupleur 90/10", fillcolor="#ede9fe", color="#7c3aed"];',
        f'  ref [label="{lbl_ref}", style="{style_ref},rounded", fillcolor="{fill_ref}", color="{col_ref}"];',
        f'  capt [label="FBG Capteur ({cfg.materiau.nom})\\nλ_B0={cfg.fbg_capteur.lambda_b0_nm:.1f} nm", fillcolor="#dcfce7", color="{col_meca}"];',
        f'  meca [label="{lbl_meca}", shape=ellipse, fillcolor="#f8fafc", color="{col_meca}"];',
        f'  spec [label="Spectromètre SR75C-G08\\nCCD Silicium | t={cfg.spectrometre.t_int_ms:.1f} ms", fillcolor="#dbeafe", color="#2563eb"];',
        f'  mon [label="Voie Réf. 10 %\\n(Normalisation)", fillcolor="#f3e8ff", color="#9333ea"];',
        f'  sled -> c9010 [label="{p_sled}"];',
        f'  c9010 -> mon [label="10 % : {p_mon}", style=dashed];',
        '  meca -> capt [label="Couplage η=' + f"{cfg.mecanique.eta_collage:.2f}" + '", style=dotted];',
    ]

    if mode == "Réflexion":
        nom_rout = (
            "Circulateur 3 ports\\n(P1→P2→P3)"
            if cfg.optique.routage == "Circulateur 3 ports"
            else f"Coupleur 50/50\\n({cfg.optique.terminaison})"
        )
        lignes.append(f'  rout [label="{nom_rout}", fillcolor="#ffe4e6", color="#e11d48"];')
        lignes.append(f'  c9010 -> rout [label="90 % : {p_90}"];')
        lignes.append('  rout -> ref [label="Aller"];')
        lignes.append('  ref -> capt [label="WDM série"];')
        lignes.append(f'  capt -> rout [label="Retour réfléchi", color="#dc2626"];')
        lignes.append(f'  rout -> spec [label="{p_spec}", color="#dc2626"];')
    else:
        lignes.append(f'  c9010 -> ref [label="90 % : {p_90}"];')
        lignes.append('  ref -> capt [label="WDM série"];')
        lignes.append(f'  capt -> spec [label="Transmission : {p_spec}", color="#2563eb"];')

    lignes.append("}")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Tableaux structurés
# ---------------------------------------------------------------------------


def tableau_valeurs_importantes(resultat: ResultatBanc) -> pd.DataFrame:
    """Construit le tableau de synthèse complet des valeurs optiques et métrologiques."""
    cfg = resultat.config
    c = resultat.constantes_materiau
    m = resultat.mesures
    prop_disp = {
        "n_eff (850 nm)": f"{c.n_eff_850:.5f}",
    }
    _ = prop_disp

    lignes: list[tuple[str, str, str]] = [
        ("Matériau fibre & modèle", f"{c.nom} ({c.modele_dispersion})", c.source_dispersion),
        ("Mode / Routage optique", f"{cfg.optique.mode} / {cfg.optique.routage}", f"Réf. T : {'ON' if cfg.thermique.ref_temp_active else 'OFF'}"),
        ("λ₀ SLED / Puissance P₀", f"{cfg.sled.lambda0_nm:.1f} nm / {cfg.sled.p0_mw:.2f} mW", f"Dérive δ_P = {cfg.sled.derive_p_pct:+.1f} %"),
        ("Indice effectif n_eff(850 nm) / ON", f"{c.n_eff_850:.5f} / {c.ouverture_numerique:.3f}", f"θ_acc = {c.theta_acc_deg:.1f}°"),
        ("Sensibilité mécanique S_ε (k_ε)", f"{c.s_eps_pm_ue:.4f} pm/µε (k_ε={c.k_eps:.4f})", f"p_e = {c.pe:.4f}"),
        ("Sensibilité thermique S_T (k_T)", f"{c.s_t_pm_k:+.3f} pm/K", f"dn/dT = {c.dndt_k*1e6:+.1f}×10⁻⁶ /K"),
        ("Réflectivité max R_max / FWHM opt.", f"{resultat.r_max_fbg * 100.0:.2f} % / {resultat.fwhm_opt_nm:.4f} nm", f"Écart R+T-1 = {resultat.ecart_energie_tmm:.1e}"),
        ("FWHM mesurée CCD / R² ajustement", f"{m.fwhm_nm:.4f} nm / {m.r2:.4f}", f"Statut : {m.statut_ajustement}"),
        ("λ_B capteur (Avant)", f"{formater_ufloat_texte(m.lambda_capteur0_nm, 4)} nm", "État référence ε=0, ΔT=0"),
        ("λ_B capteur (Après)", f"{formater_ufloat_texte(m.lambda_capteur_nm, 4)} nm", f"Δλ_B = {m.delta_lambda_pm:+.2f} pm"),
        (
            "λ_B référence T (Après)",
            f"{formater_ufloat_texte(m.lambda_ref_nm, 4)} nm" if m.lambda_ref_nm is not None else "Désactivée",
            f"ΔT vrai = {resultat.delta_T_vrai_c:+.1f} °C",
        ),
        ("Déformation vraie ε_vraie", f"{resultat.eps_vraie_ue:.2f} µε", f"Gradient = {resultat.etat_mecanique.grad_eps_ue:.2f} µε"),
        ("Déformation mesurée brute (sans comp.)", f"{formater_ufloat_texte(m.epsilon_brute, 2)} µε", "Sensible au biais thermique"),
        (
            "Déformation compensée ε_comp",
            f"{formater_ufloat_texte(m.epsilon_comp, 2)} µε" if m.epsilon_comp is not None else "N/A (Réf. OFF)",
            f"Erreur = {m.erreur_abs_ue:+.2f} µε ({m.erreur_rel_pct:.2f} %)",
        ),
        (
            "Température mesurée ΔT_mes",
            f"{formater_ufloat_texte(m.delta_T_mes, 2)} °C" if m.delta_T_mes is not None else "N/A",
            "Via FBG référence série",
        ),
        ("RSB (SNR) / ε_min théorique", f"{m.snr_db:.1f} dB / {m.epsilon_min_ue:.2f} µε", f"t_int = {cfg.spectrometre.t_int_ms:.1f} ms"),
        ("Contrainte fibre σ_f / Marge rupture", f"{resultat.etat_mecanique.sigma_f_mpa:.2f} MPa / {resultat.etat_mecanique.marge_rupture_pct:.1f} %", resultat.etat_mecanique.statut),
    ]
    return pd.DataFrame(lignes, columns=["Grandeur", "Valeur", "Contexte / Statut"])


def tableau_bilan_puissance(bilan: list[EtapeBilan]) -> pd.DataFrame:
    """Convertit la liste des étapes du bilan en DataFrame français."""
    return pd.DataFrame(
        [
            {
                "Étape du banc": e.nom_etape,
                "Perte étape (dB)": round(e.perte_db, 3),
                "Puissance (mW)": f"{e.puissance_mw:.6g}",
                "Niveau (dBm)": round(e.puissance_dbm, 2),
            }
            for e in bilan
        ]
    )


def tableau_comparaison_materiaux(
    res_silice: ResultatBanc,
    res_pmma: ResultatBanc,
    res_silice_off: ResultatBanc,
    res_pmma_off: ResultatBanc,
) -> pd.DataFrame:
    """Tableau comparatif côte à côte Silice vs PMMA (avec/sans référence thermique)."""
    cs = res_silice.constantes_materiau
    cp = res_pmma.constantes_materiau
    ms = res_silice.mesures
    mp = res_pmma.mesures

    lignes = [
        ("Indice effectif n_eff (850 nm)", f"{cs.n_eff_850:.5f}", f"{cp.n_eff_850:.5f}"),
        ("Ouverture numérique (ON)", f"{cs.ouverture_numerique:.3f}", f"{cp.ouverture_numerique:.3f}"),
        ("Sensibilité mécanique S_ε (pm/µε)", f"{cs.s_eps_pm_ue:.4f}", f"{cp.s_eps_pm_ue:.4f}"),
        ("Sensibilité thermique S_T (pm/K)", f"{cs.s_t_pm_k:+.3f}", f"{cp.s_t_pm_k:+.3f}"),
        ("Atténuation linéique (dB/m)", f"{cs.att_db_m:.3f}", f"{cp.att_db_m:.3f}"),
        ("Décalage Δλ_B mesuré (pm)", f"{ms.delta_lambda_pm:+.2f}", f"{mp.delta_lambda_pm:+.2f}"),
        ("Contrainte axiale σ_f (MPa)", f"{res_silice.etat_mecanique.sigma_f_mpa:.2f}", f"{res_pmma.etat_mecanique.sigma_f_mpa:.2f}"),
        ("Marge avant rupture (%)", f"{res_silice.etat_mecanique.marge_rupture_pct:.1f} %", f"{res_pmma.etat_mecanique.marge_rupture_pct:.1f} %"),
        ("Statut mécanique", res_silice.etat_mecanique.statut, res_pmma.etat_mecanique.statut),
        (
            "Erreur ε (Référence T ON)",
            f"{ms.erreur_abs_ue:+.2f} µε" if ms.epsilon_comp is not None else f"{res_silice.mesures.erreur_abs_ue:+.2f} µε",
            f"{mp.erreur_abs_ue:+.2f} µε" if mp.epsilon_comp is not None else f"{res_pmma.mesures.erreur_abs_ue:+.2f} µε",
        ),
        (
            "Erreur ε (Référence T OFF)",
            f"{res_silice_off.mesures.erreur_abs_ue:+.2f} µε",
            f"{res_pmma_off.mesures.erreur_abs_ue:+.2f} µε",
        ),
    ]
    return pd.DataFrame(lignes, columns=["Propriété / Métrologie", "Silice (SiO₂)", "Polymère (PMMA)"])


# ---------------------------------------------------------------------------
# Figures Plotly (avec repli Matplotlib si Plotly indisponible)
# ---------------------------------------------------------------------------


def figure_spectres_plotly(
    resultat: ResultatBanc,
    echelle: EchelleSpectre = "Coups CCD (ADU)",
    superposer_ideal: bool = False,
) -> Any:
    """Trace les spectres Avant vs Après contrainte avec marqueurs Bragg."""
    if not PLOTLY_DISPONIBLE:
        return None
    mode = resultat.config.optique.mode
    x_av, y_av, ylab = _extraire_ordonnees(resultat.avant, echelle, mode)
    x_ap, y_ap, _ = _extraire_ordonnees(resultat.apres, echelle, mode)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_av,
            y=y_av,
            mode="lines",
            name="Avant contrainte (référence)",
            line=dict(color="#2563eb", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_ap,
            y=y_ap,
            mode="lines",
            name="Après contrainte (mesuré)",
            line=dict(color="#dc2626", width=2.0),
        )
    )

    if superposer_ideal:
        x_id_av, y_id_av = _extraire_ideal(resultat.avant, echelle, float(x_av[0]), float(x_av[-1]))
        x_id_ap, y_id_ap = _extraire_ideal(resultat.apres, echelle, float(x_ap[0]), float(x_ap[-1]))
        fig.add_trace(
            go.Scatter(
                x=x_id_av,
                y=y_id_av,
                mode="lines",
                name="Idéal optique Avant (haute rés.)",
                line=dict(color="#60a5fa", width=1.2, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_id_ap,
                y=y_id_ap,
                mode="lines",
                name="Idéal optique Après (haute rés.)",
                line=dict(color="#f87171", width=1.2, dash="dot"),
            )
        )

    lam_capt = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        fig.add_vline(
            x=lam_capt,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"λ_B,capt = {lam_capt:.3f} nm",
            annotation_position="top right",
        )
    if resultat.mesures.lambda_ref_nm is not None:
        lam_ref = float(resultat.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            fig.add_vline(
                x=lam_ref,
                line_dash="dash",
                line_color="#059669",
                annotation_text=f"λ_B,réf = {lam_ref:.3f} nm",
                annotation_position="top left",
            )

    fig.update_layout(
        title=f"Spectres du banc ({mode} — {resultat.constantes_materiau.nom})",
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title=ylab,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=470,
    )
    return fig


def figure_comparaison_materiaux_plotly(
    res_silice: ResultatBanc,
    res_pmma: ResultatBanc,
) -> Any:
    """Superpose les spectres Avant/Après pour la Silice et le PMMA."""
    if not PLOTLY_DISPONIBLE:
        return None
    mode = res_silice.config.optique.mode
    fig = go.Figure()
    for res, prefixe, col_av, col_ap in (
        (res_silice, "Silice", "#93c5fd", "#1d4ed8"),
        (res_pmma, "PMMA", "#fdba74", "#ea580c"),
    ):
        x_av, y_av, ylab = _extraire_ordonnees(res.avant, "Coups CCD (ADU)", mode)
        x_ap, y_ap, _ = _extraire_ordonnees(res.apres, "Coups CCD (ADU)", mode)
        fig.add_trace(
            go.Scatter(
                x=x_av,
                y=y_av,
                mode="lines",
                name=f"{prefixe} — Avant",
                line=dict(color=col_av, width=1.6, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_ap,
                y=y_ap,
                mode="lines",
                name=f"{prefixe} — Après",
                line=dict(color=col_ap, width=2.2),
            )
        )
    fig.update_layout(
        title="Comparaison spectrale directe : Silice (SiO₂) vs Polymère (PMMA)",
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title=ylab,
        template="plotly_white",
        hovermode="x unified",
        height=460,
    )
    return fig


def figures_etalonnage_plotly(
    df: pd.DataFrame,
    methode_active: str,
) -> tuple[Any, Any, Any]:
    """Construit les 3 figures d'étalonnage, linéarité et erreur des 4 algorithmes."""
    if not PLOTLY_DISPONIBLE:
        return None, None, None

    df_act = df[df["Algorithme"] == methode_active]

    fig_calib = go.Figure()
    fig_lin = go.Figure()
    couleurs_mat = {"Silice": "#2563eb", "PMMA": "#ea580c"}
    for mat in df_act["Matériau"].unique():
        sub = df_act[df_act["Matériau"] == mat].sort_values("ε_vraie (µε)")
        col = couleurs_mat.get(str(mat), "#0f172a")
        fig_calib.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["Δλ_B (pm)"],
                mode="lines+markers",
                name=str(mat),
                line=dict(color=col, width=2.2),
            )
        )
        fig_lin.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["ε_mesurée (µε)"],
                mode="lines+markers",
                name=f"Mesurée ({mat})",
                line=dict(color=col, width=2.2),
            )
        )

    eps_max = float(df_act["ε_vraie (µε)"].max()) if not df_act.empty else 1000.0
    fig_lin.add_trace(
        go.Scatter(
            x=[0.0, eps_max],
            y=[0.0, eps_max],
            mode="lines",
            name="Idéale y = x",
            line=dict(color="#64748b", dash="dash"),
        )
    )

    fig_calib.update_layout(
        title=f"Courbe d'étalonnage Δλ_B(ε_vraie) — {methode_active}",
        xaxis_title="Déformation vraie ε_vraie (µε)",
        yaxis_title="Décalage spectral Δλ_B (pm)",
        template="plotly_white",
        height=390,
    )
    fig_lin.update_layout(
        title=f"Courbe de linéarité ε_mesurée vs ε_vraie — {methode_active}",
        xaxis_title="Déformation vraie ε_vraie (µε)",
        yaxis_title="Déformation mesurée ε_mes (µε)",
        template="plotly_white",
        height=390,
    )

    # Erreur résiduelle des 4 algorithmes (sur le premier matériau disponible)
    mat_cible = "Silice" if "Silice" in df["Matériau"].values else str(df["Matériau"].iloc[0])
    df_m = df[df["Matériau"] == mat_cible]
    fig_err = go.Figure()
    palette_algo = {
        "Maximum brut": "#94a3b8",
        "Interpolation parabolique": "#f59e0b",
        "Centroïde pondéré": "#10b981",
        "Ajustement Gaussien (lmfit)": "#dc2626",
    }
    for algo in df_m["Algorithme"].unique():
        sub = df_m[df_m["Algorithme"] == algo].sort_values("ε_vraie (µε)")
        fig_err.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["Erreur absolue (µε)"],
                mode="lines+markers",
                name=str(algo),
                line=dict(color=palette_algo.get(str(algo), "#334155"), width=2.0),
            )
        )
    fig_err.update_layout(
        title=f"Comparaison des erreurs résiduelles |ε_mes - ε_vraie| ({mat_cible})",
        xaxis_title="Déformation vraie ε_vraie (µε)",
        yaxis_title="Erreur absolue (µε)",
        template="plotly_white",
        height=410,
    )
    return fig_calib, fig_lin, fig_err


def figure_bilan_plotly(
    bilan_circ: list[EtapeBilan],
    bilan_c5050: list[EtapeBilan],
) -> Any:
    """Compare en cascade l'évolution de la puissance (dBm) Circulateur vs 50/50."""
    if not PLOTLY_DISPONIBLE:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[e.nom_etape for e in bilan_circ],
            y=[e.puissance_dbm for e in bilan_circ],
            name="Circulateur 3 ports",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[e.nom_etape for e in bilan_c5050],
            y=[e.puissance_dbm for e in bilan_c5050],
            name="Coupleur 50/50",
            marker_color="#ea580c",
        )
    )
    fig.update_layout(
        title="Bilan de puissance étape par étape : Circulateur 3 ports vs Coupleur 50/50",
        xaxis_title="Étape de la chaîne optique",
        yaxis_title="Puissance optique (dBm)",
        barmode="group",
        template="plotly_white",
        height=450,
    )
    return fig


# ---------------------------------------------------------------------------
# Figures Matplotlib haute résolution (PNG 300 DPI & SVG + repli UI)
# ---------------------------------------------------------------------------


def figure_spectres_mpl(
    resultat: ResultatBanc,
    echelle: EchelleSpectre = "Coups CCD (ADU)",
    superposer_ideal: bool = False,
) -> matplotlib.figure.Figure:
    """Génère la figure Matplotlib haute résolution des spectres Avant/Après."""
    mode = resultat.config.optique.mode
    x_av, y_av, ylab = _extraire_ordonnees(resultat.avant, echelle, mode)
    x_ap, y_ap, _ = _extraire_ordonnees(resultat.apres, echelle, mode)

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    ax.plot(x_av, y_av, color="#1d4ed8", linewidth=1.6, label="Avant contrainte (référence)")
    ax.plot(x_ap, y_ap, color="#dc2626", linewidth=1.6, label="Après contrainte (mesuré)")

    if superposer_ideal:
        x_id_av, y_id_av = _extraire_ideal(resultat.avant, echelle, float(x_av[0]), float(x_av[-1]))
        x_id_ap, y_id_ap = _extraire_ideal(resultat.apres, echelle, float(x_ap[0]), float(x_ap[-1]))
        ax.plot(x_id_av, y_id_av, ":", color="#60a5fa", linewidth=1.1, label="Idéal optique Avant")
        ax.plot(x_id_ap, y_id_ap, ":", color="#f87171", linewidth=1.1, label="Idéal optique Après")

    lam_capt = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        ax.axvline(lam_capt, color="#dc2626", linestyle="--", linewidth=1.0, label=f"λ_B,capt = {lam_capt:.3f} nm")
    if resultat.mesures.lambda_ref_nm is not None:
        lam_ref = float(resultat.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            ax.axvline(lam_ref, color="#059669", linestyle="--", linewidth=1.0, label=f"λ_B,réf = {lam_ref:.3f} nm")

    ax.set_title(
        f"Spectres du banc optique FBG ({mode} — {resultat.constantes_materiau.nom})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Longueur d'onde λ (nm)", fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    return fig


def figure_bilan_mpl(
    bilan_circ: list[EtapeBilan],
    bilan_c5050: list[EtapeBilan],
) -> matplotlib.figure.Figure:
    """Génère la figure Matplotlib comparative Circulateur vs Coupleur 50/50."""
    n = max(len(bilan_circ), len(bilan_c5050))
    etapes = [e.nom_etape for e in bilan_circ]
    y_circ = [e.puissance_dbm for e in bilan_circ]
    y_c50 = [e.puissance_dbm for e in bilan_c5050]

    x = np.arange(len(etapes))
    largeur = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    ax.bar(x - largeur / 2, y_circ, width=largeur, color="#2563eb", label="Circulateur 3 ports")
    if len(y_c50) == n:
        ax.bar(x + largeur / 2, y_c50, width=largeur, color="#ea580c", label="Coupleur 50/50")
    ax.set_xticks(x)
    ax.set_xticklabels(etapes, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Puissance optique (dBm)", fontsize=10)
    ax.set_title("Bilan de puissance : Circulateur 3 ports vs Coupleur 50/50", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def _fig_mpl_vers_bytes(fig: matplotlib.figure.Figure, fmt: str) -> bytes:
    """Sérialise une figure Matplotlib en octets (PNG 300 DPI ou SVG) et la ferme."""
    tampon = io.BytesIO()
    fig.savefig(tampon, format=fmt, dpi=300 if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return tampon.getvalue()


def construire_exports(
    resultat: ResultatBanc,
    bilan_circ: Optional[list[EtapeBilan]] = None,
    bilan_c5050: Optional[list[EtapeBilan]] = None,
) -> dict[str, bytes]:
    """Construit le dictionnaire complet des exports CSV, Markdown, LaTeX, PNG et SVG."""
    masque = resultat.avant.mesure.masque_fenetre
    df_spec = pd.DataFrame(
        {
            "Longueur d'onde (nm)": resultat.avant.mesure.lambda_pixels_nm[masque],
            "ADU Avant contrainte": resultat.avant.mesure.adu[masque],
            "ADU Après contrainte": resultat.apres.mesure.adu[masque],
            "Puissance pixel Avant (W)": resultat.avant.mesure.puissance_pixel_w[masque],
            "Puissance pixel Après (W)": resultat.apres.mesure.puissance_pixel_w[masque],
            "Transmission normalisée Avant": (
                resultat.avant.t_norm_pixels[masque]
                if resultat.avant.t_norm_pixels is not None
                else np.nan
            ),
            "Transmission normalisée Après": (
                resultat.apres.t_norm_pixels[masque]
                if resultat.apres.t_norm_pixels is not None
                else np.nan
            ),
        }
    )

    df_valeurs = tableau_valeurs_importantes(resultat)
    df_bilan = tableau_bilan_puissance(resultat.bilan_puissance)

    if bilan_circ is None or bilan_c5050 is None:
        bilan_circ_eff = resultat.bilan_puissance
        bilan_c50_eff = resultat.bilan_puissance
    else:
        bilan_circ_eff = bilan_circ
        bilan_c50_eff = bilan_c5050

    fig_sp_png = figure_spectres_mpl(resultat, echelle="Coups CCD (ADU)", superposer_ideal=True)
    fig_sp_svg = figure_spectres_mpl(resultat, echelle="Coups CCD (ADU)", superposer_ideal=True)
    fig_bi_png = figure_bilan_mpl(bilan_circ_eff, bilan_c50_eff)
    fig_bi_svg = figure_bilan_mpl(bilan_circ_eff, bilan_c50_eff)

    return {
        "spectres_avant_apres.csv": _df_vers_csv_bytes(df_spec),
        "valeurs_importantes.csv": _df_vers_csv_bytes(df_valeurs),
        "valeurs_importantes.md": df_vers_markdown(df_valeurs).encode("utf-8"),
        "valeurs_importantes.tex": df_vers_latex(df_valeurs).encode("utf-8"),
        "bilan_puissance.csv": _df_vers_csv_bytes(df_bilan),
        "figure_spectres.png": _fig_mpl_vers_bytes(fig_sp_png, "png"),
        "figure_spectres.svg": _fig_mpl_vers_bytes(fig_sp_svg, "svg"),
        "figure_bilan.png": _fig_mpl_vers_bytes(fig_bi_png, "png"),
        "figure_bilan.svg": _fig_mpl_vers_bytes(fig_bi_svg, "svg"),
    }
