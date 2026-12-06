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
import re
from typing import Any, Mapping, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.materials import constantes, dispersion_ps_nm_km, indice_groupe
from core.thermal import biais_thermique_ue, delta_temperature
from core.types import (
    ConfigBanc,
    EchelleSpectre,
    EtapeBilan,
    ResultatBanc,
    ResultatDemodulation,
    ResultatSpectrometre,
    SpectresEtat,
)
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


_SUPERSCRIPTS_LATEX: dict[str, str] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁻": "-",
}
_SUBSCRIPTS_LATEX: dict[str, str] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
}
_MATH_CHARS_LATEX: dict[str, str] = {
    "µ": r"\mu",
    "±": r"\pm",
    "°": r"^\circ",
    "λ": r"\lambda",
    "Δ": r"\Delta",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "σ": r"\sigma",
    "α": r"\alpha",
    "η": r"\eta",
    "θ": r"\theta",
    "×": r"\times",
    "→": r"\rightarrow",
}
_TEXT_ESCAPES_LATEX: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "—": "---",
    "–": "--",
    "•": r"\textbullet{}",
}


def _echapper_latex(texte: object) -> str:
    """Échappe proprement caractères spéciaux, indices/exposants et symboles grecs pour LaTeX."""
    s = str(texte)
    sortie: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in _SUPERSCRIPTS_LATEX:
            run = []
            while i < n and s[i] in _SUPERSCRIPTS_LATEX:
                run.append(_SUPERSCRIPTS_LATEX[s[i]])
                i += 1
            sortie.append(f"$^{{{''.join(run)}}}$")
            continue
        if ch in _SUBSCRIPTS_LATEX:
            run = []
            while i < n and s[i] in _SUBSCRIPTS_LATEX:
                run.append(_SUBSCRIPTS_LATEX[s[i]])
                i += 1
            sortie.append(f"$_{{{''.join(run)}}}$")
            continue
        if ch in _MATH_CHARS_LATEX:
            sortie.append(f"${_MATH_CHARS_LATEX[ch]}$")
        elif ch in _TEXT_ESCAPES_LATEX:
            sortie.append(_TEXT_ESCAPES_LATEX[ch])
        else:
            sortie.append(ch)
        i += 1
    return re.sub(r"(?<!\\)\$\$", "", "".join(sortie))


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

    if echelle == "Puissance optique (mW)":
        return x_pix, etat.mesure.puissance_pixel_w[masque] * 1e3, "Puissance optique par pixel (mW)"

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

    if echelle == "Puissance optique (mW)":
        pas_med = float(np.median(etat.mesure.pas_local_nm[etat.mesure.masque_fenetre]))
        return x_id, dsp_w * 1e3 * pas_med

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
    """Recherche le libellé linéaire et dBm d'une étape du bilan de puissance."""
    for etape in bilan:
        if etape.nom_etape.startswith(prefixe):
            return f"{etape.puissance_mw:.4g} mW ({etape.puissance_dbm:.2f} dBm)"
    return "—"


def _puissance_etape_valeurs(bilan: list[EtapeBilan], prefixe: str) -> tuple[float, float]:
    """Retourne ``(puissance_mw, puissance_dbm)`` pour une étape du bilan."""
    for etape in bilan:
        if etape.nom_etape.startswith(prefixe):
            return float(etape.puissance_mw), float(etape.puissance_dbm)
    return float("nan"), float("nan")


def construire_schema_dot(resultat: ResultatBanc) -> str:
    """Construit la description Graphviz DOT 100 % paramétrée du banc optique actif."""
    cfg = resultat.config
    bilan = resultat.bilan_puissance
    p_sled = _puissance_etape(bilan, "Sortie SLED")
    p_voie_p = _puissance_etape(bilan, "Coupleur 90/10")
    p_mon = _puissance_etape(bilan, "Voie 10 %")
    p_spec = _puissance_etape(bilan, "Entrée spectromètre")

    pct_p = round(cfg.optique.ratio_9010 * 100.0)
    pct_m = round((1.0 - cfg.optique.ratio_9010) * 100.0)

    ref_on = cfg.thermique.ref_temp_active
    meca_on = cfg.mecanique.contrainte_active
    mode = cfg.optique.mode

    lam_ref_ap = (
        float(resultat.mesures.lambda_ref_nm.nominal_value)
        if resultat.mesures.lambda_ref_nm is not None
        and np.isfinite(float(resultat.mesures.lambda_ref_nm.nominal_value))
        else cfg.fbg_reference.lambda_b0_nm
    )
    lam_capt_ap = (
        float(resultat.mesures.lambda_capteur_nm.nominal_value)
        if np.isfinite(float(resultat.mesures.lambda_capteur_nm.nominal_value))
        else cfg.fbg_capteur.lambda_b0_nm
    )

    col_ref = "#0ea5e9" if ref_on else "#94a3b8"
    style_ref = "filled" if ref_on else "dashed,filled"
    fill_ref = "#e0f2fe" if ref_on else "#f1f5f9"
    lbl_ref = (
        f"FBG de référence T (ON)\\nλ : {cfg.fbg_reference.lambda_b0_nm:.1f} → {lam_ref_ap:.3f} nm\\n"
        f"T : {cfg.thermique.t0_c:.1f} → {cfg.thermique.t_c:.1f} °C"
        if ref_on
        else "FBG de référence T (OFF)"
    )

    col_meca = "#16a34a" if not resultat.etat_mecanique.fibre_rompue else "#dc2626"
    if not meca_on:
        col_meca = "#94a3b8"
    lbl_meca = (
        f"Dispositif mécanique (ON)\\n{cfg.mecanique.methode}\\nε = {resultat.eps_vraie_ue:+.0f} µε"
        if meca_on
        else "Dispositif mécanique (OFF)\\nε = 0 µε"
    )

    lbl_sled = (
        f"Source SLED\\nλ₀={cfg.sled.lambda0_nm:.0f} nm | Δλ={cfg.sled.fwhm_nm:.0f} nm\\n"
        f"P={cfg.sled.p0_mw:.2f} mW (dérive {cfg.sled.derive_p_pct:+.1f} %)"
    )
    lbl_coup = f"Coupleur {pct_p}/{pct_m}\\nEL={cfg.optique.el_9010_db:.2f} dB"
    lbl_mon = (
        f"Voie de référence ({pct_m} %)\\n"
        f"{'Compensation source active' if cfg.optique.normaliser_voie10 else 'Compensation source inactive'}"
    )
    lbl_capt = (
        f"FBG Capteur ({cfg.materiau.nom})\\nL={cfg.fbg_capteur.longueur_mm:.0f} mm | "
        f"δn={cfg.fbg_capteur.dn_ac * 1e5:.1f}×10⁻⁵\\n"
        f"λ_B : {cfg.fbg_capteur.lambda_b0_nm:.1f} → {lam_capt_ap:.3f} nm"
    )
    lbl_spec = (
        f"Spectromètre : {cfg.spectrometre.modele}\\n"
        f"FWHM_inst={cfg.spectrometre.fwhm_inst_nm:.2f} nm | t={cfg.spectrometre.t_int_ms:.1f} ms"
    )
    lbl_liaison = (
        f"Aller ({cfg.optique.n_conn}× {cfg.optique.il_conn_db:.2f} dB, "
        f"{cfg.fbg_capteur.l_fibre_m:.1f} m)"
    )

    lignes = [
        "digraph BancFBG {",
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        '  edge [fontname="Helvetica", fontsize=9, color="#334155"];',
        f'  sled [label="{lbl_sled}", fillcolor="#fef3c7", color="#d97706"];',
        f'  c_entree [label="{lbl_coup}", fillcolor="#ede9fe", color="#7c3aed"];',
        f'  ref [label="{lbl_ref}", style="{style_ref},rounded", fillcolor="{fill_ref}", color="{col_ref}"];',
        f'  capt [label="{lbl_capt}", fillcolor="#dcfce7", color="{col_meca}"];',
        f'  meca [label="{lbl_meca}", shape=ellipse, fillcolor="#f8fafc", color="{col_meca}"];',
        f'  spec [label="{lbl_spec}", fillcolor="#dbeafe", color="#2563eb"];',
        f'  mon [label="{lbl_mon}", fillcolor="#f3e8ff", color="#9333ea"];',
        f'  sled -> c_entree [label="{p_sled}"];',
        f'  c_entree -> mon [label="{pct_m} % : {p_mon}", style=dashed];',
        f'  meca -> capt [label="Collage {cfg.mecanique.eta_collage * 100:.0f} %", style=dotted];',
    ]

    if mode == "Réflexion":
        nom_rout = (
            f"Circulateur 3 ports\\nIL12={cfg.optique.il12_db:.1f} dB | IL23={cfg.optique.il23_db:.1f} dB\\n"
            f"ISO13={cfg.optique.iso13_db:.0f} dB"
            if cfg.optique.routage == "Circulateur 3 ports"
            else f"Coupleur 50/50\\nEL={cfg.optique.el_5050_db:.2f} dB | {cfg.optique.terminaison}"
        )
        lignes.append(f'  rout [label="{nom_rout}", fillcolor="#ffe4e6", color="#e11d48"];')
        lignes.append(f'  c_entree -> rout [label="{pct_p} % : {p_voie_p}"];')
        lignes.append(f'  rout -> ref [label="{lbl_liaison}"];')
        lignes.append(f'  ref -> capt [label="Série d={cfg.optique.d_sep_m:.2f} m"];')
        lignes.append('  capt -> rout [label="Retour réfléchi", color="#dc2626"];')
        lignes.append(f'  rout -> spec [label="{p_spec}", color="#dc2626"];')
    else:
        lignes.append(f'  c_entree -> ref [label="{pct_p} % ({lbl_liaison}) : {p_voie_p}"];')
        lignes.append(f'  ref -> capt [label="Série d={cfg.optique.d_sep_m:.2f} m"];')
        lignes.append(f'  capt -> spec [label="Transmission : {p_spec}", color="#2563eb"];')

    lignes.append("}")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Référentiel Unifié des 35 Paramètres de Résultats & Tableaux Comparatifs
# ---------------------------------------------------------------------------


def _fmt_val(val: float, dec: int = 2) -> str:
    """Formate un flottant ou renvoie '—' si non fini."""
    if not np.isfinite(val):
        return "—"
    return f"{val:.{dec}f}"


def _val_u(u: object, dec: int = 2) -> str:
    """Extrait la valeur nominale formatée d'un ``UFloat`` ou d'un scalaire."""
    if u is None:
        return "—"
    try:
        nom = float(u.nominal_value)  # type: ignore[attr-defined]
    except AttributeError:
        try:
            nom = float(u)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(u)
    return _fmt_val(nom, dec)


def _inc_u(u: object, dec: int = 2) -> str:
    """Extrait l'incertitude GUM formatée d'un ``UFloat`` (``± ...`` ou ``—``)."""
    if u is None:
        return "—"
    try:
        std = float(u.std_dev)  # type: ignore[attr-defined]
        nom = float(u.nominal_value)  # type: ignore[attr-defined]
    except AttributeError:
        return "—"
    if not np.isfinite(nom) or not np.isfinite(std) or std <= 0.0:
        return "—"
    return f"± {std:.{dec}f}"


def extraire_parametres_unifies(resultat: ResultatBanc) -> pd.DataFrame:
    """Construit le tableau unifié atomique (35 paramètres, 1 grandeur par ligne)."""
    cfg = resultat.config
    c = resultat.constantes_materiau
    m = resultat.mesures
    em = resultat.etat_mecanique

    lam_b0_arr = np.array([cfg.fbg_capteur.lambda_b0_nm], dtype=np.float64)
    n_g_b0 = float(indice_groupe(cfg.materiau, lam_b0_arr)[0])
    d_mat_b0 = float(dispersion_ps_nm_km(cfg.materiau, lam_b0_arr)[0])

    eps_ret_u = m.epsilon_comp if m.epsilon_comp is not None else m.epsilon_brute
    biais_t_app = biais_thermique_ue(c.k_t_k, c.k_eps, resultat.delta_T_vrai_c)

    p_source_mw, p_source_dbm = _puissance_etape_valeurs(resultat.bilan_puissance, "Sortie SLED")
    p_spec_mw, p_spec_dbm = _puissance_etape_valeurs(resultat.bilan_puissance, "Entrée spectromètre")
    fen_ap = resultat.apres.mesure.masque_fenetre
    i_max_adu = float(np.max(resultat.apres.mesure.adu[fen_ap]))

    fwhm_opt_note = (
        f"Init. {resultat.fwhm_opt_avant_nm:.4f} nm"
        if np.isfinite(resultat.fwhm_opt_avant_nm)
        and np.isfinite(resultat.fwhm_opt_nm)
        and abs(resultat.fwhm_opt_nm - resultat.fwhm_opt_avant_nm) > 1e-4
        else "Solveur TMM"
    )

    statut_comp = "Compensée par référence T" if m.epsilon_comp is not None else "Sans référence T (brute)"
    statut_ccd = "SATURÉ (65 535 ADU)" if resultat.apres.mesure.saturation_detectee else cfg.spectrometre.modele
    statut_tmm = "Écart < 10⁻¹²" if resultat.ecart_energie_tmm < 1e-12 else "Écart > 10⁻¹²"
    statut_on = f"{c.modele_dispersion} ({c.source_dispersion})"

    lignes: list[tuple[str, str, str, str, str, str, str]] = [
        # 1. Mesure & Température (9)
        ("1. Mesure & Température", "Déformation finale retenue", "ε_mes", _val_u(eps_ret_u, 2), _inc_u(eps_ret_u, 2), "µε", statut_comp),
        ("1. Mesure & Température", "Déformation appliquée (référence)", "ε_vraie", _fmt_val(resultat.eps_vraie_ue, 2), "—", "µε", cfg.mecanique.methode),
        ("1. Mesure & Température", "Écart absolu de mesure", "Δε", _fmt_val(m.erreur_abs_ue, 2), "—", "µε", f"Algorithme : {m.statut_ajustement}"),
        ("1. Mesure & Température", "Écart relatif de mesure", "|Δε|/|ε|", _fmt_val(m.erreur_rel_pct, 2), "—", "%", "Par rapport à ε_vraie"),
        ("1. Mesure & Température", "Déformation brute (sans référence T)", "ε_brute", _val_u(m.epsilon_brute, 2), _inc_u(m.epsilon_brute, 2), "µε", "Inclut la dérive thermique"),
        ("1. Mesure & Température", "Déformation compensée en température", "ε_comp", _val_u(m.epsilon_comp, 2), _inc_u(m.epsilon_comp, 2), "µε", "Référence T active" if m.epsilon_comp is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Variation thermique appliquée", "ΔT_vrai", f"{resultat.delta_T_vrai_c:+.2f}", "—", "°C", f"{cfg.thermique.t0_c:.1f} → {cfg.thermique.t_c:.1f} °C"),
        ("1. Mesure & Température", "Variation thermique mesurée", "ΔT_mes", _val_u(m.delta_T_mes, 2), _inc_u(m.delta_T_mes, 2), "°C", "Via FBG de référence" if m.delta_T_mes is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Dérive thermique apparente sans référence", "ε_app,T", f"{biais_t_app:+.2f}", "—", "µε", "Biais si référence T absente"),
        # 2. Métrologie spectrale (9)
        ("2. Métrologie spectrale", "Longueur d'onde initiale capteur", "λ_B,capt(0)", _val_u(m.lambda_capteur0_nm, 4), _inc_u(m.lambda_capteur0_nm, 4), "nm", "État initial"),
        ("2. Métrologie spectrale", "Longueur d'onde mesurée capteur", "λ_B,capt", _val_u(m.lambda_capteur_nm, 4), _inc_u(m.lambda_capteur_nm, 4), "nm", "État mesuré"),
        ("2. Métrologie spectrale", "Décalage spectral du capteur", "Δλ_B,capt", f"{m.delta_lambda_pm:+.2f}" if np.isfinite(m.delta_lambda_pm) else "—", "—", "pm", "Glissement de Bragg"),
        ("2. Métrologie spectrale", "Longueur d'onde mesurée FBG de référence", "λ_B,réf", _val_u(m.lambda_ref_nm, 4), _inc_u(m.lambda_ref_nm, 4), "nm", "Référence T active" if m.lambda_ref_nm is not None else "Référence T désactivée"),
        ("2. Métrologie spectrale", "Largeur optique du réseau (TMM)", "FWHM_opt", _fmt_val(resultat.fwhm_opt_nm, 4), "—", "nm", fwhm_opt_note),
        ("2. Métrologie spectrale", "Largeur du pic lu sur le détecteur", "FWHM_CCD", _fmt_val(m.fwhm_nm, 4), "—", "nm", f"LSF = {cfg.spectrometre.fwhm_inst_nm:.2f} nm"),
        ("2. Métrologie spectrale", "Qualité d'ajustement du pic", "R²", _fmt_val(m.r2, 4), "—", "—", f"Statut : {m.statut_ajustement}"),
        ("2. Métrologie spectrale", "Rapport signal sur bruit optique", "RSB", _fmt_val(m.snr_db, 2), "—", "dB", f"t_int = {cfg.spectrometre.t_int_ms:.1f} ms"),
        ("2. Métrologie spectrale", "Plus petite déformation détectable", "ε_min", _fmt_val(m.epsilon_min_ue, 2), "—", "µε", "Résolution limite GUM"),
        # 3. Chaîne optique & Détecteur (7)
        ("3. Chaîne optique & Détecteur", "Puissance optique source (linéaire)", "P_source,lin", f"{p_source_mw:.4g}" if np.isfinite(p_source_mw) else "—", "—", "mW", "Sortie SLED"),
        ("3. Chaîne optique & Détecteur", "Puissance émise par la source", "P_source", _fmt_val(p_source_dbm, 2), "—", "dBm", f"SLED {cfg.sled.p0_mw:.2f} mW"),
        ("3. Chaîne optique & Détecteur", "Puissance entrée spectromètre (linéaire)", "P_spec,lin", f"{p_spec_mw:.4g}" if np.isfinite(p_spec_mw) else "—", "—", "mW", f"{cfg.optique.mode} / {cfg.optique.routage}"),
        ("3. Chaîne optique & Détecteur", "Puissance utile entrée spectromètre", "P_spec", _fmt_val(p_spec_dbm, 2), "—", "dBm", f"{cfg.optique.mode} / {cfg.optique.routage}"),
        ("3. Chaîne optique & Détecteur", "Intensité maximale sur le CCD", "I_max", f"{i_max_adu:.0f}", "—", "ADU", statut_ccd),
        ("3. Chaîne optique & Détecteur", "Réflectivité crête du FBG capteur", "R_max", _fmt_val(resultat.r_max_fbg * 100.0, 2), "—", "%", cfg.fbg_capteur.apodisation),
        ("3. Chaîne optique & Détecteur", "Erreur numérique conservation TMM", "|R+T-1|", f"{resultat.ecart_energie_tmm:.2e}", "—", "—", statut_tmm),
        # 4. État mécanique de la fibre (4)
        ("4. État mécanique de la fibre", "Contrainte axiale dans la fibre", "σ_f", _fmt_val(em.sigma_f_mpa, 2), "—", "MPa", em.statut),
        ("4. État mécanique de la fibre", "Gradient de déformation sur le FBG", "Δε_grad", _fmt_val(em.grad_eps_ue, 2), "—", "µε", "Uniforme" if em.uniforme else "Non uniforme (chirp)"),
        ("4. État mécanique de la fibre", "Effort mécanique sur l'épreuve", "F", _fmt_val(em.force_n, 2), "—", "N", cfg.mecanique.methode),
        ("4. État mécanique de la fibre", "Marge de sécurité avant rupture", "Marge", _fmt_val(em.marge_rupture_pct, 1), "—", "%", em.statut),
        # 5. Propriétés physiques de la fibre (6)
        ("5. Propriétés physiques de la fibre", "Indice effectif du mode guidé", "n_eff", f"{c.n_eff_850:.5f}", "—", "—", statut_on),
        ("5. Propriétés physiques de la fibre", "Indice de groupe chromatique", "n_g", f"{n_g_b0:.5f}", "—", "—", f"À {cfg.fbg_capteur.lambda_b0_nm:.1f} nm"),
        ("5. Propriétés physiques de la fibre", "Dispersion chromatique matériau", "D_mat", f"{d_mat_b0:+.1f}", "—", "ps/(nm·km)", c.nom),
        ("5. Propriétés physiques de la fibre", "Ouverture numérique de la fibre", "ON", f"{c.ouverture_numerique:.3f}", "—", "—", f"θ_acc = {c.theta_acc_deg:.1f}°"),
        ("5. Propriétés physiques de la fibre", "Sensibilité mécanique du FBG", "S_ε", f"{c.s_eps_pm_ue:.4f}", "—", "pm/µε", f"k_ε = {c.k_eps:.4f}"),
        ("5. Propriétés physiques de la fibre", "Sensibilité thermique du FBG", "S_T", f"{c.s_t_pm_k:+.3f}", "—", "pm/K", f"dn/dT = {c.dndt_k * 1e6:+.1f}×10⁻⁶ /K"),
    ]
    return pd.DataFrame(
        lignes,
        columns=["Catégorie", "Paramètre", "Symbole", "Valeur", "Incertitude GUM", "Unité", "Statut / Interprétation"],
    )


def extraire_parametres_unifies_experimental(
    spec_apres: ResultatSpectrometre,
    res_demod: ResultatDemodulation,
    config: ConfigBanc,
    spec_avant: Optional[ResultatSpectrometre] = None,
    eps_ref_ue: Optional[float] = None,
    delta_t_ref_c: Optional[float] = None,
) -> pd.DataFrame:
    """Construit le tableau unifié de 35 paramètres pour une mesure expérimentale CSV/TXT."""
    c = constantes(config.materiau, lambda_b0_nm=config.fbg_capteur.lambda_b0_nm)
    lam_b0_arr = np.array([config.fbg_capteur.lambda_b0_nm], dtype=np.float64)
    n_g_b0 = float(indice_groupe(config.materiau, lam_b0_arr)[0])
    d_mat_b0 = float(dispersion_ps_nm_km(config.materiau, lam_b0_arr)[0])

    m = res_demod
    eps_ret_u = m.epsilon_comp if m.epsilon_comp is not None else m.epsilon_brute
    try:
        eps_ret_nom = float(eps_ret_u.nominal_value)  # type: ignore[attr-defined]
    except AttributeError:
        eps_ret_nom = float("nan")

    if eps_ref_ue is not None and np.isfinite(eps_ret_nom):
        err_abs = eps_ret_nom - float(eps_ref_ue)
        err_rel = (abs(err_abs) / abs(eps_ref_ue) * 100.0) if abs(eps_ref_ue) > 1e-6 else 0.0
    else:
        err_abs = float("nan")
        err_rel = float("nan")

    dt_ref_eff = delta_t_ref_c if delta_t_ref_c is not None else delta_temperature(config.thermique)
    biais_t_app = biais_thermique_ue(c.k_t_k, c.k_eps, dt_ref_eff)

    fen_ap = spec_apres.masque_fenetre
    i_max_adu = float(np.max(spec_apres.adu[fen_ap])) if np.any(fen_ap) else float(np.max(spec_apres.adu))

    sigma_f_mpa = c.e_f_gpa * 1e3 * (eps_ret_nom * 1e-6) if np.isfinite(eps_ret_nom) else float("nan")
    marge_pct = (
        max(0.0, (1.0 - abs(eps_ret_nom) / max(c.seuil_rupture_ue, 1.0)) * 100.0)
        if np.isfinite(eps_ret_nom)
        else float("nan")
    )
    statut_comp = "Compensée par référence T" if m.epsilon_comp is not None else "Sans référence T (brute)"
    src_avant = "Spectre Avant importé" if spec_avant is not None else "Référence synthétique ε=0"

    lignes: list[tuple[str, str, str, str, str, str, str]] = [
        ("1. Mesure & Température", "Déformation finale retenue", "ε_mes", _val_u(eps_ret_u, 2), _inc_u(eps_ret_u, 2), "µε", statut_comp),
        ("1. Mesure & Température", "Déformation appliquée (référence)", "ε_vraie", _fmt_val(eps_ref_ue, 2) if eps_ref_ue is not None else "—", "—", "µε", "Référence utilisateur" if eps_ref_ue is not None else "Mesure expérimentale"),
        ("1. Mesure & Température", "Écart absolu de mesure", "Δε", _fmt_val(err_abs, 2), "—", "µε", f"Algorithme : {m.statut_ajustement}"),
        ("1. Mesure & Température", "Écart relatif de mesure", "|Δε|/|ε|", _fmt_val(err_rel, 2), "—", "%", "Par rapport à la référence" if eps_ref_ue is not None else "Non renseigné"),
        ("1. Mesure & Température", "Déformation brute (sans référence T)", "ε_brute", _val_u(m.epsilon_brute, 2), _inc_u(m.epsilon_brute, 2), "µε", "Inclut la dérive thermique"),
        ("1. Mesure & Température", "Déformation compensée en température", "ε_comp", _val_u(m.epsilon_comp, 2), _inc_u(m.epsilon_comp, 2), "µε", "Référence T active" if m.epsilon_comp is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Variation thermique appliquée", "ΔT_vrai", f"{dt_ref_eff:+.2f}" if delta_t_ref_c is not None else "—", "—", "°C", "Référence utilisateur" if delta_t_ref_c is not None else "Mesure expérimentale"),
        ("1. Mesure & Température", "Variation thermique mesurée", "ΔT_mes", _val_u(m.delta_T_mes, 2), _inc_u(m.delta_T_mes, 2), "°C", "Via FBG de référence" if m.delta_T_mes is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Dérive thermique apparente sans référence", "ε_app,T", f"{biais_t_app:+.2f}" if delta_t_ref_c is not None else "—", "—", "µε", "Biais estimé" if delta_t_ref_c is not None else "Mesure expérimentale"),
        ("2. Métrologie spectrale", "Longueur d'onde initiale capteur", "λ_B,capt(0)", _val_u(m.lambda_capteur0_nm, 4), _inc_u(m.lambda_capteur0_nm, 4), "nm", src_avant),
        ("2. Métrologie spectrale", "Longueur d'onde mesurée capteur", "λ_B,capt", _val_u(m.lambda_capteur_nm, 4), _inc_u(m.lambda_capteur_nm, 4), "nm", "Spectre Après importé"),
        ("2. Métrologie spectrale", "Décalage spectral du capteur", "Δλ_B,capt", f"{m.delta_lambda_pm:+.2f}" if np.isfinite(m.delta_lambda_pm) else "—", "—", "pm", "Glissement mesuré"),
        ("2. Métrologie spectrale", "Longueur d'onde mesurée FBG de référence", "λ_B,réf", _val_u(m.lambda_ref_nm, 4), _inc_u(m.lambda_ref_nm, 4), "nm", "Référence T active" if m.lambda_ref_nm is not None else "Référence T désactivée"),
        ("2. Métrologie spectrale", "Largeur optique du réseau (TMM)", "FWHM_opt", "—", "—", "nm", "Mesure directe (non déconvoluée)"),
        ("2. Métrologie spectrale", "Largeur du pic lu sur le détecteur", "FWHM_CCD", _fmt_val(m.fwhm_nm, 4), "—", "nm", "Largeur mesurée"),
        ("2. Métrologie spectrale", "Qualité d'ajustement du pic", "R²", _fmt_val(m.r2, 4), "—", "—", f"Statut : {m.statut_ajustement}"),
        ("2. Métrologie spectrale", "Rapport signal sur bruit optique", "RSB", _fmt_val(m.snr_db, 2), "—", "dB", "Estimé sur le spectre importé"),
        ("2. Métrologie spectrale", "Plus petite déformation détectable", "ε_min", _fmt_val(m.epsilon_min_ue, 2), "—", "µε", "Résolution limite GUM"),
        ("3. Chaîne optique & Détecteur", "Puissance optique source (linéaire)", "P_source,lin", "—", "—", "mW", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Puissance émise par la source", "P_source", "—", "—", "dBm", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Puissance entrée spectromètre (linéaire)", "P_spec,lin", "—", "—", "mW", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Puissance utile entrée spectromètre", "P_spec", "—", "—", "dBm", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Intensité maximale sur le CCD", "I_max", f"{i_max_adu:.1f}", "—", "ADU", "SATURÉ (65 535 ADU)" if spec_apres.saturation_detectee else "Spectre importé"),
        ("3. Chaîne optique & Détecteur", "Réflectivité crête du FBG capteur", "R_max", "—", "—", "%", "Mesure directe"),
        ("3. Chaîne optique & Détecteur", "Erreur numérique conservation TMM", "|R+T-1|", "—", "—", "—", "Non applicable (données réelles)"),
        ("4. État mécanique de la fibre", "Contrainte axiale dans la fibre", "σ_f", _fmt_val(sigma_f_mpa, 2), "—", "MPa", "Déduite de ε_mes"),
        ("4. État mécanique de la fibre", "Gradient de déformation sur le FBG", "Δε_grad", "—", "—", "µε", "Mesure ponctuelle"),
        ("4. État mécanique de la fibre", "Effort mécanique sur l'épreuve", "F", "—", "—", "N", "Mesure expérimentale"),
        ("4. État mécanique de la fibre", "Marge de sécurité avant rupture", "Marge", _fmt_val(marge_pct, 1), "—", "%", "Déduite de ε_mes"),
        ("5. Propriétés physiques de la fibre", "Indice effectif du mode guidé", "n_eff", f"{c.n_eff_850:.5f}", "—", "—", f"{c.modele_dispersion} ({c.source_dispersion})"),
        ("5. Propriétés physiques de la fibre", "Indice de groupe chromatique", "n_g", f"{n_g_b0:.5f}", "—", "—", f"À {config.fbg_capteur.lambda_b0_nm:.1f} nm"),
        ("5. Propriétés physiques de la fibre", "Dispersion chromatique matériau", "D_mat", f"{d_mat_b0:+.1f}", "—", "ps/(nm·km)", c.nom),
        ("5. Propriétés physiques de la fibre", "Ouverture numérique de la fibre", "ON", f"{c.ouverture_numerique:.3f}", "—", "—", f"θ_acc = {c.theta_acc_deg:.1f}°"),
        ("5. Propriétés physiques de la fibre", "Sensibilité mécanique du FBG", "S_ε", f"{c.s_eps_pm_ue:.4f}", "—", "pm/µε", f"k_ε = {c.k_eps:.4f}"),
        ("5. Propriétés physiques de la fibre", "Sensibilité thermique du FBG", "S_T", f"{c.s_t_pm_k:+.3f}", "—", "pm/K", f"dn/dT = {c.dndt_k * 1e6:+.1f}×10⁻⁶ /K"),
    ]
    return pd.DataFrame(
        lignes,
        columns=["Catégorie", "Paramètre", "Symbole", "Valeur", "Incertitude GUM", "Unité", "Statut / Interprétation"],
    )


def construire_tableau_comparatif_unifie(
    tableaux: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Assemble côte à côte plusieurs tableaux unifiés (35 paramètres identiques)."""
    if not tableaux:
        return pd.DataFrame()
    noms = list(tableaux.keys())
    base = tableaux[noms[0]][["Catégorie", "Paramètre", "Symbole", "Unité"]].copy()
    for nom in noms:
        df_c = tableaux[nom]
        col_vals: list[str] = []
        for _, row in df_c.iterrows():
            val = str(row["Valeur"])
            inc = str(row["Incertitude GUM"])
            if inc not in ("—", "", "nan", "None") and val not in ("—", "NaN"):
                col_vals.append(f"{val} {inc}")
            else:
                col_vals.append(val)
        base[nom] = col_vals
    return base


def tableau_valeurs_importantes(resultat: ResultatBanc) -> pd.DataFrame:
    """Retourne le référentiel unifié des 35 paramètres de résultats du banc."""
    return extraire_parametres_unifies(resultat)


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
    """Compare Silice vs PMMA (référence T active/inactive) sur les 35 paramètres unifiés."""
    return construire_tableau_comparatif_unifie(
        {
            "Silice (Référence T active)": extraire_parametres_unifies(res_silice),
            "PMMA (Référence T active)": extraire_parametres_unifies(res_pmma),
            "Silice (Sans référence T)": extraire_parametres_unifies(res_silice_off),
            "PMMA (Sans référence T)": extraire_parametres_unifies(res_pmma_off),
        }
    )


# ---------------------------------------------------------------------------
# Figures Plotly (avec repli Matplotlib si Plotly indisponible)
# ---------------------------------------------------------------------------


def figure_spectres_plotly(
    resultat: ResultatBanc,
    echelle: EchelleSpectre = "Coups CCD (ADU)",
    superposer_ideal: bool = False,
    afficher_difference: bool = False,
) -> Any:
    """Trace les spectres Avant vs Après contrainte avec marqueurs Bragg et résidu optionnel."""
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
            name="Avant sollicitation (référence)",
            line=dict(color="#0072B2", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_ap,
            y=y_ap,
            mode="lines",
            name="Après sollicitation (mesuré)",
            line=dict(color="#D55E00", width=2.0),
        )
    )

    if afficher_difference and x_av.size == x_ap.size:
        fig.add_trace(
            go.Scatter(
                x=x_ap,
                y=y_ap - y_av,
                mode="lines",
                name="Différence (Après − Avant)",
                line=dict(color="#009E73", width=1.6, dash="dot"),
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
                name="Réponse optique pure Avant (TMM)",
                line=dict(color="#60a5fa", width=1.2, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_id_ap,
                y=y_id_ap,
                mode="lines",
                name="Réponse optique pure Après (TMM)",
                line=dict(color="#f87171", width=1.2, dash="dot"),
            )
        )

    lam_capt = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        fig.add_vline(
            x=lam_capt,
            line_dash="dash",
            line_color="#D55E00",
            annotation_text=f"λ_B,capt = {lam_capt:.3f} nm",
            annotation_position="top right",
        )
    if resultat.mesures.lambda_ref_nm is not None:
        lam_ref = float(resultat.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            fig.add_vline(
                x=lam_ref,
                line_dash="dash",
                line_color="#009E73",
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


def figure_comparaison_spectres_multiples_plotly(
    courbes: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]],
    titre: str,
    ylab: str,
) -> Any:
    """Superpose un nombre quelconque de spectres issus de configurations différentes."""
    if not PLOTLY_DISPONIBLE:
        return None
    palette = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#334155"]
    fig = go.Figure()
    for idx, (nom, x, y) in enumerate(courbes):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=nom,
                line=dict(color=palette[idx % len(palette)], width=2.0),
            )
        )
    fig.update_layout(
        title=titre,
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title=ylab,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=450,
    )
    return fig


def figure_comparaison_materiaux_plotly(
    res_silice: ResultatBanc,
    res_pmma: ResultatBanc,
    echelle: EchelleSpectre = "Coups CCD (ADU)",
) -> Any:
    """Superpose les spectres Avant/Après pour la Silice et le PMMA."""
    if not PLOTLY_DISPONIBLE:
        return None
    mode = res_silice.config.optique.mode
    fig = go.Figure()
    ylab = "Intensité CCD (ADU)"
    for res, prefixe, col_av, col_ap in (
        (res_silice, "Silice", "#7dd3fc", "#0072B2"),
        (res_pmma, "PMMA", "#fdba74", "#D55E00"),
    ):
        x_av, y_av, ylab = _extraire_ordonnees(res.avant, echelle, mode)
        x_ap, y_ap, _ = _extraire_ordonnees(res.apres, echelle, mode)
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


def figure_spectre_experimental_plotly(
    spec_apres: ResultatSpectrometre,
    res_demod: ResultatDemodulation,
    spec_avant: Optional[ResultatSpectrometre] = None,
) -> Any:
    """Trace les spectres expérimentaux importés et les marqueurs Bragg démodulés."""
    if not PLOTLY_DISPONIBLE:
        return None
    fig = go.Figure()
    if spec_avant is not None:
        m_av = spec_avant.masque_fenetre
        fig.add_trace(
            go.Scatter(
                x=spec_avant.lambda_pixels_nm[m_av],
                y=spec_avant.adu[m_av],
                mode="lines",
                name="Spectre expérimental Avant",
                line=dict(color="#0072B2", width=1.8, dash="dash"),
            )
        )
    m_ap = spec_apres.masque_fenetre
    fig.add_trace(
        go.Scatter(
            x=spec_apres.lambda_pixels_nm[m_ap],
            y=spec_apres.adu[m_ap],
            mode="lines",
            name="Spectre expérimental Après",
            line=dict(color="#D55E00", width=2.2),
        )
    )
    lam_capt = float(res_demod.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        fig.add_vline(
            x=lam_capt,
            line_dash="dash",
            line_color="#D55E00",
            annotation_text=f"λ_B,capt = {lam_capt:.3f} nm",
            annotation_position="top right",
        )
    if res_demod.lambda_ref_nm is not None:
        lam_ref = float(res_demod.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            fig.add_vline(
                x=lam_ref,
                line_dash="dash",
                line_color="#009E73",
                annotation_text=f"λ_B,réf = {lam_ref:.3f} nm",
                annotation_position="top left",
            )
    fig.update_layout(
        title="Analyse du spectre expérimental importé",
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title="Signal mesuré (ADU ou u.a.)",
        template="plotly_white",
        hovermode="x unified",
        height=440,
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
    couleurs_mat = {"Silice": "#0072B2", "PMMA": "#D55E00"}
    a_incert = "Incertitude u_ε (µε)" in df_act.columns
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
        err_kw: dict[str, Any] = {}
        if a_incert:
            err_kw["error_y"] = dict(
                type="data",
                array=sub["Incertitude u_ε (µε)"].fillna(0.0),
                visible=True,
                thickness=1.2,
            )
        fig_lin.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["ε_mesurée (µε)"],
                mode="lines+markers",
                name=f"Mesurée ({mat})",
                line=dict(color=col, width=2.2),
                **err_kw,
            )
        )

    eps_min = float(df_act["ε_vraie (µε)"].min()) if not df_act.empty else 0.0
    eps_max = float(df_act["ε_vraie (µε)"].max()) if not df_act.empty else 1000.0
    fig_lin.add_trace(
        go.Scatter(
            x=[eps_min, eps_max],
            y=[eps_min, eps_max],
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
        title=f"Courbe de linéarité ε_mesurée ± u_GUM vs ε_vraie — {methode_active}",
        xaxis_title="Déformation vraie ε_vraie (µε)",
        yaxis_title="Déformation mesurée ε_mes (µε)",
        template="plotly_white",
        height=390,
    )

    # Erreur résiduelle des 4 algorithmes (palette Okabe-Ito daltonien-compatible)
    mat_cible = "Silice" if "Silice" in df["Matériau"].values else str(df["Matériau"].iloc[0])
    df_m = df[df["Matériau"] == mat_cible]
    fig_err = go.Figure()
    palette_algo = {
        "Maximum brut": "#64748b",
        "Interpolation parabolique": "#E69F00",
        "Centroïde pondéré": "#009E73",
        "Ajustement Gaussien (lmfit)": "#D55E00",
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


def _nom_canonique_etape(nom: str) -> str:
    """Aligne les libellés Circulateur et Coupleur 50/50 sur des étapes canoniques."""
    if nom.startswith("Circulateur (Port 1") or nom.startswith("Coupleur 50/50 (aller)"):
        return "Routage aller"
    if nom.startswith("Circulateur (Port 2") or nom.startswith("Coupleur 50/50 (retour)"):
        return "Routage retour"
    if nom.startswith("Connecteurs aller"):
        return "Connecteurs aller"
    if nom.startswith("Fibre liaison aller"):
        return "Fibre liaison aller"
    if nom.startswith("Fond de fuite") or nom.startswith("Rétro-réflexion"):
        return "Fond parasite (fuite / RL)"
    if nom.startswith("Voie 10 %"):
        return "Voie 10 % (moniteur)"
    return nom


def _aligner_bilans_routage(
    bilan_circ: list[EtapeBilan],
    bilan_c5050: list[EtapeBilan],
) -> tuple[list[str], list[float], list[float]]:
    """Aligne étape par étape les niveaux dBm du circulateur et du coupleur 50/50."""
    map_circ = {_nom_canonique_etape(e.nom_etape): e.puissance_dbm for e in bilan_circ}
    map_c50 = {_nom_canonique_etape(e.nom_etape): e.puissance_dbm for e in bilan_c5050}
    ordre_etapes = [_nom_canonique_etape(e.nom_etape) for e in bilan_circ]
    for e in bilan_c5050:
        nom_c = _nom_canonique_etape(e.nom_etape)
        if nom_c not in ordre_etapes:
            ordre_etapes.append(nom_c)
    y_circ = [map_circ.get(et, float("nan")) for et in ordre_etapes]
    y_c50 = [map_c50.get(et, float("nan")) for et in ordre_etapes]
    return ordre_etapes, y_circ, y_c50


def figure_bilan_plotly(
    bilan_circ: list[EtapeBilan],
    bilan_c5050: list[EtapeBilan],
) -> Any:
    """Compare en cascade l'évolution de la puissance (dBm) Circulateur vs 50/50."""
    if not PLOTLY_DISPONIBLE:
        return None
    etapes, y_circ, y_c50 = _aligner_bilans_routage(bilan_circ, bilan_c5050)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=etapes,
            y=y_circ,
            name="Circulateur 3 ports",
            marker_color="#0072B2",
        )
    )
    fig.add_trace(
        go.Bar(
            x=etapes,
            y=y_c50,
            name="Coupleur 50/50",
            marker_color="#D55E00",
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
    etapes, y_circ, y_c50 = _aligner_bilans_routage(bilan_circ, bilan_c5050)

    x = np.arange(len(etapes))
    largeur = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    ax.bar(x - largeur / 2, y_circ, width=largeur, color="#0072B2", label="Circulateur 3 ports")
    ax.bar(x + largeur / 2, y_c50, width=largeur, color="#D55E00", label="Coupleur 50/50")
    ax.set_xticks(x)
    ax.set_xticklabels(etapes, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Puissance optique (dBm)", fontsize=10)
    ax.set_title("Bilan de puissance : Circulateur 3 ports vs Coupleur 50/50", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def _fig_mpl_vers_png_et_svg(fig: matplotlib.figure.Figure) -> tuple[bytes, bytes]:
    """Sérialise une figure Matplotlib en PNG (300 DPI) et SVG en un seul rendu."""
    tampon_png = io.BytesIO()
    fig.savefig(tampon_png, format="png", dpi=300, bbox_inches="tight")
    tampon_svg = io.BytesIO()
    fig.savefig(tampon_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    return tampon_png.getvalue(), tampon_svg.getvalue()


def construire_exports_tabulaires(resultat: ResultatBanc) -> dict[str, bytes]:
    """Construit uniquement les 5 exports tabulaires rapides (CSV, Markdown, LaTeX)."""
    masque = resultat.avant.mesure.masque_fenetre
    df_spec = pd.DataFrame(
        {
            "Longueur d'onde (nm)": resultat.avant.mesure.lambda_pixels_nm[masque],
            "Puissance Avant (mW/px)": resultat.avant.mesure.puissance_pixel_w[masque] * 1e3,
            "Puissance Après (mW/px)": resultat.apres.mesure.puissance_pixel_w[masque] * 1e3,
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

    return {
        "spectres_avant_apres.csv": _df_vers_csv_bytes(df_spec),
        "valeurs_importantes.csv": _df_vers_csv_bytes(df_valeurs),
        "valeurs_importantes.md": df_vers_markdown(df_valeurs).encode("utf-8"),
        "valeurs_importantes.tex": df_vers_latex(df_valeurs).encode("utf-8"),
        "bilan_puissance.csv": _df_vers_csv_bytes(df_bilan),
    }


def construire_exports(
    resultat: ResultatBanc,
    bilan_circ: Optional[list[EtapeBilan]] = None,
    bilan_c5050: Optional[list[EtapeBilan]] = None,
) -> dict[str, bytes]:
    """Construit le dictionnaire complet des exports CSV, Markdown, LaTeX, PNG et SVG."""
    exports = construire_exports_tabulaires(resultat)

    if bilan_circ is None or bilan_c5050 is None:
        bilan_circ_eff = resultat.bilan_puissance
        bilan_c50_eff = resultat.bilan_puissance
    else:
        bilan_circ_eff = bilan_circ
        bilan_c50_eff = bilan_c5050

    fig_sp = figure_spectres_mpl(resultat, echelle="Coups CCD (ADU)", superposer_ideal=True)
    fig_bi = figure_bilan_mpl(bilan_circ_eff, bilan_c50_eff)
    sp_png, sp_svg = _fig_mpl_vers_png_et_svg(fig_sp)
    bi_png, bi_svg = _fig_mpl_vers_png_et_svg(fig_bi)

    exports.update(
        {
            "figure_spectres.png": sp_png,
            "figure_spectres.svg": sp_svg,
            "figure_bilan.png": bi_png,
            "figure_bilan.svg": bi_svg,
        }
    )
    return exports
