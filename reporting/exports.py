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
        return x_pix, etat.mesure.adu[masque], "Signal du convertisseur 16 bits (coups)"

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

    col_ref = "#374151" if ref_on else "#9ca3af"
    style_ref = "filled" if ref_on else "dashed,filled"
    fill_ref = "#f3f4f6" if ref_on else "#f9fafb"
    lbl_ref = (
        f"FBG de référence T (ON)\\nλ : {cfg.fbg_reference.lambda_b0_nm:.1f} → {lam_ref_ap:.3f} nm\\n"
        f"T : {cfg.thermique.t0_c:.1f} → {cfg.thermique.t_c:.1f} °C"
        if ref_on
        else "FBG de référence T (OFF)"
    )

    col_meca = "#111827" if meca_on else "#9ca3af"
    style_meca = "filled,bold" if resultat.etat_mecanique.fibre_rompue else ("filled" if meca_on else "dashed,filled")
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
        '  node [shape=box, style="rounded,filled", fontname="Times New Roman, serif", fontsize=10, fontcolor="#111827"];',
        '  edge [fontname="Times New Roman, serif", fontsize=9, color="#111827", fontcolor="#111827"];',
        f'  sled [label="{lbl_sled}", fillcolor="#ffffff", color="#111827"];',
        f'  c_entree [label="{lbl_coup}", fillcolor="#ffffff", color="#111827"];',
        f'  ref [label="{lbl_ref}", style="{style_ref},rounded", fillcolor="{fill_ref}", color="{col_ref}"];',
        f'  capt [label="{lbl_capt}", fillcolor="#ffffff", color="{col_meca}"];',
        f'  meca [label="{lbl_meca}", shape=ellipse, style="{style_meca}", fillcolor="#f3f4f6", color="{col_meca}"];',
        f'  spec [label="{lbl_spec}", fillcolor="#ffffff", color="#111827"];',
        f'  mon [label="{lbl_mon}", fillcolor="#f3f4f6", color="#374151"];',
        f'  sled -> c_entree [label="{p_sled}"];',
        f'  c_entree -> mon [label="{pct_m} % : {p_mon}", style=dashed, color="#4b5563"];',
        f'  meca -> capt [label="Collage {cfg.mecanique.eta_collage * 100:.0f} %", style=dotted, color="#4b5563"];',
    ]

    if mode == "Réflexion":
        nom_rout = (
            f"Circulateur 3 ports\\nIL12={cfg.optique.il12_db:.1f} dB | IL23={cfg.optique.il23_db:.1f} dB\\n"
            f"ISO13={cfg.optique.iso13_db:.0f} dB"
            if cfg.optique.routage == "Circulateur 3 ports"
            else f"Coupleur 50/50\\nEL={cfg.optique.el_5050_db:.2f} dB | {cfg.optique.terminaison}"
        )
        lignes.append(f'  rout [label="{nom_rout}", fillcolor="#ffffff", color="#111827"];')
        lignes.append(f'  c_entree -> rout [label="{pct_p} % : {p_voie_p}"];')
        lignes.append(f'  rout -> ref [label="{lbl_liaison}"];')
        lignes.append(f'  ref -> capt [label="Série d={cfg.optique.d_sep_m:.2f} m"];')
        lignes.append('  capt -> rout [label="Retour réfléchi", style=dashed, color="#4b5563"];')
        lignes.append(f'  rout -> spec [label="{p_spec}", color="#111827", penwidth=1.4];')
    else:
        lignes.append(f'  c_entree -> ref [label="{pct_p} % ({lbl_liaison}) : {p_voie_p}"];')
        lignes.append(f'  ref -> capt [label="Série d={cfg.optique.d_sep_m:.2f} m"];')
        lignes.append(f'  capt -> spec [label="Transmission : {p_spec}", color="#111827", penwidth=1.4];')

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

    statut_comp = "Avec réseau de référence T" if m.epsilon_comp is not None else "Sans réseau de référence T"
    statut_ccd = "SATURÉ (65 535 coups)" if resultat.apres.mesure.saturation_detectee else cfg.spectrometre.modele
    statut_tmm = "Écart < 10⁻¹²" if resultat.ecart_energie_tmm < 1e-12 else "Écart > 10⁻¹²"
    statut_on = f"{c.modele_dispersion} ({c.source_dispersion})"

    lignes: list[tuple[str, str, str, str, str, str, str]] = [
        # 1. Mesure & Température (9)
        ("1. Mesure & Température", "Déformation mesurée", "ε_mes", _val_u(eps_ret_u, 2), _inc_u(eps_ret_u, 2), "µε", statut_comp),
        ("1. Mesure & Température", "Déformation appliquée", "ε_app", _fmt_val(resultat.eps_vraie_ue, 2), "—", "µε", cfg.mecanique.methode),
        ("1. Mesure & Température", "Écart de mesure", "Δε", _fmt_val(m.erreur_abs_ue, 2), "—", "µε", f"Méthode : {m.statut_ajustement}"),
        ("1. Mesure & Température", "Écart relatif", "|Δε|/|ε|", _fmt_val(m.erreur_rel_pct, 2), "—", "%", "Par rapport à ε_app"),
        ("1. Mesure & Température", "Déformation sans correction thermique", "ε_brute", _val_u(m.epsilon_brute, 2), _inc_u(m.epsilon_brute, 2), "µε", "Inclut la dérive thermique"),
        ("1. Mesure & Température", "Déformation avec correction thermique", "ε_comp", _val_u(m.epsilon_comp, 2), _inc_u(m.epsilon_comp, 2), "µε", "Référence T active" if m.epsilon_comp is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Écart de température appliqué", "ΔT_app", f"{resultat.delta_T_vrai_c:+.2f}", "—", "°C", f"{cfg.thermique.t0_c:.1f} → {cfg.thermique.t_c:.1f} °C"),
        ("1. Mesure & Température", "Écart de température mesuré", "ΔT_mes", _val_u(m.delta_T_mes, 2), _inc_u(m.delta_T_mes, 2), "°C", "Via FBG de référence" if m.delta_T_mes is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Biais thermique sans réseau de référence", "ε_app,T", f"{biais_t_app:+.2f}", "—", "µε", "Biais si référence T absente"),
        # 2. Métrologie spectrale (9)
        ("2. Métrologie spectrale", "Longueur d'onde initiale du capteur", "λ_B,capt(0)", _val_u(m.lambda_capteur0_nm, 4), _inc_u(m.lambda_capteur0_nm, 4), "nm", "État initial"),
        ("2. Métrologie spectrale", "Longueur d'onde du capteur sous charge", "λ_B,capt", _val_u(m.lambda_capteur_nm, 4), _inc_u(m.lambda_capteur_nm, 4), "nm", "État sous charge"),
        ("2. Métrologie spectrale", "Décalage spectral du capteur", "Δλ_B,capt", f"{m.delta_lambda_pm:+.2f}" if np.isfinite(m.delta_lambda_pm) else "—", "—", "pm", "Glissement de Bragg"),
        ("2. Métrologie spectrale", "Longueur d'onde du réseau de référence", "λ_B,réf", _val_u(m.lambda_ref_nm, 4), _inc_u(m.lambda_ref_nm, 4), "nm", "Référence T active" if m.lambda_ref_nm is not None else "Référence T désactivée"),
        ("2. Métrologie spectrale", "Largeur optique du réseau", "FWHM_opt", _fmt_val(resultat.fwhm_opt_nm, 4), "—", "nm", fwhm_opt_note),
        ("2. Métrologie spectrale", "Largeur du pic sur le spectromètre", "FWHM_mes", _fmt_val(m.fwhm_nm, 4), "—", "nm", f"Fente {cfg.spectrometre.fwhm_inst_nm:.2f} nm"),
        ("2. Métrologie spectrale", "Qualité de l'ajustement R²", "R²", _fmt_val(m.r2, 4), "—", "—", f"Statut : {m.statut_ajustement}"),
        ("2. Métrologie spectrale", "Rapport signal sur bruit", "RSB", _fmt_val(m.snr_db, 2), "—", "dB", f"t_int = {cfg.spectrometre.t_int_ms:.1f} ms"),
        ("2. Métrologie spectrale", "Seuil de détection en déformation", "ε_min", _fmt_val(m.epsilon_min_ue, 2), "—", "µε", "Limite liée au bruit et aux pixels"),
        # 3. Chaîne optique & Détecteur (7)
        ("3. Chaîne optique & Détecteur", "Puissance émise par la source", "P_source", f"{p_source_mw:.4g}" if np.isfinite(p_source_mw) else "—", "—", "mW", "Sortie SLED"),
        ("3. Chaîne optique & Détecteur", "Niveau émis par la source", "P_source,dBm", _fmt_val(p_source_dbm, 2), "—", "dBm", f"SLED {cfg.sled.p0_mw:.2f} mW"),
        ("3. Chaîne optique & Détecteur", "Puissance reçue au spectromètre", "P_reçue", f"{p_spec_mw:.4g}" if np.isfinite(p_spec_mw) else "—", "—", "mW", f"{cfg.optique.mode}, {cfg.optique.routage}"),
        ("3. Chaîne optique & Détecteur", "Niveau reçu au spectromètre", "P_reçue,dBm", _fmt_val(p_spec_dbm, 2), "—", "dBm", f"{cfg.optique.mode}, {cfg.optique.routage}"),
        ("3. Chaîne optique & Détecteur", "Niveau maximal du convertisseur 16 bits", "I_max", f"{i_max_adu:.0f}", "—", "coups", statut_ccd),
        ("3. Chaîne optique & Détecteur", "Réflectivité maximale du réseau", "R_max", _fmt_val(resultat.r_max_fbg * 100.0, 2), "—", "%", cfg.fbg_capteur.apodisation),
        ("3. Chaîne optique & Détecteur", "Bilan d'énergie optique R + T - 1", "|R+T-1|", f"{resultat.ecart_energie_tmm:.2e}", "—", "—", statut_tmm),
        # 4. État mécanique de la fibre (4)
        ("4. État mécanique de la fibre", "Contrainte axiale dans la fibre", "σ_f", _fmt_val(em.sigma_f_mpa, 2), "—", "MPa", em.statut),
        ("4. État mécanique de la fibre", "Gradient de déformation sur le réseau", "Δε_grad", _fmt_val(em.grad_eps_ue, 2), "—", "µε", "Uniforme" if em.uniforme else "Non uniforme (chirp)"),
        ("4. État mécanique de la fibre", "Effort mécanique appliqué", "F", _fmt_val(em.force_n, 2), "—", "N", cfg.mecanique.methode),
        ("4. État mécanique de la fibre", "Marge avant rupture de la fibre", "Marge", _fmt_val(em.marge_rupture_pct, 1), "—", "%", em.statut),
        # 5. Propriétés physiques de la fibre (6)
        ("5. Propriétés physiques de la fibre", "Indice effectif guidé", "n_eff", f"{c.n_eff_850:.5f}", "—", "—", statut_on),
        ("5. Propriétés physiques de la fibre", "Indice de groupe", "n_g", f"{n_g_b0:.5f}", "—", "—", f"À {cfg.fbg_capteur.lambda_b0_nm:.1f} nm"),
        ("5. Propriétés physiques de la fibre", "Dispersion chromatique du matériau", "D_mat", f"{d_mat_b0:+.1f}", "—", "ps/(nm·km)", c.nom),
        ("5. Propriétés physiques de la fibre", "Ouverture numérique", "ON", f"{c.ouverture_numerique:.3f}", "—", "—", f"θ_acc = {c.theta_acc_deg:.1f}°"),
        ("5. Propriétés physiques de la fibre", "Sensibilité à la déformation", "S_ε", f"{c.s_eps_pm_ue:.4f}", "—", "pm/µε", f"k_ε = {c.k_eps:.4f}"),
        ("5. Propriétés physiques de la fibre", "Sensibilité à la température", "S_T", f"{c.s_t_pm_k:+.3f}", "—", "pm/K", f"dn/dT = {c.dndt_k * 1e6:+.1f}×10⁻⁶ /K"),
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
    statut_comp = "Avec réseau de référence T" if m.epsilon_comp is not None else "Sans réseau de référence T"
    src_avant = "Spectre avant charge importé" if spec_avant is not None else "État initial simulé (0 µε)"

    lignes: list[tuple[str, str, str, str, str, str, str]] = [
        ("1. Mesure & Température", "Déformation mesurée", "ε_mes", _val_u(eps_ret_u, 2), _inc_u(eps_ret_u, 2), "µε", statut_comp),
        ("1. Mesure & Température", "Déformation appliquée", "ε_app", _fmt_val(eps_ref_ue, 2) if eps_ref_ue is not None else "—", "—", "µε", "Référence saisie" if eps_ref_ue is not None else "Mesure expérimentale"),
        ("1. Mesure & Température", "Écart de mesure", "Δε", _fmt_val(err_abs, 2), "—", "µε", f"Méthode : {m.statut_ajustement}"),
        ("1. Mesure & Température", "Écart relatif", "|Δε|/|ε|", _fmt_val(err_rel, 2), "—", "%", "Par rapport à la référence" if eps_ref_ue is not None else "Non renseigné"),
        ("1. Mesure & Température", "Déformation sans correction thermique", "ε_brute", _val_u(m.epsilon_brute, 2), _inc_u(m.epsilon_brute, 2), "µε", "Inclut la dérive thermique"),
        ("1. Mesure & Température", "Déformation avec correction thermique", "ε_comp", _val_u(m.epsilon_comp, 2), _inc_u(m.epsilon_comp, 2), "µε", "Référence T active" if m.epsilon_comp is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Écart de température appliqué", "ΔT_app", f"{dt_ref_eff:+.2f}" if delta_t_ref_c is not None else "—", "—", "°C", "Référence saisie" if delta_t_ref_c is not None else "Mesure expérimentale"),
        ("1. Mesure & Température", "Écart de température mesuré", "ΔT_mes", _val_u(m.delta_T_mes, 2), _inc_u(m.delta_T_mes, 2), "°C", "Via FBG de référence" if m.delta_T_mes is not None else "Référence T désactivée"),
        ("1. Mesure & Température", "Biais thermique sans réseau de référence", "ε_app,T", f"{biais_t_app:+.2f}" if delta_t_ref_c is not None else "—", "—", "µε", "Biais estimé" if delta_t_ref_c is not None else "Mesure expérimentale"),
        ("2. Métrologie spectrale", "Longueur d'onde initiale du capteur", "λ_B,capt(0)", _val_u(m.lambda_capteur0_nm, 4), _inc_u(m.lambda_capteur0_nm, 4), "nm", src_avant),
        ("2. Métrologie spectrale", "Longueur d'onde du capteur sous charge", "λ_B,capt", _val_u(m.lambda_capteur_nm, 4), _inc_u(m.lambda_capteur_nm, 4), "nm", "Spectre sous charge importé"),
        ("2. Métrologie spectrale", "Décalage spectral du capteur", "Δλ_B,capt", f"{m.delta_lambda_pm:+.2f}" if np.isfinite(m.delta_lambda_pm) else "—", "—", "pm", "Glissement mesuré"),
        ("2. Métrologie spectrale", "Longueur d'onde du réseau de référence", "λ_B,réf", _val_u(m.lambda_ref_nm, 4), _inc_u(m.lambda_ref_nm, 4), "nm", "Référence T active" if m.lambda_ref_nm is not None else "Référence T désactivée"),
        ("2. Métrologie spectrale", "Largeur optique du réseau", "FWHM_opt", "—", "—", "nm", "Mesure directe (non déconvoluée)"),
        ("2. Métrologie spectrale", "Largeur du pic sur le spectromètre", "FWHM_mes", _fmt_val(m.fwhm_nm, 4), "—", "nm", "Largeur mesurée"),
        ("2. Métrologie spectrale", "Qualité de l'ajustement R²", "R²", _fmt_val(m.r2, 4), "—", "—", f"Statut : {m.statut_ajustement}"),
        ("2. Métrologie spectrale", "Rapport signal sur bruit", "RSB", _fmt_val(m.snr_db, 2), "—", "dB", "Estimé sur le spectre importé"),
        ("2. Métrologie spectrale", "Seuil de détection en déformation", "ε_min", _fmt_val(m.epsilon_min_ue, 2), "—", "µε", "Limite liée au bruit et aux pixels"),
        ("3. Chaîne optique & Détecteur", "Puissance émise par la source", "P_source", "—", "—", "mW", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Niveau émis par la source", "P_source,dBm", "—", "—", "dBm", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Puissance reçue au spectromètre", "P_reçue", "—", "—", "mW", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Niveau reçu au spectromètre", "P_reçue,dBm", "—", "—", "dBm", "Mesure directe (non simulée)"),
        ("3. Chaîne optique & Détecteur", "Niveau maximal du convertisseur 16 bits", "I_max", f"{i_max_adu:.1f}", "—", "coups", "SATURÉ (65 535 coups)" if spec_apres.saturation_detectee else "Spectre importé"),
        ("3. Chaîne optique & Détecteur", "Réflectivité maximale du réseau", "R_max", "—", "—", "%", "Mesure directe"),
        ("3. Chaîne optique & Détecteur", "Bilan d'énergie optique R + T - 1", "|R+T-1|", "—", "—", "—", "Non applicable (données réelles)"),
        ("4. État mécanique de la fibre", "Contrainte axiale dans la fibre", "σ_f", _fmt_val(sigma_f_mpa, 2), "—", "MPa", "Déduite de ε_mes"),
        ("4. État mécanique de la fibre", "Gradient de déformation sur le réseau", "Δε_grad", "—", "—", "µε", "Mesure ponctuelle"),
        ("4. État mécanique de la fibre", "Effort mécanique appliqué", "F", "—", "—", "N", "Mesure expérimentale"),
        ("4. État mécanique de la fibre", "Marge avant rupture de la fibre", "Marge", _fmt_val(marge_pct, 1), "—", "%", "Déduite de ε_mes"),
        ("5. Propriétés physiques de la fibre", "Indice effectif guidé", "n_eff", f"{c.n_eff_850:.5f}", "—", "—", f"{c.modele_dispersion} ({c.source_dispersion})"),
        ("5. Propriétés physiques de la fibre", "Indice de groupe", "n_g", f"{n_g_b0:.5f}", "—", "—", f"À {config.fbg_capteur.lambda_b0_nm:.1f} nm"),
        ("5. Propriétés physiques de la fibre", "Dispersion chromatique du matériau", "D_mat", f"{d_mat_b0:+.1f}", "—", "ps/(nm·km)", c.nom),
        ("5. Propriétés physiques de la fibre", "Ouverture numérique", "ON", f"{c.ouverture_numerique:.3f}", "—", "—", f"θ_acc = {c.theta_acc_deg:.1f}°"),
        ("5. Propriétés physiques de la fibre", "Sensibilité à la déformation", "S_ε", f"{c.s_eps_pm_ue:.4f}", "—", "pm/µε", f"k_ε = {c.k_eps:.4f}"),
        ("5. Propriétés physiques de la fibre", "Sensibilité à la température", "S_T", f"{c.s_t_pm_k:+.3f}", "—", "pm/K", f"dn/dT = {c.dndt_k * 1e6:+.1f}×10⁻⁶ /K"),
    ]
    return pd.DataFrame(
        lignes,
        columns=["Catégorie", "Paramètre", "Symbole", "Valeur", "Incertitude GUM", "Unité", "Statut / Interprétation"],
    )


PARAMETRES_SYNTHESE_10: tuple[str, ...] = (
    "Déformation mesurée",
    "Déformation appliquée",
    "Écart de mesure",
    "Décalage spectral du capteur",
    "Largeur optique du réseau",
    "Largeur du pic sur le spectromètre",
    "Puissance reçue au spectromètre",
    "Niveau reçu au spectromètre",
    "Rapport signal sur bruit",
    "Contrainte axiale dans la fibre",
)


def filtrer_parametres_synthese(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre un tableau unifié (ou comparatif) sur les 10 grandeurs de synthèse."""
    if df.empty or "Paramètre" not in df.columns:
        return df
    return df[df["Paramètre"].isin(PARAMETRES_SYNTHESE_10)].reset_index(drop=True)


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
    """Compare Silice et PMMA avec et sans réseau de référence sur les 35 grandeurs."""
    return construire_tableau_comparatif_unifie(
        {
            "Silice (avec référence)": extraire_parametres_unifies(res_silice),
            "Silice (sans référence)": extraire_parametres_unifies(res_silice_off),
            "PMMA (avec référence)": extraire_parametres_unifies(res_pmma),
            "PMMA (sans référence)": extraire_parametres_unifies(res_pmma_off),
        }
    )


# ---------------------------------------------------------------------------
# Figures Plotly (avec repli Matplotlib si Plotly indisponible)
# ---------------------------------------------------------------------------


def figure_spectres_plotly(
    resultat: ResultatBanc,
    echelle: EchelleSpectre = "Puissance optique (mW)",
    superposer_ideal: bool = False,
    afficher_difference: bool = False,
    zoom_capteur: bool = False,
) -> Any:
    """Trace les spectres avant et sous charge avec marqueurs de Bragg."""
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
            name="Avant charge (état initial)",
            line=dict(color="#1d4ed8", width=2.0, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_ap,
            y=y_ap,
            mode="lines",
            name="Après charge (état sollicité)",
            line=dict(color="#b91c1c", width=2.4, dash="solid"),
        )
    )

    if afficher_difference and x_av.size == x_ap.size:
        fig.add_trace(
            go.Scatter(
                x=x_ap,
                y=y_ap - y_av,
                mode="lines",
                name="Différence (Après - Avant)",
                line=dict(color="#15803d", width=1.7, dash="dot"),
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
                name="Spectre optique initial (avant fente)",
                line=dict(color="#64748b", width=1.3, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_id_ap,
                y=y_id_ap,
                mode="lines",
                name="Spectre optique sous charge (avant fente)",
                line=dict(color="#0f172a", width=1.3, dash="dot"),
            )
        )

    lam0 = float(resultat.config.fbg_capteur.lambda_b0_nm)
    lam_capt = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        fig.add_vline(
            x=lam_capt,
            line_dash="dot",
            line_color="#b91c1c",
            annotation_text=f"Capteur = {lam_capt:.3f} nm",
            annotation_position="top right",
        )
    if resultat.mesures.lambda_ref_nm is not None and not zoom_capteur:
        lam_ref = float(resultat.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            fig.add_vline(
                x=lam_ref,
                line_dash="dashdot",
                line_color="#15803d",
                annotation_text=f"Référence T = {lam_ref:.3f} nm",
                annotation_position="top left",
            )

    fig.update_layout(
        title=f"Spectres du banc ({mode}, {resultat.constantes_materiau.nom})",
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title=ylab,
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=460,
    )
    if zoom_capteur:
        cible = lam_capt if np.isfinite(lam_capt) else lam0
        fig.update_xaxes(range=[min(lam0, cible) - 1.2, max(lam0, cible) + 1.2])
    return fig


def figure_comparaison_spectres_multiples_plotly(
    courbes: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]],
    titre: str,
    ylab: str,
) -> Any:
    """Superpose plusieurs spectres avec couleurs et tracés distincts."""
    if not PLOTLY_DISPONIBLE:
        return None
    styles = [
        ("#1d4ed8", "dash"),
        ("#b91c1c", "solid"),
        ("#15803d", "dashdot"),
        ("#d97706", "dot"),
        ("#475569", "longdash"),
    ]
    fig = go.Figure()
    for idx, (nom, x, y) in enumerate(courbes):
        col, dash = styles[idx % len(styles)]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=nom,
                line=dict(color=col, width=2.0, dash=dash),
            )
        )
    fig.update_layout(
        title=titre,
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title=ylab,
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=450,
    )
    return fig


def figure_comparaison_materiaux_plotly(
    res_silice: ResultatBanc,
    res_pmma: ResultatBanc,
    echelle: EchelleSpectre = "Puissance optique (mW)",
) -> Any:
    """Compare Avant et Après sur Silice et PMMA dans deux panneaux zoomés distincts."""
    if not PLOTLY_DISPONIBLE:
        return None
    mode = res_silice.config.optique.mode
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Fibre en silice (SiO2) : pic du capteur",
            "Fibre polymère (PMMA) : pic du capteur",
        ),
    )

    ylab = "Puissance optique par pixel (mW)"
    panneaux = (
        (1, res_silice, "Silice", "#1d4ed8", "#b91c1c"),
        (2, res_pmma, "PMMA", "#1d4ed8", "#15803d"),
    )
    for col_idx, res, prefixe, col_av, col_ap in panneaux:
        x_av, y_av, ylab = _extraire_ordonnees(res.avant, echelle, mode)
        x_ap, y_ap, _ = _extraire_ordonnees(res.apres, echelle, mode)
        fig.add_trace(
            go.Scatter(
                x=x_av,
                y=y_av,
                mode="lines",
                name=f"{prefixe} avant charge",
                line=dict(color=col_av, width=1.9, dash="dash"),
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=x_ap,
                y=y_ap,
                mode="lines",
                name=f"{prefixe} après charge",
                line=dict(color=col_ap, width=2.4, dash="solid"),
            ),
            row=1,
            col=col_idx,
        )
        lam0 = float(res.config.fbg_capteur.lambda_b0_nm)
        lam_ap_r = float(res.mesures.lambda_capteur_nm.nominal_value)
        lam_ap = lam_ap_r if np.isfinite(lam_ap_r) else lam0
        fig.update_xaxes(
            title_text="Longueur d'onde λ (nm)",
            range=[min(lam0, lam_ap) - 1.2, max(lam0, lam_ap) + 1.2],
            row=1,
            col=col_idx,
        )

    fig.update_yaxes(title_text=ylab, row=1, col=1)
    fig.update_yaxes(title_text=ylab, row=1, col=2)
    fig.update_layout(
        title="Décalage du pic capteur (Avant en bleu tireté, Après en trait plein)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
        height=430,
    )
    return fig


def figure_derive_thermique_comparative_plotly(
    dts: NDArray[np.float64],
    sil_avec: list[float],
    sil_sans: list[float],
    pmma_avec: list[float],
    pmma_sans: list[float],
    eps_cible: float,
    dt_actif: float = 0.0,
) -> Any:
    """Compare l'effet de la température avec et sans réseau de référence pour Silice et PMMA."""
    if not PLOTLY_DISPONIBLE:
        return None
    fig = go.Figure()
    courbes = (
        ("Silice avec réseau de référence", sil_avec, "#1d4ed8", "solid", "circle", "#1d4ed8"),
        ("Silice sans réseau de référence (+8,2 µε/°C)", sil_sans, "#3b82f6", "dash", "circle-open", "#3b82f6"),
        ("PMMA avec réseau de référence", pmma_avec, "#b91c1c", "solid", "square", "#b91c1c"),
        ("PMMA sans réseau de référence (-21,6 µε/°C)", pmma_sans, "#d97706", "dot", "triangle-up-open", "#d97706"),
    )
    for nom, vals, col, dash, sym, mcol in courbes:
        fig.add_trace(
            go.Scatter(
                x=dts,
                y=vals,
                mode="lines+markers",
                name=nom,
                line=dict(color=col, width=2.1, dash=dash),
                marker=dict(symbol=sym, size=7, color=mcol, line=dict(width=1.6, color=mcol)),
            )
        )
    fig.add_hline(
        y=eps_cible,
        line_dash="dashdot",
        line_color="#0f172a",
        annotation_text=f"Déformation appliquée ({eps_cible:.0f} µε)",
        annotation_position="bottom right",
    )
    if np.isfinite(dt_actif) and float(dts[0]) <= dt_actif <= float(dts[-1]):
        fig.add_vline(
            x=dt_actif,
            line_dash="dot",
            line_color="#475569",
            annotation_text=f"ΔT actuel ({dt_actif:+.1f} °C)",
            annotation_position="top left",
        )
    fig.update_layout(
        title="Effet d'un écart de température ΔT sur la déformation mesurée",
        xaxis_title="Écart de température ΔT = T - T0 (°C)",
        yaxis_title="Déformation mesurée (µε)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=420,
    )
    return fig


_METHODES_DESCRIPTIF: dict[str, tuple[str, str, str, str]] = {
    "Maximum brut": (
        "Pixel le plus haut",
        "Prend directement la position du pixel maximal (pas ~38 pm)",
        "#64748b",
        "dot",
    ),
    "Interpolation parabolique": (
        "Parabole sur 3 pixels",
        "Ajuste une parabole sur le pixel maximal et ses deux voisins",
        "#d97706",
        "dash",
    ),
    "Centroïde pondéré": (
        "Centroïde du sommet",
        "Moyenne pondérée des pixels au-dessus de la moitié du pic",
        "#15803d",
        "dashdot",
    ),
    "Ajustement Gaussien (lmfit)": (
        "Ajustement gaussien",
        "Ajuste une cloche gaussienne sur l'ensemble du pic",
        "#b91c1c",
        "solid",
    ),
}


def tableau_comparaison_methodes(resultat: ResultatBanc) -> pd.DataFrame:
    """Construit un tableau lisible centré uniquement sur le repérage du pic et l'écart en µε."""
    lignes: list[dict[str, str]] = []
    eps_app = float(resultat.eps_vraie_ue)
    for algo, mes in resultat.mesures_par_methode.items():
        nom_court, principe, _, _ = _METHODES_DESCRIPTIF.get(algo, (algo, "", "#111827", "solid"))
        eps_u = mes.epsilon_comp if mes.epsilon_comp is not None else mes.epsilon_brute
        lignes.append(
            {
                "Méthode": nom_court,
                "Principe de calcul": principe,
                "Pic repéré (nm)": _val_u(mes.lambda_capteur_nm, 4),
                "Décalage (pm)": f"{mes.delta_lambda_pm:+.1f}" if np.isfinite(mes.delta_lambda_pm) else "—",
                "Déformation mesurée (µε)": _val_u(eps_u, 1),
                "Incertitude-type (µε)": _inc_u(eps_u, 1),
                "Écart à ε appliquée (µε)": (
                    f"{mes.erreur_abs_ue:+.1f}" if np.isfinite(mes.erreur_abs_ue) else "—"
                ),
            }
        )
    if not lignes:
        return pd.DataFrame(
            [{"Méthode": "Aucune", "Déformation appliquée (µε)": f"{eps_app:.1f}"}]
        )
    return pd.DataFrame(lignes)


def figure_comparaison_methodes_plotly(resultat: ResultatBanc) -> Any:
    """Montre les pixels autour du pic en µW et l'écart de déformation des quatre méthodes."""
    if not PLOTLY_DISPONIBLE:
        return None
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Pixels du spectromètre autour du pic capteur",
            "Écart absolu |ε_mesurée - ε_appliquée| (µε)",
        ),
    )

    lam_pix = resultat.apres.mesure.lambda_pixels_nm
    p_uw = resultat.apres.mesure.puissance_pixel_w * 1e6
    lam_ref_zoom = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if not np.isfinite(lam_ref_zoom):
        lam_ref_zoom = float(resultat.config.fbg_capteur.lambda_b0_nm)

    masque_zoom = (lam_pix >= lam_ref_zoom - 0.55) & (lam_pix <= lam_ref_zoom + 0.55)
    if np.any(masque_zoom):
        fig.add_trace(
            go.Scatter(
                x=lam_pix[masque_zoom],
                y=p_uw[masque_zoom],
                mode="lines+markers",
                name="Échantillons par pixel (µW)",
                line=dict(color="#1f2937", width=1.6, dash="dot"),
                marker=dict(symbol="circle", size=6, color="#1f2937"),
            ),
            row=1,
            col=1,
        )

    noms_bar: list[str] = []
    errs_bar: list[float] = []
    cols_bar: list[str] = []
    for algo, mes in resultat.mesures_par_methode.items():
        nom_court, _, col, dash = _METHODES_DESCRIPTIF.get(algo, (algo, "", "#111827", "solid"))
        lam_m = float(mes.lambda_capteur_nm.nominal_value)
        if np.isfinite(lam_m):
            fig.add_vline(
                x=lam_m,
                line_dash=dash,
                line_color=col,
                line_width=2.0,
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    name=f"{nom_court} ({lam_m:.4f} nm)",
                    line=dict(color=col, width=2.2, dash=dash),
                ),
                row=1,
                col=1,
            )
        noms_bar.append(nom_court)
        errs_bar.append(abs(float(mes.erreur_abs_ue)) if np.isfinite(mes.erreur_abs_ue) else 0.0)
        cols_bar.append(col)

    fig.add_trace(
        go.Bar(
            x=noms_bar,
            y=errs_bar,
            name="Écart absolu (µε)",
            marker=dict(color=cols_bar, line=dict(color="#111827", width=1.0)),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Longueur d'onde λ (nm)", row=1, col=1)
    fig.update_yaxes(title_text="Puissance optique par pixel (µW)", row=1, col=1)
    fig.update_xaxes(title_text="Méthode de repérage", row=1, col=2)
    fig.update_yaxes(title_text="Écart absolu (µε)", row=1, col=2)
    fig.update_layout(
        title="Influence de la méthode de repérage du pic sur l'erreur en déformation",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
        height=430,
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
                line=dict(color="#1d4ed8", width=1.9, dash="dash"),
            )
        )
    m_ap = spec_apres.masque_fenetre
    fig.add_trace(
        go.Scatter(
            x=spec_apres.lambda_pixels_nm[m_ap],
            y=spec_apres.adu[m_ap],
            mode="lines",
            name="Spectre expérimental Après",
            line=dict(color="#b91c1c", width=2.3, dash="solid"),
        )
    )
    lam_capt = float(res_demod.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        fig.add_vline(
            x=lam_capt,
            line_dash="dot",
            line_color="#b91c1c",
            annotation_text=f"Capteur = {lam_capt:.3f} nm",
            annotation_position="top right",
        )
    if res_demod.lambda_ref_nm is not None:
        lam_ref = float(res_demod.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            fig.add_vline(
                x=lam_ref,
                line_dash="dashdot",
                line_color="#15803d",
                annotation_text=f"Référence T = {lam_ref:.3f} nm",
                annotation_position="top left",
            )
    fig.update_layout(
        title="Spectres expérimentaux importés",
        xaxis_title="Longueur d'onde λ (nm)",
        yaxis_title="Signal brut du spectromètre (coups)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        hovermode="x unified",
        height=440,
    )
    return fig


def figures_etalonnage_plotly(
    df: pd.DataFrame,
    methode_active: str,
) -> tuple[Any, Any, Any]:
    """Construit les figures d'étalonnage, de linéarité et d'erreur des quatre méthodes."""
    if not PLOTLY_DISPONIBLE:
        return None, None, None

    df_act = df[df["Algorithme"] == methode_active]

    fig_calib = go.Figure()
    fig_lin = go.Figure()
    styles_mat = {
        "Silice": ("#1d4ed8", "solid", "circle"),
        "PMMA": ("#b91c1c", "dash", "square"),
    }
    a_incert = "Incertitude u_ε (µε)" in df_act.columns
    for mat in df_act["Matériau"].unique():
        sub = df_act[df_act["Matériau"] == mat].sort_values("ε_vraie (µε)")
        col, dash, sym = styles_mat.get(str(mat), ("#111827", "solid", "circle"))
        fig_calib.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["Δλ_B (pm)"],
                mode="lines+markers",
                name=str(mat),
                line=dict(color=col, width=2.0, dash=dash),
                marker=dict(symbol=sym, size=6),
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
                line=dict(color=col, width=2.0, dash=dash),
                marker=dict(symbol=sym, size=6),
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
            name="Droite y = x",
            line=dict(color="#64748b", dash="dot"),
        )
    )

    fig_calib.update_layout(
        title=f"Droite d'étalonnage Δλ_B(ε) : {methode_active}",
        xaxis_title="Déformation appliquée ε (µε)",
        yaxis_title="Décalage spectral Δλ_B (pm)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        height=390,
    )
    fig_lin.update_layout(
        title=f"Linéarité ε_mesurée ± u_GUM selon ε appliquée : {methode_active}",
        xaxis_title="Déformation appliquée ε (µε)",
        yaxis_title="Déformation mesurée ε_mes (µε)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
        height=390,
    )

    mat_cible = "Silice" if "Silice" in df["Matériau"].values else str(df["Matériau"].iloc[0])
    df_m = df[df["Matériau"] == mat_cible]
    fig_err = go.Figure()
    styles_algo = {
        "Maximum brut": ("#64748b", "dot", "x"),
        "Interpolation parabolique": ("#d97706", "dash", "triangle-up"),
        "Centroïde pondéré": ("#15803d", "dashdot", "diamond"),
        "Ajustement Gaussien (lmfit)": ("#b91c1c", "solid", "circle"),
    }
    for algo in df_m["Algorithme"].unique():
        sub = df_m[df_m["Algorithme"] == algo].sort_values("ε_vraie (µε)")
        col, dash, sym = styles_algo.get(str(algo), ("#334155", "solid", "circle"))
        fig_err.add_trace(
            go.Scatter(
                x=sub["ε_vraie (µε)"],
                y=sub["Erreur absolue (µε)"],
                mode="lines+markers",
                name=str(algo),
                line=dict(color=col, width=2.0, dash=dash),
                marker=dict(symbol=sym, size=6),
            )
        )
    fig_err.update_layout(
        title=f"Écart absolu |ε_mesurée - ε_appliquée| ({mat_cible})",
        xaxis_title="Déformation appliquée ε (µε)",
        yaxis_title="Écart absolu (µε)",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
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
            marker=dict(color="#e5e7eb", line=dict(color="#111827", width=1.0), pattern=dict(shape="/")),
        )
    )
    fig.add_trace(
        go.Bar(
            x=etapes,
            y=y_c50,
            name="Coupleur 50/50",
            marker=dict(color="#4b5563", line=dict(color="#111827", width=1.0)),
        )
    )
    fig.update_layout(
        title="Bilan de puissance étape par étape : Circulateur 3 ports vs Coupleur 50/50",
        xaxis_title="Étape de la chaîne optique",
        yaxis_title="Puissance optique (dBm)",
        barmode="group",
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", color="#111827"),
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
    ax.plot(x_av, y_av, color="#6b7280", linestyle="--", linewidth=1.4, label="Avant contrainte (référence)")
    ax.plot(x_ap, y_ap, color="#111827", linestyle="-", linewidth=1.7, label="Après contrainte (mesuré)")

    if superposer_ideal:
        x_id_av, y_id_av = _extraire_ideal(resultat.avant, echelle, float(x_av[0]), float(x_av[-1]))
        x_id_ap, y_id_ap = _extraire_ideal(resultat.apres, echelle, float(x_ap[0]), float(x_ap[-1]))
        ax.plot(x_id_av, y_id_av, ":", color="#9ca3af", linewidth=1.1, label="Idéal optique Avant")
        ax.plot(x_id_ap, y_id_ap, ":", color="#374151", linewidth=1.1, label="Idéal optique Après")

    lam_capt = float(resultat.mesures.lambda_capteur_nm.nominal_value)
    if np.isfinite(lam_capt):
        ax.axvline(lam_capt, color="#111827", linestyle=":", linewidth=1.0, label=f"λ_B,capt = {lam_capt:.3f} nm")
    if resultat.mesures.lambda_ref_nm is not None:
        lam_ref = float(resultat.mesures.lambda_ref_nm.nominal_value)
        if np.isfinite(lam_ref):
            ax.axvline(lam_ref, color="#4b5563", linestyle="-.", linewidth=1.0, label=f"λ_B,réf = {lam_ref:.3f} nm")

    ax.set_title(
        f"Spectres du banc optique FBG ({mode}, {resultat.constantes_materiau.nom})",
        fontsize=10.5,
        fontfamily="serif",
    )
    ax.set_xlabel("Longueur d'onde λ (nm)", fontsize=9.5, fontfamily="serif")
    ax.set_ylabel(ylab, fontsize=9.5, fontfamily="serif")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, color="#cbd5e1")
    ax.legend(fontsize=8.0, loc="best")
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
    ax.bar(
        x - largeur / 2,
        y_circ,
        width=largeur,
        facecolor="white",
        edgecolor="#111827",
        hatch="///",
        linewidth=0.8,
        label="Circulateur 3 ports",
    )
    ax.bar(
        x + largeur / 2,
        y_c50,
        width=largeur,
        facecolor="#4b5563",
        edgecolor="#111827",
        linewidth=0.8,
        label="Coupleur 50/50",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(etapes, rotation=28, ha="right", fontsize=8, fontfamily="serif")
    ax.set_ylabel("Puissance optique (dBm)", fontsize=9.5, fontfamily="serif")
    ax.set_title("Bilan de puissance : Circulateur 3 ports vs Coupleur 50/50", fontsize=10.5, fontfamily="serif")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#cbd5e1")
    ax.legend(fontsize=8.5)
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
