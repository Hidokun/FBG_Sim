"""Suite de validation physique et d'intégrité du simulateur de banc FBG.

Vérifie la conservation d'énergie TMM, l'intégrale radiométrique SLED,
la dispersion des matériaux, la compensation thermique, l'étalonnage SR75C-G08
et le bilan de puissance, ainsi que 5 tests de garde-fou numérique,
radiométrique, architectural et de performance.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

RACINE_PKG = Path(__file__).resolve().parents[1]
if str(RACINE_PKG) not in sys.path:
    sys.path.insert(0, str(RACINE_PKG))

os.environ.setdefault("SIMFBG_DISPERSION", "analytique")

from core.fbg import cascade_wdm, reponse_tmm
from core.materials import constantes, indice, indice_effectif
from core.source import spectre_sled
from core.spectrometer import grille_pixels
from core.thermal import biais_thermique_ue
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
    grille_spectrale,
)
from pipeline.bench import balayage_etalonnage, comparer_routages_bilan, executer_banc
from pipeline.demodulation import (
    charger_spectre_experimental,
    demoduler_spectres_experimentaux,
    generer_csv_exemple_experimental,
)
from reporting.exports import (
    _aligner_bilans_routage,
    construire_exports,
    construire_schema_dot,
    construire_tableau_comparatif_unifie,
    extraire_parametres_unifies,
    extraire_parametres_unifies_experimental,
    figure_bilan_mpl,
)


@pytest.mark.parametrize(
    ("apodisation", "eps_profil"),
    [
        ("Uniforme", np.zeros(1, dtype=np.float64)),
        ("Gaussienne", np.zeros(50, dtype=np.float64)),
        ("Cosinus surélevé", np.zeros(50, dtype=np.float64)),
        ("Uniforme", np.linspace(0.0, 1.5e-3, 50, dtype=np.float64)),
    ],
)
def test_conservation_energie_tmm(
    apodisation: str,
    eps_profil: np.ndarray,
) -> None:
    """Vérifie ``|R(λ) + T(λ) - 1| < 1e-12`` pour réseaux uniformes, apodisés et chirpés."""
    lam = grille_spectrale(0.005)
    mat_cfg = ConfigMateriau(nom="Silice", utiliser_bibliotheque=False)
    n_eff = indice_effectif(mat_cfg, lam)
    consts = constantes(mat_cfg, 850.0)
    fbg_cfg = ConfigFBG(lambda_b0_nm=850.0, apodisation=apodisation)  # type: ignore[arg-type]

    r_sp, t_sp, ecart = reponse_tmm(
        fbg_cfg,
        lam,
        n_eff,
        eps_profil,
        consts.k_eps,
        consts.k_t_k,
        delta_t=0.0,
    )
    assert ecart < 1e-12
    assert float(np.max(np.abs(r_sp + t_sp - 1.0))) < 1e-12


@pytest.mark.parametrize(
    ("p0_mw", "ordre_m", "ripple_db"),
    [
        (10.0, 1.0, 0.15),
        (5.0, 2.0, 0.50),
        (20.0, 3.0, 0.0),
    ],
)
def test_integrale_radiometrique_sled(
    p0_mw: float,
    ordre_m: float,
    ripple_db: float,
) -> None:
    """Vérifie la normalisation stricte de puissance ``∫ S_SLED(λ) dλ == P₀``."""
    lam = grille_spectrale(0.005)
    cfg = ConfigSLED(p0_mw=p0_mw, ordre_m=ordre_m, ripple_db=ripple_db)
    sig = spectre_sled(cfg, lam, appliquer_derive=False)
    p0_w = p0_mw * 1e-3
    err_rel = abs(sig.puissance_totale_w() - p0_w) / p0_w
    assert err_rel < 1e-4


def test_indices_et_sensibilites_materiaux() -> None:
    """Vérifie ``n(850 nm)`` et ``S_ε`` pour Silice et PMMA (Sultanova & Tsuda)."""
    cfg_silice = ConfigMateriau(nom="Silice", utiliser_bibliotheque=False)
    c_s = constantes(cfg_silice, 850.0)
    assert c_s.n_eff_850 == pytest.approx(1.456, abs=1e-3)
    assert c_s.s_eps_pm_ue == pytest.approx(0.666, abs=2e-3)

    for modele in ("Sultanova", "Tsuda"):
        cfg_pmma = ConfigMateriau(
            nom="PMMA",
            modele_pmma=modele,  # type: ignore[arg-type]
            utiliser_bibliotheque=False,
        )
        n_850 = float(indice(cfg_pmma, np.array([850.0]))[0])
        c_p = constantes(cfg_pmma, 850.0)
        assert 1.479 <= n_850 <= 1.485
        assert c_p.s_eps_pm_ue == pytest.approx(0.694, abs=2e-3)


def test_efficacite_compensation_thermique() -> None:
    """Vérifie ΔT=+15 °C, ε=1000 µε sans bruit : erreur < 5 µε en ON et biais exact en OFF."""
    base_cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(
            contrainte_active=True,
            methode="Déformation directe",
            eps_direct_ue=1000.0,
        ),
        thermique=ConfigThermique(t0_c=20.0, t_c=35.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )

    res_on = executer_banc(base_cfg)
    assert res_on.mesures.epsilon_comp is not None
    eps_comp_nom = float(res_on.mesures.epsilon_comp.nominal_value)
    assert abs(eps_comp_nom - 1000.0) < 5.0

    cfg_off = replace(
        base_cfg,
        thermique=replace(base_cfg.thermique, ref_temp_active=False),
    )
    res_off = executer_banc(cfg_off)
    c = res_off.constantes_materiau
    biais_theorique = (c.k_t_k / c.k_eps) * 15.0 * 1e6
    assert biais_thermique_ue(c.k_t_k, c.k_eps, 15.0) == pytest.approx(biais_theorique, rel=1e-12)
    eps_brute_nom = float(res_off.mesures.epsilon_brute.nominal_value)
    assert abs(eps_brute_nom - (1000.0 + biais_theorique)) < 5.0


def test_polynome_calibration_sr75c_g08() -> None:
    """Vérifie l'étalonnage SR75C-G08 : λ(0) ≈ 747,30 nm, λ(3999) ≈ 901,1 nm et monotonie."""
    lam_pix, pas_loc, _ = grille_pixels()
    assert lam_pix.size == 4000
    assert lam_pix[0] == pytest.approx(747.30, abs=0.01)
    assert lam_pix[-1] == pytest.approx(901.12, abs=0.05)
    assert bool(np.all(np.diff(lam_pix) > 0.0))
    assert bool(np.all(pas_loc > 0.0))


def test_pertes_coupleur_5050_vs_circulateur() -> None:
    """Vérifie l'écart d'environ 4,5–4,62 dB entre coupleur 50/50 et circulateur."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    bilan_circ, bilan_c50 = comparer_routages_bilan(cfg)

    p_circ = next(e.puissance_dbm for e in bilan_circ if e.nom_etape == "Entrée spectromètre (signal)")
    p_c50 = next(e.puissance_dbm for e in bilan_c50 if e.nom_etape == "Entrée spectromètre (signal)")
    ecart_db = p_circ - p_c50
    assert ecart_db == pytest.approx(4.62, abs=0.03)
    assert abs(ecart_db - 4.5) < 0.25


# ---------------------------------------------------------------------------
# Garde-fous supplémentaires (analytique, radiométrie, architecture, rupture)
# ---------------------------------------------------------------------------


def test_tmm_m1_egal_cmt_analytique() -> None:
    """Vérifie l'équivalence exacte entre TMM (M=1) et la formule analytique CMT."""
    lam = grille_spectrale(0.005)
    mat = ConfigMateriau(nom="Silice", utiliser_bibliotheque=False)
    n_eff = indice_effectif(mat, lam)
    fbg = ConfigFBG(lambda_b0_nm=850.0, longueur_mm=10.0, dn_ac=6.5e-5, eta=0.80)
    r_tmm, _, _ = reponse_tmm(fbg, lam, n_eff, np.zeros(1), 0.7843, 6.46e-6, 0.0)

    lam_m = lam * 1e-9
    lg_m = 10.0e-3
    kap = (math.pi * 0.80 * 6.5e-5) / lam_m
    sig = 2.0 * math.pi * n_eff * ((1.0 / lam_m) - (1.0 / (850.0e-9)))
    gam = np.sqrt((kap**2 - sig**2).astype(np.complex128))
    r_ana = np.abs(
        (1j * kap * np.sinh(gam * lg_m))
        / (gam * np.cosh(gam * lg_m) - 1j * sig * np.sinh(gam * lg_m))
    ) ** 2
    assert float(np.max(np.abs(r_tmm - r_ana))) < 1e-10


def test_pic_nominal_adu_spectrometre() -> None:
    """Vérifie que le pic réfléchi nominal (10 mW, 10 ms) se situe entre 25 000 et 40 000 ADU."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        spectrometre=ConfigSpectrometre(bruit_actif=False, t_int_ms=10.0),
    )
    res = executer_banc(cfg)
    pic_max_adu = float(np.max(res.avant.mesure.adu[res.avant.mesure.masque_fenetre]))
    assert 25000.0 <= pic_max_adu <= 40000.0


def test_isolation_headless_sans_streamlit() -> None:
    """Garantit qu'aucun module de core/, pipeline/ ou reporting/ n'importe streamlit."""
    for dossier in ("core", "pipeline", "reporting"):
        for fichier in (RACINE_PKG / dossier).glob("*.py"):
            contenu = fichier.read_text(encoding="utf-8")
            assert "import streamlit" not in contenu, f"Import streamlit interdit dans {fichier}"
            assert "from streamlit" not in contenu, f"Import streamlit interdit dans {fichier}"


def test_rupture_fibre_sans_exception() -> None:
    """Une rupture mécanique (20 000 µε sur Silice) renvoie NaN + alerte sans lever d'exception."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(
            contrainte_active=True,
            methode="Vis micrométrique",
            l0_mm=100.0,
            delta_l_mm=2.0,  # 20 000 µε > seuil rupture silice 12 000 µε
        ),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    res = executer_banc(cfg)
    assert res.etat_mecanique.fibre_rompue is True
    assert res.etat_mecanique.statut == "Rupture fibre dépassée"
    assert not np.isfinite(float(res.mesures.lambda_capteur_nm.nominal_value))
    assert any("RUPTURE" in a for a in res.alertes)


def test_performance_execution_banc() -> None:
    """Vérifie qu'une exécution complète avec cantilever (M=50) reste rapide (< 6 s max)."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(
            contrainte_active=True,
            methode="Poutre encastrée-libre (Cantilever)",
            fleche_mm=10.0,
        ),
    )
    t0 = time.perf_counter()
    res = executer_banc(cfg)
    duree = time.perf_counter() - t0
    assert res.ecart_energie_tmm < 1e-12
    assert duree < 6.0


# ---------------------------------------------------------------------------
# Validation des correctifs métrologiques, fonctionnels et de l'interface
# ---------------------------------------------------------------------------


def test_exactitude_delta_t_mesure_ecart_wdm() -> None:
    """Vérifie l'absence de biais d'échelle sur ΔT_mes même avec un fort écart WDM (820 / 860 nm)."""
    cfg = ConfigBanc(
        sled=ConfigSLED(lambda0_nm=845.0, fwhm_nm=60.0, ripple_db=0.0),
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        fbg_reference=ConfigFBG(lambda_b0_nm=820.0),
        fbg_capteur=ConfigFBG(lambda_b0_nm=860.0),
        thermique=ConfigThermique(t0_c=20.0, t_c=35.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(bruit_actif=False, lambda_centre_nm=840.0, span_nm=80.0),
    )
    res = executer_banc(cfg)
    assert res.mesures.delta_T_mes is not None
    dt_mes = float(res.mesures.delta_T_mes.nominal_value)
    assert dt_mes == pytest.approx(15.0, abs=0.05)


def test_annulation_mode_commun_gigue_connecteur_gum() -> None:
    """Vérifie que la gigue connecteur partagée s'annule largement dans ε_comp."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(contrainte_active=True, eps_direct_ue=1000.0),
        thermique=ConfigThermique(t0_c=20.0, t_c=20.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(
            bruit_actif=False,
            bruit_repetabilite_connecteur=True,
            sigma_rep_nm=0.02,
            seed=42,
        ),
        demod=ConfigDemodulation(incert_rel_keps=0.0, incert_rel_kt=0.0),
    )
    res = executer_banc(cfg)
    assert res.mesures.epsilon_comp is not None
    u_brute = float(res.mesures.epsilon_brute.std_dev)
    u_comp = float(res.mesures.epsilon_comp.std_dev)
    assert u_brute > 30.0
    assert u_comp < 5.0


def test_alerte_saturation_moniteur_10pct() -> None:
    """Vérifie la détection et l'alerte de saturation sur la voie moniteur 10 % à 15 ms."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        spectrometre=ConfigSpectrometre(bruit_actif=False, t_int_ms=15.0),
    )
    res = executer_banc(cfg)
    assert res.apres.mesure.saturation_detectee is False
    assert res.apres.moniteur is not None
    assert res.apres.moniteur.saturation_detectee is True
    assert any("moniteur 10 %" in al for al in res.alertes)


def test_transmission_saturation_10ms_et_normalisation_1ms() -> None:
    """Vérifie la saturation à 10 ms en Transmission, la mesure à 1 ms et la normalisation 10 %."""
    cfg_sat = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        optique=ConfigOptique(mode="Transmission"),
        spectrometre=ConfigSpectrometre(t_int_ms=10.0, bruit_actif=True),
    )
    res_sat = executer_banc(cfg_sat)
    assert res_sat.apres.mesure.saturation_detectee is True
    assert any("1,0 ms recommandé" in al for al in res_sat.alertes)

    cfg_1ms = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        sled=ConfigSLED(derive_p_pct=15.0),
        optique=ConfigOptique(mode="Transmission", normaliser_voie10=True),
        mecanique=ConfigMecanique(contrainte_active=True, eps_direct_ue=1000.0),
        thermique=ConfigThermique(t0_c=20.0, t_c=20.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(t_int_ms=1.0, bruit_actif=False),
    )
    res_1ms = executer_banc(cfg_1ms)
    assert res_1ms.apres.mesure.saturation_detectee is False
    assert res_1ms.mesures.epsilon_comp is not None
    assert abs(float(res_1ms.mesures.epsilon_comp.nominal_value) - 1000.0) < 10.0
    assert np.isfinite(res_1ms.mesures.snr_db) and res_1ms.mesures.snr_db > 10.0


def test_quatre_algorithmes_et_repli_echec() -> None:
    """Vérifie les 4 algorithmes sur un cas nominal et le repli propre en cas de fenêtre vide."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(contrainte_active=True, eps_direct_ue=1000.0),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    res = executer_banc(cfg)
    for meth, mes in res.mesures_par_methode.items():
        eps_u = mes.epsilon_comp if mes.epsilon_comp is not None else mes.epsilon_brute
        assert abs(float(eps_u.nominal_value) - 1000.0) < 40.0, meth

    # Pic hors bande SLED et puissance quasi nulle -> statut echec sans exception
    cfg_vide = ConfigBanc(
        sled=ConfigSLED(p0_mw=0.05),
        fbg_capteur=ConfigFBG(lambda_b0_nm=890.0),
        thermique=ConfigThermique(ref_temp_active=False),
        spectrometre=ConfigSpectrometre(lambda_centre_nm=770.0, span_nm=5.0, bruit_actif=True),
    )
    res_vide = executer_banc(cfg_vide)
    assert res_vide.mesures.statut_ajustement == "echec"
    assert not np.isfinite(float(res_vide.mesures.lambda_capteur_nm.nominal_value))


def test_deformation_compressive_negative() -> None:
    """Vérifie la prise en charge physique d'une déformation de compression (-1500 µε)."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(contrainte_active=True, eps_direct_ue=-1500.0),
        thermique=ConfigThermique(t0_c=20.0, t_c=20.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    res = executer_banc(cfg)
    assert res.eps_vraie_ue == pytest.approx(-1500.0, abs=1e-6)
    assert res.mesures.delta_lambda_pm < -950.0
    assert res.mesures.epsilon_comp is not None
    assert abs(float(res.mesures.epsilon_comp.nominal_value) - (-1500.0)) < 10.0


def test_quatre_bancs_mecaniques_et_chirp_fwhm_apres() -> None:
    """Vérifie les 4 bancs mécaniques et le reporting de FWHM optique élargie sous chirp."""
    for meth in (
        "Déformation directe",
        "Vis micrométrique",
        "Flexion 4 points / 2 appuis",
        "Poutre encastrée-libre (Cantilever)",
    ):
        cfg = ConfigBanc(
            materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
            fbg_capteur=ConfigFBG(longueur_mm=25.0),
            mecanique=ConfigMecanique(
                contrainte_active=True,
                methode=meth,  # type: ignore[arg-type]
                x0_mm=20.0,
                fleche_mm=25.0,
            ),
            spectrometre=ConfigSpectrometre(bruit_actif=False),
        )
        res = executer_banc(cfg)
        assert np.isfinite(res.eps_vraie_ue) and res.eps_vraie_ue > 0.0
        if meth == "Poutre encastrée-libre (Cantilever)":
            assert res.etat_mecanique.grad_eps_ue > 10.0
            assert res.fwhm_opt_nm > res.fwhm_opt_avant_nm


def test_cascade_wdm_conservation_energie_recouvrement() -> None:
    """Vérifie R_chaîne + T_chaîne == 1 même lorsque deux FBG sans perte se recouvrent."""
    lam = grille_spectrale(0.005)
    mat = ConfigMateriau(nom="Silice", utiliser_bibliotheque=False)
    n_eff = indice_effectif(mat, lam)
    consts = constantes(mat, 850.0)
    fbg = ConfigFBG(lambda_b0_nm=850.0)
    r, t, _ = reponse_tmm(fbg, lam, n_eff, np.zeros(1), consts.k_eps, consts.k_t_k, 0.0)
    r_ch, t_ch = cascade_wdm(r, t, r, t, alpha_att_db_m=0.0, d_sep_m=0.2, ref_active=True)
    assert float(np.max(np.abs(r_ch + t_ch - 1.0))) < 1e-12


def test_exports_et_validite_latex_sans_unicode_brut() -> None:
    """Vérifie les 9 exports, l'alignement du bilan et l'absence de symboles Unicode bruts en LaTeX."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    res = executer_banc(cfg)
    b_circ, b_c50 = comparer_routages_bilan(cfg)
    etapes, y_c, y_50 = _aligner_bilans_routage(b_circ, b_c50)
    assert len(etapes) == 13
    assert len(y_c) == len(y_50) == 13
    assert all(np.isfinite(v) for v in y_c)
    assert all(np.isfinite(v) for v in y_50)
    fig_b = figure_bilan_mpl(b_circ, b_c50)
    assert fig_b is not None

    exports = construire_exports(res, bilan_circ=b_circ, bilan_c5050=b_c50)
    cles_attendues = {
        "spectres_avant_apres.csv",
        "valeurs_importantes.csv",
        "valeurs_importantes.md",
        "valeurs_importantes.tex",
        "bilan_puissance.csv",
        "figure_spectres.png",
        "figure_spectres.svg",
        "figure_bilan.png",
        "figure_bilan.svg",
    }
    assert set(exports.keys()) == cles_attendues
    for cle, val in exports.items():
        assert len(val) > 100, cle

    tex = exports["valeurs_importantes.tex"].decode("utf-8")
    for car_interdit in ("²", "³", "δ", "⁶", "⁻", "₀", "₂", "µ", "λ", "ε", "Δ"):
        assert car_interdit not in tex, f"Caractère non échappé {car_interdit} dans .tex"


def test_balayage_etalonnage_avec_incertitudes() -> None:
    """Vérifie le balayage continu négatif→positif et la présence des incertitudes GUM."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    df = balayage_etalonnage(
        cfg, nb_points=5, val_min=-1000.0, val_max=1000.0, materiaux=("Silice",)
    )
    assert not df.empty
    assert "Incertitude u_ε (µε)" in df.columns
    assert "Incertitude u_λ (pm)" in df.columns
    assert float(df["ε_vraie (µε)"].min()) == pytest.approx(-1000.0, abs=1.0)
    assert float(df["ε_vraie (µε)"].max()) == pytest.approx(1000.0, abs=1.0)


def test_import_et_demodulation_spectre_experimental_csv() -> None:
    """Vérifie le parsing CSV (séparateur ';' et ',') et la démodulation expérimentale."""
    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        mecanique=ConfigMecanique(contrainte_active=True, eps_direct_ue=1000.0),
        thermique=ConfigThermique(t0_c=20.0, t_c=20.0, ref_temp_active=True),
        spectrometre=ConfigSpectrometre(bruit_actif=False),
    )
    csv_av, csv_ap = generer_csv_exemple_experimental(cfg)
    # Teste aussi la virgule décimale française avec séparateur point-virgule
    csv_ap_fr = csv_ap.decode("utf-8-sig").replace(".", ",")
    spec_av = charger_spectre_experimental(csv_av)
    spec_ap = charger_spectre_experimental(csv_ap_fr)

    res_exp = demoduler_spectres_experimentaux(spec_ap, cfg, spectre_avant=spec_av)
    mes = res_exp["Ajustement Gaussien (lmfit)"]
    assert mes.epsilon_comp is not None
    assert abs(float(mes.epsilon_comp.nominal_value) - 1000.0) < 10.0


def test_presets_spectrometre() -> None:
    """Vérifie la validité et la monotonie des 3 préréglages de spectromètre CCD silicium."""
    tailles_attendues = {
        "JINSP SR75C-G08": 4000,
        "HR compact 750–900 nm (2048 px)": 2048,
        "Haute résolution 800–880 nm (4096 px)": 4096,
    }
    for modele, n_px in tailles_attendues.items():
        lam, pas, bornes = grille_pixels(modele)  # type: ignore[arg-type]
        assert lam.size == n_px
        assert bornes.size == n_px + 1
        assert bool(np.all(np.diff(lam) > 0.0))
        assert bool(np.all(pas > 0.0))


def test_schema_sans_nominal_et_parametres_unifies() -> None:
    """Vérifie le schéma 100 % paramétré, l'échelle linéaire mW et l'unicité des 35 paramètres."""
    from reporting.exports import _extraire_ordonnees

    cfg = ConfigBanc(
        materiau=ConfigMateriau(nom="Silice", utiliser_bibliotheque=False),
        optique=ConfigOptique(ratio_9010=0.80),
        spectrometre=ConfigSpectrometre(
            bruit_actif=False,
            modele="HR compact 750–900 nm (2048 px)",
        ),
    )
    res = executer_banc(cfg)
    assert res.etat_mecanique.statut == "Domaine élastique"

    _, y_mw, ylab_mw = _extraire_ordonnees(res.apres, "Puissance optique (mW)", "Réflexion")
    assert "(mW)" in ylab_mw
    assert float(np.max(y_mw)) > 0.0
    assert np.allclose(y_mw, res.apres.mesure.puissance_pixel_w[res.apres.mesure.masque_fenetre] * 1e3)

    dot = construire_schema_dot(res)
    assert "Coupleur 80/20" in dot
    assert "2048 px" in dot
    assert "mW (" in dot
    assert "90/10" not in dot
    assert "SR75C-G08" not in dot

    df_sim = extraire_parametres_unifies(res)
    assert len(df_sim) == 35
    assert all(" / " not in str(p) for p in df_sim["Paramètre"])

    csv_av, csv_ap = generer_csv_exemple_experimental(cfg)
    spec_av = charger_spectre_experimental(csv_av)
    spec_ap = charger_spectre_experimental(csv_ap)
    res_exp = demoduler_spectres_experimentaux(spec_ap, cfg, spectre_avant=spec_av)
    df_exp = extraire_parametres_unifies_experimental(
        spec_ap,
        res_exp["Ajustement Gaussien (lmfit)"],
        cfg,
        spec_avant=spec_av,
    )
    assert len(df_exp) == 35
    assert list(df_sim["Paramètre"]) == list(df_exp["Paramètre"])
    assert list(df_sim["Symbole"]) == list(df_exp["Symbole"])
    assert list(df_sim["Unité"]) == list(df_exp["Unité"])

    df_cmp = construire_tableau_comparatif_unifie({"Simulation": df_sim, "Mesure réelle": df_exp})
    assert len(df_cmp) == 35
    assert "Simulation" in df_cmp.columns and "Mesure réelle" in df_cmp.columns


def test_smoke_interface_streamlit_apptest() -> None:
    """Vérifie l'exécution de l'interface Streamlit sans exception, le scénario et le Comparateur."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(RACINE_PKG / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Désactive la référence thermique et monte la température à 35 °C :
    # le Comparateur (Onglet 2) doit conserver une différence nette entre Référence T active et inactive
    at.toggle(key="therm_ref_on").set_value(False).run()
    at.slider(key="therm_tc").set_value(35.0).run()
    assert len(at.exception) == 0
    df_tab2 = at.dataframe[1].value
    ligne_mes = df_tab2[df_tab2["Paramètre"] == "Déformation mesurée"]
    val_on = str(ligne_mes["Silice (avec référence)"].iloc[0])
    val_off = str(ligne_mes["Silice (sans référence)"].iloc[0])
    assert val_on != val_off

    # Teste le bouton d'exemple expérimental (Onglet 5) et l'épinglage
    at.button(key="ong5_btn_ex").click().run()
    assert len(at.exception) == 0


def test_absence_icones_interface_et_demarrage_c1() -> None:
    """Vérifie sobriété textuelle, absence d'icônes, cas C1-C6b et nouvelles figures."""
    from streamlit.testing.v1 import AppTest

    from reporting.exports import (
        figure_comparaison_materiaux_plotly,
        figure_comparaison_methodes_plotly,
        figure_derive_thermique_comparative_plotly,
        tableau_comparaison_methodes,
    )
    from reporting.figures_rapport import config_nominale_c1

    icones_interdites = ("↺", "⚠️", "🚨", "📌", "🔬")
    termes_interdits = ("exacte", "réaliste", "sur l'épreuve")
    cibles = (
        RACINE_PKG / "app.py",
        RACINE_PKG / "reporting" / "exports.py",
        RACINE_PKG / "reporting" / "figures_rapport.py",
    )
    for fichier in cibles:
        contenu = fichier.read_text(encoding="utf-8")
        assert "page_icon=" not in contenu, f"page_icon interdit dans {fichier}"
        assert "icon=" not in contenu, f"icon= interdit dans {fichier}"
        for ico in icones_interdites:
            assert ico not in contenu, f"Icône {ico} interdite dans {fichier}"
        assert not any(ord(ch) >= 0x1F000 for ch in contenu), f"Emoji interdit dans {fichier}"
        if fichier.name in ("app.py", "exports.py"):
            bas = contenu.lower()
            for mot in termes_interdits:
                assert mot not in bas, f"Terme '{mot}' interdit dans {fichier}"
            if fichier.name == "app.py":
                assert "ConfigBanc()" not in contenu
                assert "Défaut des structures Python" not in contenu

    at = AppTest.from_file(str(RACINE_PKG / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox(key="topo_archi").value == "Coupleur 50/50 en réflexion"
    assert at.selectbox(key="meca_methode").value == "Flexion 4 points / 2 appuis"
    assert any("1000.0 µε" in cap.value for cap in at.caption)

    at.selectbox(key="scenario_choisi").select("C3 : transmission à 10 ms (saturation du détecteur)").run()
    assert len(at.exception) == 0
    assert at.selectbox(key="topo_archi").value == "Transmission directe"

    at.selectbox(key="scenario_choisi").select("C5 : fibre polymère PMMA au même point de charge").run()
    assert len(at.exception) == 0
    assert at.selectbox(key="topo_fibre").value == "Polymère (PMMA)"

    at.selectbox(key="scenario_choisi").select("C6 : échauffement +5 °C sans réseau de référence").run()
    assert len(at.exception) == 0
    assert at.toggle(key="therm_ref_on").value is False
    assert at.slider(key="therm_tc").value == pytest.approx(25.0)

    res_c1 = executer_banc(config_nominale_c1())
    df_meth = tableau_comparaison_methodes(res_c1)
    assert len(df_meth) == 4
    fig_meth = figure_comparaison_methodes_plotly(res_c1)
    assert fig_meth is not None
    fig_mat = figure_comparaison_materiaux_plotly(res_c1, res_c1)
    assert fig_mat is not None
    fig_thm = figure_derive_thermique_comparative_plotly(
        np.array([-5.0, 0.0, 5.0]),
        [1000.0, 1000.0, 996.0],
        [960.0, 1000.0, 1041.0],
        [1000.0, 1000.0, 1002.0],
        [1108.0, 1000.0, 892.0],
        1000.0,
        dt_actif=0.0,
    )
    assert fig_thm is not None


def test_generation_figures_manuscrit_niveaux_de_gris() -> None:
    """Vérifie la configuration nominale C1 et le rendu PNG/SVG des figures du rapport."""
    from reporting.figures_rapport import config_nominale_c1, rendre_figure_manuscrit

    cfg_c1 = config_nominale_c1()
    res_c1 = executer_banc(cfg_c1)
    assert res_c1.eps_vraie_ue == pytest.approx(1000.0, abs=0.1)

    for cle in ("fig02", "fig08"):
        png_bytes, svg_bytes = rendre_figure_manuscrit(cle, cfg_c1)
        assert png_bytes.startswith(b"\x89PNG")
        assert len(png_bytes) > 1000
        assert b"<svg" in svg_bytes
        assert len(svg_bytes) > 1000
