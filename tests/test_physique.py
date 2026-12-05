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

from core.fbg import reponse_tmm
from core.materials import constantes, indice, indice_effectif
from core.source import spectre_sled
from core.spectrometer import grille_pixels
from core.thermal import biais_thermique_ue
from core.types import (
    ConfigBanc,
    ConfigFBG,
    ConfigMateriau,
    ConfigMecanique,
    ConfigOptique,
    ConfigSLED,
    ConfigSpectrometre,
    ConfigThermique,
    grille_spectrale,
)
from pipeline.bench import comparer_routages_bilan, executer_banc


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
