"""Types contractuels, grilles spectrales et structures de configuration du banc FBG.

Définit l'ensemble des constantes physiques, types littéraux, dataclasses
figées de configuration (sérialisables en dictionnaire) et dataclasses de
résultats du simulateur 750–900 nm, ainsi que la fonction ``valider_config``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Mapping, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

# ---------------------------------------------------------------------------
# Constantes physiques et domaine spectral contractuel
# ---------------------------------------------------------------------------

LAMBDA_MIN_NM: float = 745.0
LAMBDA_MAX_NM: float = 905.0
PAS_DEFAUT_NM: float = 0.005

C_M_S: float = 299_792_458.0
H_J_S: float = 6.62607015e-34
G_M_S2: float = 9.81

# ---------------------------------------------------------------------------
# Types littéraux contractuels (100 % français)
# ---------------------------------------------------------------------------

Materiau = Literal["Silice", "PMMA"]
ModeleDispersionPMMA = Literal["Sultanova", "Tsuda"]
ModeInterrogation = Literal["Réflexion", "Transmission"]
RoutageOptique = Literal["Circulateur 3 ports", "Coupleur 50/50"]
TerminaisonCoupleur = Literal["Adaptée (-60 dB)", "Clivée air (-14.3 dB)"]
ProfilApodisation = Literal["Uniforme", "Gaussienne", "Cosinus surélevé"]
MethodeMecanique = Literal[
    "Déformation directe",
    "Vis micrométrique",
    "Flexion 4 points / 2 appuis",
    "Poutre encastrée-libre (Cantilever)",
]
MateriauBarreau = Literal["Aluminium", "Acier", "PMMA", "Personnalisé"]
MethodeDemodulation = Literal[
    "Maximum brut",
    "Interpolation parabolique",
    "Centroïde pondéré",
    "Ajustement Gaussien (lmfit)",
]
StatutAjustement = Literal[
    "lmfit",
    "curve_fit",
    "centroide",
    "parabolique",
    "argmax",
    "echec",
]
EchelleSpectre = Literal[
    "Puissance optique (mW)",
    "Coups CCD (ADU)",
    "Puissance normalisée",
    "DSP (dBm/nm)",
]
ModeleSpectrometre = Literal[
    "JINSP SR75C-G08",
    "HR compact 750–900 nm (2048 px)",
    "Haute résolution 800–880 nm (4096 px)",
]


def grille_spectrale(pas_nm: float = PAS_DEFAUT_NM) -> NDArray[np.float64]:
    """Construit la grille spectrale haute résolution par indexation exacte.

    Paramètres
    ----------
    pas_nm : float, optionnel
        Pas d'échantillonnage spectral en nanomètres (défaut ``0.005`` nm).

    Retourne
    -------
    NDArray[np.float64]
        Vecteur croissant des longueurs d'onde sur ``[745.0, 905.0]`` nm
        (32 001 points exactement pour le pas par défaut).
    """
    pas = max(float(pas_nm), 1e-4)
    nb_points = int(round((LAMBDA_MAX_NM - LAMBDA_MIN_NM) / pas)) + 1
    indices = np.arange(nb_points, dtype=np.float64)
    return LAMBDA_MIN_NM + indices * pas


# ---------------------------------------------------------------------------
# Structure fondamentale de signal optique
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalOptique:
    """Signal optique spectral défini par sa densité spectrale de puissance.

    Attributs
    ---------
    lambda_nm : NDArray[np.float64]
        Grille de longueurs d'onde en nanomètres.
    dsp_w_par_nm : NDArray[np.float64]
        Densité spectrale de puissance (DSP) en W/nm.
    """

    lambda_nm: NDArray[np.float64]
    dsp_w_par_nm: NDArray[np.float64]

    def puissance_totale_w(self) -> float:
        """Calcule la puissance optique intégrée en watts via la méthode des trapèzes."""
        if self.lambda_nm.size < 2:
            return 0.0
        valeur = float(trapezoid(self.dsp_w_par_nm, self.lambda_nm))
        return max(valeur, 0.0)

    def puissance_totale_dbm(self) -> float:
        """Calcule la puissance optique intégrée en dBm (plancher -200 dBm)."""
        p_w = self.puissance_totale_w()
        if p_w <= 1e-23:
            return -200.0
        return 10.0 * math.log10(p_w * 1e3)

    def mise_a_echelle(self, facteur: float) -> SignalOptique:
        """Retourne un nouveau signal multiplié par un facteur scalaire positif."""
        return SignalOptique(
            lambda_nm=self.lambda_nm,
            dsp_w_par_nm=self.dsp_w_par_nm * float(facteur),
        )

    def multiplier(self, transfert: NDArray[np.float64]) -> SignalOptique:
        """Applique une fonction de transfert spectrale point à point."""
        return SignalOptique(
            lambda_nm=self.lambda_nm,
            dsp_w_par_nm=self.dsp_w_par_nm * transfert,
        )


# ---------------------------------------------------------------------------
# Dataclasses figées de configuration (sérialisables pour le cache Streamlit)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigSLED:
    """Configuration radiométrique de la source SLED fibrée."""

    lambda0_nm: float = 850.0
    fwhm_nm: float = 40.0
    p0_mw: float = 10.0
    ordre_m: float = 1.0
    ripple_db: float = 0.15
    l_puce_mm: float = 0.5
    ng_puce: float = 3.6
    derive_p_pct: float = 0.0
    inclure_pertes_injection: bool = False

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigSLED:
        """Reconstruit une instance ``ConfigSLED`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigMateriau:
    """Configuration du matériau de fibre optique (silice ou polymère PMMA)."""

    nom: Materiau = "Silice"
    modele_pmma: ModeleDispersionPMMA = "Sultanova"
    utiliser_bibliotheque: bool = True
    pe_pmma_isotrope: bool = False
    e_pmma_gpa: float = 1.0
    dndt_pmma: float = -130e-6
    att_pmma_db_m: float = 0.20
    s_t_override_pm_k: Optional[float] = None

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigMateriau:
        """Reconstruit une instance ``ConfigMateriau`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigFBG:
    """Paramètres géométriques et optiques d'un réseau de Bragg sur fibre."""

    lambda_b0_nm: float = 850.0
    longueur_mm: float = 10.0
    dn_ac: float = 6.5e-5
    eta: float = 0.80
    dn_dc: float = 0.0
    apodisation: ProfilApodisation = "Uniforme"
    l_fibre_m: float = 2.0

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigFBG:
        """Reconstruit une instance ``ConfigFBG`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigOptique:
    """Configuration de la topologie optique et des composants passifs."""

    mode: ModeInterrogation = "Réflexion"
    routage: RoutageOptique = "Circulateur 3 ports"
    terminaison: TerminaisonCoupleur = "Adaptée (-60 dB)"
    ratio_9010: float = 0.90
    el_9010_db: float = 0.20
    normaliser_voie10: bool = True
    il12_db: float = 1.0
    il23_db: float = 1.0
    iso13_db: float = 45.0
    el_5050_db: float = 0.30
    n_conn: int = 2
    il_conn_db: float = 0.30
    d_sep_m: float = 0.2

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigOptique:
        """Reconstruit une instance ``ConfigOptique`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigMecanique:
    """Paramètres du système de sollicitation mécanique (4 bancs continus)."""

    contrainte_active: bool = True
    methode: MethodeMecanique = "Déformation directe"
    eta_collage: float = 1.00
    eps_direct_ue: float = 1000.0
    l0_mm: float = 100.0
    pas_vis_mm: float = 0.5
    delta_l_mm: float = 0.1
    materiau_barreau: MateriauBarreau = "Aluminium"
    e_bar_gpa: float = 69.0
    nu_bar: float = 0.33
    b_mm: float = 30.0
    h_mm: float = 4.0
    a_mm: float = 100.0
    masse_kg: float = 1.0
    l_cant_mm: float = 300.0
    h_cant_mm: float = 2.0
    x0_mm: float = 50.0
    fleche_mm: float = 5.0

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigMecanique:
        """Reconstruit une instance ``ConfigMecanique`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigThermique:
    """Paramètres d'environnement thermique et de référence température."""

    t0_c: float = 20.0
    t_c: float = 20.0
    ref_temp_active: bool = True

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigThermique:
        """Reconstruit une instance ``ConfigThermique`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigSpectrometre:
    """Paramètres physiques du spectromètre CCD silicium (SR75C-G08 par défaut)."""

    fwhm_inst_nm: float = 0.25
    t_int_ms: float = 10.0
    bruit_actif: bool = True
    seed: int = 42
    bruit_repetabilite_connecteur: bool = False
    sigma_rep_nm: float = 0.0
    lambda_centre_nm: float = 845.0
    span_nm: float = 30.0
    modele: ModeleSpectrometre = "JINSP SR75C-G08"

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigSpectrometre:
        """Reconstruit une instance ``ConfigSpectrometre`` depuis un dictionnaire."""
        copie = dict(donnees)
        if copie.get("modele") == "JINSP SR75C-G08 (Certifié)":
            copie["modele"] = "JINSP SR75C-G08"
        copie.setdefault("modele", "JINSP SR75C-G08")
        return cls(**copie)


@dataclass(frozen=True)
class ConfigDemodulation:
    """Configuration de l'algorithme de démodulation et des incertitudes GUM."""

    methode: MethodeDemodulation = "Ajustement Gaussien (lmfit)"
    incert_rel_keps: float = 0.01
    incert_rel_kt: float = 0.01

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise la configuration en dictionnaire."""
        return asdict(self)

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigDemodulation:
        """Reconstruit une instance ``ConfigDemodulation`` depuis un dictionnaire."""
        return cls(**dict(donnees))


@dataclass(frozen=True)
class ConfigBanc:
    """Configuration complète et hachable du banc optique à capteurs FBG."""

    sled: ConfigSLED = field(default_factory=ConfigSLED)
    materiau: ConfigMateriau = field(default_factory=ConfigMateriau)
    fbg_capteur: ConfigFBG = field(default_factory=lambda: ConfigFBG(lambda_b0_nm=850.0))
    fbg_reference: ConfigFBG = field(default_factory=lambda: ConfigFBG(lambda_b0_nm=840.0))
    optique: ConfigOptique = field(default_factory=ConfigOptique)
    mecanique: ConfigMecanique = field(default_factory=ConfigMecanique)
    thermique: ConfigThermique = field(default_factory=ConfigThermique)
    spectrometre: ConfigSpectrometre = field(default_factory=ConfigSpectrometre)
    demod: ConfigDemodulation = field(default_factory=ConfigDemodulation)
    pas_nm: float = PAS_DEFAUT_NM

    def vers_dict(self) -> dict[str, Any]:
        """Sérialise l'ensemble de la configuration en dictionnaire imbriqué."""
        return {
            "sled": self.sled.vers_dict(),
            "materiau": self.materiau.vers_dict(),
            "fbg_capteur": self.fbg_capteur.vers_dict(),
            "fbg_reference": self.fbg_reference.vers_dict(),
            "optique": self.optique.vers_dict(),
            "mecanique": self.mecanique.vers_dict(),
            "thermique": self.thermique.vers_dict(),
            "spectrometre": self.spectrometre.vers_dict(),
            "demod": self.demod.vers_dict(),
            "pas_nm": float(self.pas_nm),
        }

    @classmethod
    def depuis_dict(cls, donnees: Mapping[str, Any]) -> ConfigBanc:
        """Reconstruit ``ConfigBanc`` depuis un dictionnaire sérialisé."""
        return cls(
            sled=ConfigSLED.depuis_dict(donnees["sled"]),
            materiau=ConfigMateriau.depuis_dict(donnees["materiau"]),
            fbg_capteur=ConfigFBG.depuis_dict(donnees["fbg_capteur"]),
            fbg_reference=ConfigFBG.depuis_dict(donnees["fbg_reference"]),
            optique=ConfigOptique.depuis_dict(donnees["optique"]),
            mecanique=ConfigMecanique.depuis_dict(donnees["mecanique"]),
            thermique=ConfigThermique.depuis_dict(donnees["thermique"]),
            spectrometre=ConfigSpectrometre.depuis_dict(donnees["spectrometre"]),
            demod=ConfigDemodulation.depuis_dict(donnees["demod"]),
            pas_nm=float(donnees.get("pas_nm", PAS_DEFAUT_NM)),
        )


# ---------------------------------------------------------------------------
# Dataclasses de résultats et de métrologie
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstantesMateriau:
    """Propriétés optiques, photoélastiques et thermomécaniques résolues."""

    nom: Materiau
    modele_dispersion: str
    source_dispersion: Literal["bibliothèque", "analytique"]
    n_eff_850: float
    e_f_gpa: float
    nu_f: float
    p11: float
    p12: float
    pe: float
    k_eps: float
    alpha_k: float
    dndt_k: float
    k_t_k: float
    s_eps_pm_ue: float
    s_t_pm_k: float
    att_db_m: float
    n_gaine: float
    ouverture_numerique: float
    theta_c_deg: float
    theta_acc_deg: float
    seuil_sur_ue: float
    seuil_alerte_ue: float
    seuil_rupture_ue: float


@dataclass(frozen=True)
class EtatMecanique:
    """État mécanique calculé le long du réseau FBG capteur."""

    eps_z: NDArray[np.float64]
    eps_moy_ue: float
    grad_eps_ue: float
    sigma_f_mpa: float
    eps_perp_ue: float
    force_n: float
    n_tours_vis: float
    statut: str
    marge_rupture_pct: float
    uniforme: bool
    fibre_rompue: bool


@dataclass(frozen=True)
class ResultatSpectrometre:
    """Spectre acquis sur la barrette CCD silicium SR75C-G08."""

    lambda_pixels_nm: NDArray[np.float64]
    adu: NDArray[np.float64]
    saturation_detectee: bool
    pas_local_nm: NDArray[np.float64]
    puissance_pixel_w: NDArray[np.float64]
    masque_fenetre: NDArray[np.bool_]


@dataclass(frozen=True)
class EtapeBilan:
    """Étape ordonnée du bilan de puissance optique du banc."""

    nom_etape: str
    perte_db: float
    puissance_mw: float
    puissance_dbm: float


@dataclass(frozen=True)
class MesurePic:
    """Résultat brut d'un détecteur de pic ou creux spectral."""

    lambda_nm: float
    fwhm_nm: float
    amplitude: float
    r2: float
    stderr_nm: float
    statut_ajustement: StatutAjustement


@dataclass(frozen=True)
class ResultatDemodulation:
    """Grandeurs démodulées avec propagation d'incertitudes GUM (``UFloat``)."""

    lambda_capteur_nm: Any
    lambda_ref_nm: Optional[Any]
    lambda_capteur0_nm: Any
    lambda_ref0_nm: Optional[Any]
    fwhm_nm: float
    r2: float
    stderr_nm: float
    statut_ajustement: StatutAjustement
    epsilon_brute: Any
    epsilon_comp: Optional[Any]
    delta_T_mes: Optional[Any]
    delta_lambda_pm: float
    snr_db: float
    epsilon_min_ue: float
    erreur_abs_ue: float
    erreur_rel_pct: float
    alertes: list[str]


@dataclass(frozen=True)
class SpectresEtat:
    """Ensemble des spectres idéal, mesuré et moniteur pour un état du banc."""

    ideal: SignalOptique
    mesure: ResultatSpectrometre
    moniteur: Optional[ResultatSpectrometre]
    t_norm_pixels: Optional[NDArray[np.float64]]


@dataclass(frozen=True)
class ResultatBanc:
    """Résultat complet d'une exécution du banc FBG (états avant et après)."""

    config: ConfigBanc
    avant: SpectresEtat
    apres: SpectresEtat
    bilan_puissance: list[EtapeBilan]
    alertes: list[str]
    etat_mecanique: EtatMecanique
    mesures: ResultatDemodulation
    mesures_par_methode: dict[str, ResultatDemodulation]
    constantes_materiau: ConstantesMateriau
    eps_vraie_ue: float
    delta_T_vrai_c: float
    fwhm_opt_nm: float
    r_max_fbg: float
    ecart_energie_tmm: float
    fwhm_opt_avant_nm: float = float("nan")
    r_max_fbg_avant: float = 0.0


# ---------------------------------------------------------------------------
# Validation douce (bornage des entrées avec alertes explicites)
# ---------------------------------------------------------------------------


def _borner(
    valeur: float,
    vmin: float,
    vmax: float,
    nom: str,
    alertes: list[str],
) -> float:
    """Borne une grandeur scalaire dans ``[vmin, vmax]`` et consigne tout ajustement."""
    val = float(valeur)
    if math.isnan(val) or math.isinf(val):
        alertes.append(f"Entrée invalide pour {nom} : ramenée à {vmin}.")
        return vmin
    if val < vmin:
        alertes.append(f"Paramètre {nom} borné à sa limite inférieure ({vmin}).")
        return vmin
    if val > vmax:
        alertes.append(f"Paramètre {nom} borné à sa limite supérieure ({vmax}).")
        return vmax
    return val


def valider_config(config: ConfigBanc) -> tuple[ConfigBanc, list[str]]:
    """Valide et borne chaque paramètre de ``ConfigBanc`` sans lever d'exception.

    Retourne
    --------
    tuple[ConfigBanc, list[str]]
        La configuration assainie et la liste des messages d'avertissement.
    """
    alertes: list[str] = []

    sled = replace(
        config.sled,
        lambda0_nm=_borner(config.sled.lambda0_nm, 780.0, 880.0, "λ₀ SLED (nm)", alertes),
        fwhm_nm=_borner(config.sled.fwhm_nm, 15.0, 80.0, "FWHM SLED (nm)", alertes),
        p0_mw=_borner(config.sled.p0_mw, 0.05, 25.0, "Puissance SLED P₀ (mW)", alertes),
        ordre_m=_borner(config.sled.ordre_m, 1.0, 3.0, "Ordre super-gaussien m", alertes),
        ripple_db=_borner(config.sled.ripple_db, 0.0, 1.0, "Ondulation SLED (dB)", alertes),
        l_puce_mm=_borner(config.sled.l_puce_mm, 0.05, 5.0, "Longueur puce SLED (mm)", alertes),
        ng_puce=_borner(config.sled.ng_puce, 1.5, 5.0, "Indice de groupe puce SLED", alertes),
        derive_p_pct=_borner(config.sled.derive_p_pct, -20.0, 20.0, "Dérive SLED (%)", alertes),
    )

    mat = replace(
        config.materiau,
        e_pmma_gpa=_borner(config.materiau.e_pmma_gpa, 1.0, 3.2, "Module E PMMA (GPa)", alertes),
        dndt_pmma=_borner(config.materiau.dndt_pmma, -160e-6, -100e-6, "dn/dT PMMA (/K)", alertes),
        att_pmma_db_m=_borner(config.materiau.att_pmma_db_m, 0.10, 1.00, "Atténuation PMMA (dB/m)", alertes),
    )

    fbg_c = replace(
        config.fbg_capteur,
        lambda_b0_nm=_borner(config.fbg_capteur.lambda_b0_nm, 755.0, 895.0, "λ_B0 capteur (nm)", alertes),
        longueur_mm=_borner(config.fbg_capteur.longueur_mm, 2.0, 30.0, "Longueur réseau capteur (mm)", alertes),
        dn_ac=_borner(config.fbg_capteur.dn_ac, 1e-5, 5e-4, "Modulation δn_ac capteur", alertes),
        eta=_borner(config.fbg_capteur.eta, 0.1, 1.0, "Confinement modal η capteur", alertes),
        dn_dc=_borner(config.fbg_capteur.dn_dc, 0.0, 1e-3, "Modulation δn_dc capteur", alertes),
        l_fibre_m=_borner(config.fbg_capteur.l_fibre_m, 0.2, 20.0, "Longueur fibre liaison (m)", alertes),
    )

    fbg_r = replace(
        config.fbg_reference,
        lambda_b0_nm=_borner(config.fbg_reference.lambda_b0_nm, 755.0, 895.0, "λ_B0 référence (nm)", alertes),
        longueur_mm=_borner(config.fbg_reference.longueur_mm, 2.0, 30.0, "Longueur réseau référence (mm)", alertes),
        dn_ac=_borner(config.fbg_reference.dn_ac, 1e-5, 5e-4, "Modulation δn_ac référence", alertes),
        eta=_borner(config.fbg_reference.eta, 0.1, 1.0, "Confinement modal η référence", alertes),
        dn_dc=_borner(config.fbg_reference.dn_dc, 0.0, 1e-3, "Modulation δn_dc référence", alertes),
        l_fibre_m=_borner(config.fbg_reference.l_fibre_m, 0.2, 20.0, "Longueur fibre référence (m)", alertes),
    )

    if config.thermique.ref_temp_active and abs(fbg_c.lambda_b0_nm - fbg_r.lambda_b0_nm) < 5.0:
        nouvelle_ref = fbg_c.lambda_b0_nm - 10.0
        if nouvelle_ref < 755.0:
            nouvelle_ref = fbg_c.lambda_b0_nm + 10.0
        alertes.append(
            f"Écart WDM insuffisant (< 5 nm) entre référence et capteur : "
            f"λ_B,réf recalée à {nouvelle_ref:.1f} nm."
        )
        fbg_r = replace(fbg_r, lambda_b0_nm=nouvelle_ref)

    opt = replace(
        config.optique,
        ratio_9010=_borner(config.optique.ratio_9010, 0.50, 0.99, "Ratio coupleur 90/10", alertes),
        el_9010_db=_borner(config.optique.el_9010_db, 0.0, 2.0, "Perte d'excès 90/10 (dB)", alertes),
        il12_db=_borner(config.optique.il12_db, 0.5, 2.5, "IL12 circulateur (dB)", alertes),
        il23_db=_borner(config.optique.il23_db, 0.5, 2.5, "IL23 circulateur (dB)", alertes),
        iso13_db=_borner(config.optique.iso13_db, 30.0, 60.0, "Isolation ISO13 (dB)", alertes),
        el_5050_db=_borner(config.optique.el_5050_db, 0.0, 2.0, "Perte d'excès 50/50 (dB)", alertes),
        n_conn=int(_borner(float(config.optique.n_conn), 0.0, 10.0, "Nombre de connecteurs", alertes)),
        il_conn_db=_borner(config.optique.il_conn_db, 0.0, 2.0, "Perte connecteur (dB)", alertes),
        d_sep_m=_borner(config.optique.d_sep_m, 0.01, 10.0, "Distance inter-réseaux (m)", alertes),
    )

    meca = replace(
        config.mecanique,
        eta_collage=_borner(config.mecanique.eta_collage, 0.50, 1.00, "Efficacité de collage", alertes),
        eps_direct_ue=_borner(config.mecanique.eps_direct_ue, -100_000.0, 100_000.0, "Déformation directe (µε)", alertes),
        l0_mm=_borner(config.mecanique.l0_mm, 5.0, 1000.0, "Longueur pincée L₀ (mm)", alertes),
        pas_vis_mm=_borner(config.mecanique.pas_vis_mm, 0.05, 5.0, "Pas de vis (mm/tour)", alertes),
        delta_l_mm=_borner(config.mecanique.delta_l_mm, -2.0, 2.0, "Déplacement vis ΔL (mm)", alertes),
        e_bar_gpa=_borner(config.mecanique.e_bar_gpa, 0.5, 400.0, "Module E barreau (GPa)", alertes),
        nu_bar=_borner(config.mecanique.nu_bar, 0.10, 0.49, "Coefficient de Poisson barreau", alertes),
        b_mm=_borner(config.mecanique.b_mm, 2.0, 200.0, "Largeur barreau b (mm)", alertes),
        h_mm=_borner(config.mecanique.h_mm, 0.5, 50.0, "Hauteur barreau h (mm)", alertes),
        a_mm=_borner(config.mecanique.a_mm, 5.0, 500.0, "Porte-à-faux a (mm)", alertes),
        masse_kg=_borner(config.mecanique.masse_kg, -5.0, 5.0, "Masse appliquée (kg)", alertes),
        l_cant_mm=_borner(config.mecanique.l_cant_mm, 20.0, 1000.0, "Longueur cantilever L (mm)", alertes),
        h_cant_mm=_borner(config.mecanique.h_cant_mm, 0.2, 30.0, "Épaisseur cantilever h (mm)", alertes),
        x0_mm=_borner(config.mecanique.x0_mm, 0.0, 900.0, "Position FBG x₀ (mm)", alertes),
        fleche_mm=_borner(config.mecanique.fleche_mm, -30.0, 30.0, "Flèche cantilever δ (mm)", alertes),
    )

    therm = replace(
        config.thermique,
        t0_c=_borner(config.thermique.t0_c, -20.0, 50.0, "Température référence T₀ (°C)", alertes),
        t_c=_borner(config.thermique.t_c, 0.0, 70.0, "Température banc T (°C)", alertes),
    )

    spec = replace(
        config.spectrometre,
        fwhm_inst_nm=_borner(config.spectrometre.fwhm_inst_nm, 0.05, 1.00, "Résolution spectromètre (nm)", alertes),
        t_int_ms=_borner(config.spectrometre.t_int_ms, 1.0, 100.0, "Temps d'intégration (ms)", alertes),
        sigma_rep_nm=_borner(config.spectrometre.sigma_rep_nm, 0.0, 0.03, "Gigue répétabilité σ_rep (nm)", alertes),
        lambda_centre_nm=_borner(config.spectrometre.lambda_centre_nm, 750.0, 900.0, "λ centre fenêtre (nm)", alertes),
        span_nm=_borner(config.spectrometre.span_nm, 2.0, 154.0, "Span fenêtre (nm)", alertes),
    )

    demod = replace(
        config.demod,
        incert_rel_keps=_borner(config.demod.incert_rel_keps, 0.0, 0.20, "Incertitude relative k_ε", alertes),
        incert_rel_kt=_borner(config.demod.incert_rel_kt, 0.0, 0.20, "Incertitude relative k_T", alertes),
    )

    pas = _borner(config.pas_nm, 0.001, 0.02, "Pas spectral simulation (nm)", alertes)
    return replace(
        config,
        sled=sled,
        materiau=mat,
        fbg_capteur=fbg_c,
        fbg_reference=fbg_r,
        optique=opt,
        mecanique=meca,
        thermique=therm,
        spectrometre=spec,
        demod=demod,
        pas_nm=pas,
    ), alertes
