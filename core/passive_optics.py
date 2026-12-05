"""Modèles des composants optiques passifs du banc FBG.

Modélise le coupleur de référence 90/10, le circulateur optique 3 ports,
le coupleur 50/50 (avec terminaison adaptée ou extrémité clivée à l'air)
et les pertes de connectique/épissures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core.types import SignalOptique, TerminaisonCoupleur


@dataclass(frozen=True)
class Coupleur9010:
    """Coupleur 90/10 de séparation source / référence spectrale."""

    ratio_9010: float = 0.90
    el_db: float = 0.20

    @property
    def perte_voie_principale_db(self) -> float:
        """Perte d'insertion totale de la voie principale (90 %) en dB."""
        return -10.0 * math.log10(max(self.ratio_9010, 1e-6)) + self.el_db

    @property
    def perte_voie_moniteur_db(self) -> float:
        """Perte d'insertion totale de la voie de surveillance (10 %) en dB."""
        return -10.0 * math.log10(max(1.0 - self.ratio_9010, 1e-6)) + self.el_db

    @property
    def transmission_principale_lin(self) -> float:
        """Facteur de transmission linéaire en puissance de la voie principale."""
        return self.ratio_9010 * (10.0 ** (-self.el_db / 10.0))

    @property
    def transmission_moniteur_lin(self) -> float:
        """Facteur de transmission linéaire en puissance de la voie moniteur."""
        return (1.0 - self.ratio_9010) * (10.0 ** (-self.el_db / 10.0))

    def appliquer_voie_principale(self, signal: SignalOptique) -> SignalOptique:
        """Transmet le signal sur la voie principale (90 %)."""
        return signal.mise_a_echelle(self.transmission_principale_lin)

    def appliquer_voie_moniteur(self, signal: SignalOptique) -> SignalOptique:
        """Transmet le signal sur la voie de référence spectrale (10 %)."""
        return signal.mise_a_echelle(self.transmission_moniteur_lin)


@dataclass(frozen=True)
class Circulateur:
    """Circulateur optique à 3 ports avec isolation finie port 1 → port 3."""

    il12_db: float = 1.0
    il23_db: float = 1.0
    iso13_db: float = 45.0

    @property
    def perte_12_db(self) -> float:
        """Perte d'insertion port 1 → port 2 en dB."""
        return self.il12_db

    @property
    def perte_23_db(self) -> float:
        """Perte d'insertion port 2 → port 3 en dB."""
        return self.il23_db

    @property
    def transmission_12_lin(self) -> float:
        """Transmission linéaire port 1 → port 2."""
        return 10.0 ** (-self.il12_db / 10.0)

    @property
    def transmission_23_lin(self) -> float:
        """Transmission linéaire port 2 → port 3."""
        return 10.0 ** (-self.il23_db / 10.0)

    @property
    def fuite_13_lin(self) -> float:
        """Diaphonie optique directe port 1 → port 3 (fond de fuite)."""
        return 10.0 ** (-self.iso13_db / 10.0)

    def appliquer_aller(self, signal: SignalOptique) -> SignalOptique:
        """Applique la traversée port 1 → port 2."""
        return signal.mise_a_echelle(self.transmission_12_lin)

    def appliquer_retour(self, signal: SignalOptique) -> SignalOptique:
        """Applique la traversée port 2 → port 3."""
        return signal.mise_a_echelle(self.transmission_23_lin)


@dataclass(frozen=True)
class Coupleur5050:
    """Coupleur symétrique 50/50 bas coût pour interrogation en réflexion."""

    el_db: float = 0.30
    terminaison: TerminaisonCoupleur = "Adaptée (-60 dB)"

    @property
    def perte_traversee_db(self) -> float:
        """Perte pour une traversée simple (3,01 dB + EL) en dB."""
        return -10.0 * math.log10(0.5) + self.el_db

    @property
    def perte_aller_retour_db(self) -> float:
        """Perte théorique aller-retour (≈ 6,62 dB pour EL = 0,30 dB)."""
        return 2.0 * self.perte_traversee_db

    @property
    def transmission_traversee_lin(self) -> float:
        """Transmission linéaire pour une traversée simple."""
        return 0.5 * (10.0 ** (-self.el_db / 10.0))

    @property
    def return_loss_db(self) -> float:
        """Réflectance de retour (RL, valeur positive d'atténuation) de la branche libre."""
        return 60.0 if self.terminaison == "Adaptée (-60 dB)" else 14.3

    @property
    def retroreflexion_lin(self) -> float:
        """Fraction de puissance entrant dans le coupleur revenant vers le détecteur."""
        return (self.transmission_traversee_lin**2) * (10.0 ** (-self.return_loss_db / 10.0))

    def appliquer_traversee(self, signal: SignalOptique) -> SignalOptique:
        """Applique une traversée de 3 dB + perte d'excès."""
        return signal.mise_a_echelle(self.transmission_traversee_lin)


@dataclass(frozen=True)
class PertesConnecteurs:
    """Pertes cumulées d'un ensemble de connecteurs et épissures sur une traversée."""

    n_conn: int = 2
    il_conn_db: float = 0.30

    @property
    def perte_db(self) -> float:
        """Perte d'une traversée complète en dB."""
        return float(self.n_conn) * self.il_conn_db

    @property
    def transmission_lin(self) -> float:
        """Transmission linéaire pour une traversée."""
        return 10.0 ** (-self.perte_db / 10.0)

    def appliquer(self, signal: SignalOptique) -> SignalOptique:
        """Applique l'atténuation des connecteurs au signal."""
        return signal.mise_a_echelle(self.transmission_lin)
