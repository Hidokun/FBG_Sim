"""Environnement thermique du banc et compensation par FBG de référence.

Calcule l'écart de température ``ΔT = T - T_0``, le décalage spectral
thermique relatif et le biais apparent en micro-déformation lorsque la
référence de température est désactivée.
"""

from __future__ import annotations

from core.types import ConfigThermique, ConstantesMateriau


def delta_temperature(cfg: ConfigThermique) -> float:
    """Retourne l'écart de température ``ΔT = T - T_0`` en kelvins (ou °C)."""
    return float(cfg.t_c) - float(cfg.t0_c)


def decalage_relatif_thermique(k_t: float, delta_t: float) -> float:
    """Calcule la variation relative de longueur d'onde ``k_T · ΔT``."""
    return float(k_t) * float(delta_t)


def biais_thermique_ue(k_t: float, k_eps: float, delta_t: float) -> float:
    """Calcule le biais apparent non compensé ``(k_T / k_ε) · ΔT`` en µε."""
    return (float(k_t) / max(float(k_eps), 1e-12)) * float(delta_t) * 1e6


def verifier_alerte_thermique(
    cfg: ConfigThermique,
    consts: ConstantesMateriau,
) -> list[str]:
    """Génère un avertissement si ``ΔT ≠ 0`` avec la référence thermique sur OFF."""
    d_t = delta_temperature(cfg)
    if not cfg.ref_temp_active and abs(d_t) > 1e-6:
        biais = biais_thermique_ue(consts.k_t_k, consts.k_eps, d_t)
        return [
            f"Dérive thermique non compensée (référence température OFF, ΔT = {d_t:+.1f} °C) : "
            f"biais systématique attendu de {biais:+.1f} µε."
        ]
    return []
