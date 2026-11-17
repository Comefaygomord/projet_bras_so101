"""
cinematique_inverse.py : cible de pince [x, y, z, dx, dy, dz, ux, uy, uz] -> positions des servos (pas), dans les butées.

    from cinematique_inverse import ik, limites_calibration
    r = ik([250, 60, 110, 0.3, 0.1, -0.95, 0.0, 1.0, 0.1])
    r["atteignable"], r["pas"], r["erreur_position_mm"], r["erreur_direction_deg"], r["erreur_rotation_deg"], r["raison"]

LE PROBLÈME SE COUPE EN DEUX (découplage exact) :
  1. (p, d) ne dépendent PAS du roll -> 4 servos (base, épaule, coude, poignet flex) : moindres carrés ci-dessous ;
  2. u (direction des mâchoires) ne dépend, une fois les 4 premiers fixés, QUE du roll -> formule directe :
         le roll tourne le repère de la pince autour de son axe z_g = −d :  x_g(r) = cos φ · x₀ + sin φ · y₀
         (x₀, y₀ = axes x, y de gripper_link pour un roll r₀ quelconque), donc pour amener x_g sur u :
         u' = projection de u dans le plan ⟂ d, normalisée ;   φ = atan2(u'·y₀, u'·x₀) ;   roll = r₀ + φ · 4096/2π
     parmi roll, roll ± 4096 on garde celui qui est DANS les limites du servo 5 (il ne fait pas un tour complet :
     environ 336° utiles). Si aucun ne l'est (u demandé dans la zone morte du roll), on prend la limite la plus proche
     et l'erreur de rotation le dit.
  Une cible à 6 valeurs (sans u) est encore acceptée : le roll est alors celui de la pose de départ.

POURQUOI c'est un problème de moindres carrés (et pas une équation exacte) :
  la cible a 5 contraintes (3 de position + 2 de direction, d est unitaire) mais seuls 4 servos les influencent :
  base, épaule, coude, poignet flex. Le poignet ROLL tourne autour de l'axe de la pince (d) : il ne change ni le
  point p (sur son axe) ni la direction d. Géométriquement, d doit être dans le plan vertical du bras.
  Les cibles du dataset sont donc atteignables exactement (elles viennent du vrai bras), mais une prédiction
  légèrement incohérente ne l'est pas : on cherche les 4 angles qui la rapprochent le plus.

MATHS : on minimise sur x = (pas_1..pas_4), DANS les limites [lo_i, hi_i] (butées) :
      F(x) = Σ ((p(x) − p*) / 1 mm)²  +  Σ ((d(x) − d*) · (180/π) · POIDS_DIRECTION)²
  p(x), d(x) = cinématique directe (modele_bras.fk_batch). POIDS_DIRECTION = 0,3 : 1° d'écart compte comme 0,3 mm,
  la POSITION est prioritaire. Solveur : scipy.optimize.least_squares (méthode « trf », qui gère les bornes),
  lancé depuis plusieurs points de départ (le meilleur gagne) ; résultat déterministe.
  Atteignable si erreur de position ≤ TOL_MM ET erreur de direction ≤ TOL_DEG.
Poignet roll : calculé depuis u (voir plus haut) ; sinon valeur donnée (roll_pas), sinon pose de départ, sinon 2048.
Pince : non prédite -> gérée par la saisie (ouverture, serrage).
Bibliothèques : numpy, scipy (optimize.least_squares), json/os/sys (stdlib) ; ml_pince/modele_bras.py.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

ICI = os.path.dirname(os.path.abspath(__file__))
ML = os.path.join(os.path.dirname(ICI), "ml_pince")
if ML not in sys.path:
    sys.path.insert(0, ML)
from modele_bras import MILIEU_DEG, PROJET, JOINTS, PAS_RAD, fk_batch    # noqa: E402

CALIBRATION = os.path.join(PROJET, "bras", "calibration_bras.json")
PAS_PAR_DEG = 4096 / 360
POIDS_DIRECTION = 0.3          # mm par degré
TOL_MM = 3.0                   # tolérance de position pour dire « atteignable »
TOL_DEG = 8.0                  # tolérance de direction
TOL_ROT_DEG = 8.0              # tolérance de rotation des mâchoires autour de d (roll)
MARGE_PAS = 20                 # marge de sécurité avant chaque butée (≈ 1,8°)


def limites_calibration(fichier=CALIBRATION, marge_pas=MARGE_PAS):
    """{id: (pas_min, pas_max)} = limites de la calibration (= tes butées réelles), resserrées de marge_pas."""
    with open(fichier, encoding="utf-8") as f:
        s = json.load(f)["servos"]
    return {int(i): (v["limite_min"] + marge_pas, v["limite_max"] - marge_pas) for i, v in s.items()}


def pince_de(pas6):
    """Cinématique directe d'une pose : [x, y, z (mm), dx, dy, dz, ux, uy, uz]."""
    T = fk_batch(np.asarray(pas6, float)[None])[0]
    return np.r_[T[:3, 3] * 1000, -T[:3, 2], T[:3, 0]]


def roll_pour_u(pas6, u, limites):
    """Roll (pas) qui amène l'axe des mâchoires sur u, les 4 premiers servos de pas6 étant fixés.
    Renvoie (roll, erreur_deg) ; erreur > 0 seulement si le roll voulu est hors des limites du servo 5."""
    T = fk_batch(np.asarray(pas6, float)[None])[0]
    x0, y0, z = T[:3, 0], T[:3, 1], T[:3, 2]
    u = np.asarray(u, float)
    u = u - (u @ z) * z                      # projection dans le plan ⟂ d
    n = np.linalg.norm(u)
    if n < 1e-9:                             # u parallèle à d : aucune info de rotation -> on garde le roll
        return float(pas6[4]), 0.0
    u = u / n
    phi = np.arctan2(u @ y0, u @ x0)         # angle (rad) de x0 vers u autour de z_g
    r = pas6[4] + phi / PAS_RAD
    lo, hi = limites[5]
    dedans = [r + k * 4096 for k in (0, -1, 1) if lo <= r + k * 4096 <= hi]
    if dedans:
        return float(min(dedans, key=lambda v: abs(v - pas6[4]))), 0.0
    # zone morte : limite la plus proche (sur le cercle) ; erreur = angle restant
    def dist(b):
        return min((r - b) % 4096, (b - r) % 4096)
    best = min((lo, hi), key=dist)
    return float(best), float(np.degrees(dist(best) * PAS_RAD))


def _depart_candidats(p, limites, depart_pas=None):
    """Points de départ du solveur : la pose de départ (continuité) + une grille autour de l'azimut de la cible.
    Base : vu du dessus, +pas tourne en sens horaire (vers −y), donc q_base ≈ −atan2(y, x)."""
    q_base = -np.degrees(np.arctan2(p[1], p[0]))
    base = 2048 + (q_base - MILIEU_DEG["shoulder_pan"]) * PAS_PAR_DEG
    c = [] if depart_pas is None else [list(depart_pas[:4])]
    for epaule in (2000, 2300, 2600):
        for coude in (1500, 1900, 2300, 2700):
            for poignet in (2300, 2700, 3100):
                c.append([base, epaule, coude, poignet])
    lo = np.array([limites[i][0] for i in range(1, 5)], float)
    hi = np.array([limites[i][1] for i in range(1, 5)], float)
    return [np.clip(np.asarray(x, float), lo + 1e-6, hi - 1e-6) for x in c], lo, hi


def ik(pince, limites=None, depart_pas=None, roll_pas=None, pince_pas=None, seulement_depart=False):
    """pince = [x, y, z (mm), dx, dy, dz, ux, uy, uz] (d, u normalisés ici ; 6 valeurs acceptées). Renvoie un dict :
       atteignable, raison, pas (liste de 6, servos 1..6), erreur_position_mm, erreur_direction_deg,
       erreur_rotation_deg (None sans u), pince_obtenue (9 valeurs).
    roll_pas  : force le roll (u est alors ignoré) ;
    limites   : {id: (min, max)} (défaut : ta calibration) ;
    depart_pas: pose actuelle (6 pas) : point de départ du solveur ; donne la pince par défaut, et le roll seulement
                si la cible n'a pas de u ;
    seulement_depart=True : un seul départ (suivi de trajectoire : continuité, rapide)."""
    limites = limites or limites_calibration()
    cible = np.asarray(pince, float)
    p_c, d_c = cible[:3], cible[3:6] / np.linalg.norm(cible[3:6])
    # roll PROVISOIRE (r0) : il ne change ni p ni d, donc n'influence pas l'étape 1 ; si u est donné, il est
    # remplacé ensuite par roll_pour_u (étape 2)
    roll = roll_pas if roll_pas is not None else (depart_pas[4] if depart_pas is not None else 2048)
    pin = pince_pas if pince_pas is not None else (depart_pas[5] if depart_pas is not None else 2048)
    departs, lo, hi = _depart_candidats(p_c, limites, depart_pas)
    if seulement_depart and depart_pas is not None:
        departs = departs[:1]

    def residus(x):
        T = fk_batch(np.r_[x, roll, pin][None])[0]
        return np.r_[T[:3, 3] * 1000 - p_c, (-T[:3, 2] - d_c) * np.degrees(1) * POIDS_DIRECTION]

    meilleur = None
    for x0 in departs:
        r = least_squares(residus, x0, bounds=(lo, hi), method="trf", x_scale=50.0, xtol=1e-6, ftol=1e-9)
        if meilleur is None or r.cost < meilleur.cost:
            meilleur = r
        if meilleur.cost < 1e-8:          # solution exacte trouvée : inutile d'essayer les autres départs
            break
    pas = [float(v) for v in meilleur.x] + [float(roll), float(pin)]
    a_u = len(cible) >= 9 and roll_pas is None
    e_rot = None
    if a_u:                                  # étape 2 : roll depuis u (formule directe)
        pas[4], _ = roll_pour_u(pas, cible[6:9], limites)
    obtenu = pince_de(pas)
    e_pos = float(np.linalg.norm(obtenu[:3] - p_c))
    e_dir = float(np.degrees(np.arccos(np.clip(obtenu[3:6] @ d_c, -1, 1))))
    if len(cible) >= 9:                      # rotation restante de u autour de d (même formule que evaluation.py)
        z = -obtenu[3:6]
        a = cible[6:9] - (cible[6:9] @ z) * z
        e_rot = float(np.degrees(np.arccos(np.clip(obtenu[6:9] @ (a / (np.linalg.norm(a) or 1)), -1, 1))))
    raisons = []
    if e_rot is not None and a_u and e_rot > TOL_ROT_DEG:
        raisons.append(f"rotation des mâchoires impossible (écart {e_rot:.1f}° > {TOL_ROT_DEG}° : roll demandé dans la "
                       f"zone hors limites du servo 5 {limites[5]})")
    if e_pos > TOL_MM:
        raisons.append(f"position hors de portée (meilleur écart {e_pos:.1f} mm > {TOL_MM} mm)")
    if e_dir > TOL_DEG:
        raisons.append(f"direction impossible pour ce bras (écart {e_dir:.1f}° > {TOL_DEG}° : "
                       "d doit être dans le plan du bras)")
    for k in (5, 6):
        if not limites[k][0] <= pas[k - 1] <= limites[k][1]:
            raisons.append(f"servo {k} ({JOINTS[k - 1]}) demandé à {pas[k - 1]:.0f} hors limites {limites[k]}")
    sur_butee = [i + 1 for i in range(4) if min(pas[i] - lo[i], hi[i] - pas[i]) < 0.5]
    return {"atteignable": not raisons, "raison": " ; ".join(raisons) or "ok", "pas": pas,
            "erreur_position_mm": e_pos, "erreur_direction_deg": e_dir, "erreur_rotation_deg": e_rot,
            "pince_obtenue": obtenu.tolist(),
            "servos_en_butee": sur_butee}
