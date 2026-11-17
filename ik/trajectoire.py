"""
trajectoire.py : planifie une SAISIE complète, sans bouger le bras (calcul pur, vérifiable avant d'exécuter).

    from trajectoire import planifier_saisie
    plan = planifier_saisie(pince, depart_pas, origine_pas)
    plan["atteignable"], plan["raison"], plan["segments"], plan["verifications"]

Déroulé planifié (le serrage lui-même se fait à l'exécution, en mesurant la charge : voir station.pincer) :
  1. ouvrir      : pince ouverte de OUVERTURE_DEG (≈ 60°) depuis sa butée fermée, bras immobile ;
  2. approche    : mouvement ARTICULAIRE « minimum jerk » jusqu'au point d'approche  p_a = p − D_APPROCHE · d
                   (D_APPROCHE = 60 mm en arrière de la cible, le long de l'axe de la pince) ;
  3. descente    : LIGNE DROITE de p_a à p, direction de pince constante (une IK tous les ~2 mm) ;
  4. (pincer)    : à l'exécution ;
  5. remontee    : ligne droite p -> p_a (même chemin à l'envers, pince serrée) ;
  6. retour      : mouvement articulaire minimum jerk vers l'ORIGINE de la collecte.
  Si une ligne droite est impossible (point hors portée, saut d'articulation, table), le segment passe en articulaire.

MATHS
  minimum jerk entre deux poses a -> b (le plus doux : accélération continue, nulle aux extrémités) :
      s(τ) = 10 τ³ − 15 τ⁴ + 6 τ⁵,  τ = t/T ∈ [0, 1],   pose(t) = a + s(τ)·(b − a)
      vitesse max = 1,875·|b − a|/T  ->  T = 1,875·max_i|b_i − a_i| / V_MAX  (aucun servo au-dessus de V_MAX).
  ligne droite : p(t) = p_a + s(τ)·(p − p_a) (même profil doux), d constant ; IK à chaque point, en partant du
      point précédent (continuité) ; saut > SAUT_MAX pas entre 2 points = changement de configuration -> refusé.
  Chaque point de chaque segment est vérifié : limites (butées) et table (collisions.verifier_table).
Les poses sont données toutes les DT secondes : la station les envoie aux servos à ce rythme.
Bibliothèques : numpy ; cinematique_inverse.py, collisions.py.
"""
import numpy as np

from cinematique_inverse import ik, limites_calibration, pince_de
from collisions import pas_pince_ouverte, verifier_table

DT = 0.05               # s entre deux consignes (20 Hz, la fréquence du bus servos)
V_MAX = 400.0           # pas/s, vitesse max d'un servo en articulaire (= vitesse lente de la collecte)
V_LIGNE = 30.0          # mm/s en ligne droite
D_APPROCHE = 60.0       # mm
OUVERTURE_DEG = 60.0
SAUT_MAX = 40           # pas entre deux points d'une ligne droite (au-delà : la solution a « sauté »)
MARGE_TABLE_MM = 3.0


def min_jerk(n):
    t = np.linspace(0, 1, n)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def segment_articulaire(a, b, v_max=V_MAX, dt=DT):
    """Poses (liste de 6 pas) de a à b, profil minimum jerk, aucun servo au-dessus de v_max."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    T = max(1.875 * np.abs(b - a).max() / v_max, 2 * dt)
    s = min_jerk(int(np.ceil(T / dt)) + 1)
    return [list(a + si * (b - a)) for si in s]


def segment_lineaire(p_a, p_b, d, depart_pas, limites, v=V_LIGNE, dt=DT):
    """Ligne droite p_a -> p_b, direction d constante. Renvoie (poses, None) ou (None, raison)."""
    p_a, p_b = np.asarray(p_a, float), np.asarray(p_b, float)
    L = np.linalg.norm(p_b - p_a)
    T = max(1.875 * L / v, 2 * dt)
    s = min_jerk(int(np.ceil(T / dt)) + 1)
    poses, prec = [], list(depart_pas)
    for si in s:
        r = ik(np.r_[p_a + si * (p_b - p_a), d], limites, depart_pas=prec, seulement_depart=True)
        if not r["atteignable"]:
            return None, f"ligne droite impossible à {si * L:.0f} mm : {r['raison']}"
        if np.abs(np.array(r["pas"][:4]) - prec[:4]).max() > SAUT_MAX:
            return None, f"ligne droite : saut d'articulation à {si * L:.0f} mm (changement de configuration)"
        poses.append(r["pas"])
        prec = r["pas"]
    return poses, None


def _verifier(poses, limites, marge_mm, depart=None):
    """Limites + table sur chaque pose. Renvoie (ok, détail du pire point).
    Si la pose de départ est elle-même hors limites (ex. origine du servo 4 sous sa limite), l'intervalle permis
    est élargi jusqu'à elle : on accepte de REVENIR dans les limites, jamais de s'en éloigner."""
    pire = None
    lim = {i: (min(limites[i][0], depart[i - 1]) if depart else limites[i][0],
               max(limites[i][1], depart[i - 1]) if depart else limites[i][1]) for i in range(1, 7)}
    for k, p in enumerate(poses):
        hors = [i for i in range(1, 7) if not lim[i][0] - 0.5 <= p[i - 1] <= lim[i][1] + 0.5]
        if hors:
            return False, {"point": k, "probleme": f"servos {hors} hors limites", "pose": p}
        t = verifier_table(p, marge_mm)
        if pire is None or t["garde_mm"] < pire["garde_mm"]:
            pire = {"point": k, **t}
        if not t["ok"]:
            return False, {"point": k, "probleme": f"contact table ({t['piece']}, garde {t['garde_mm']:.1f} mm)", "pose": p}
    return True, pire


def planifier_saisie(pince, depart_pas, origine_pas, limites=None, ouverture_deg=OUVERTURE_DEG,
                     d_approche=D_APPROCHE, marge_table_mm=MARGE_TABLE_MM, roll_pas=None, roll_libre=False):
    """Plan complet d'une saisie, SANS bouger le bras. pince = [x, y, z, dx, dy, dz, ux, uy, uz] (prédiction).
    depart_pas : pose actuelle (6 pas) ; origine_pas : pose de retour (origine de la collecte).
    Roll : donné par u (prédit) ; roll_pas le force ; cible sans u (6 valeurs) : roll de la pose de départ.
    roll_libre=True : si la pince ouverte touche la table, on accepte de tourner les mâchoires (autre roll que u).
    Renvoie {atteignable, raison, ik, pince_ouverte_pas, segments: [{nom, type, poses, dt}], verifications, duree_s}."""
    limites = limites or limites_calibration()
    depart = [float(v) for v in depart_pas]
    ouverte = pas_pince_ouverte(ouverture_deg, limites[6][0])
    plan = {"atteignable": False, "raison": "", "segments": [], "verifications": {}, "pince_ouverte_pas": ouverte}

    # cible (IK), pince ouverte
    cible = ik(pince, limites, depart_pas=depart, roll_pas=roll_pas, pince_pas=ouverte)
    plan["ik"] = cible
    if not cible["atteignable"]:
        plan["raison"] = "cible : " + cible["raison"]
        return plan
    roll = roll0 = cible["pas"][4]          # roll calculé depuis u (ou forcé, ou celui du départ)
    a_u = len(pince) >= 9 and roll_pas is None
    # table à la cible, pince ouverte. Le roll ne change ni p ni d : s'il y a contact ET que le roll est libre
    # (pas de u, ou roll_libre=True), on essaie les rolls les plus proches (±15°, ... ±180°) ; sinon on refuse.
    t = verifier_table(cible["pas"], marge_table_mm)
    if not t["ok"] and roll_pas is None and (not a_u or roll_libre):
        for k in range(1, 13):
            for sgn in (1, -1):
                r2 = roll + sgn * k * 15 * 4096 / 360
                if not limites[5][0] <= r2 <= limites[5][1]:
                    continue
                essai = list(cible["pas"])
                essai[4] = r2
                t2 = verifier_table(essai, marge_table_mm)
                if t2["ok"]:
                    roll, cible["pas"], t = r2, essai, t2
                    plan["verifications"]["roll_change"] = f"roll {roll0:.0f} -> {r2:.0f} pas pour dégager la table"
                    break
            if t["ok"]:
                break
    plan["verifications"]["table_a_la_cible_pince_ouverte"] = t
    if not t["ok"]:
        quel = ("avec l'orientation de mâchoires prédite (u) ; roll_libre=True pour en autoriser une autre"
                if a_u and not roll_libre else "quel que soit le roll")
        plan["raison"] = (f"la pince ouverte à {ouverture_deg:.0f}° toucherait la table à la cible, {quel} "
                          f"({t['piece']}, garde {t['garde_mm']:.1f} mm < {marge_table_mm} mm)")
        return plan
    # point d'approche : D_APPROCHE en arrière le long de d ; s'il est hors de portée, on raccourcit (40, 20 mm)
    p, d = np.asarray(cible["pince_obtenue"][:3]), np.asarray(cible["pince_obtenue"][3:6])
    for dist in (d_approche, 40.0, 20.0):
        p_a = p - dist * d
        appro = ik(np.r_[p_a, d], limites, depart_pas=cible["pas"], roll_pas=roll, pince_pas=ouverte)
        if appro["atteignable"]:
            break
    if not appro["atteignable"]:
        plan["raison"] = "point d'approche (60, 40 et 20 mm avant la cible) : " + appro["raison"]
        return plan
    plan["distance_approche_mm"] = dist

    # segments
    ouvrir = segment_articulaire(depart, depart[:5] + [ouverte])
    approche = segment_articulaire(ouvrir[-1], appro["pas"])
    descente, pb = segment_lineaire(p_a, p, d, appro["pas"], limites)
    type_desc = "ligne droite"
    if descente is None:
        descente, type_desc = segment_articulaire(appro["pas"], cible["pas"]), f"articulaire ({pb})"
    remontee = list(reversed(descente))
    origine = [float(v) for v in origine_pas]
    hors_origine = [i for i in range(1, 7) if not limites[i][0] <= origine[i - 1] <= limites[i][1]]
    origine_bornee = [min(max(origine[i], limites[i + 1][0]), limites[i + 1][1]) for i in range(6)]
    retour = segment_articulaire(remontee[-1], origine_bornee)
    plan["segments"] = [
        {"nom": "ouvrir", "type": "articulaire (pince seule)", "poses": ouvrir, "dt": DT},
        {"nom": "approche", "type": "articulaire minimum jerk", "poses": approche, "dt": DT},
        {"nom": "descente", "type": type_desc, "poses": descente, "dt": DT},
        {"nom": "pincer", "type": "à l'exécution (mesure de la charge)", "poses": [], "dt": DT},
        {"nom": "remontee", "type": type_desc, "poses": remontee, "dt": DT},
        {"nom": "retour", "type": "articulaire minimum jerk", "poses": retour, "dt": DT},
    ]
    # vérifications de TOUS les points (pince ouverte : cas le plus encombrant)
    for seg in plan["segments"]:
        if not seg["poses"]:
            continue
        ok, detail = _verifier(seg["poses"], limites, marge_table_mm if seg["nom"] != "ouvrir" else -1e9,
                               depart=seg["poses"][0] if seg["nom"] in ("ouvrir", "approche") else None)
        plan["verifications"][seg["nom"]] = detail
        if not ok:
            plan["raison"] = f"segment « {seg['nom']} » : {detail['probleme']} (point {detail['point']})"
            return plan
    if hors_origine:
        plan["verifications"]["origine"] = (f"origine hors limites pour les servos {hors_origine} : "
                                           f"retour borné à {[int(round(v)) for v in origine_bornee]}")
    plan["atteignable"] = True
    plan["raison"] = "ok"
    plan["duree_s"] = DT * sum(len(s["poses"]) for s in plan["segments"])
    return plan
