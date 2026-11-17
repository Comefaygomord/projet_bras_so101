"""
modele_bras.py : LE modèle 3D du SO-101, en un seul endroit.

Contenu :
  - chemins (URDF, tes STL imprimés), noms des joints, correspondance maillage URDF -> pièce imprimée ;
  - MILIEU_DEG : milieu entre les butées du modèle 3D (analyse_butees.py) ;
  - lire_urdf()        : description de la scène pour la page web ;
  - fk_batch(pas)      : cinématique directe jusqu'au bout du servo 5 (repère gripper_link) ;
  - pince_depuis_pas() : la CIBLE ML [x, y, z (mm), dx, dy, dz, ux, uy, uz] ;
  - orthonormer()      : (d, u) quelconques -> (d, u) unitaires et perpendiculaires (Gram-Schmidt) ;
  - repere_pince()     : [p, d, u] -> matrice 4×4 pour afficher une pince fermée ;
  - ecarts()           : erreur de position (mm), de direction (°) et de rotation des mâchoires (°).

MATHS (tout est déterministe, rien n'est ajusté sur des données) :
  q_i = (pas_i − 2048)·2π/4096 + milieu_i          2048 = milieu entre TES butées (calibration de collecte/app.py)
  T   = Π_{i=1..5} T_origin,i · R(axe_i, q_i)      matrices homogènes 4×4 ; R par Rodrigues : I + sin q K + (1 − cos q) K²
  p   = T[:3, 3]  (bout du servo 5)     d = −T[:3, 2]  (l'axe z de gripper_link pointe vers le servo, les doigts sont en −z)
  u   = T[:3, 0]  (axe x de gripper_link) = direction de la mâchoire FIXE vers la mâchoire MOBILE (perpendiculaire à d).
        C'est u qui porte le poignet ROLL : le roll tourne autour de d, donc ne change ni p ni d, seulement u.
        (d, u) = les 2 premières colonnes d'une matrice de rotation : l'orientation COMPLÈTE de la pince, sans
        discontinuité (contrairement à un angle, qui saute de +180° à −180°).
Signes : +1 partout (épaule/coude/poignet : seule combinaison cohérente avec la table ; base : vérifiée sur les photos,
+pas = sens horaire vu du dessus).

Bibliothèques : numpy, xml.etree.ElementTree + os (stdlib).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(ICI)
URDF = os.path.join(PROJET, "simulation", "so101_new_calib.urdf")
PIECES = os.path.join(PROJET, "SO101_Follower_Arm_Parts", "SO101_Follower_Arm_Parts")
DATASET = os.path.join(PROJET, "dataset_ml")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]  # = servos 1..6

# Maillage URDF -> TA pièce imprimée (même repère, en mm au lieu de m ; écart médian < 0,2 mm). Les servos restent ceux de l'URDF.
IMPRIME = {
    "base_so101_v2": "SO101_01_Base",
    "base_motor_holder_so101_v1": "SO101_02_Base_Motor_Holder",
    "waveshare_mounting_plate_so101_v2": "SO101_03_Driver_Board_Mounting_Plate",
    "rotation_pitch_so101_v1": "SO101_04_Shoulder_Rotation_Pitch",
    "motor_holder_so101_base_v1": "SO101_05_Shoulder_Motor_Holder",
    "upper_arm_so101_v1": "SO101_06_Upper_Arm",
    "under_arm_so101_v1": "SO101_07_Lower_Arm",
    "motor_holder_so101_wrist_v1": "SO101_08_Wrist_Motor_Holder",
    "wrist_roll_pitch_so101_v2": "SO101_09_Wrist_Roll_Pitch",
    "wrist_roll_follower_so101_v1": "SO101_10_Gripper_Fixed_Jaw",
    "moving_jaw_so101_v1": "SO101_11_Gripper_Moving_Jaw_WITH_CAMERA_MOUNT",
}

# Milieu entre les butées mécaniques du modèle 3D (analyse_butees.py, moyenne des tolérances 1/2/3 mm, ±3°).
# Poignet roll : pas de butée physique -> milieu de l'URDF.
MILIEU_DEG = {"shoulder_pan": 1.0, "shoulder_lift": 0.0, "elbow_flex": -11.0,
              "wrist_flex": -2.0, "wrist_roll": 3.0, "gripper": 50.0}
REGLAGES = {"signe": {j: 1 for j in JOINTS}, "zero_deg": MILIEU_DEG}     # format attendu par la page web
PINCE_FERMEE_DEG = -10.0          # angle URDF de la mâchoire mobile affichée = borne basse URDF = fermée
CIBLE = ["x_mm", "y_mm", "z_mm", "dx", "dy", "dz", "ux", "uy", "uz"]
PAS_RAD = 2 * np.pi / 4096
LINK_CIBLE = "gripper_link"       # pièce de pince, origine au bout de l'arbre du servo 5


# ------------------------------------------------------------------ URDF -> scène (pour la page)
def _vec(s, n=3):
    return [float(x) for x in s.split()] if s else [0.0] * n


def _origine(el):
    o = el.find("origin")
    return (_vec(o.get("xyz")), _vec(o.get("rpy"))) if o is not None else ([0.0] * 3, [0.0] * 3)


def lire_urdf():
    """URDF (xml.etree.ElementTree) -> {root, links, joints, meshes, ordre}. Seuls les <visual> sont gardés."""
    root = ET.parse(URDF).getroot()
    links, meshes = {}, {}
    for link in root.findall("link"):
        vis = []
        for v in link.findall("visual"):
            m = v.find("geometry/mesh")
            if m is None:
                continue
            cle = os.path.splitext(os.path.basename(m.get("filename")))[0]
            if cle in IMPRIME:
                meshes[cle] = {"url": f"/stl/piece/{IMPRIME[cle]}.stl", "echelle": 0.001, "imprime": True,
                               "nom": IMPRIME[cle]}
            else:
                meshes[cle] = {"url": f"/stl/urdf/{cle}.stl", "echelle": 1.0, "imprime": False,
                               "nom": "Servo STS3215" if cle.startswith("sts3215") else cle}
            xyz, rpy = _origine(v)
            vis.append({"mesh": cle, "xyz": xyz, "rpy": rpy})
        links[link.get("name")] = vis
    joints = []
    for j in root.findall("joint"):             # pas root.iter : <transmission> contient aussi des <joint>
        xyz, rpy = _origine(j)
        lim, ax = j.find("limit"), j.find("axis")
        joints.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "xyz": xyz, "rpy": rpy, "axis": _vec(ax.get("xyz")) if ax is not None else [0, 0, 1],
            "lower": float(lim.get("lower")) if lim is not None else 0.0,
            "upper": float(lim.get("upper")) if lim is not None else 0.0,
        })
    enfants = {j["child"] for j in joints}
    manquantes = [IMPRIME[k] for k in meshes if k in IMPRIME
                  and not os.path.exists(os.path.join(PIECES, IMPRIME[k] + ".stl"))]
    if manquantes:
        raise SystemExit(f"Pièces introuvables dans {PIECES} : {manquantes}")
    return {"root": [n for n in links if n not in enfants][0], "links": links, "joints": joints,
            "meshes": meshes, "ordre": JOINTS}


# ------------------------------------------------------------------ cinématique directe
def _rpy(r, p, y):
    """URDF : R = Rz(yaw)·Ry(pitch)·Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _chaine(cible=LINK_CIBLE):
    """Joints de base_link jusqu'à `cible` : [(nom, type, T_origin 4×4, axe unitaire)]."""
    par_enfant = {}
    for j in ET.parse(URDF).getroot().findall("joint"):
        o, ax = j.find("origin"), j.find("axis")
        T = np.eye(4)
        T[:3, :3] = _rpy(*_vec(o.get("rpy")))
        T[:3, 3] = _vec(o.get("xyz"))
        a = np.array(_vec(ax.get("xyz")) if ax is not None else [0, 0, 1])
        par_enfant[j.find("child").get("link")] = (j.get("name"), j.get("type"), T,
                                                   a / (np.linalg.norm(a) or 1), j.find("parent").get("link"))
    chaine, l = [], cible
    while l in par_enfant:
        nom, typ, T, a, parent = par_enfant[l]
        chaine.insert(0, (nom, typ, T, a))
        l = parent
    return chaine


CHAINE = _chaine()
MILIEU_RAD = np.radians([MILIEU_DEG[j] for j in JOINTS])


def pas_vers_q(pas):
    """pas (..., 6) -> angles URDF (..., 6) en rad."""
    return (np.asarray(pas, float) - 2048) * PAS_RAD + MILIEU_RAD


def _rodrigues(axe, q):
    """Rotations (N, 4, 4) autour d'un axe fixe, pour des angles q (N,)."""
    K = np.array([[0, -axe[2], axe[1]], [axe[2], 0, -axe[0]], [-axe[1], axe[0], 0]])
    s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
    R = np.zeros((len(q), 4, 4))
    R[:, :3, :3] = np.eye(3) + s * K + (1 - c) * (K @ K)
    R[:, 3, 3] = 1
    return R


def fk_batch(pas):
    """pas (N, 6) -> T (N, 4, 4) du repère gripper_link dans le repère base_link (m)."""
    q = pas_vers_q(np.atleast_2d(pas))
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for nom, typ, T0, axe in CHAINE:
        T = T @ T0
        if typ == "revolute":
            T = T @ _rodrigues(axe, q[:, JOINTS.index(nom)])
    return T


def pince_depuis_pas(pas):
    """pas (N, 6) -> cible (N, 9) = [x, y, z (mm), dx, dy, dz, ux, uy, uz] (d et u unitaires, perpendiculaires)."""
    T = fk_batch(np.atleast_2d(np.asarray(pas, float)))
    return np.hstack([T[:, :3, 3] * 1000, -T[:, :3, 2], T[:, :3, 0]])


def orthonormer(d, u):
    """Gram-Schmidt : d̂ = d/|d| ;  û = (u − (u·d̂) d̂) / |u − (u·d̂) d̂|.
    Une prédiction de réseau n'est jamais exactement unitaire ni perpendiculaire : on garde la direction d telle
    quelle et on corrige u (la partie de u le long de d est retirée). Marche aussi en lot : d, u de forme (N, 3)."""
    d = np.asarray(d, float)
    u = np.asarray(u, float)
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12)
    u = u - (u * d).sum(-1, keepdims=True) * d
    return d, u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-12)


def repere_pince(pince):
    """[x, y, z (mm), dx, dy, dz, ux, uy, uz] -> 4×4 (m) pour AFFICHER une pince. (d, u) orthonormés ici.
    Colonnes du repère gripper_link : x_g = u, z_g = −d, y_g = z_g × x_g.
    Ancienne cible à 6 valeurs (sans u) : rotation autour de d fixée par convention (x_g horizontal)."""
    p = np.asarray(pince[:3], float) / 1000
    if len(pince) >= 9:
        d, x = orthonormer(pince[3:6], pince[6:9])
        z = -d
    else:
        d = np.asarray(pince[3:6], float)
        z = -d / (np.linalg.norm(d) or 1)
        x = np.cross([0.0, 0.0, 1.0], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = p
    return T


def angle_rotation(d, u_vrai, u_pred):
    """Erreur de rotation des mâchoires AUTOUR de d (°) : angle entre u_vrai et u_pred une fois projetés dans le plan
    perpendiculaire à d (on ne compte pas deux fois l'erreur de direction). En lot : (N, 3) -> (N,)."""
    d, a = orthonormer(d, u_vrai)
    _, b = orthonormer(d, u_pred)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def ecarts(vraie, pred):
    """(position mm, direction °, rotation des mâchoires °) pour UNE prise. Rotation = None si une des deux
    pinces n'a que 6 valeurs."""
    a, b = np.asarray(vraie, float), np.asarray(pred, float)
    da, db = a[3:6] / np.linalg.norm(a[3:6]), b[3:6] / (np.linalg.norm(b[3:6]) or 1)
    rot = float(angle_rotation(da, a[6:9], b[6:9])) if len(a) >= 9 and len(b) >= 9 else None
    return (float(np.linalg.norm(b[:3] - a[:3])), float(np.degrees(np.arccos(np.clip(da @ db, -1, 1)))), rot)
