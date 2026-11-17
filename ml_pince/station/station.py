"""
station.py : la STATION D'INFÉRENCE sans interface = bras + 2 caméras + prétraitement.
Utilisée par app_station.py (fenêtre) ; toutes ses méthodes sont aussi appelables depuis ton code ML via
client_station.py (quand l'appli tourne) ou directement (Station(...).demarrer(), sans l'appli).

Réutilise le code de la collecte (collecte/) : bus.py (seul thread qui parle au port série), cameras.py
(un thread par caméra, garde la dernière image), calibration.py (maths + fichier), feetech.py (protocole).
Même config : collecte/config.json (port COM, sources des caméras, vitesses, fichier de calibration).

Méthodes (toutes renvoient des types simples, ou des images numpy) :
  images_brutes()                     -> {"dessus": BGR 640×480, "cote": BGR 640×480, "t": s, "ecart_ms": ...}
  image(taille_dessus, taille_cote, format)
                                      -> images prétraitées comme dataset_ml ("modele" = RGB float [0,1], "bgr" = uint8)
  capturer(dossier=None)              -> enregistre brut + prétraité en PNG, renvoie le dossier
  cadre() / deplacer_cadre(cam, x, y) -> cadre d'inférence (coin haut-gauche, taille fixe)
  filigrane(mode=None)                -> lit / règle le filigrane de synthèse À AJOUTER ("auto", "W1", "W2", "aucun", "les deux")
  pose()                              -> positions des 6 servos (pas)
  aller(pose, attendre)               -> déplacement lent vers une pose {id: pas} ou [6 pas]
  origine(attendre)                   -> va à la pose d'origine de la collecte (dataset/origine.json)
  tenir() / relacher()                -> couple ON / OFF sur les 6 servos
  calibration_debut(servos)           -> coupe le couple des servos choisis, suit leurs min/max
  calibration_suivi()                 -> {id: {pos, min, max, plage_deg}} pendant que tu les amènes aux butées
  calibration_fin(ecrire)             -> calcule offset/limites ; ecrire=True les écrit en EEPROM + fichier
  arret_urgence()                     -> couple coupé partout (paquet broadcast)
  etat()                              -> résumé : servos, caméras, calibration, cadre, filigrane détecté
Bibliothèques : numpy, opencv-python (cv2), json/os/sys/time (stdlib) ; modules de collecte/ et ml_pince/.
"""
import json
import tempfile
import os
import sys
import time

import cv2
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(ICI)
PROJET = os.path.dirname(ML)
COLLECTE = os.path.join(PROJET, "collecte")
for p in (COLLECTE, ML, os.path.join(PROJET, "ik")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bus import BusWorker                                   # noqa: E402  (collecte/)
from calibration import NOMS, CalibrationStore, calculer    # noqa: E402  (collecte/)
from cameras import CameraThread, photo_simultanee          # noqa: E402  (collecte/)
from pretraitement import Pretraitement                     # noqa: E402  (ml_pince/)
from trajectoire import DT, planifier_saisie                # noqa: E402  (ik/)
from cinematique_inverse import MARGE_PAS                   # noqa: E402  (ik/)
from collisions import pas_pince_ouverte                    # noqa: E402  (ik/)

CAPTURES = os.path.join(ICI, "captures")
PORT_API = 8770


def charger_config(sim=False, sim_servos=False, sim_cameras=False):
    """collecte/config.json + chemins absolus. Simulation : servos/caméras simulés, calibration à part."""
    with open(os.path.join(COLLECTE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("dataset", "calibration"):
        cfg[k] = os.path.normpath(os.path.join(COLLECTE, cfg[k]))
    cfg["origine"] = os.path.join(cfg["dataset"], "origine.json")      # définie par la collecte
    if sim or sim_servos:
        cfg["port"] = "SIM"
        cfg["calibration"] = os.path.join(tempfile.gettempdir(), "so101_station_sim_calibration.json")  # jamais mélanger simulé et réel
    if sim or sim_cameras:
        cfg["camera_dessus"] = cfg["camera_cote"] = "SIM"
    cfg["sim"] = bool(sim or sim_servos or sim_cameras)
    return cfg


class BusStation(BusWorker):
    """Bus de la collecte + 2 commandes pour suivre une trajectoire (exécutées dans le thread du bus) :
    - consignes : écrit Goal_Position + Goal_Speed de chaque servo SANS toucher au couple ni relire la position
      (la commande « aller » de la collecte remet d'abord consigne = position actuelle : à 20 Hz, ça ferait des à-coups) ;
    - acceleration : registre 41 de tous les servos (0 = pas de rampe interne : c'est la trajectoire, déjà douce,
      qui impose le profil)."""

    def _cmd_consignes(self, pose, vitesses):
        for i, p in pose.items():
            self.bus.set_goal(int(i), int(round(p)), int(max(1, min(3000, vitesses.get(i, 0)))))
        return True

    def _cmd_acceleration(self, acc):
        for i in self.ids:
            self.bus.write_u8(i, 41, int(acc))
        return True


def _ids_liste(pose, ids):
    if isinstance(pose, dict):
        return {int(k): int(v) for k, v in pose.items()}
    return {i: int(v) for i, v in zip(ids, pose)}


class Station:
    def __init__(self, cfg=None, sim=False):
        self.cfg = cfg or charger_config(sim=sim)
        self.ids = list(self.cfg["ids"])
        if str(self.cfg["port"]).upper() == "SIM":
            # servos simulés calés sur les butées du modèle 3D (pas les butées arbitraires de collecte/simulation.py)
            import simulation_modele
            simulation_modele.activer()
            if not os.path.exists(self.cfg["calibration"]):
                simulation_modele.ecrire_calibration(self.cfg["calibration"])
        self.pre = Pretraitement()
        self.calib = CalibrationStore(self.cfg["calibration"], self.ids)
        self.bus = BusStation(self.cfg["port"], self.ids, self.cfg["frequence_lecture_hz"],
                             self.cfg["vitesse_lente_pas_s"], self.cfg["acceleration"])
        self.cams = {"dessus": CameraThread("dessus", self.cfg["camera_dessus"], self.cfg["largeur"], self.cfg["hauteur"]),
                     "cote": CameraThread("cote", self.cfg["camera_cote"], self.cfg["largeur"], self.cfg["hauteur"])}
        self._calib_info = None
        self._abandon = False
        self.demarre = False

    # ------------------------------------------------------------------ cycle de vie
    def demarrer(self, attendre_s=5.0):
        """Lance les threads servos + caméras ; attend (au plus attendre_s) qu'ils répondent."""
        if not self.demarre:
            self.bus.start()
            for c in self.cams.values():
                c.start()
            self.demarre = True
        fin = time.time() + attendre_s
        while time.time() < fin and not (self.bus.snapshot()["connecte"] and all(c.vivante() for c in self.cams.values())):
            time.sleep(0.1)
        return self.etat()

    def arreter(self):
        """Arrête les threads. Ne touche PAS au couple (le bras ne tombe pas s'il est tenu)."""
        self.bus.arreter()
        for c in self.cams.values():
            c.arreter()

    # ------------------------------------------------------------------ images
    def images_brutes(self, timeout=2.0):
        """Une image de chaque caméra, prises au même instant (première image reçue après t0)."""
        t0, imgs, ts = photo_simultanee(list(self.cams.values()), timeout=timeout)
        return {"dessus": imgs["dessus"], "cote": imgs["cote"], "t": t0,
                "ecart_ms": 1000 * (max(ts.values()) - min(ts.values()))}

    def image(self, taille_dessus=None, taille_cote=None, format="modele"):
        """Images prêtes pour le modèle, prétraitées EXACTEMENT comme dataset_ml.
        format "modele" : RGB float32 [0, 1] (H, W, 3), redimensionnées comme donnees.charger si tailles données ;
        format "bgr"    : uint8 BGR 240×169 et 491×206 (comme les PNG du dataset)."""
        b = self.images_brutes()
        d, c = self.pre.appliquer(b["dessus"], b["cote"])
        out = {"t": b["t"], "ecart_ms": b["ecart_ms"], "filigrane_detecte": list(self.pre.derniere_detection),
               "cadre": {k: list(v) for k, v in self.pre.cadre.items()}}
        if format == "bgr":
            out.update(dessus=d, cote=c)
        else:
            out.update(dessus=self.pre.vers_modele(d, taille_dessus), cote=self.pre.vers_modele(c, taille_cote))
        return out

    def capturer(self, dossier=None):
        """Enregistre brut (640×480) + prétraité en PNG dans station/captures/<date>/ (ou `dossier`)."""
        b = self.images_brutes()
        d, c = self.pre.appliquer(b["dessus"], b["cote"])
        dossier = dossier or os.path.join(CAPTURES, time.strftime("%Y-%m-%d_%Hh%Mm%Ss"))
        os.makedirs(dossier, exist_ok=True)
        for nom, img in (("dessus_brut", b["dessus"]), ("cote_brut", b["cote"]), ("dessus", d), ("cote", c)):
            cv2.imwrite(os.path.join(dossier, nom + ".png"), img)
        with open(os.path.join(dossier, "capture.json"), "w", encoding="utf-8") as f:
            json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "pose_pas": self.pose(),
                       "cadre": {k: list(v) for k, v in self.pre.cadre.items()},
                       "filigrane_detecte": self.pre.derniere_detection, "ecart_cameras_ms": b["ecart_ms"]}, f, indent=2)
        return dossier

    # ------------------------------------------------------------------ cadre / filigrane
    def cadre(self):
        return {k: list(v) for k, v in self.pre.cadre.items()}

    def deplacer_cadre(self, cam, x, y, sauver=True):
        """Place le coin haut-gauche du cadre de `cam` ("dessus" ou "cote") en (x, y). Taille fixe, borné à l'image."""
        return list(self.pre.definir_cadre(cam, x, y, sauver))

    def cadre_session(self, session=None):
        """Remet le cadre d'une session d'entraînement (défaut : la dernière)."""
        sessions = sorted(self.pre.p["cadres_sessions"]["dessus"])
        s = session or sessions[-1]
        for cam in ("dessus", "cote"):
            self.pre.definir_cadre(cam, *self.pre.cadre_session(cam, s), sauver=False)
        self.pre.sauver_cadre()
        return self.cadre()

    def filigrane(self, mode=None):
        """Filigrane de synthèse À AJOUTER sur l'image du dessus (le vrai filigrane DroidCam est gardé) :
        "auto" (ajoute celui qui manque), "W1", "W2", "les deux", "aucun". Sans argument : lit le réglage."""
        if mode is not None:
            if mode not in ("auto", "aucun", "les deux", *self.pre.noms_fil):
                raise ValueError(f"mode de filigrane inconnu : {mode}")
            self.pre.mode_filigrane = mode
            self.pre.sauver_cadre()
        return {"mode": self.pre.mode_filigrane, "derniere_detection": self.pre.derniere_detection,
                "dernier_ajout": getattr(self.pre, "dernier_ajout", [])}

    # ------------------------------------------------------------------ bras
    def pose(self):
        """Positions actuelles des servos 1..6 (pas), ou None si non lues."""
        t = self.bus.snapshot()["telem"]
        return [None if t[i] is None else t[i]["pos"] for i in self.ids]

    def _attendre(self, f, timeout=5.0):
        return f.result(timeout=timeout)

    def aller(self, pose, attendre=True, timeout=30.0, tolerance=None):
        """Va LENTEMENT (vitesse de config.json) à `pose` ({id: pas} ou liste de 6 pas). Couple ON.
        attendre=True : rend la main quand tous les servos sont à `tolerance` pas près et immobiles."""
        cible = _ids_liste(pose, self.ids)
        self._attendre(self.bus.submit("aller", cible))
        if not attendre:
            return {"arrive": None, "pose": self.pose()}
        tol = tolerance or self.cfg["tolerance_origine_pas"]
        fin = time.time() + timeout
        while time.time() < fin:
            t = self.bus.snapshot()["telem"]
            if all(t[i] and abs(t[i]["pos"] - cible[i]) <= tol and not t[i]["bouge"] for i in self.ids):
                return {"arrive": True, "pose": self.pose()}
            time.sleep(0.1)
        return {"arrive": False, "pose": self.pose()}

    def pose_origine(self):
        """Pose d'origine définie lors de la collecte (dataset/origine.json), {id: pas}."""
        with open(self.cfg["origine"], encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f)["pose"].items()}

    def origine(self, attendre=True, timeout=30.0):
        """Remet le bras à l'origine de la collecte (même pose que sur les photos d'entraînement)."""
        return self.aller(self.pose_origine(), attendre, timeout)

    def tenir(self):
        return self._attendre(self.bus.submit("tenir"))

    def relacher(self, servos=None):
        """Couple OFF (tous, ou la liste `servos`). ATTENTION : le bras tombe."""
        return self._attendre(self.bus.submit("relacher", servos))

    def arret_urgence(self):
        self._abandon = True                 # interrompt une trajectoire / un serrage en cours
        self.bus.arret_urgence()
        return True

    # ------------------------------------------------------------------ saisie (cinématique inverse : ik/)
    def limites(self, marge_pas=MARGE_PAS):
        """{id: (min, max)} = limites de la calibration active (tes butées réelles ; en simulation, celles du modèle)."""
        s = self.calib.data["servos"]
        return {i: (s[str(i)]["limite_min"] + marge_pas, s[str(i)]["limite_max"] - marge_pas) for i in self.ids}

    def planifier_saisie(self, pince, ouverture_deg=60.0, marge_table_mm=3.0, roll_pas=None, roll_libre=False):
        """Plan complet SANS bouger : IK de la cible [x, y, z, dx, dy, dz, ux, uy, uz] (roll calculé depuis u), butées,
        table (pince ouverte), trajectoire. roll_libre=True : autre roll permis si la table gêne. Voir ik/trajectoire.py."""
        depart = self.pose()
        if None in depart:
            raise RuntimeError("positions des servos non lues")
        origine = self.pose_origine()
        return planifier_saisie(pince, depart, [origine[i] for i in self.ids], self.limites(),
                                ouverture_deg=ouverture_deg, marge_table_mm=marge_table_mm, roll_pas=roll_pas,
                                roll_libre=roll_libre)

    def suivre(self, poses, dt=DT, tolerance=None, timeout_fin=5.0):
        """Envoie une suite de poses (listes de 6 pas) toutes les dt secondes. Vitesse de chaque servo entre 2 points :
        v_i = |Δpas_i| / dt, pour que tous arrivent ensemble (mouvement coordonné : la ligne droite reste droite).
        S'arrête si arret_urgence(). Renvoie {fini, pose, ecart_max_pas}."""
        if not poses:
            return {"fini": True, "pose": self.pose(), "ecart_max_pas": 0}
        prec = self.pose()
        t = time.perf_counter()
        for p in poses:
            if self._abandon:
                return {"fini": False, "raison": "arrêt d'urgence", "pose": self.pose()}
            vit = {i: abs(p[k] - (prec[k] if prec[k] is not None else p[k])) / dt for k, i in enumerate(self.ids)}
            self._attendre(self.bus.submit("consignes", {i: p[k] for k, i in enumerate(self.ids)}, vit))
            prec = p
            t += dt
            time.sleep(max(0.0, t - time.perf_counter()))
        tol = tolerance or self.cfg["tolerance_origine_pas"]
        fin = time.time() + timeout_fin
        while time.time() < fin and not self._abandon:
            pos = self.pose()
            if all(v is not None and abs(v - c) <= tol for v, c in zip(pos, poses[-1])):
                break
            time.sleep(0.05)
        pos = self.pose()
        return {"fini": not self._abandon, "pose": pos,
                "ecart_max_pas": max(abs(v - c) for v, c in zip(pos, poses[-1]) if v is not None)}

    def ouvrir_pince(self, ouverture_deg=60.0):
        """Ouvre la pince de ouverture_deg depuis sa butée fermée (calibration), bras immobile."""
        cible = pas_pince_ouverte(ouverture_deg, self.limites(0)[6][0])
        self.tenir()
        return self.aller({**{i: v for i, v in zip(self.ids, self.pose())}, 6: cible})

    def pincer(self, seuil_charge_pct=30.0, pas_par_cycle=6, serrage_pas=12, blocage_pas=40, dt=DT, timeout_s=10.0):
        """Ferme la pince PROGRESSIVEMENT jusqu'à sentir l'objet, puis serre d'un cran fixe.

        Le servo est asservi en POSITION : son couple ≈ Kp · (consigne − position), plafonné. Contre un objet,
        la position ne suit plus la consigne : l'écart grandit, le couple et la CHARGE lue (registre 60, en %) montent.
        Boucle (toutes les dt) : consigne −= pas_par_cycle ; contact si charge ≥ seuil_charge_pct OU si l'écart
        consigne − position dépasse blocage_pas (objet qui bloque même si la charge est mal lue).
        Au contact : consigne finale = position mesurée − serrage_pas  ->  écart constant = force de serrage
        constante et modérée (un écart plus grand = plus de force, plus de courant, plus de chaleur).
        Sans objet : la pince se ferme jusqu'à sa butée (limite de calibration)."""
        self._abandon = False
        ferme = self.limites(0)[6][0]
        t = self.bus.snapshot()["telem"][6]
        if t is None:
            raise RuntimeError("pince non lue")
        consigne, t0, contact, raison = float(t["pos"]), time.time(), False, "butée fermée atteinte, pas d'objet"
        while consigne > ferme and time.time() - t0 < timeout_s and not self._abandon:
            consigne = max(ferme, consigne - pas_par_cycle)
            self._attendre(self.bus.submit("consignes", {6: consigne}, {6: pas_par_cycle / dt}))
            time.sleep(dt)
            t = self.bus.snapshot()["telem"][6]
            if t is None:
                continue
            if abs(t["charge"]) >= seuil_charge_pct:
                contact, raison = True, f"charge {abs(t['charge']):.0f} % ≥ {seuil_charge_pct} %"
                break
            if consigne - t["pos"] > blocage_pas:
                contact, raison = True, f"pince bloquée (écart consigne − position {consigne - t['pos']:.0f} pas)"
                break
        pos = self.bus.snapshot()["telem"][6]["pos"]
        finale = max(ferme, pos - serrage_pas) if contact else ferme
        self._attendre(self.bus.submit("consignes", {6: finale}, {6: 200}))
        time.sleep(0.3)
        t = self.bus.snapshot()["telem"][6]
        return {"objet": contact, "raison": raison, "position_pas": t["pos"], "consigne_pas": finale,
                "charge_pct": t["charge"], "courant_ma": t["courant"],
                "ouverture_deg": round((t["pos"] - ferme) * 360 / 4096, 1)}

    def saisir(self, pince, seuil_charge_pct=30.0, attente_s=3.0, relacher_a_la_fin=True,
               ouverture_deg=60.0, marge_table_mm=3.0, executer=True, roll_libre=False):
        """Séquence complète : planifier -> (si atteignable) ouvrir -> approche -> descente en ligne droite ->
        pincer (charge) -> remontée -> retour à l'ORIGINE de la collecte -> attendre attente_s -> relâcher tout.
        executer=False : renvoie seulement le plan. Le bras ne bouge PAS si la cible n'est pas atteignable."""
        plan = self.planifier_saisie(pince, ouverture_deg, marge_table_mm, roll_libre=roll_libre)
        rapport = {"plan": {k: v for k, v in plan.items() if k != "segments"},
                   "segments": [{"nom": s["nom"], "type": s["type"], "points": len(s["poses"])} for s in plan["segments"]],
                   "execute": False}
        if not plan["atteignable"] or not executer:
            return rapport
        self._abandon = False
        seg = {s["nom"]: s["poses"] for s in plan["segments"]}
        self.tenir()
        self._attendre(self.bus.submit("acceleration", 0))
        etapes = {}
        try:
            for nom in ("ouvrir", "approche", "descente"):
                etapes[nom] = self.suivre(seg[nom])
                if not etapes[nom]["fini"]:
                    rapport.update(execute=True, etapes=etapes, raison=f"interrompu pendant « {nom} »")
                    return rapport
            prise = self.pincer(seuil_charge_pct)
            etapes["pincer"] = prise
            serre = prise["consigne_pas"]                 # la pince garde CE serrage jusqu'à la fin
            for nom in ("remontee", "retour"):
                etapes[nom] = self.suivre([p[:5] + [serre] for p in seg[nom]])
                if not etapes[nom]["fini"]:
                    rapport.update(execute=True, etapes=etapes, raison=f"interrompu pendant « {nom} »")
                    return rapport
        finally:
            self._attendre(self.bus.submit("acceleration", self.cfg["acceleration"]))
        time.sleep(attente_s)
        if relacher_a_la_fin:
            self.relacher()
        rapport.update(execute=True, etapes=etapes, relache=relacher_a_la_fin, raison="ok")
        return rapport

    # ------------------------------------------------------------------ calibration (mêmes maths que la collecte)
    def calibration_debut(self, servos="tous"):
        """Coupe le couple des servos choisis SEULEMENT (les autres restent tenus) et suit leur min/max.
        Ensuite : amène chacun à ses 2 butées à la main, puis calibration_fin()."""
        ids = list(self.ids) if servos in ("tous", None) else [int(s) for s in (servos if isinstance(servos, (list, tuple)) else [servos])]
        info = self._attendre(self.bus.submit("calib_debut", ids))
        self._calib_info = {"ids": ids, "info": info}
        return {"servos": ids, "message": "Amène chaque servo à ses DEUX butées, puis calibration_fin()."}

    def calibration_suivi(self):
        tr = self.bus.snapshot()["trackers"]
        if not tr:
            return {}
        return {i: {"pos": last, "min": mn, "max": mx, "plage_deg": round(span * 360 / 4096, 1),
                    "plage_avant_deg": self.calib.ancienne_plage(i)} for i, (last, mn, mx, span) in tr.items()}

    def calibration_fin(self, ecrire=False):
        """Calcule offset + limites (2048 = milieu entre les 2 butées).
        ecrire=False : renvoie seulement le résultat et les alertes (le suivi s'arrête, le couple reste coupé).
        ecrire=True  : écrit en EEPROM puis dans le fichier de calibration (nouvelle version)."""
        if not self._calib_info:
            raise RuntimeError("pas de calibration en cours : calibration_debut() d'abord")
        trackers = self._attendre(self.bus.submit("calib_fin"))
        ids, info = self._calib_info["ids"], self._calib_info["info"]
        self._calib_info = None
        res = [calculer(i, trackers[i], info[i]["ancien_offset"]) for i in ids]
        alertes = self.calib.avertissements(res, self.cfg["seuil_ecart_plage_deg"])
        sortie = {"resultats": res, "alertes": alertes, "ecrit": False}
        if ecrire:
            retour = self._attendre(self.bus.submit("calib_ecrire", res))
            ko = [i for i, r in retour.items() if not r["ok"]]
            if ko:
                raise RuntimeError(f"écriture EEPROM ratée sur {ko} : fichier de calibration NON modifié")
            sortie.update(ecrit=True, version=self.calib.enregistrer(res), relu=retour)
        return sortie

    # ------------------------------------------------------------------ état
    def etat(self):
        s = self.bus.snapshot()
        return {
            "servos": {"connecte": s["connecte"], "erreur": s["erreur"], "frequence_hz": round(s["freq"], 1),
                       "pose": self.pose(), "couple": [s["couple"][i] for i in self.ids],
                       "temperature": [None if s["telem"][i] is None else s["telem"][i]["temp"] for i in self.ids]},
            "cameras": {n: {"vivante": c.vivante(), "fps": round(c.fps, 1), "erreur": c.erreur}
                        for n, c in self.cams.items()},
            "calibration": {"version": self.calib.version, "complete": self.calib.est_complete()},
            "cadre": self.cadre(), "filigrane": self.filigrane(),
            "calibration_en_cours": self._calib_info is not None, "sim": self.cfg["sim"],
            "noms_servos": {i: NOMS.get(i, "?") for i in self.ids},
        }
