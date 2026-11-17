"""
dataset.py : rangement des prises sur le disque.

dataset/
  meta.json                         résolution, sources caméras, ids servos
  origine.json                      pose d'origine actuelle + historique des changements
  index.csv                         1 ligne par prise valide (regénéré à chaque ajout/suppression)
  _corbeille/                       prises supprimées (déplacées, pas effacées)
  session_2026-11-13_19h30/
    ref_dessus.png  ref_cote.png    1re photo de la session (contrôle « la caméra a-t-elle bougé ? »)
    prise_0001/
      dessus.png  cote.png          les 2 photos, prises ensemble, bras à l'origine
      prise.json                    pose finale des 6 servos (pas, degrés, rad), télémétrie,
                                    pose au moment de la photo, origine, version calibration, horodatages

Une prise est écrite d'abord dans un dossier « _en_cours », puis renommée quand la pose finale est
enregistrée : un dossier prise_XXXX contient donc TOUJOURS photos + pose (compteur juste après redémarrage).
Bibliothèques : opencv-python (cv2.imwrite), json, csv, shutil, os (stdlib).
"""
import csv
import json
import os
import shutil
from datetime import datetime

import cv2  # opencv-python

from feetech import steps_to_deg, steps_to_rad


def _ecrire_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class Dataset:
    def __init__(self, racine, ids, meta=None):
        self.racine, self.ids = os.path.abspath(racine), list(ids)
        os.makedirs(self.racine, exist_ok=True)
        self.session_nom = "session_" + datetime.now().strftime("%Y-%m-%d_%Hh%M")
        self.session = os.path.join(self.racine, self.session_nom)
        self.en_cours = None
        if meta is not None:
            p = os.path.join(self.racine, "meta.json")
            old = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
            if old and any(old.get(k) != v for k, v in meta.items() if k in ("resolution", "ids")):
                meta = dict(meta, attention="résolution ou ids différents d'une session précédente",
                            precedent=old)
            _ecrire_json(p, meta)

    # ------------------------------------------------ comptage
    def prises(self, session=None):
        """Liste triée des dossiers de prises valides (chemins absolus)."""
        out = []
        sessions = [session] if session else sorted(
            d for d in os.listdir(self.racine) if d.startswith("session_"))
        for s in sessions:
            ds = os.path.join(self.racine, s)
            if not os.path.isdir(ds):
                continue
            for p in sorted(os.listdir(ds)):
                full = os.path.join(ds, p)
                if p.startswith("prise_") and os.path.exists(os.path.join(full, "prise.json")):
                    out.append(full)
        return out

    def compteurs(self):
        return len(self.prises(self.session_nom)), len(self.prises())

    # ------------------------------------------------ origine
    def origine(self):
        p = os.path.join(self.racine, "origine.json")
        if not os.path.exists(p):
            return None
        d = json.load(open(p, encoding="utf-8"))
        return {int(k): v for k, v in d["pose"].items()}

    def definir_origine(self, pose):
        p = os.path.join(self.racine, "origine.json")
        d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"historique": []}
        date = datetime.now().isoformat(timespec="seconds")
        if "pose" in d:
            d["historique"].append({"pose": d["pose"], "remplacee_le": date})
        d["pose"] = {str(i): int(v) for i, v in pose.items()}
        d["date"] = date
        _ecrire_json(p, d)

    # ------------------------------------------------ une prise
    def commencer(self, images, t_photo, t_images, pose_photo, origine, version_calib):
        """Étape 1 (juste après la photo) : écrit les 2 images dans session/_en_cours."""
        os.makedirs(self.session, exist_ok=True)
        self.annuler()
        d = os.path.join(self.session, "_en_cours")
        os.makedirs(d)
        for nom, img in images.items():
            cv2.imwrite(os.path.join(d, f"{nom}.png"), img)     # PNG = sans perte
        ref_alerte = self._references(images)
        self.en_cours = {
            "dossier": d,
            "date_photo": datetime.now().isoformat(timespec="milliseconds"),
            "t_photo": t_photo, "t_images": t_images,
            "ecart_cameras_ms": round(1000 * (max(t_images.values()) - min(t_images.values())), 1),
            "pose_photo": {str(i): int(v) for i, v in pose_photo.items()},
            "origine": {str(i): int(v) for i, v in origine.items()},
            "ecart_origine_max_pas": max(abs(pose_photo[i] - origine[i]) for i in origine),
            "version_calibration": version_calib,
        }
        return ref_alerte

    def terminer(self, pose, etendue, telem, t_pose):
        """Étape 2 : pose finale -> prise.json, puis renomme _en_cours en prise_XXXX."""
        if not self.en_cours:
            raise RuntimeError("aucune photo en cours")
        info = dict(self.en_cours)
        d = info.pop("dossier")
        info["date_pose"] = datetime.now().isoformat(timespec="milliseconds")
        info["t_pose"] = t_pose
        info["pose_finale"] = {
            str(i): {"pas": int(pose[i]), "deg": round(steps_to_deg(pose[i]), 2),
                     "rad": round(steps_to_rad(pose[i]), 5), "etendue_pas": int(etendue[i])}
            for i in self.ids}
        info["telemetrie_finale"] = {str(i): telem.get(i) for i in self.ids}
        _ecrire_json(os.path.join(d, "prise.json"), info)
        existants = [int(p[6:]) for p in os.listdir(self.session) if p.startswith("prise_") and p[6:].isdigit()]
        nom = f"prise_{(max(existants) + 1 if existants else 1):04d}"
        final = os.path.join(self.session, nom)
        os.replace(d, final)
        self.en_cours = None
        self.regenerer_index()
        return final

    def annuler(self):
        d = os.path.join(self.session, "_en_cours")
        if os.path.isdir(d):
            shutil.rmtree(d)
        self.en_cours = None

    def supprimer_derniere(self):
        """Déplace la dernière prise valide (tout le dataset) dans _corbeille/. Renvoie son chemin."""
        p = self.prises()
        if not p:
            return None
        der = p[-1]
        cor = os.path.join(self.racine, "_corbeille")
        os.makedirs(cor, exist_ok=True)
        dest = os.path.join(cor, os.path.basename(os.path.dirname(der)) + "__" + os.path.basename(der)
                            + datetime.now().strftime("__%H%M%S"))
        shutil.move(der, dest)
        self.regenerer_index()
        return der

    # ------------------------------------------------ contrôle caméras + index
    def _references(self, images):
        """1re photo de la session = référence. Compare avec la référence de la session précédente.
        Renvoie {nom_camera: écart (0..255)} ou {} s'il n'y a pas de session précédente."""
        from cameras import ecart_images
        if any(os.path.exists(os.path.join(self.session, f"ref_{n}.png")) for n in images):
            return {}
        for n, img in images.items():
            cv2.imwrite(os.path.join(self.session, f"ref_{n}.png"), img)
        avant = sorted(d for d in os.listdir(self.racine)
                       if d.startswith("session_") and d < self.session_nom
                       and os.path.exists(os.path.join(self.racine, d, "ref_dessus.png")))
        if not avant:
            return {}
        res = {}
        for n, img in images.items():
            old = cv2.imread(os.path.join(self.racine, avant[-1], f"ref_{n}.png"))
            if old is not None and old.shape == img.shape:
                res[n] = round(ecart_images(old, img), 1)
        return res

    def regenerer_index(self):
        """index.csv : session, prise, version_calibration, puis pas et degrés des 6 servos."""
        lignes = []
        for p in self.prises():
            info = json.load(open(os.path.join(p, "prise.json"), encoding="utf-8"))
            pf = info["pose_finale"]
            lignes.append([os.path.basename(os.path.dirname(p)), os.path.basename(p), info["version_calibration"]]
                          + [pf[str(i)]["pas"] for i in self.ids] + [pf[str(i)]["deg"] for i in self.ids])
        with open(os.path.join(self.racine, "index.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["session", "prise", "version_calibration"]
                       + [f"pas_{i}" for i in self.ids] + [f"deg_{i}" for i in self.ids])
            w.writerows(lignes)
