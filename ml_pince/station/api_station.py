"""
api_station.py : expose les méthodes de Station en HTTP local (127.0.0.1:8770), pour ton code ML.

Pourquoi : une caméra ou un port série ne peut être ouvert que par UN programme à la fois. Quand l'appli
(app_station.py) tourne, c'est elle qui possède le matériel ; ton code lui demande les images / mouvements
par cette API (client_station.py fait les appels pour toi).

Protocole : POST /api/<méthode> avec un JSON des arguments nommés -> JSON {"ok": true, "resultat": ...}
            ou {"ok": false, "erreur": "..."}. Les images voyagent en PNG (sans perte) encodé en base64.
Seules les méthodes de la liste METHODES sont accessibles. Le serveur n'écoute que sur 127.0.0.1 (ton PC).
Bibliothèques : stdlib (http.server, json, base64, threading), opencv-python (cv2.imencode), numpy.
"""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

METHODES = {"etat", "image", "images_brutes", "capturer", "cadre", "deplacer_cadre", "cadre_session", "filigrane",
            "pose", "pose_origine", "aller", "origine", "tenir", "relacher", "arret_urgence",
            "calibration_debut", "calibration_suivi", "calibration_fin",
            "planifier_saisie", "saisir", "pincer", "ouvrir_pince", "limites"}


def png_b64(img):
    ok, buf = cv2.imencode(".png", img)
    return {"__png__": base64.b64encode(buf.tobytes()).decode()}


def en_json(x):
    """Convertit le résultat d'une méthode en JSON : images uint8 -> PNG base64, numpy -> listes."""
    if isinstance(x, np.ndarray):
        return png_b64(x) if x.dtype == np.uint8 and x.ndim in (2, 3) else x.tolist()
    if isinstance(x, dict):
        return {str(k): en_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [en_json(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


def lancer_api(station, port=8770):
    """Démarre le serveur dans un thread (daemon). Renvoie l'objet serveur (srv.shutdown() pour l'arrêter)."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _repondre(self, code, d):
            corps = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_POST(self):
            nom = self.path.strip("/").split("/")[-1]
            if nom not in METHODES:
                return self._repondre(404, {"ok": False, "erreur": f"méthode inconnue : {nom}"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                kw = json.loads(self.rfile.read(n) or b"{}")
                if nom == "image":
                    kw = {"format": "bgr"}          # le client fait lui-même la conversion (identique) vers le modèle
                res = getattr(station, nom)(**kw)
                self._repondre(200, {"ok": True, "resultat": en_json(res)})
            except Exception as e:                  # l'erreur est renvoyée au code ML, l'appli continue
                self._repondre(200, {"ok": False, "erreur": f"{type(e).__name__}: {e}"})

        do_GET = do_POST

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="api-station").start()
    return srv
