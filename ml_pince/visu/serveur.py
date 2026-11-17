#!/usr/bin/env python3
"""
serveur.py : visualiseur PINCE data vs PINCE prédite, sur dataset_ml (manifeste.csv).

Depuis ton code :  from serveur import demarrer ; srv = demarrer()     (non bloquant)
En ligne de commande :  py serveur.py   (ouvre http://127.0.0.1:8765)
Training : client_visu.py (VisuPince) avec les id du manifeste (prise_0001...) ; test : py faux_training.py

Pipeline (déterministe, tout le calcul est dans ../modele_bras.py) :
   manifeste.csv : cible data [x, y, z, dx, dy, dz, ux, uy, uz] + pas      modèle -> cible prédite (mêmes 9 valeurs)
   chaque cible --repere_pince--> 4×4 --> la page pose une pince FERMÉE dessus ; le bras data est posé avec les pas.

Architecture : training --POST /api/pred--> serveur (mémoire) <--GET /api/etat toutes les 0,5 s-- page (three.js).
Bibliothèques : stdlib (http.server, json, csv, threading) + numpy (via modele_bras).
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))
from modele_bras import (CIBLE, DATASET, PIECES, PINCE_FERMEE_DEG, REGLAGES, URDF,   # noqa: E402
                         ecarts, lire_urdf, orthonormer, pince_depuis_pas, repere_pince)


def emballer(pince):
    """cible [9] -> {pince, T} ; T = repère 4×4 (m, ligne par ligne) pour poser la pince fermée.
    La pince renvoyée a d et u orthonormés (ce que la page affiche dans le tableau)."""
    v = [float(x) for x in pince]
    if len(v) >= 9:
        d, u = orthonormer(v[3:6], v[6:9])
        v = v[:3] + d.tolist() + u.tolist()
    return {"pince": v, "T": repere_pince(v).ravel().tolist()}


def lire_manifeste(dossier):
    """manifeste.csv -> [{id, session, prise, split, pas, images, pince, T}] (relu à chaque appel)."""
    chemin = os.path.join(dossier, "manifeste.csv")
    if not os.path.exists(chemin):
        return []
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return [{"id": r["id"], "session": r["session_origine"], "prise": r["id"], "split": r["split"],
             "pas": [int(r[f"pas_{i}"]) for i in range(1, 7)],
             "images": {"dessus": f"/dataset/{r['dessus']}", "cote": f"/dataset/{r['cote']}"},
             **emballer([float(r[k]) for k in CIBLE])} for r in lignes]


class Etat:
    """Prédictions reçues. Verrou car ThreadingHTTPServer traite chaque requête dans son propre thread."""

    def __init__(self):
        self.verrou = threading.Lock()
        self.seq, self.preds, self.libre, self.derniere, self.info = 0, {}, {"data": None, "pred": None}, None, ""

    def recevoir(self, msg):
        with self.verrou:
            info, t = str(msg.get("info", "")), time.time()
            if msg.get("effacer"):
                self.preds.clear()
            for pid, v in (msg.get("pinces") or {}).items():
                self.preds[pid] = {**emballer(v), "info": info, "t": t}
                self.derniere = pid
            if "libre_pince" in msg:
                for k in ("data", "pred"):
                    v = msg["libre_pince"].get(k)
                    self.libre[k] = None if v is None else emballer(v)
                self.derniere = "__libre__"
            self.info = info
            self.seq += 1
            return self.seq

    def instantane(self):
        with self.verrou:
            return {"seq": self.seq, "preds": self.preds, "libre": self.libre, "derniere": self.derniere,
                    "info": self.info}


def fabriquer_handler(scene, dataset_dir, etat):
    page = os.path.join(ICI, "page.html")
    racines = {"/stl/piece/": PIECES, "/stl/urdf/": os.path.join(os.path.dirname(URDF), "assets"),
               "/dataset/": dataset_dir, "/vendor/": os.path.join(ICI, "vendor")}
    mimes = {".png": "image/png", ".js": "text/javascript", ".stl": "application/octet-stream"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _envoyer(self, code, corps, mime="application/json", cache=False):
            if isinstance(corps, (dict, list)):
                corps = json.dumps(corps, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(corps)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(corps)

        def _fichier(self, racine, rel):
            chemin = os.path.realpath(os.path.join(racine, rel))      # anti path traversal
            if not chemin.startswith(os.path.realpath(racine) + os.sep) or not os.path.isfile(chemin):
                return self._envoyer(404, {"erreur": "introuvable"})
            with open(chemin, "rb") as f:
                data = f.read()
            self._envoyer(200, data, mimes.get(os.path.splitext(chemin)[1].lower(), "application/octet-stream"), True)

        def do_GET(self):
            u = urlparse(self.path)
            p = unquote(u.path)
            if p in ("/", "/index.html"):
                with open(page, "rb") as f:
                    return self._envoyer(200, f.read(), "text/html; charset=utf-8")
            if p == "/api/scene":
                return self._envoyer(200, {**scene, "pince_fermee_deg": PINCE_FERMEE_DEG})
            if p == "/api/reglages":
                return self._envoyer(200, REGLAGES)
            if p == "/api/dataset":
                return self._envoyer(200, lire_manifeste(dataset_dir))
            if p == "/api/etat":
                s = etat.instantane()
                if parse_qs(u.query).get("seq", [""])[0] == str(s["seq"]):
                    return self._envoyer(200, {"seq": s["seq"]})
                return self._envoyer(200, s)
            for prefixe, racine in racines.items():
                if p.startswith(prefixe):
                    return self._fichier(racine, p[len(prefixe):])
            self._envoyer(404, {"erreur": "introuvable"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                msg = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._envoyer(400, {"erreur": "JSON invalide"})
            p = urlparse(self.path).path
            try:
                if p == "/api/pred":
                    return self._envoyer(200, {"ok": True, "seq": etat.recevoir(msg)})
                if p == "/api/pince":                          # pose libre : pas -> cible (même calcul)
                    return self._envoyer(200, emballer(pince_depuis_pas([msg["pas"]])[0]))
                if p == "/api/ecart":
                    dp, da, dr = ecarts(msg["vraie"], msg["pred"])
                    return self._envoyer(200, {"position_mm": dp, "direction_deg": da, "rotation_deg": dr})
            except (KeyError, ValueError, TypeError) as e:
                return self._envoyer(400, {"erreur": str(e)})
            self._envoyer(404, {"erreur": "introuvable"})

    return H


def demarrer(port=8765, dataset=DATASET, navigateur=True):
    """Lance le visualiseur dans un thread (NON bloquant) et renvoie le serveur ; srv.shutdown() pour l'arrêter.
    Il vit tant que ton programme Python tourne."""
    dossier = os.path.abspath(dataset)
    srv = ThreadingHTTPServer(("127.0.0.1", port), fabriquer_handler(lire_urdf(), dossier, Etat()))
    threading.Thread(target=srv.serve_forever, daemon=True, name="visu").start()
    url = f"http://127.0.0.1:{port}"
    print(f"Visualiseur pince : {url}   ({len(lire_manifeste(dossier))} prises dans {dossier})")
    if navigateur:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description="Visualiseur pince data vs prédite (dataset_ml)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--sans-navigateur", action="store_true")
    a = ap.parse_args()
    demarrer(a.port, a.dataset, not a.sans_navigateur)
    print("Ctrl+C pour arrêter.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
