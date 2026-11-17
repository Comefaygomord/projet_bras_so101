#!/usr/bin/env python3
"""
pipeline.py : PORTE D'ENTRÉE de ml_pince. Une fonction Python = une étape, à appeler depuis ton propre fichier :

    import sys; sys.path.insert(0, r"C:\\Users\\faygo\\Projects\\Robo\\projet_bras_so101\\ml_pince")
    import pipeline
    pipeline.verifier()                 # contrôle dataset_ml -> dict {ok, problemes, ...}
    pipeline.visu()                     # ouvre le visualiseur du training (non bloquant)
    st = pipeline.station()             # ouvre la station d'inférence (autre processus) -> StationClient

| fonction                        | rôle                                                                    | durée     |
| verifier()                      | dataset_ml : images, tailles, split, cibles = recalcul depuis les pas   | ~1 s      |
| cibles()                        | recalcule les cibles -> manifeste.csv + clé "pince" des prise.json      | ~1 s      |
| butees(ecrire=True)             | butées du modèle 3D -> butees_modele.json (d'où viennent les milieux)   | ~25 s     |
| pretraitement()                 | refait dataset_ml pixel pour pixel depuis dataset/, mesure le mode inférence | ~10 s |
| visu(navigateur=True)           | visualiseur du training dans un thread (vit tant que ton programme vit) | immédiat  |
| faux_training(epochs, pause_s)  | envoie de fausses prédictions à la visu (test)                          | epochs × pause |
| station(sim=False)              | fenêtre de la station (autre processus) + StationClient connecté        | ~5 s      |
| tester_station()                | test complet de la station en simulation (autre processus)              | ~30 s     |
| collecte(sim=False)             | ouvre le logiciel de collecte (autre processus)                         | immédiat  |
| planifier(pince)                | IK + butées + table + trajectoire depuis l'origine, SANS matériel        | ~1 s      |
| tester_saisie()                 | saisie complète en simulation (ouvrir, descente droite, pincer, retour)  | ~60 s     |

Saisie sur le bras : st = station() ; st.saisir(pince)   (voir ik/ et LISEZMOI.md)
En ligne de commande (optionnel) : py pipeline.py <verifier|cibles|butees|pretraitement|visu|faux-training|station|test-station|test-saisie> [--sim]
Bibliothèques : stdlib (os, sys, subprocess, time) ; chaque fonction appelle le module concerné.
"""
import os
import subprocess
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
for _p in (ICI, os.path.join(ICI, "visu"), os.path.join(ICI, "station"), os.path.join(os.path.dirname(ICI), "ik")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def verifier(verbeux=True):
    """Contrôle dataset_ml (donnees.verifier_dataset). Renvoie {ok, problemes, n_train, n_val, tailles}."""
    from donnees import verifier_dataset
    return verifier_dataset(verbeux)


def cibles(verbeux=True):
    """Recalcule les cibles avec modele_bras.py (construire_manifeste.construire). À faire si un milieu change."""
    from construire_manifeste import construire
    return construire(verbeux)


def butees(ecrire=True, verbeux=True):
    """Ré-analyse les butées du modèle 3D (analyse_butees.analyser). Renvoie {joint: {...}}."""
    from analyse_butees import analyser
    return analyser(ecrire, verbeux)


def pretraitement(verbeux=True):
    """Vérifie le prétraitement contre dataset_ml (pretraitement.verifier_reproduction). True si 100/100 identiques."""
    from pretraitement import verifier_reproduction
    return verifier_reproduction(verbeux)


def visu(navigateur=True, port=8765):
    """Ouvre le visualiseur du training dans un thread de TON programme (non bloquant). Renvoie le serveur.
    Si un visualiseur répond déjà sur ce port, ne fait rien et renvoie None."""
    import urllib.request
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/etat", timeout=0.5)
        return None
    except OSError:
        pass
    from serveur import demarrer
    return demarrer(port=port, navigateur=navigateur)


def faux_training(epochs=10, pause_s=2.0):
    """Fausses prédictions envoyées à la visu (visu() doit tourner). Renvoie l'erreur par époque (mm)."""
    from faux_training import faux_training as f
    return f(epochs, pause_s)


def station(sim=False, port=8770):
    """Ouvre la fenêtre de la station d'inférence dans un autre processus et renvoie un StationClient.
    st.fermer() la ferme. Si elle est déjà ouverte, renvoie juste le client."""
    from client_station import demarrer_station
    return demarrer_station(sim=sim, port=port)


def collecte(sim=False):
    """Ouvre le logiciel de collecte (collecte/app.py) dans un autre processus. Renvoie le subprocess.Popen.
    Ferme la station avant : une caméra / le port COM ne s'ouvrent que dans un programme à la fois."""
    dossier = os.path.join(os.path.dirname(ICI), "collecte")
    return subprocess.Popen([sys.executable, os.path.join(dossier, "app.py")] + (["--sim"] if sim else []), cwd=dossier)


def planifier(pince, depart_pas=None, ouverture_deg=60.0, marge_table_mm=3.0, roll_libre=False):
    """Plan de saisie SANS matériel (calcul pur) pour pince = [x, y, z, dx, dy, dz, ux, uy, uz] (roll calculé depuis u ;
    roll_libre=True : autre roll permis si la table gêne). Départ = origine de la collecte (ou depart_pas), limites = ta
    calibration. Renvoie le plan de ik/trajectoire.planifier_saisie (atteignable, raison, ik, segments, ...)."""
    import json
    from trajectoire import planifier_saisie
    with open(os.path.join(os.path.dirname(ICI), "dataset", "origine.json"), encoding="utf-8") as f:
        o = json.load(f)["pose"]
    origine = [o[str(i)] for i in range(1, 7)]
    return planifier_saisie(pince, depart_pas or origine, origine, ouverture_deg=ouverture_deg,
                            marge_table_mm=marge_table_mm, roll_libre=roll_libre)


def tester_saisie(verbeux=True):
    """Saisie complète en simulation (../ik/tests/test_saisie_sim.py). True si tout est OK."""
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(ICI), "ik", "tests", "test_saisie_sim.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if verbeux:
        print(r.stdout[-3000:])
    return r.returncode == 0


def tester_station(verbeux=True):
    """Lance le test complet de la station en simulation (fenêtre invisible). True si tout est OK."""
    r = subprocess.run([sys.executable, os.path.join(ICI, "station", "tests", "test_station_sim.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if verbeux:
        print(r.stdout[-3000:])
    return r.returncode == 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "aide"):
        print(__doc__)
        return
    cmd, sim = sys.argv[1], "--sim" in sys.argv
    if cmd == "verifier":
        sys.exit(0 if verifier()["ok"] else 1)
    elif cmd == "cibles":
        cibles()
    elif cmd == "butees":
        butees()
    elif cmd == "pretraitement":
        sys.exit(0 if pretraitement() else 1)
    elif cmd == "visu":
        visu()
        print("Ctrl+C pour arrêter.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    elif cmd in ("faux-training", "test-visu"):
        faux_training()
    elif cmd == "station":
        from app_station import lancer
        sys.exit(lancer(sim=sim))
    elif cmd == "test-station":
        sys.exit(0 if tester_station() else 1)
    elif cmd == "test-saisie":
        sys.exit(0 if tester_saisie() else 1)
    else:
        print(f"commande inconnue : {cmd}\n{__doc__}")
        sys.exit(2)


if __name__ == "__main__":
    main()
