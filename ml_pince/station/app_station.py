#!/usr/bin/env python3
"""
app_station.py : STATION D'INFÉRENCE (fenêtre). Adaptée de collecte/app.py.

  - vue en direct des 2 caméras, avec le CADRE d'inférence (rectangle vert, taille fixe) :
      glisser le rectangle à la souris, ou flèches du clavier (1 px ; Maj + flèche = 10 px) après un clic sur la vue.
      Pas de zoom ni de changement de taille : le cadre a toujours la taille des images d'entraînement.
  - à côté : l'image PRÉTRAITÉE, exactement ce que reçoit le modèle (recadrage + filigranes comme dataset_ml) ;
    case « superposer le dataset » : mélange 50/50 avec une photo d'entraînement prise à l'origine, pour aligner.
  - bras : Remettre à l'origine (celle de la collecte), Tenir, Relâcher, Recalibrer…, ARRÊT D'URGENCE (Échap).
  - API locale http://127.0.0.1:8770 : ton code ML appelle les MÊMES fonctions (client_station.py).

Lancer :
  py app_station.py              vrai bras + caméras (collecte/config.json)
  py app_station.py --sim        tout simulé, pour tester sans matériel
  py app_station.py --sim-servos / --sim-cameras
Bibliothèques : PySide6 (Qt), opencv-python, numpy ; station.py, api_station.py, collecte/app.py (calibration).
"""
import argparse
import csv
import importlib.util
import os
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from api_station import lancer_api                                    # noqa: E402
from station import COLLECTE, PORT_API, PROJET, Station, charger_config  # noqa: E402

# boîte de recalibration de la collecte, réutilisée telle quelle (chargée par chemin : évite le conflit de nom « app »)
_spec = importlib.util.spec_from_file_location("collecte_app", os.path.join(COLLECTE, "app.py"))
_collecte_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_collecte_app)
DialogueCalibration = _collecte_app.DialogueCalibration


class Passeur(QObject):
    """Ramène un appel d'un thread quelconque dans le thread de la GUI (signal Qt = thread-safe)."""
    appel = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.appel.connect(lambda f, x: f(x))


def vers_pixmap(img_bgr, w, h):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    qi = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qi.copy()).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class VueCadre(QLabel):
    """Image brute 640×480 + rectangle du cadre. Glisser = déplacer (taille fixe). Flèches = 1 px, Maj = 10 px."""
    deplace = Signal(str, int, int, bool)       # caméra, x, y, sauver

    def __init__(self, cam, taille):
        super().__init__("connexion…")
        self.cam, (self.cw, self.ch) = cam, taille
        self.x = self.y = 0
        self.img_w, self.img_h = 640, 480
        self.prise = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet("background: #111; color: #bbb;")

    def afficher(self, img, x, y):
        self.x, self.y = x, y
        self.img_h, self.img_w = img.shape[:2]
        v = img.copy()
        cv2.rectangle(v, (x, y), (x + self.cw - 1, y + self.ch - 1), (0, 220, 0), 2)
        cv2.putText(v, f"cadre ({x}, {y})", (x + 4, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        self.setPixmap(vers_pixmap(v, self.width(), self.height()))

    def _vers_image(self, pos):
        """Coordonnées du widget -> pixels de l'image (l'image est centrée et mise à l'échelle sans déformation)."""
        s = min(self.width() / self.img_w, self.height() / self.img_h)
        ox, oy = (self.width() - self.img_w * s) / 2, (self.height() - self.img_h * s) / 2
        return (pos.x() - ox) / s, (pos.y() - oy) / s

    def mousePressEvent(self, e):
        self.setFocus()
        px, py = self._vers_image(e.position())
        if self.x <= px <= self.x + self.cw and self.y <= py <= self.y + self.ch:
            self.prise = (px - self.x, py - self.y)      # où on a attrapé le rectangle

    def mouseMoveEvent(self, e):
        if self.prise:
            px, py = self._vers_image(e.position())
            self.deplace.emit(self.cam, int(round(px - self.prise[0])), int(round(py - self.prise[1])), False)

    def mouseReleaseEvent(self, e):
        if self.prise:
            self.prise = None
            self.deplace.emit(self.cam, self.x, self.y, True)

    def keyPressEvent(self, e):
        pas = 10 if e.modifiers() & Qt.ShiftModifier else 1
        d = {Qt.Key_Left: (-pas, 0), Qt.Key_Right: (pas, 0), Qt.Key_Up: (0, -pas), Qt.Key_Down: (0, pas)}.get(e.key())
        if d:
            self.deplace.emit(self.cam, self.x + d[0], self.y + d[1], True)
        else:
            super().keyPressEvent(e)


class AppStation(QMainWindow):
    def __init__(self, station, port_api=PORT_API):
        super().__init__()
        self.st, self.port_api = station, port_api
        # attributs attendus par DialogueCalibration (collecte/app.py)
        self.bus, self.calib, self.ids, self.cfg = station.bus, station.calib, station.ids, station.cfg
        self.passeur = Passeur()
        self.msg = ("", False, 0.0)
        self.ref = self._images_reference()
        self.setWindowTitle(f"Station d'inférence SO-101   ·   API http://127.0.0.1:{port_api}"
                            + ("   ·   SIMULATION" if station.cfg["sim"] else ""))
        self._construire()
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.arret_urgence)
        self.t_cam = QTimer(self, timeout=self.maj_cameras)
        self.t_cam.start(80)
        self.t_etat = QTimer(self, timeout=self.maj_etat)
        self.t_etat.start(200)

    def _images_reference(self):
        """Une photo d'entraînement de la DERNIÈRE session (bras à l'origine), pour aligner le cadre."""
        ds = os.path.join(PROJET, "dataset_ml")
        try:
            with open(os.path.join(ds, "manifeste.csv"), encoding="utf-8") as f:
                lignes = list(csv.DictReader(f))
            r = [x for x in lignes if x["session_origine"] == max(x["session_origine"] for x in lignes)][0]
            return {"dessus": cv2.imread(os.path.join(ds, r["dessus"])), "cote": cv2.imread(os.path.join(ds, r["cote"]))}
        except (OSError, IndexError, ValueError):
            return None

    # ------------------------------------------------------------ interface
    def _construire(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        lay = QVBoxLayout(cw)
        grille = QGridLayout()
        self.vue, self.apercu, self.titre = {}, {}, {}
        for col, (cam, titre) in enumerate((("dessus", "Dessus (téléphone)"), ("cote", "Côté (webcam PC)"))):
            t = QLabel(titre)
            t.setStyleSheet("font-weight: bold;")
            v = VueCadre(cam, self.st.pre.taille[cam])
            v.deplace.connect(self.deplacer_cadre)
            a = QLabel()
            a.setAlignment(Qt.AlignCenter)
            a.setMinimumHeight(180)
            a.setStyleSheet("background: #1b1b1b;")
            grille.addWidget(t, 0, col)
            grille.addWidget(v, 1, col)
            grille.addWidget(QLabel("↓ image prétraitée (ce que voit le modèle)"), 2, col)
            grille.addWidget(a, 3, col)
            self.vue[cam], self.apercu[cam], self.titre[cam] = v, a, (t, titre)
        grille.setRowStretch(1, 3)
        grille.setRowStretch(3, 2)
        lay.addLayout(grille, 1)

        # cadre / filigrane / capture
        c = QHBoxLayout()
        self.cb_ref = QCheckBox("Superposer le dataset (50 %)")
        self.cb_ref.setEnabled(self.ref is not None)
        self.b_session = QPushButton("Cadre de la dernière session")
        self.choix_fil = QComboBox()
        for m, t in (("auto", "auto (celui qui manque)"), ("W1", "W1 (session du 13)"), ("W2", "W2 (session du 14)"),
                     ("aucun", "aucun"), ("les deux", "les deux")):
            self.choix_fil.addItem(f"filigrane à ajouter : {t}", m)
        self.choix_fil.setCurrentIndex(self.choix_fil.findData(self.st.pre.mode_filigrane))
        self.b_capture = QPushButton("📷 Capturer (brut + prétraité)")
        for w in (self.cb_ref, self.b_session, self.choix_fil, self.b_capture):
            c.addWidget(w)
        c.addStretch(1)
        lay.addLayout(c)

        # saisie : cible [x, y, z, dx, dy, dz, ux, uy, uz] -> planifier / saisir (cinématique inverse, ik/)
        # valeurs par défaut = prise_0050 du dataset
        from PySide6.QtWidgets import QDoubleSpinBox
        sa = QHBoxLayout()
        sa.addWidget(QLabel("Cible :"))
        self.cible = []
        for nom, (lo, hi, dec, val) in zip(("x", "y", "z", "dx", "dy", "dz", "ux", "uy", "uz"),
                                           ((-500, 500, 1, 315.6), (-500, 500, 1, 31.2), (-100, 500, 1, 113.8),
                                            (-1, 1, 3, 0.376), (-1, 1, 3, 0.043), (-1, 1, 3, -0.926),
                                            (-1, 1, 3, 0.823), (-1, 1, 3, 0.443), (-1, 1, 3, 0.355))):
            b = QDoubleSpinBox()
            b.setRange(lo, hi)
            b.setDecimals(dec)
            b.setValue(val)
            b.setPrefix(f"{nom} ")
            b.setSingleStep(1 if dec == 1 else 0.01)
            sa.addWidget(b)
            self.cible.append(b)
        self.seuil = QDoubleSpinBox()
        self.seuil.setRange(5, 90)
        self.seuil.setValue(30)
        self.seuil.setPrefix("serrage ")
        self.seuil.setSuffix(" %")
        self.b_plan = QPushButton("Planifier")
        self.b_saisir = QPushButton("▶ Saisir")
        self.b_saisir.setStyleSheet("font-weight: bold;")
        self.b_ouvrir = QPushButton("Ouvrir pince 60°")
        self.b_pincer = QPushButton("Pincer")
        for w in (self.seuil, self.b_plan, self.b_saisir, self.b_ouvrir, self.b_pincer):
            sa.addWidget(w)
        lay.addLayout(sa)
        val = lambda: [b.value() for b in self.cible]
        self.b_plan.clicked.connect(lambda: self._faire(lambda: self._resume_plan(self.st.planifier_saisie(val())), "{}"))
        self.b_saisir.clicked.connect(self.saisir)
        self.b_ouvrir.clicked.connect(lambda: self._faire(self.st.ouvrir_pince, "Pince ouverte : {}"))
        self.b_pincer.clicked.connect(lambda: self._faire(lambda: self.st.pincer(self.seuil.value()), "Pincer : {}"))

        # servos
        cols = ["ID", "articulation", "pos (pas)", "origine", "écart", "temp (°C)", "couple"]
        self.table = QTableWidget(len(self.ids), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFixedHeight(30 + 28 * len(self.ids))
        lay.addWidget(self.table)

        b = QHBoxLayout()
        self.b_origine = QPushButton("⟲  Remettre à l'origine")
        self.b_origine.setStyleSheet("font-weight: bold; padding: 8px;")
        self.b_tenir = QPushButton("Tenir")
        self.b_relacher = QPushButton("Relâcher")
        self.choix_calib = QComboBox()
        self.choix_calib.addItem("tous", "tous")
        for i in self.ids:
            self.choix_calib.addItem(f"servo {i}", i)
        self.choix_calib.setCurrentIndex(self.choix_calib.findData(5))
        self.b_calib = QPushButton("Recalibrer…")
        self.b_estop = QPushButton("ARRÊT D'URGENCE (Échap)")
        self.b_estop.setStyleSheet("background: #c62828; color: white; font-weight: bold; padding: 8px;")
        for w in (self.b_origine, self.b_tenir, self.b_relacher, QLabel("  "), self.choix_calib, self.b_calib,
                  QLabel("  "), self.b_estop):
            b.addWidget(w)
        lay.addLayout(b)
        self.statut = QLabel()
        self.statut.setWordWrap(True)
        lay.addWidget(self.statut)

        self.b_session.clicked.connect(lambda: self._faire(self.st.cadre_session, "Cadre de la dernière session remis"))
        self.choix_fil.currentIndexChanged.connect(lambda _: self.st.filigrane(self.choix_fil.currentData()))
        self.b_capture.clicked.connect(lambda: self._faire(self.st.capturer, "Capture enregistrée : {}"))
        self.b_origine.clicked.connect(lambda: self._faire(self.st.origine, "Origine : {}"))
        self.b_tenir.clicked.connect(lambda: self._faire(self.st.tenir, "Bras tenu"))
        self.b_relacher.clicked.connect(self.relacher)
        self.b_calib.clicked.connect(self.recalibrer)
        self.b_estop.clicked.connect(self.arret_urgence)

    # ------------------------------------------------------------ outils
    def message(self, txt, rouge=False):
        self.msg = (txt, rouge, time.time())

    def _faire(self, fonction, texte_ok):
        """Lance une méthode de Station dans un thread (pas de gel de la fenêtre), affiche le résultat."""
        def travail():
            try:
                r = fonction()
                self.passeur.appel.emit(lambda x: self.message(texte_ok.format(x)), r)
            except Exception as e:
                self.passeur.appel.emit(lambda x: self.message(f"Erreur : {x}", True), e)
        threading.Thread(target=travail, daemon=True).start()

    def apres(self, future, ok, err=None):
        """Utilisé par DialogueCalibration : rappelle ok(résultat) / err(exception) dans la GUI."""
        def fini(f):
            e = f.exception()
            self.passeur.appel.emit(ok if e is None else (err or (lambda x: self.message(f"Erreur : {x}", True))),
                                    f.result() if e is None else e)
        future.add_done_callback(fini)

    # ------------------------------------------------------------ actions
    def deplacer_cadre(self, cam, x, y, sauver):
        x, y = self.st.deplacer_cadre(cam, x, y, sauver)
        if sauver:
            self.message(f"Cadre {cam} : ({x}, {y}) enregistré dans cadre_inference.json")

    @staticmethod
    def _resume_plan(plan):
        if not plan["atteignable"]:
            return f"NON atteignable : {plan['raison']}"
        ik = plan["ik"]
        return (f"Atteignable : écart {ik['erreur_position_mm']:.1f} mm / {ik['erreur_direction_deg']:.1f}°, "
                f"descente {plan['segments'][2]['type']}, approche {plan['distance_approche_mm']:.0f} mm, "
                f"durée ≈ {plan['duree_s']:.0f} s, garde table min "
                f"{plan['verifications']['descente']['garde_mm']:.1f} mm")

    def saisir(self):
        cible = [b.value() for b in self.cible]
        plan = self.st.planifier_saisie(cible)
        if not plan["atteignable"]:
            self.message(f"Saisie impossible : {plan['raison']}", True)
            return
        if QMessageBox.question(self, "Saisir", self._resume_plan(plan) + "\n\nLe bras va bouger : ouvrir, approcher, "
                                "descendre, pincer, revenir à l'origine, attendre 3 s puis TOUT RELÂCHER "
                                "(tiens le bras). Échap = arrêt d'urgence. Continuer ?",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self._faire(lambda: self.st.saisir(cible, self.seuil.value())["raison"], "Saisie : {}")

    def relacher(self):
        if QMessageBox.warning(self, "Relâcher", "TIENS LE BRAS : le couple va être coupé, il va tomber.",
                               QMessageBox.Ok | QMessageBox.Cancel) == QMessageBox.Ok:
            self._faire(self.st.relacher, "Couple coupé")

    def recalibrer(self):
        c = self.choix_calib.currentData()
        d = DialogueCalibration(self, c if c != "tous" else 5)
        if c == "tous":
            d.choix.setCurrentIndex(0)
        d.exec()
        self.message(f"Calibration v{self.calib.version}" if self.calib.est_complete() else "Calibration incomplète")

    def arret_urgence(self):
        self.st.arret_urgence()
        self.message("ARRÊT D'URGENCE : couple coupé partout.", True)

    # ------------------------------------------------------------ rafraîchissements
    def maj_cameras(self):
        pre = self.st.pre
        for cam, c in self.st.cams.items():
            img, _, _ = c.derniere()
            t, titre = self.titre[cam]
            t.setText(f"{'🟢' if c.vivante() else '🔴'} {titre}   {c.fps:4.1f} fps"
                      + ("" if c.vivante() else f"   ({c.erreur or 'image figée'})"))
            if img is None:
                continue
            x, y = pre.cadre[cam]
            self.vue[cam].afficher(img, x, y)
            p = pre.dessus(img) if cam == "dessus" else pre.cote(img)
            if self.cb_ref.isChecked() and self.ref is not None:
                p = cv2.addWeighted(p, 0.5, self.ref[cam], 0.5, 0)
            a = self.apercu[cam]
            a.setPixmap(vers_pixmap(p, a.width(), a.height()))

    def maj_etat(self):
        e = self.st.etat()
        try:
            orig = self.st.pose_origine()
        except (OSError, KeyError, ValueError):
            orig = None
        for r, i in enumerate(self.ids):
            pos = e["servos"]["pose"][r]
            o = None if orig is None else orig.get(i)
            vals = [i, e["noms_servos"][i], "—" if pos is None else pos, "—" if o is None else o,
                    "—" if pos is None or o is None else f"{pos - o:+d}",
                    "—" if e["servos"]["temperature"][r] is None else e["servos"]["temperature"][r],
                    "ON" if e["servos"]["couple"][r] else "off"]
            for col, v in enumerate(vals):
                self.table.setItem(r, col, QTableWidgetItem(str(v)))
        s = e["servos"]
        txt = (f"{'🟢' if s['connecte'] else '🔴'} servos {s['frequence_hz']:.0f} Hz"
               + ("" if s["connecte"] else f" ({s['erreur'] or 'connexion…'})")
               + f"   ·   calibration v{e['calibration']['version']}"
               + ("" if e["calibration"]["complete"] else " (INCOMPLÈTE)")
               + f"   ·   filigrane présent {e['filigrane']['derniere_detection'] or 'aucun'}"
               + f" → ajouté {e['filigrane']['dernier_ajout'] or 'aucun'} (réglage {e['filigrane']['mode']})"
               + f"   ·   cadre dessus {tuple(e['cadre']['dessus'])} côté {tuple(e['cadre']['cote'])}"
               + f"   ·   API 127.0.0.1:{self.port_api}")
        if self.msg[0] and time.time() - self.msg[2] < 15:
            coul = "#c62828" if self.msg[1] else "#1565c0"
            txt += f"<br><span style='color:{coul}'>{self.msg[0]}</span>"
        self.statut.setText(txt)
        for b in (self.b_origine, self.b_tenir, self.b_relacher, self.b_calib, self.b_plan, self.b_saisir,
                  self.b_ouvrir, self.b_pincer):
            b.setEnabled(s["connecte"])

    def closeEvent(self, ev):
        self.st.arreter()          # ne touche pas au couple
        super().closeEvent(ev)


def lancer(sim=False, sim_servos=False, sim_cameras=False, port_api=PORT_API):
    """Ouvre la fenêtre de la station dans CE processus (BLOQUANT jusqu'à sa fermeture).
    Pour l'ouvrir depuis ton code sans bloquer : client_station.demarrer_station()."""
    st = Station(charger_config(sim, sim_servos, sim_cameras))
    st.demarrer(attendre_s=0)
    srv = lancer_api(st, port_api)
    qa = QApplication.instance() or QApplication(sys.argv)
    w = AppStation(st, port_api)
    w.resize(1400, 980)
    w.show()
    code = qa.exec()
    srv.shutdown()
    return code


def main():
    ap = argparse.ArgumentParser(description="Station d'inférence SO-101")
    ap.add_argument("--sim", action="store_true", help="servos et caméras simulés")
    ap.add_argument("--sim-servos", action="store_true")
    ap.add_argument("--sim-cameras", action="store_true")
    ap.add_argument("--port-api", type=int, default=PORT_API)
    a = ap.parse_args()
    sys.exit(lancer(a.sim, a.sim_servos, a.sim_cameras, a.port_api))


if __name__ == "__main__":
    main()
