#!/usr/bin/env python3
"""
app.py : logiciel de collecte de démonstrations de saisie (SO-101 + 2 caméras fixes).

Une PRISE :
  1. [Remettre à l'origine]  le bras va lentement à la pose d'origine (toujours la même : pas de biais
                             dans les images d'une prise à l'autre) ;
  2. [PHOTO]                 photo simultanée téléphone (dessus) + webcam PC (côté), puis le couple est
                             coupé au bout de 1 s (TIENS LE BRAS) ;
  3. tu amènes la pince sur le bloc rouge et tu le saisis à la main ;
  4. [Enregistrer la pose]   la position finale des 6 servos est sauvée, le bras se bloque dans cette pose.

Lancer :
  py app.py                  vrai bras (COM9) + caméras de config.json
  py app.py --sim            tout simulé (servos + caméras), pour tester sans matériel
  py app.py --sim-servos     servos simulés, vraies caméras
  py app.py --sim-cameras    vrai bras, caméras simulées
  py app.py --lister         liste les webcams Windows (index) et quitte

Bibliothèques : PySide6 (Qt, GUI), opencv-python, numpy, pyserial.
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2  # opencv-python
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QMainWindow, QMessageBox, QPushButton, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from bus import BusWorker
from calibration import NOMS, CalibrationStore, calculer
from cameras import CameraThread, lister_cameras, photo_simultanee
from dataset import Dataset
from feetech import CENTER, steps_to_deg

ICI = os.path.dirname(os.path.abspath(__file__))

LIBRE, PHOTO, POSITIONNEMENT = "libre", "photo", "positionnement"


class Passeur(QObject):
    """Fait passer un appel d'un thread quelconque vers le thread de la GUI (signal Qt = thread-safe)."""
    appel = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.appel.connect(lambda f, x: f(x))


def bgr_to_pixmap(img, w, h):
    """numpy BGR (OpenCV) -> QPixmap redimensionné en gardant les proportions."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    qi = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qi.copy()).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


# ====================================================================== fenêtre de recalibration
class DialogueCalibration(QDialog):
    def __init__(self, app, servo_defaut=5):
        super().__init__(app)
        self.app, self.bus, self.store = app, app.bus, app.calib
        self.setWindowTitle("Recalibrer")
        self.setMinimumWidth(640)
        self.ids, self.info, self.en_cours = [], {}, False

        lay = QVBoxLayout(self)
        haut = QHBoxLayout()
        haut.addWidget(QLabel("Servo :"))
        self.choix = QComboBox()
        self.choix.addItem("Tous (calibration complète)", "tous")
        for i in app.ids:
            self.choix.addItem(f"{i} - {NOMS.get(i, '?')}", i)
        self.choix.setCurrentIndex(self.choix.findData(servo_defaut))
        if not self.store.est_complete():
            self.choix.setCurrentIndex(0)
        haut.addWidget(self.choix, 1)
        self.b_go = QPushButton("Commencer (coupe le couple)")
        self.b_go.clicked.connect(self.commencer)
        haut.addWidget(self.b_go)
        lay.addLayout(haut)

        self.msg = QLabel("Choisis le servo. Seuls les servos choisis sont relâchés, les autres restent tenus.")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "articulation", "pos", "min", "max", "plage (°) / avant"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        lay.addWidget(self.table)

        bas = QHBoxLayout()
        self.b_ok = QPushButton("Valider et écrire dans les servos…")
        self.b_ok.setEnabled(False)
        self.b_ok.clicked.connect(self.valider)
        b_annuler = QPushButton("Fermer / annuler")
        b_annuler.clicked.connect(self.reject)
        bas.addWidget(self.b_ok)
        bas.addWidget(b_annuler)
        lay.addLayout(bas)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.rafraichir)
        self.timer.start(100)

    def commencer(self):
        c = self.choix.currentData()
        self.ids = list(self.app.ids) if c == "tous" else [c]
        tenus = [i for i in self.ids if i in (2, 3, 4)] or len(self.ids) > 1
        if QMessageBox.warning(self, "Couple coupé",
                               f"Le couple va être coupé sur : {self.ids}.\n"
                               + ("TIENS LE BRAS, il va tomber.\n" if tenus else "")
                               + "Continuer ?", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        self.choix.setEnabled(False)
        self.b_go.setEnabled(False)
        self.app.apres(self.bus.submit("calib_debut", self.ids), self.demarre, self.erreur)

    def demarre(self, info):
        self.info, self.en_cours = info, True
        self.msg.setText("Amène chaque servo choisi à ses DEUX butées (doucement), puis « Valider ». "
                         "Le passage 4095 → 0 est géré (unwrapping).")
        self.table.setRowCount(len(self.ids))
        self.b_ok.setEnabled(True)

    def erreur(self, e):
        QMessageBox.critical(self, "Erreur", str(e))
        self.choix.setEnabled(True)
        self.b_go.setEnabled(True)

    def rafraichir(self):
        tr = self.bus.snapshot()["trackers"]
        if not self.en_cours or not tr:
            return
        for r, i in enumerate(self.ids):
            if i not in tr:
                continue
            last, mn, mx, span = tr[i]
            old = self.store.ancienne_plage(i)
            vals = [i, NOMS.get(i, "?"), last, mn, mx,
                    f"{span * 360 / 4096:.1f}  /  {old if old is not None else '—'}"]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))

    def valider(self):
        self.timer.stop()
        self.b_ok.setEnabled(False)
        self.app.apres(self.bus.submit("calib_fin"), self.confirmer, self.erreur)

    def confirmer(self, trackers):
        self.en_cours = False
        res = [calculer(i, trackers[i], self.info[i]["ancien_offset"]) for i in self.ids]
        lignes = [f"servo {r['servo']} : plage {r['plage_degres']}°, offset {r['ancien_offset']} → {r['offset']}, "
                  f"limites {r['limite_min']}..{r['limite_max']}" for r in res]
        alertes = self.store.avertissements(res, self.app.cfg["seuil_ecart_plage_deg"])
        texte = "\n".join(lignes)
        if alertes:
            texte += "\n\n⚠ " + "\n⚠ ".join(alertes)
        texte += "\n\nÉcrire en EEPROM (Lock 55 = 0, offset + limites, Lock 55 = 1) ?"
        box = QMessageBox.warning if alertes else QMessageBox.question
        if box(self, "Confirmer la calibration", texte, QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            self.msg.setText("Rien n'a été écrit. Le couple reste coupé sur ces servos.")
            self.choix.setEnabled(True)
            self.b_go.setEnabled(True)
            self.timer.start(100)
            return
        self.app.apres(self.bus.submit("calib_ecrire", res), lambda r: self.ecrit(res, r), self.erreur)

    def ecrit(self, res, retour):
        ko = [i for i, r in retour.items() if not r["ok"]]
        if ko:
            QMessageBox.critical(self, "Échec", f"Écriture ratée (offset relu différent) sur : {ko}.\n"
                                 "Le fichier de calibration N'A PAS été mis à jour. Recommence.")
            self.reject()
            return
        v = self.store.enregistrer(res)
        pos = ", ".join(f"{i}: {r['position']}" for i, r in retour.items())
        QMessageBox.information(self, "Calibration écrite",
                                f"Version de calibration : {v}\nPositions relues : {pos}\n\n"
                                "Vérifie à l'œil : [Centrer] puis [Relâcher].")
        self.accept()

    def reject(self):
        if self.en_cours:
            self.bus.submit("calib_fin")
        self.timer.stop()
        super().reject()


# ====================================================================== fenêtre principale
class App(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.ids = cfg, cfg["ids"]
        self.setWindowTitle("Collecte SO-101 : origine → photo → saisie → pose")
        self.passeur = Passeur()
        self.etat = LIBRE
        self.dernier_msg = ""

        self.calib = CalibrationStore(cfg["calibration"], self.ids)
        self.ds = Dataset(cfg["dataset"], self.ids, meta={
            "resolution": [cfg["largeur"], cfg["hauteur"]], "ids": self.ids,
            "camera_dessus": str(cfg["camera_dessus"]), "camera_cote": str(cfg["camera_cote"]),
            "format": "1 prise = 2 PNG à l'origine + pose finale (prise.json)"})
        self.bus = BusWorker(cfg["port"], self.ids, cfg["frequence_lecture_hz"],
                             cfg["vitesse_lente_pas_s"], cfg["acceleration"])
        self.cams = {"dessus": CameraThread("dessus", cfg["camera_dessus"], cfg["largeur"], cfg["hauteur"]),
                     "cote": CameraThread("cote", cfg["camera_cote"], cfg["largeur"], cfg["hauteur"])}
        self.bus.start()
        for c in self.cams.values():
            c.start()

        self._construire()
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.arret_urgence)
        self.t_cam = QTimer(self, timeout=self.maj_cameras)
        self.t_cam.start(33)
        self.t_etat = QTimer(self, timeout=self.maj_etat)
        self.t_etat.start(100)
        self.maj_compteurs()
        self.maj_etat()

    # ------------------------------------------------------------ construction de l'interface
    def _construire(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        lay = QVBoxLayout(cw)

        # --- caméras
        cams = QHBoxLayout()
        self.vue, self.titre_cam = {}, {}
        for nom, titre in (("dessus", "Vue du dessus (téléphone, DroidCam)"), ("cote", "Vue latérale (webcam PC)")):
            col = QVBoxLayout()
            t = QLabel(titre)
            t.setStyleSheet("font-weight: bold;")
            v = QLabel("connexion…")
            v.setAlignment(Qt.AlignCenter)
            v.setMinimumSize(480, 360)
            v.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            v.setStyleSheet("background: #111; color: #bbb;")
            col.addWidget(t)
            col.addWidget(v, 1)
            cams.addLayout(col)
            self.vue[nom], self.titre_cam[nom] = v, (t, titre)
        lay.addLayout(cams, 3)

        # --- tableau servos
        cols = ["ID", "articulation", "pos (pas)", "angle (°)", "vitesse (pas/s)", "charge (%)",
                "courant (mA)", "tension (V)", "temp (°C)", "couple", "écart origine"]
        self.table = QTableWidget(len(self.ids), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFixedHeight(30 + 30 * len(self.ids))
        lay.addWidget(self.table)

        # --- bandeau étape
        self.bandeau = QLabel()
        f = QFont()
        f.setPointSize(14)
        f.setBold(True)
        self.bandeau.setFont(f)
        self.bandeau.setAlignment(Qt.AlignCenter)
        self.bandeau.setMinimumHeight(44)
        lay.addWidget(self.bandeau)

        # --- boutons du cycle de prise
        g = QGridLayout()
        self.b_origine = QPushButton("⟲  Remettre à l'origine")
        self.b_photo = QPushButton("📷  PHOTO")
        self.b_pose = QPushButton("✔  Enregistrer la pose")
        self.b_annuler = QPushButton("Annuler la prise")
        self.b_suppr = QPushButton("Supprimer la dernière prise")
        for b in (self.b_origine, self.b_photo, self.b_pose):
            b.setMinimumHeight(48)
            b.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.compteur = QLabel()
        self.compteur.setStyleSheet("font-size: 18px; font-weight: bold;")
        g.addWidget(self.b_origine, 0, 0)
        g.addWidget(self.b_photo, 0, 1)
        g.addWidget(self.b_pose, 0, 2)
        g.addWidget(self.compteur, 0, 3, Qt.AlignCenter)
        g.addWidget(self.b_annuler, 1, 1)
        g.addWidget(self.b_suppr, 1, 2)
        lay.addLayout(g)

        # --- maintenance
        m = QHBoxLayout()
        self.b_def_origine = QPushButton("Définir l'origine (pose actuelle)")
        self.b_centrer = QPushButton("Centrer (2048)")
        self.b_relacher = QPushButton("Relâcher")
        self.choix_calib = QComboBox()
        self.choix_calib.addItem("tous", "tous")
        for i in self.ids:
            self.choix_calib.addItem(f"servo {i}", i)
        self.choix_calib.setCurrentIndex(self.choix_calib.findData(5))
        self.b_calib = QPushButton("Recalibrer…")
        self.b_estop = QPushButton("ARRÊT D'URGENCE (Échap)")
        self.b_estop.setStyleSheet("background: #c62828; color: white; font-weight: bold; padding: 8px;")
        for w in (self.b_def_origine, self.b_centrer, self.b_relacher, QLabel("  "), self.choix_calib,
                  self.b_calib, QLabel("  "), self.b_estop):
            m.addWidget(w)
        lay.addLayout(m)

        self.statut = QLabel()
        self.statut.setWordWrap(True)
        lay.addWidget(self.statut)

        self.b_origine.clicked.connect(self.aller_origine)
        self.b_photo.clicked.connect(self.photo)
        self.b_pose.clicked.connect(self.enregistrer_pose)
        self.b_annuler.clicked.connect(self.annuler_prise)
        self.b_suppr.clicked.connect(self.supprimer_derniere)
        self.b_def_origine.clicked.connect(self.definir_origine)
        self.b_centrer.clicked.connect(self.centrer)
        self.b_relacher.clicked.connect(self.relacher)
        self.b_calib.clicked.connect(self.recalibrer)
        self.b_estop.clicked.connect(self.arret_urgence)

    # ------------------------------------------------------------ outils
    def apres(self, future, ok, err=None):
        """Quand la commande du bus est finie, appelle ok(résultat) ou err(exception) dans la GUI."""
        def fini(f):
            e = f.exception()
            if e is None:
                self.passeur.appel.emit(ok, f.result())
            else:
                self.passeur.appel.emit(err or self.erreur, e)
        future.add_done_callback(fini)

    def erreur(self, e):
        self.message(f"Erreur : {e}", rouge=True)

    def message(self, txt, rouge=False):
        self.dernier_msg = (txt, rouge, time.time())

    def conditions_photo(self, snap):
        """Liste des raisons qui empêchent la photo (vide = OK)."""
        r = []
        if not self.calib.est_complete():
            r.append("bras non calibré")
        origine = self.ds.origine()
        if origine is None:
            r.append("pas d'origine définie")
        if not snap["connecte"]:
            r.append("servos non connectés")
        for n, c in self.cams.items():
            if not c.vivante():
                r.append(f"caméra {n} : {c.erreur or 'pas d image'}")
        if snap["connecte"] and origine:
            if not all(snap["couple"].values()):
                r.append("bras pas tenu (couple coupé)")
            tol = self.cfg["tolerance_origine_pas"]
            loin = [i for i in self.ids if snap["telem"][i] is None
                    or abs(snap["telem"][i]["pos"] - origine[i]) > tol]
            if loin:
                r.append(f"pas à l'origine (servos {loin})")
            elif any(t and t["bouge"] for t in snap["telem"].values()):
                r.append("le bras bouge encore")
        return r

    # ------------------------------------------------------------ rafraîchissements
    def maj_cameras(self):
        for n, c in self.cams.items():
            img, t, _ = c.derniere()
            v = self.vue[n]
            lbl, titre = self.titre_cam[n]
            vivante = c.vivante()
            lbl.setText(f"{'🟢' if vivante else '🔴'} {titre}   {c.fps:4.1f} fps"
                        + ("" if vivante else f"   ({c.erreur or 'image figée'})"))
            if img is not None:
                v.setPixmap(bgr_to_pixmap(img, v.width(), v.height()))
            elif c.erreur:
                v.setText(f"{c.erreur}\nsource = {c.source!r}\n(voir LISEZMOI.md, section DroidCam)")

    def maj_etat(self):
        snap = self.bus.snapshot()
        origine = self.ds.origine()
        rouge = QColor("#ef9a9a")
        for r, i in enumerate(self.ids):
            t = snap["telem"][i]
            if t is None:
                vals = [i, NOMS.get(i, "?")] + ["—"] * 9
            else:
                ec = "—" if origine is None else f"{t['pos'] - origine[i]:+d}"
                vals = [i, NOMS.get(i, "?"), t["pos"], f"{steps_to_deg(t['pos']):+.1f}", t["vitesse"],
                        f"{t['charge']:.1f}", f"{t['courant']:.0f}", f"{t['tension']:.1f}", t["temp"],
                        "ON" if snap["couple"][i] else "off", ec]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if t is not None and ((c == 8 and t["temp"] >= self.cfg["seuil_temperature_c"])
                                      or (c == 6 and abs(t["courant"]) >= self.cfg["seuil_courant_ma"])):
                    it.setBackground(rouge)
                self.table.setItem(r, c, it)

        raisons = self.conditions_photo(snap)
        busy = self.etat != LIBRE
        self.b_photo.setEnabled(self.etat == LIBRE and not raisons)
        self.b_photo.setToolTip("\n".join(raisons))
        self.b_pose.setEnabled(self.etat == POSITIONNEMENT)
        self.b_annuler.setEnabled(self.etat == POSITIONNEMENT)
        self.b_origine.setEnabled(not busy and origine is not None and snap["connecte"])
        self.b_centrer.setEnabled(not busy and snap["connecte"])
        self.b_def_origine.setEnabled(not busy and snap["connecte"] and self.calib.est_complete())
        self.b_calib.setEnabled(not busy and snap["connecte"])
        self.b_relacher.setEnabled(self.etat != PHOTO and snap["connecte"])

        # bandeau
        if not self.calib.est_complete():
            txt, coul = f"Bras NON CALIBRÉ (servos {self.calib.manquants()}) → Recalibrer ▸ tous", "#ffcc80"
        elif origine is None:
            txt, coul = "Pas d'origine : place le bras dans la pose de départ, puis « Définir l'origine »", "#ffcc80"
        elif self.etat == PHOTO:
            txt, coul = "📷 Photo… le couple se coupe dans 1 s : TIENS LE BRAS", "#ff8a65"
        elif self.etat == POSITIONNEMENT:
            txt, coul = "3. Amène la pince sur le bloc rouge et saisis-le, puis « Enregistrer la pose »", "#90caf9"
        elif raisons:
            txt, coul = "1. " + ("Remettre à l'origine" if any("origine" in x or "tenu" in x for x in raisons)
                                 else "Attente : " + raisons[0]), "#fff59d"
        else:
            txt, coul = "2. Place le bloc rouge, puis 📷 PHOTO", "#a5d6a7"
        self.bandeau.setText(txt)
        self.bandeau.setStyleSheet(f"background: {coul}; color: #111; border-radius: 6px;")

        cal = f"calibration v{self.calib.version}" if self.calib.est_complete() else "NON calibré"
        bus = (f"🟢 servos {snap['freq']:.0f} Hz" if snap["connecte"]
               else f"🔴 servos : {snap['erreur'] or 'connexion…'}")
        cams = " · ".join(f"{'🟢' if c.vivante() else '🔴'} {n} {c.fps:.0f} fps" for n, c in self.cams.items())
        s = f"{bus}   ·   {cams}   ·   {cal}   ·   port {self.cfg['port']}"
        if self.dernier_msg and time.time() - self.dernier_msg[2] < 15:
            s += ("\n<span style='color:#c62828'>" if self.dernier_msg[1] else "\n<span>") \
                 + self.dernier_msg[0] + "</span>"
        self.statut.setText(s.replace("\n", "<br>"))

    def maj_compteurs(self):
        s, t = self.ds.compteurs()
        self.compteur.setText(f"Prises : {s} (session) / {t} (total)")

    # ------------------------------------------------------------ cycle d'une prise
    def aller_origine(self):
        o = self.ds.origine()
        self.apres(self.bus.submit("aller", o), lambda _: self.message("En route vers l'origine (lentement)…"))

    def photo(self):
        snap = self.bus.snapshot()
        raisons = self.conditions_photo(snap)
        if raisons or self.etat != LIBRE:
            self.message("Photo impossible : " + ", ".join(raisons), rouge=True)
            return
        pose_photo, _, _ = self.bus.pose_moyenne(0.2)
        if pose_photo is None:
            self.message("Photo impossible : pas de lecture servos récente", rouge=True)
            return
        self.etat = PHOTO
        origine = self.ds.origine()

        def travail():   # dans un thread : attendre les images + écrire les PNG ne bloque pas la GUI
            try:
                t0, imgs, ts = photo_simultanee(list(self.cams.values()), timeout=2.0)
                alerte = self.ds.commencer(imgs, t0, ts, pose_photo, origine, self.calib.version)
                self.passeur.appel.emit(self.photo_ok, (ts, alerte))
            except Exception as e:
                self.passeur.appel.emit(self.photo_ratee, e)
        threading.Thread(target=travail, daemon=True).start()

    def photo_ok(self, x):
        ts, alerte = x
        ecart = 1000 * (max(ts.values()) - min(ts.values()))
        self.message(f"Photo OK (écart d'arrivée entre caméras {ecart:.0f} ms). Relâchement dans "
                     f"{self.cfg['delai_relachement_s']:.0f} s…")
        QTimer.singleShot(int(1000 * self.cfg["delai_relachement_s"]), self.relacher_apres_photo)
        bougees = {n: v for n, v in alerte.items() if v > self.cfg["seuil_camera_bougee"]}
        if alerte:
            self.message(f"Contrôle caméras vs session précédente : {alerte}", rouge=bool(bougees))
        if bougees:
            QMessageBox.warning(self, "Caméra déplacée ?",
                                f"L'image de référence diffère de la session précédente : {bougees}\n"
                                f"(seuil {self.cfg['seuil_camera_bougee']}). Vérifie que la caméra n'a pas bougé "
                                "(ou que l'éclairage n'a pas changé).")

    def photo_ratee(self, e):
        self.etat = LIBRE
        self.ds.annuler()
        QMessageBox.critical(self, "Photo ratée", f"{e}\nRien n'a été enregistré.")

    def relacher_apres_photo(self):
        if self.etat != PHOTO:      # arrêt d'urgence entre temps, etc.
            return
        self.apres(self.bus.submit("relacher"), lambda _: self._positionnement())

    def _positionnement(self):
        self.etat = POSITIONNEMENT
        self.message("Couple coupé. Amène la pince sur le bloc.")

    def enregistrer_pose(self):
        pose, etendue, n = self.bus.pose_moyenne(0.3)
        if pose is None:
            self.message("Pas de lecture servos récente", rouge=True)
            return
        lim = self.cfg["etendue_max_pose_pas"]
        bouge = {i: e for i, e in etendue.items() if e > lim}
        if bouge and QMessageBox.question(
                self, "Le bras bougeait",
                f"Sur les 0,3 dernières s, ces servos ont bougé de plus de {lim} pas : {bouge}.\n"
                "Enregistrer quand même ?", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        snap = self.bus.snapshot()
        telem = {i: {k: v for k, v in (snap["telem"][i] or {}).items() if k != "t"} for i in self.ids}
        try:
            dossier = self.ds.terminer(pose, etendue, telem, snap["t"])
        except Exception as e:
            QMessageBox.critical(self, "Erreur d'écriture", str(e))
            return
        self.etat = LIBRE
        self.maj_compteurs()
        # le bras se bloque dans la pose finale : tu peux le lâcher sans qu'il tombe
        self.apres(self.bus.submit("tenir"), lambda _: None)
        self.message(f"Pose enregistrée ({n} lectures) → {os.path.relpath(dossier, ICI)}. "
                     "Le bras tient la pose : lâche-le, puis « Remettre à l'origine ».")

    def annuler_prise(self):
        self.ds.annuler()
        self.etat = LIBRE
        self.message("Prise annulée (photos effacées). Le couple reste coupé.")

    def supprimer_derniere(self):
        p = self.ds.prises()
        if not p:
            self.message("Aucune prise à supprimer")
            return
        nom = os.path.relpath(p[-1], self.ds.racine)
        if QMessageBox.question(self, "Supprimer", f"Supprimer {nom} ?\n(déplacée dans dataset/_corbeille)",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.ds.supprimer_derniere()
            self.maj_compteurs()
            self.message(f"{nom} supprimée")

    # ------------------------------------------------------------ maintenance
    def definir_origine(self):
        pose, etendue, _ = self.bus.pose_moyenne(0.3)
        if pose is None:
            return
        old = self.ds.origine()
        txt = "La pose ACTUELLE devient l'origine :\n" + ", ".join(f"{i}: {p}" for i, p in pose.items())
        if old is not None and self.ds.prises():
            txt += ("\n\n⚠ Des prises existent avec l'ancienne origine. En changer crée un biais entre "
                    "anciennes et nouvelles images (chaque prise garde l'origine utilisée).")
        if QMessageBox.question(self, "Définir l'origine", txt,
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.ds.definir_origine(pose)
            self.apres(self.bus.submit("tenir"), lambda _: self.message("Origine enregistrée, bras tenu."))

    def centrer(self):
        self.apres(self.bus.submit("aller", {i: CENTER for i in self.ids}),
                   lambda _: self.message("Centrage lent vers 2048…"))

    def relacher(self):
        if QMessageBox.warning(self, "Relâcher", "TIENS LE BRAS : le couple va être coupé, il va tomber.",
                               QMessageBox.Ok | QMessageBox.Cancel) == QMessageBox.Ok:
            self.apres(self.bus.submit("relacher"), lambda _: self.message("Couple coupé sur les 6 servos."))

    def recalibrer(self):
        d = DialogueCalibration(self, self.choix_calib.currentData()
                                if self.choix_calib.currentData() != "tous" else 5)
        if self.choix_calib.currentData() == "tous":
            d.choix.setCurrentIndex(0)
        d.exec()
        self.message(f"Calibration : {'v' + str(self.calib.version) if self.calib.est_complete() else 'incomplète'}")

    def arret_urgence(self):
        self.bus.arret_urgence()
        if self.etat == PHOTO:
            self.etat = POSITIONNEMENT if self.ds.en_cours else LIBRE
        self.message("ARRÊT D'URGENCE : couple coupé partout.", rouge=True)

    def closeEvent(self, e):
        # on ne touche PAS au couple en quittant (le bras ne tombe pas si il est tenu)
        self.ds.annuler()
        self.bus.arreter()
        for c in self.cams.values():
            c.arreter()
        super().closeEvent(e)


def charger_config(args):
    with open(os.path.join(ICI, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("dataset", "calibration"):
        cfg[k] = os.path.normpath(os.path.join(ICI, cfg[k]))
    if args.sim or args.sim_servos:
        cfg["port"] = "SIM"
        cfg["calibration"] = os.path.join(ICI, "sim_calibration.json")
    if args.sim or args.sim_cameras:
        cfg["camera_dessus"] = cfg["camera_cote"] = "SIM"
    if args.sim or args.sim_servos:
        cfg["dataset"] = os.path.join(ICI, "dataset_sim")   # jamais mélanger simulé et réel
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Collecte de démonstrations SO-101")
    ap.add_argument("--sim", action="store_true", help="servos et caméras simulés")
    ap.add_argument("--sim-servos", action="store_true")
    ap.add_argument("--sim-cameras", action="store_true")
    ap.add_argument("--lister", action="store_true", help="liste les webcams Windows et quitte")
    args = ap.parse_args()
    if args.lister:
        dossier = os.path.join(ICI, "cameras_trouvees")
        for src, w, h in lister_cameras(dossier=dossier):
            print(f'"{src}" : {w}x{h}')
        print(f"Une image de chacune est dans {dossier} : regarde laquelle est le téléphone.")
        return
    cfg = charger_config(args)
    qa = QApplication(sys.argv)
    w = App(cfg)
    w.resize(1280, 950)
    w.show()
    sys.exit(qa.exec())


if __name__ == "__main__":
    sys.path.insert(0, ICI)
    main()
