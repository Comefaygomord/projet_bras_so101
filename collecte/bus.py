"""
bus.py : le SEUL thread qui parle au port série (COM9).

Les boutons de la GUI n'écrivent jamais sur le bus : ils déposent une commande dans une file
(queue.Queue, stdlib) et reçoivent un Future (concurrent.futures, stdlib) qui contiendra le résultat.
Entre deux commandes, le thread lit la télémétrie des 6 servos et la publie dans un état partagé
protégé par un verrou (threading.Lock).

L'arrêt d'urgence ne passe PAS par la file : il lève un drapeau (threading.Event) vérifié à chaque tour,
et envoie un torque off en broadcast (un seul paquet).
"""
import collections
import queue
import threading
import time
from concurrent.futures import Future

from calibration import Tracker
from feetech import ADDR_MAX_LIMIT, ADDR_MIN_LIMIT, ServoBus


class BusWorker(threading.Thread):
    def __init__(self, port, ids, freq_hz=20, vitesse=400, acc=20):
        super().__init__(daemon=True, name="bus-servos")
        self.port, self.ids, self.periode = port, list(ids), 1 / freq_hz
        self.vitesse, self.acc = vitesse, acc
        self.cmd = queue.Queue()
        self.estop = threading.Event()
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        # ---- état partagé (lu par la GUI via snapshot()) ----
        self.telem = {i: None for i in ids}      # dernier dict de télémétrie par servo
        self.t_telem = 0.0                        # time.perf_counter() de la dernière lecture complète
        self.freq = 0.0                           # fréquence réelle mesurée (Hz)
        self.connecte = False
        self.erreur = ""
        self.couple = {i: False for i in ids}    # torque on/off connu
        self.histo = collections.deque(maxlen=200)   # (t, {id: pos}) pour moyenner une pose
        self.trackers = None                      # calibration en cours : {id: Tracker}
        self.bus = None

    # ================================================= API appelée par la GUI (autre thread)
    def submit(self, nom, *args):
        f = Future()
        self.cmd.put((nom, args, f))
        return f

    def arret_urgence(self):
        self.estop.set()

    def arreter(self):
        self.stop_flag.set()

    def snapshot(self):
        with self.lock:
            return {
                "telem": {i: (dict(t) if t else None) for i, t in self.telem.items()},
                "t": self.t_telem, "freq": self.freq, "connecte": self.connecte, "erreur": self.erreur,
                "couple": dict(self.couple),
                "trackers": None if self.trackers is None else {
                    i: (t.last, t.min, t.max, t.span) for i, t in self.trackers.items()},
            }

    def pose_moyenne(self, duree=0.3):
        """Médiane des positions sur les `duree` dernières secondes + étendue (max - min) en pas.
        Renvoie ({id: pos}, {id: etendue}, nb_lectures)."""
        with self.lock:
            t_fin = self.t_telem
            echant = [p for (t, p) in self.histo if t >= t_fin - duree and len(p) == len(self.ids)]
        if not echant:
            return None, None, 0
        pose, etendue = {}, {}
        for i in self.ids:
            v = sorted(e[i] for e in echant)
            pose[i] = v[len(v) // 2]
            etendue[i] = v[-1] - v[0]
        return pose, etendue, len(echant)

    # ================================================= boucle du thread
    def run(self):
        t_prec = None
        while not self.stop_flag.is_set():
            if self.bus is None and not self._connecter():
                time.sleep(2)
                continue
            t_debut = time.perf_counter()
            try:
                if self.estop.is_set():
                    self._faire_estop()
                self._traiter_commandes()
                self._lire_tout()
            except Exception as e:   # câble débranché, etc. : on se reconnecte
                with self.lock:
                    self.connecte, self.erreur = False, f"{type(e).__name__}: {e}"
                try:
                    self.bus.close()
                except Exception:
                    pass
                self.bus, t_prec = None, None
                continue
            if t_prec is not None:   # fréquence réelle = 1 / (temps entre deux débuts de tour), lissée
                f = 1 / max(t_debut - t_prec, 1e-6)
                with self.lock:
                    self.freq = 0.9 * self.freq + 0.1 * f if self.freq else f
            t_prec = t_debut
            reste = self.periode - (time.perf_counter() - t_debut)
            if reste > 0:
                self.estop.wait(reste)   # se réveille tout de suite en cas d'arrêt d'urgence
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception:
                pass

    def _connecter(self):
        try:
            self.bus = ServoBus(self.port)
            trouves = [i for i in self.ids if self.bus.ping(i)]
            manquants = set(self.ids) - set(trouves)
            with self.lock:
                self.connecte = not manquants
                self.erreur = "" if not manquants else f"servos sans réponse : {sorted(manquants)} (alim 12 V ?)"
            if manquants:
                self.bus.close()
                self.bus = None
                return False
            return True
        except Exception as e:
            with self.lock:
                self.connecte, self.erreur = False, f"{self.port} : {e}"
            self.bus = None
            return False

    def _faire_estop(self):
        self.bus.torque_off_broadcast()
        for i in self.ids:
            self.bus.torque(i, False)
        while True:   # on annule tout ce qui attendait
            try:
                _, _, f = self.cmd.get_nowait()
                f.set_exception(RuntimeError("annulé par l'arrêt d'urgence"))
            except queue.Empty:
                break
        with self.lock:
            self.couple = {i: False for i in self.ids}
        self.estop.clear()

    def _traiter_commandes(self):
        while True:
            try:
                nom, args, f = self.cmd.get_nowait()
            except queue.Empty:
                return
            if self.estop.is_set():
                self._faire_estop()
                f.set_exception(RuntimeError("annulé par l'arrêt d'urgence"))
                continue
            try:
                f.set_result(getattr(self, "_cmd_" + nom)(*args))
            except Exception as e:
                f.set_exception(e)

    def _lire_tout(self):
        lu, poses = {}, {}
        for i in self.ids:
            d = self.bus.read_telemetry(i)
            if d is not None:
                lu[i] = d
                poses[i] = d["pos"]
        if not lu:
            raise IOError("aucun servo ne répond")
        now = time.perf_counter()
        with self.lock:
            for i, d in lu.items():
                d["t"] = now
                self.telem[i] = d
                if self.trackers and i in self.trackers:
                    self.trackers[i].update(d["pos"])
            self.t_telem = now
            self.histo.append((now, poses))
            self.connecte = len(lu) == len(self.ids)
            self.erreur = "" if self.connecte else f"servos sans réponse : {sorted(set(self.ids) - set(lu))}"

    # ================================================= commandes (exécutées dans ce thread)
    def _tenir(self, ids):
        """Torque ON sans à-coup : on écrit d'abord consigne = position actuelle.
        (sinon le servo saute vers l'ancienne consigne restée dans le registre 42)."""
        for i in ids:
            p = self.bus.read_position(i)
            if p is None:
                raise IOError(f"servo {i} : position illisible")
            self.bus.set_goal(i, p, self.vitesse, self.acc)
            self.bus.torque(i, True)
            with self.lock:
                self.couple[i] = True

    def _cmd_tenir(self):
        self._tenir(self.ids)
        return True

    def _cmd_relacher(self, ids=None):
        for i in (ids or self.ids):
            self.bus.torque(i, False)
            with self.lock:
                self.couple[i] = False
        return True

    def _cmd_aller(self, pose, vitesse=None):
        """pose : {id: position}. Torque on puis déplacement lent (vitesse en pas/s)."""
        self._tenir(self.ids)
        v = vitesse or self.vitesse
        for i in self.ids:
            self.bus.set_goal(i, pose[i], v, self.acc)
        return True

    def _cmd_calib_debut(self, ids):
        """Coupe le couple des servos choisis SEULEMENT, lit anciens offsets/limites, lance le suivi min/max."""
        info = {}
        for i in ids:
            self.bus.torque(i, False)
            with self.lock:
                self.couple[i] = False
        for i in ids:
            off = self.bus.read_offset(i)
            p = self.bus.read_position(i)
            if off is None or p is None:
                raise IOError(f"servo {i} : lecture offset/position impossible")
            info[i] = {"ancien_offset": off,
                       "limite_min": self.bus.read_u16(i, ADDR_MIN_LIMIT),
                       "limite_max": self.bus.read_u16(i, ADDR_MAX_LIMIT)}
        with self.lock:
            self.trackers = {i: Tracker(self.bus.read_position(i)) for i in ids}
        return info

    def _cmd_calib_fin(self):
        with self.lock:
            t, self.trackers = self.trackers, None
        return t

    def _cmd_calib_ecrire(self, resultats):
        """resultats : liste de dicts de calibration.calculer(). Écrit l'EEPROM, relit la position."""
        retour = {}
        for r in resultats:
            i = r["servo"]
            self.bus.torque(i, False)
            ok = self.bus.write_calibration(i, r["offset"], r["limite_min"], r["limite_max"])
            time.sleep(0.05)
            off = self.bus.read_offset(i)
            retour[i] = {"ok": bool(ok) and off == r["offset"], "offset_relu": off,
                         "position": self.bus.read_position(i)}
        self.histo.clear()   # les anciennes positions ne veulent plus rien dire
        return retour
