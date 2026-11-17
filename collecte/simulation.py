"""
simulation.py : faux matériel pour tester le logiciel sans le bras ni les caméras.

FakeSerial : imite la carte Bus Servo Adapter avec 6 servos STS3215, au niveau des OCTETS
             (paquets, checksum, table de contrôle). Le vrai code protocole (feetech.py) est donc testé.
FakeCamera : imite cv2.VideoCapture (image synthétique avec un bloc rouge et l'heure).
"""
import math
import random
import time

import numpy as np  # numpy

from feetech import (ADDR_ACC, ADDR_GOAL, ADDR_LOCK, ADDR_MAX_LIMIT, ADDR_MIN_LIMIT, ADDR_OFFSET,
                     ADDR_TORQUE, BROADCAST, PING, READ, STEPS, SYNC_WRITE, WRITE, checksum,
                     decode_sm, encode_sm, u16)

# butées mécaniques simulées, en position BRUTE du capteur (avant offset). hi > 4095 = plage à cheval sur 0.
BUTEES = {1: (700, 3400), 2: (3500, 4800), 3: (300, 1500), 4: (1400, 2700), 5: (0, 4095), 6: (1900, 2700)}


class FakeServo:
    def __init__(self, sid):
        self.sid = sid
        self.mem = bytearray(256)
        lo, hi = BUTEES[sid]
        self.lo, self.hi = lo, hi
        self.raw = (lo + hi) / 2 + random.uniform(-100, 100)  # position brute « déroulée »
        self.phase = random.uniform(0, 6.28)
        self.mem[ADDR_LOCK] = 1
        self._w16(ADDR_OFFSET, encode_sm(random.randint(-300, 300), 11))
        self._w16(ADDR_MAX_LIMIT, 4095)
        self.t = time.perf_counter()
        self.v = 0.0

    def _w16(self, a, v):
        self.mem[a], self.mem[a + 1] = v & 0xFF, (v >> 8) & 0xFF

    def _r16(self, a):
        return u16(self.mem[a], self.mem[a + 1])

    @property
    def offset(self):
        return decode_sm(self._r16(ADDR_OFFSET), 11)

    def step(self):
        """Fait avancer la physique : couple ON -> va vers la consigne ; couple OFF -> « la main » bouge."""
        now = time.perf_counter()
        dt, self.t = now - self.t, now
        old = self.raw
        if self.mem[ADDR_TORQUE]:
            goal_read = self._r16(ADDR_GOAL)
            vmax = self._r16(ADDR_GOAL + 4) or 3000
            # comme le vrai servo : trajet linéaire en position LUE (0..4095), pas de raccourci par 0
            d = goal_read - self.present()
            self.raw += max(-vmax * dt, min(vmax * dt, d))
        elif FakeSerial.main_active:
            a = (math.sin(now * FakeSerial.vitesse_main + self.phase) + 1) / 2   # balaie toute la plage mécanique
            self.raw = self.lo + a * (self.hi - self.lo)
        self.raw = min(max(self.raw, self.lo), self.hi)
        self.v = (self.raw - old) / dt if dt > 0 else 0

    def present(self):
        return int(round(self.raw - self.offset)) % STEPS

    def read(self, a, n):
        self.step()
        p = self.present()
        self._w16(56, p)
        self._w16(58, encode_sm(int(self.v), 15))
        load = int(min(1000, abs(self.v) / 3)) if self.mem[ADDR_TORQUE] else 0
        self._w16(60, load)
        self.mem[62] = 120 + random.randint(-1, 1)
        self.mem[63] = 31 + (self.sid % 3)
        self.mem[66] = 1 if abs(self.v) > 5 else 0
        self._w16(69, 20 + load // 10)
        return bytes(self.mem[a:a + n])

    def write(self, a, data):
        self.step()
        if a < ADDR_TORQUE and self.mem[ADDR_LOCK] == 1:
            return  # EEPROM verrouillée : ignoré
        self.mem[a:a + len(data)] = bytes(data)


class FakeSerial:
    vitesse_main = 0.8   # rad/s du balayage simulé
    main_active = True   # en simulation, quand le couple est coupé, « ta main » balaie les articulations

    def __init__(self, ids=range(1, 7)):
        self.servos = {i: FakeServo(i) for i in ids}
        self.out = b""

    def reset_input_buffer(self):
        self.out = b""

    def close(self):
        pass

    def read(self, n):
        o, self.out = self.out[:n], self.out[n:]
        return o

    def write(self, pkt):
        assert pkt[:2] == b"\xFF\xFF" and checksum(pkt[2:-1]) == pkt[-1], "paquet mal formé"
        sid, ln, ins = pkt[2], pkt[3], pkt[4]
        p = pkt[5:5 + ln - 2]
        time.sleep(0.0004)  # ~ temps de transmission + latence
        if ins == SYNC_WRITE:
            a, L = p[0], p[1]
            for k in range(2, len(p), L + 1):
                if p[k] in self.servos:
                    self.servos[p[k]].write(a, p[k + 1:k + 1 + L])
            return
        targets = list(self.servos.values()) if sid == BROADCAST else (
            [self.servos[sid]] if sid in self.servos else [])
        data = b""
        for s in targets:
            if ins == READ:
                data = s.read(p[0], p[1])
            elif ins == WRITE:
                s.write(p[0], p[1:])
        if sid == BROADCAST or not targets:
            return
        body = bytes([sid, len(data) + 2, 0]) + data
        self.out = b"\xFF\xFF" + body + bytes([checksum(body)])


class FakeCamera:
    """Remplace cv2.VideoCapture : renvoie ~30 images/s synthétiques."""

    def __init__(self, nom, w=640, h=480, fps=30, latence=0.0):
        self.nom, self.w, self.h, self.dt, self.latence = nom, w, h, 1 / fps, latence
        self.t = time.perf_counter()

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def get(self, *a):
        return 0

    def release(self):
        pass

    def read(self):
        attente = self.t + self.dt - time.perf_counter()
        if attente > 0:
            time.sleep(attente)
        self.t = time.perf_counter()
        img = np.full((self.h, self.w, 3), 60, np.uint8)
        img[:, :, 1] = np.linspace(40, 120, self.w, dtype=np.uint8)[None, :]
        x = int(self.w / 2 + 120 * math.sin(self.t * 0.3))
        img[300:340, x - 20:x + 20] = (0, 0, 220)     # bloc rouge (BGR)
        import cv2  # opencv-python
        cv2.putText(img, f"SIM {self.nom} {time.strftime('%H:%M:%S')}.{int(self.t * 1000) % 1000:03d}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return True, img
