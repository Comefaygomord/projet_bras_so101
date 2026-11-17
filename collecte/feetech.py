"""
feetech.py : protocole série des servos Feetech STS3215 / Waveshare ST3215 (bus half-duplex, 1 Mbps).

Factorise le code dupliqué dans calibrer_bras.py et apprendre_rejouer.py (même paquets, même checksum).

Paquet envoyé   : FF FF  ID  LEN  INSTR  P1..Pn  CHK      LEN = n + 2
Réponse         : FF FF  ID  LEN  ERR    D1..Dn  CHK      LEN = n + 2
CHK = ~(ID + LEN + INSTR + somme des P) & 0xFF            (octet de poids faible, complément à 1)

Bibliothèque : pyserial (serial.Serial). En mode simulé, simulation.FakeSerial la remplace.
"""
import time

BAUD = 1_000_000
PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
BROADCAST = 0xFE

# ---- table de contrôle (adresses) ----
# Celles marquées (doc) sont dans docs/protocole_sts3215.md et déjà utilisées sur le vrai bras.
# Celles marquées (LeRobot) viennent de la table STS de LeRobot : PAS encore vérifiées sur ton bras.
ADDR_MIN_LIMIT = 9        # 2 o, EEPROM (doc)
ADDR_MAX_LIMIT = 11       # 2 o, EEPROM (doc)
ADDR_OFFSET = 31          # 2 o, EEPROM, signe-magnitude bit 11 (doc)
ADDR_TORQUE = 40          # 1 o (doc)
ADDR_ACC = 41             # 1 o (doc)
ADDR_GOAL = 42            # 2 o position + 2 o temps + 2 o vitesse (doc)
ADDR_LOCK = 55            # 1 o, 0 = EEPROM écrivable (doc)
ADDR_POSITION = 56        # 2 o, signe bit 15 (doc)
ADDR_SPEED = 58           # 2 o, signe bit 15, pas/s (LeRobot)
ADDR_LOAD = 60            # 2 o, signe bit 10, unité 0,1 % (LeRobot)
ADDR_VOLTAGE = 62         # 1 o, unité 0,1 V (LeRobot)
ADDR_TEMP = 63            # 1 o, °C (LeRobot)
ADDR_MOVING = 66          # 1 o, 1 = en mouvement (LeRobot)
ADDR_CURRENT = 69         # 2 o, signe bit 15, ~6,5 mA/unité (LeRobot, unité NON vérifiée)
BLOC_DEBUT, BLOC_TAILLE = 56, 15   # une seule lecture 56..70 donne toute la télémétrie

STEPS = 4096
CENTER = 2048
DEG_PER_STEP = 360 / STEPS
MA_PAR_UNITE = 6.5


def checksum(body):
    """body : octets ID..dernier paramètre. Renvoie ~somme & 0xFF."""
    return (~sum(body)) & 0xFF


def packet(sid, instr, params=b""):
    body = bytes([sid, len(params) + 2, instr]) + bytes(params)
    return b"\xFF\xFF" + body + bytes([checksum(body)])


def decode_sm(v, bit):
    """Signe-magnitude : le bit `bit` porte le signe, les bits en dessous la valeur absolue."""
    mag = v & ((1 << bit) - 1)
    return -mag if v & (1 << bit) else mag


def encode_sm(v, bit):
    return ((1 << bit) | (-v)) if v < 0 else v


def u16(lo, hi):
    return lo | (hi << 8)


def steps_to_deg(pos):
    """Angle articulaire en degrés, zéro au milieu (2048), même convention que l'URDF new_calib."""
    return (pos - CENTER) * DEG_PER_STEP


def steps_to_rad(pos):
    """q = (pos - 2048) * 2*pi / 4096"""
    import math
    return (pos - CENTER) * 2 * math.pi / STEPS


class ServoBus:
    """Accès bas niveau au bus. NE PAS appeler depuis deux threads : seul BusWorker (bus.py) s'en sert.

    port : "COM9" (vrai bras) ou "SIM" (6 servos simulés, voir simulation.py).
    """

    def __init__(self, port="COM9", timeout=0.02):
        self.port = port
        if port.upper() == "SIM":
            from simulation import FakeSerial
            self.ser = FakeSerial()
        else:
            import serial  # pyserial
            self.ser = serial.Serial(port, BAUD, timeout=timeout)

    def close(self):
        self.ser.close()

    # ------------------------------------------------ transaction de base
    def transact(self, sid, instr, params=b"", retries=3):
        """Envoie une instruction à `sid`, renvoie les octets de données de la réponse (b"" si aucune),
        ou None si pas de réponse valide après `retries` essais (latence USB Windows)."""
        pkt = packet(sid, instr, params)
        for _ in range(retries):
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            head = self.ser.read(5)                  # FF FF ID LEN ERR
            if len(head) < 5 or head[:2] != b"\xFF\xFF" or head[2] != sid:
                time.sleep(0.002)
                continue
            rest = self.ser.read(head[3] - 1)        # données + checksum
            if len(rest) != head[3] - 1 or checksum(head[2:] + rest[:-1]) != rest[-1]:
                continue
            return bytes(rest[:-1])
        return None

    def ping(self, sid):
        return self.transact(sid, PING, retries=2) is not None

    def read(self, sid, addr, n):
        d = self.transact(sid, READ, bytes([addr, n]))
        return None if d is None or len(d) < n else d[:n]

    def read_u16(self, sid, addr):
        d = self.read(sid, addr, 2)
        return None if d is None else u16(d[0], d[1])

    def write(self, sid, addr, data):
        """Écrit des octets à partir de `addr`. Pas de réponse en broadcast."""
        params = bytes([addr]) + bytes(data)
        if sid == BROADCAST:
            self.ser.write(packet(BROADCAST, WRITE, params))
            return True
        return self.transact(sid, WRITE, params) is not None

    def write_u8(self, sid, addr, v):
        return self.write(sid, addr, [v & 0xFF])

    def write_u16(self, sid, addr, v):
        return self.write(sid, addr, [v & 0xFF, (v >> 8) & 0xFF])

    # ------------------------------------------------ fonctions de haut niveau
    def read_position(self, sid):
        v = self.read_u16(sid, ADDR_POSITION)
        return None if v is None else decode_sm(v, 15)

    def read_offset(self, sid):
        v = self.read_u16(sid, ADDR_OFFSET)
        return None if v is None else decode_sm(v, 11)

    def read_telemetry(self, sid):
        """Lit les registres 56..70 en un seul paquet READ. Renvoie un dict ou None."""
        b = self.read(sid, BLOC_DEBUT, BLOC_TAILLE)
        if b is None:
            return None
        o = lambda addr: addr - BLOC_DEBUT
        return {
            "pos": decode_sm(u16(b[o(56)], b[o(57)]), 15),
            "vitesse": decode_sm(u16(b[o(58)], b[o(59)]), 15),             # pas/s
            "charge": decode_sm(u16(b[o(60)], b[o(61)]), 10) / 10,         # %
            "tension": b[o(62)] / 10,                                       # V
            "temp": b[o(63)],                                               # °C
            "bouge": b[o(66)],
            "courant": decode_sm(u16(b[o(69)], b[o(70)]), 15) * MA_PAR_UNITE,  # mA (unité à vérifier)
        }

    def torque(self, sid, on):
        return self.write_u8(sid, ADDR_TORQUE, 1 if on else 0)

    def torque_off_broadcast(self):
        """Un seul paquet, aucun servo ne répond : le plus rapide pour l'arrêt d'urgence."""
        self.write(BROADCAST, ADDR_TORQUE, [0])

    def set_goal(self, sid, pos, speed=0, acc=None):
        """Goal_Position (42) + temps (44, laissé à 0) + vitesse (46, pas/s, 0 = max)."""
        if acc is not None:
            self.write_u8(sid, ADDR_ACC, acc)
        pos = max(0, min(STEPS - 1, int(pos)))
        return self.write(sid, ADDR_GOAL, [pos & 0xFF, pos >> 8, 0, 0, speed & 0xFF, speed >> 8])

    def write_calibration(self, sid, offset, lim_min, lim_max):
        """Écriture EEPROM : Lock=0, offset + limites, Lock=1. Renvoie True si tout a répondu."""
        ok = self.write_u8(sid, ADDR_LOCK, 0)
        ok &= self.write_u16(sid, ADDR_OFFSET, encode_sm(offset, 11))
        ok &= self.write_u16(sid, ADDR_MIN_LIMIT, lim_min)
        ok &= self.write_u16(sid, ADDR_MAX_LIMIT, lim_max)
        ok &= self.write_u8(sid, ADDR_LOCK, 1)
        return ok
