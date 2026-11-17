#!/usr/bin/env python3
"""
Met le bras SO-101 dans sa position milieu : tous les servos à 2048
(= milieu entre tes 2 butées, défini par la calibration de la collecte).

    py aller_au_milieu.py          (port COM9 par défaut)
    py aller_au_milieu.py COM5

1. Recopie la position actuelle dans Goal_Position (évite un saut brutal à l'activation du couple).
2. Active le couple, puis envoie 2048 à vitesse lente (VITESSE pas/s).
3. Attend que tous les servos soient arrivés, puis tient la pose.
4. Entrée -> propose de couper le couple (TIENS LE BRAS si tu dis oui, il retombe).

Protocole : collecte/feetech.py (ServoBus : ping, read_position, set_goal, torque).
Dépendance : pip install pyserial
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "collecte"))
from calibration import NOMS                      # noqa: E402  (collecte/)
from feetech import CENTER, ServoBus              # noqa: E402  (collecte/)

VITESSE = 300          # pas/s, soit 300 * 360/4096 ≈ 26 °/s
ACCEL = 20             # 20 * 100 = 2000 pas/s² : démarrage/arrêt en douceur
TOLERANCE = 20         # pas (≈ 1,8°) pour considérer qu'un servo est arrivé
TIMEOUT = 15           # s


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "COM9"
    bus = ServoBus(port)
    try:
        ids = [i for i in range(1, 7) if bus.ping(i)]
        if not ids:
            sys.exit(f"Aucun servo trouvé sur {port} (alim 12 V ? bon port ?).")
        print(f"Servos trouvés : {ids}")

        # 1. consigne = position actuelle, pour que l'activation du couple ne fasse pas bouger le bras
        for i in ids:
            p = bus.read_position(i)
            if p is None:
                sys.exit(f"Lecture impossible sur le servo {i}, j'arrête (couple non activé).")
            bus.set_goal(i, p, VITESSE, ACCEL)

        # 2. couple ON puis consigne 2048
        for i in ids:
            bus.torque(i, True)
        for i in ids:
            bus.set_goal(i, CENTER, VITESSE, ACCEL)
        print(f"En route vers le milieu ({CENTER}) à {VITESSE} pas/s... (Ctrl+C = arrêt + couple coupé)")

        # 3. attente de l'arrivée
        try:
            t0 = time.time()
            while time.time() - t0 < TIMEOUT:
                pos = {i: bus.read_position(i) for i in ids}
                if all(p is not None and abs(p - CENTER) <= TOLERANCE for p in pos.values()):
                    break
                time.sleep(0.1)
            for i in ids:
                p = bus.read_position(i)
                print(f"  ID {i} {NOMS[i]:<20} pos {p}  écart {None if p is None else p - CENTER} pas")
        except KeyboardInterrupt:
            for i in ids:
                bus.torque(i, False)
            sys.exit("\nArrêt : couple coupé, le bras est libre.")

        # 4. tenir la pose
        input("\nBras au milieu, couple actif. Entrée pour continuer...")
        if input("Couper le couple ? Le bras va retomber, tiens-le ! (o/n) ").strip().lower() == "o":
            for i in ids:
                bus.torque(i, False)
            print("Couple coupé, bras libre.")
        else:
            print("Couple laissé actif : le bras tient la pose.")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
