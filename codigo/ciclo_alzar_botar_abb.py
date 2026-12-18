#!/usr/bin/env python3
"""
ciclo_alzar_botar_abb.py - Ciclo repetitivo seguro de Alzar y Botar Caja (ABB IRB 120).

Funciona directo contra ROS_TcpMover (192.168.125.1:5005) en modo AUTO sin gatillo.
Subdivide automaticamente cualquier movimiento en pasos seguros <= 15 deg.

Poses reales grabadas del ABB IRB 120:
  POSE_ESPERA            = [  0.0,  0.0,   0.0, 0.0, 0.0, 0.0]
  POSE_SOBRE_CAJA        = [ 15.0, 10.0,  13.5, 0.0, 0.0, 0.0]
  POSE_AGARRE            = [ 15.0, 11.0,  20.0, 0.0, 0.0, 0.0]
  POSE_TRANSITO_DESCARGA = [-86.5,  0.0,   0.0, 0.0, 0.0, 0.0]
  POSE_DESCARGA          = [-75.0,  8.0,  24.5, 0.0, 0.0, 0.0]

Uso:
  python ciclo_alzar_botar_abb.py --ciclos 1 --vel 40     # 1 ciclo de prueba suave
  python ciclo_alzar_botar_abb.py --ciclos 0 --vel 60     # Bucle infinito (Ctrl+C para parar)
  python ciclo_alzar_botar_abb.py --camara --vel 60       # Solo alza cuando la camara ve CAJA NEGRA
"""
import argparse
import http.cookiejar
import math
import socket
import sys
import time
import urllib.request

ROBOT_IP = "192.168.125.1"
TCP_PORT = 5005
MAX_STEP_DEG = 15.0

# Poses grabadas en campo (grados J1..J6)
POSE_ESPERA = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
POSE_SOBRE_CAJA = [15.0, 10.0, 13.5, 0.0, 0.0, 0.0]
POSE_AGARRE = [15.0, 11.0, 20.0, 0.0, 0.0, 0.0]
POSE_TRANSITO_DESCARGA = [-86.5, 0.0, 0.0, 0.0, 0.0, 0.0]
POSE_DESCARGA = [-75.0, 8.0, 24.5, 0.0, 0.0, 0.0]


class ABBClient:
    def __init__(self, ip=ROBOT_IP, port=TCP_PORT, gripper_do="DO7"):
        self.ip = ip
        self.port = port
        self.gripper_do = gripper_do
        self.sock = None

        # Sesion RWS para pinza (DO)
        cj = http.cookiejar.CookieJar()
        pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        pm.add_password(None, f"http://{ip}/", "Default User", "robotics")
        self.rws = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(cj),
            urllib.request.HTTPDigestAuthHandler(pm),
        )

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), timeout=15.0)
        resp = self._cmd("PING")
        if resp != "PONG":
            raise RuntimeError(f"ServidorTCP no respondio PONG: {resp!r}")

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _cmd(self, text):
        self.sock.sendall(text.encode("ascii"))
        return self.sock.recv(256).decode("ascii", errors="ignore").strip()

    def get_joints(self):
        raw = self._cmd("GET")
        vals = raw.strip("[] ").split(",")
        if len(vals) != 6:
            raise RuntimeError(f"Respuesta GET invalida: {raw!r}")
        return [float(v) for v in vals]

    def set_speed(self, v_tcp=40.0, v_ori=20.0):
        v_tcp = max(5.0, min(150.0, float(v_tcp)))
        v_ori = max(5.0, min(60.0, float(v_ori)))
        resp = self._cmd(f"V:[{v_tcp:.1f},{v_ori:.1f},{v_tcp:.1f},{v_ori:.1f}]")
        if resp != "OK":
            raise RuntimeError(f"Error ajustando velocidad: {resp}")

    def move_joints(self, target, label=""):
        cur = self.get_joints()
        max_delta = max(abs(t - c) for t, c in zip(target, cur))
        n_steps = max(1, int(math.ceil(max_delta / MAX_STEP_DEG)))
        if label:
            print(f"  -> {label}: {[round(x, 1) for x in target]} ({n_steps} pasos)", flush=True)
        for step in range(1, n_steps + 1):
            alpha = step / float(n_steps)
            q = [c + alpha * (t - c) for c, t in zip(cur, target)]
            msg = "[" + ",".join(f"{x:.2f}" for x in q) + "]"
            resp = self._cmd(msg)
            if resp != "OK":
                raise RuntimeError(f"Error moviendo a {msg}: {resp}")

    def set_gripper(self, closed):
        if not self.gripper_do:
            return
        val = 1 if closed else 0
        url = f"http://{self.ip}/rw/iosystem/signals/DeviceNet/d652/{self.gripper_do}?action=set"
        req = urllib.request.Request(
            url,
            data=f"lvalue={val}".encode("ascii"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with self.rws.open(req, timeout=3):
                pass
        except Exception:
            pass
        print(f"  [PINZA] {'CERRAR' if closed else 'ABRIR'} ({self.gripper_do}={val})", flush=True)


def ejecutar_ciclo(abb, pausa_pinza=0.8):
    # 1. Ir a posicion inicial (todo 0) con pinza abierta
    abb.set_gripper(False)
    abb.move_joints(POSE_ESPERA, "1. ESPERA (0)")

    # 2. Acercarse encima de la caja
    abb.move_joints(POSE_SOBRE_CAJA, "2. SOBRE CAJA")

    # 3. Bajar a agarrar y cerrar pinza
    abb.move_joints(POSE_AGARRE, "3. AGARRE")
    abb.set_gripper(True)
    time.sleep(pausa_pinza)

    # 4. Volver a posicion inicial (todo 0)
    abb.move_joints(POSE_ESPERA, "4. VOLVER A 0")

    # 5. Ir directo a descarga y soltar/botar la caja
    abb.move_joints(POSE_DESCARGA, "5. DESCARGA (BOTAR)")
    abb.set_gripper(False)
    time.sleep(pausa_pinza)

    # 6. Volver directo a posicion inicial (todo 0)
    abb.move_joints(POSE_ESPERA, "6. RETORNO A 0")


def esperar_caja_negra(cam_url):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(cam_url)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara en {cam_url}")
    print("[CAMARA] Esperando CAJA NEGRA (Gray <= 72) en zona CW...", flush=True)
    consecutivos = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            roi = frame[205:265, 275:370]
            g_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
            if g_med <= 72.0:
                consecutivos += 1
                if consecutivos >= 5:
                    print(f"[CAMARA] CAJA NEGRA CONFIRMADA (Gray={g_med:.1f}) -> INICIANDO RETIRO!", flush=True)
                    return True
            else:
                consecutivos = 0
            time.sleep(0.05)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description="Ciclo repetitivo Alzar y Botar Caja - ABB IRB 120")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--port", type=int, default=TCP_PORT)
    parser.add_argument("--vel", type=float, default=45.0, help="Velocidad TCP mm/s (5..150)")
    parser.add_argument("--ori", type=float, default=25.0, help="Velocidad orientacion deg/s (5..60)")
    parser.add_argument("--ciclos", type=int, default=1, help="Numero de ciclos (0 = infinito)")
    parser.add_argument("--pausa", type=float, default=1.0, help="Pausa entre ciclos (segundos)")
    parser.add_argument("--do", default="DO7", help="Salida digital pinza (DO7, DO0, etc.)")
    parser.add_argument("--camara", action="store_true", help="Esperar CAJA NEGRA en camara antes de cada ciclo")
    parser.add_argument("--cam-url", default="http://localhost:8080/video", help="URL MJPEG de camara")
    args = parser.parse_args()

    abb = ABBClient(ip=args.ip, port=args.port, gripper_do=args.do)
    # Verificar conexion inicial al ABB
    print(f"[ABB] Verificando conexion con {args.ip}:{args.port}...", flush=True)
    abb.connect()
    abb.close()
    print(f"[ABB] Listo! Vel={args.vel:.0f} mm/s | Ciclos={'INFINITO' if args.ciclos == 0 else args.ciclos}", flush=True)

    n = 0
    try:
        while args.ciclos == 0 or n < args.ciclos:
            if args.camara:
                esperar_caja_negra(args.cam_url)
            n += 1
            print(f"\n=== CICLO {n} ===", flush=True)
            abb.connect()
            abb.set_speed(args.vel, args.ori)
            ejecutar_ciclo(abb)
            abb.close()
            print(f"=== CICLO {n} COMPLETADO ===", flush=True)
            if args.ciclos == 0 or n < args.ciclos:
                time.sleep(args.pausa)
    except KeyboardInterrupt:
        print("\n[ABB] Detenido por usuario (Ctrl+C).", flush=True)
    finally:
        abb.close()


if __name__ == "__main__":
    main()
