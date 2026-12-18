#!/usr/bin/env python3
"""
solo_color_recoger_ros.py - Solo Deteccion de Color (Negra/Blanca) + Recoger y Botar (ABB IRB 120 + RViz)

Mismas poses reales del proyecto IMT-343, SIN PLC y SIN funciones extra de Hito 1/Hito 2.
Funciona en Ubuntu ROS:
  - Modo simulacion RViz (sin brazo conectado): muestra la camara y mueve el ABB en RViz al ver CAJA NEGRA.
  - Modo real (--real): mueve el brazo fisico ABB IRB 120 (192.168.125.1:5005 + pinza DO7) y RViz a la vez.

Uso en Ubuntu:
  python3 ~/solo_color_recoger_ros.py                  # Camara + RViz (sin brazo conectado)
  python3 ~/solo_color_recoger_ros.py --real --vel 45  # Camara + Brazo fisico ABB + RViz

Teclas en ventana de camara:
  ESPACIO : Pausar / Reanudar deteccion automatica
  M       : Ejecutar 1 ciclo manual de recoger y botar
  + / -   : Subir / bajar umbral de CAJA NEGRA en vivo
  Q / ESC : Salir
"""
import argparse
import http.cookiejar
import math
import socket
import threading
import time
import urllib.request

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import JointState

ROBOT_IP = "192.168.125.1"
TCP_PORT = 5005
MAX_STEP_DEG = 15.0

# Mismas poses reales grabadas del proyecto (grados J1..J6)
POSE_ESPERA = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
POSE_SOBRE_CAJA = [15.0, 10.0, 13.5, 0.0, 0.0, 0.0]
POSE_AGARRE = [15.0, 11.0, 20.0, 0.0, 0.0, 0.0]
POSE_DESCARGA = [-75.0, 8.0, 24.5, 0.0, 0.0, 0.0]

# ROI calibrado en zona de lectura
ROI_Y1, ROI_Y2 = 205, 265
ROI_X1, ROI_X2 = 275, 370

JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]


class ABBRealClient:
    def __init__(self, ip=ROBOT_IP, port=TCP_PORT, gripper_do="DO7"):
        self.ip = ip
        self.port = port
        self.gripper_do = gripper_do
        self.sock = None

        cj = http.cookiejar.CookieJar()
        pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        pm.add_password(None, f"http://{ip}/", "Default User", "robotics")
        self.rws = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(cj),
            urllib.request.HTTPDigestAuthHandler(pm),
        )

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), timeout=10.0)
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

    def set_speed(self, v_tcp=45.0, v_ori=25.0):
        v_tcp = max(5.0, min(150.0, float(v_tcp)))
        v_ori = max(5.0, min(60.0, float(v_ori)))
        resp = self._cmd(f"V:[{v_tcp:.1f},{v_ori:.1f},{v_tcp:.1f},{v_ori:.1f}]")
        if resp != "OK":
            raise RuntimeError(f"Error ajustando velocidad: {resp}")

    def move_joints(self, target, on_step=None):
        cur = self.get_joints()
        max_delta = max(abs(t - c) for t, c in zip(target, cur))
        n_steps = max(1, int(math.ceil(max_delta / MAX_STEP_DEG)))
        for step in range(1, n_steps + 1):
            alpha = step / float(n_steps)
            q = [c + alpha * (t - c) for c, t in zip(cur, target)]
            msg = "[" + ",".join(f"{x:.2f}" for x in q) + "]"
            resp = self._cmd(msg)
            if resp != "OK":
                raise RuntimeError(f"Error moviendo a {msg}: {resp}")
            if on_step:
                on_step(q)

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


def clasificar_gris(g, umb_negro, umb_blanco):
    if g <= umb_negro:
        return "NEGRA"
    if g >= umb_blanco:
        return "BLANCA"
    return "VACIO"


class FastMJPEGReader:
    """Lector MJPEG en hilo dedicado con CERO retraso (sin buffer de FFmpeg)."""

    def __init__(self, url):
        self.url = url
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                stream = urllib.request.urlopen(self.url, timeout=5)
                buf = b""
                while self.running:
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    buf += chunk
                    # Quedarse siempre con el ULTIMO JPEG completo del buffer (cero lag)
                    end = buf.rfind(b"\xff\xd9")
                    if end != -1:
                        start = buf.rfind(b"\xff\xd8", 0, end)
                        if start != -1:
                            jpg = buf[start : end + 2]
                            buf = buf[end + 2 :]
                            arr = np.frombuffer(jpg, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is not None:
                                with self.lock:
                                    self.latest = img
                        elif len(buf) > 200000:
                            buf = b""
                    elif len(buf) > 400000:
                        buf = b""
            except Exception:
                time.sleep(0.3)

    def read(self):
        with self.lock:
            if self.latest is None:
                return False, None
            return True, self.latest.copy()

    def release(self):
        self.running = False


def main():
    parser = argparse.ArgumentParser(description="Solo Color + Recoger y Botar (ABB IRB 120 + RViz)")
    parser.add_argument("--cam-url", default="http://10.0.2.2:8080/video", help="URL de camara Windows")
    parser.add_argument("--real", action="store_true", help="Enviar movimiento al brazo ABB fisico")
    parser.add_argument("--ip", default=ROBOT_IP, help="IP del ABB IRC5")
    parser.add_argument("--port", type=int, default=TCP_PORT, help="Puerto TCP ROS_TcpMover")
    parser.add_argument("--do", default="DO7", help="Salida digital de pinza")
    parser.add_argument("--vel", type=float, default=45.0, help="Velocidad TCP mm/s")
    parser.add_argument("--ori", type=float, default=25.0, help="Velocidad orientacion deg/s")
    parser.add_argument("--umb-negro", type=float, default=120.0, help="Gris <= CAJA NEGRA")
    parser.add_argument("--umb-blanco", type=float, default=165.0, help="Gris >= CAJA BLANCA")
    parser.add_argument("--frames", type=int, default=4, help="Frames seguidos para confirmar (rapido)")
    parser.add_argument("--cooldown", type=float, default=1.5, help="Espera entre ciclos (s)")
    args, _ = parser.parse_known_args()

    rospy.init_node("solo_color_recoger", anonymous=False)
    js_pub = rospy.Publisher("/joint_states", JointState, queue_size=10)

    q_actual = list(POSE_ESPERA)
    q_lock = threading.Lock()
    running = True

    def _pub_loop():
        rate = rospy.Rate(25)
        while running and not rospy.is_shutdown():
            msg = JointState()
            msg.header.stamp = rospy.Time.now()
            msg.name = JOINT_NAMES
            with q_lock:
                msg.position = [math.radians(a) for a in q_actual]
            js_pub.publish(msg)
            rate.sleep()

    threading.Thread(target=_pub_loop, daemon=True).start()

    def set_q(q):
        with q_lock:
            q_actual[:] = list(q)

    def animar_rviz(destino, duracion=1.2):
        with q_lock:
            inicio = list(q_actual)
        pasos = max(10, int(duracion * 30))
        for i in range(1, pasos + 1):
            if not running or rospy.is_shutdown():
                return
            a = i / float(pasos)
            # Suavizado coseno
            s = 0.5 - 0.5 * math.cos(math.pi * a)
            set_q([c + s * (t - c) for c, t in zip(inicio, destino)])
            time.sleep(duracion / float(pasos))

    abb = ABBRealClient(ip=args.ip, port=args.port, gripper_do=args.do) if args.real else None
    if args.real:
        print(f"[ABB] Verificando conexion real {args.ip}:{args.port}...", flush=True)
        abb.connect()
        set_q(abb.get_joints())
        abb.close()
        print("[ABB] Conectado OK!", flush=True)
    else:
        print("[MODO] RViz (simulacion sin brazo fisico). Usa --real cuando conectes el ABB.", flush=True)

    print(f"[CAMARA] Conectando sin lag a {args.cam_url} ...", flush=True)
    cap = FastMJPEGReader(args.cam_url)
    t0 = time.time()
    while time.time() - t0 < 6.0:
        ok, _ = cap.read()
        if ok:
            break
        time.sleep(0.05)
    if not cap.read()[0]:
        raise RuntimeError(f"No se pudo recibir video desde {args.cam_url}")

    umb_negro = float(args.umb_negro)
    umb_blanco = float(args.umb_blanco)
    pausado = False
    moviendo = False
    ciclos = 0
    consec_negra = 0
    cooldown_hasta = 0.0
    paso_txt = "ESPERANDO CAJA NEGRA"

    def ejecutar_recoger(origen="AUTO"):
        nonlocal moviendo, ciclos, cooldown_hasta, paso_txt
        if moviendo:
            return
        moviendo = True

        def _worker():
            nonlocal moviendo, ciclos, cooldown_hasta, paso_txt
            try:
                if args.real:
                    abb.connect()
                    abb.set_speed(args.vel, args.ori)
                    paso_txt = "1. ESPERA (ABRIR PINZA)"
                    abb.set_gripper(False)
                    abb.move_joints(POSE_ESPERA, set_q)
                    paso_txt = "2. SOBRE CAJA"
                    abb.move_joints(POSE_SOBRE_CAJA, set_q)
                    paso_txt = "3. AGARRE (CERRAR PINZA)"
                    abb.move_joints(POSE_AGARRE, set_q)
                    abb.set_gripper(True)
                    time.sleep(0.8)
                    paso_txt = "4. SUBIENDO CAJA"
                    abb.move_joints(POSE_ESPERA, set_q)
                    paso_txt = "5. DESCARGA (SOLTAR)"
                    abb.move_joints(POSE_DESCARGA, set_q)
                    abb.set_gripper(False)
                    time.sleep(0.8)
                    paso_txt = "6. VOLVIENDO A HOME"
                    abb.move_joints(POSE_ESPERA, set_q)
                    abb.close()
                else:
                    paso_txt = "1. SOBRE CAJA (RViz)"
                    animar_rviz(POSE_SOBRE_CAJA, 1.0)
                    paso_txt = "2. AGARRE + PINZA CERRADA"
                    animar_rviz(POSE_AGARRE, 0.7)
                    time.sleep(0.6)
                    paso_txt = "3. SUBIENDO CAJA"
                    animar_rviz(POSE_ESPERA, 0.9)
                    paso_txt = "4. DESCARGA + SOLTAR"
                    animar_rviz(POSE_DESCARGA, 1.4)
                    time.sleep(0.6)
                    paso_txt = "5. VOLVIENDO A HOME"
                    animar_rviz(POSE_ESPERA, 1.2)

                ciclos += 1
                print(f"[CICLO #{ciclos}] ({origen}) Completado!", flush=True)
                paso_txt = "ESPERANDO CAJA NEGRA"
            except Exception as e:
                print(f"[ERROR] {e}", flush=True)
                if abb:
                    abb.close()
                paso_txt = f"ERROR: {e}"
            finally:
                cooldown_hasta = time.time() + args.cooldown
                moviendo = False

        threading.Thread(target=_worker, daemon=True).start()

    print("==============================================================", flush=True)
    print("  SOLO COLOR (NEGRA/BLANCA) + RECOGER CON ABB IRB 120", flush=True)
    print("  Teclas: [ESPACIO]=Pausa  [M]=Manual  [+/-]=Umbral  [Q]=Salir", flush=True)
    print("==============================================================", flush=True)

    try:
        while not rospy.is_shutdown():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            y1, y2 = min(ROI_Y1, h - 10), min(ROI_Y2, h)
            x1, x2 = min(ROI_X1, w - 10), min(ROI_X2, w)
            roi = frame[y1:y2, x1:x2]
            g_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
            color_txt = clasificar_gris(g_med, umb_negro, umb_blanco)

            en_cooldown = time.time() < cooldown_hasta
            if (not pausado) and (not moviendo) and (not en_cooldown):
                if color_txt == "NEGRA":
                    consec_negra += 1
                    if consec_negra >= args.frames:
                        consec_negra = 0
                        print(f"[VISION] CAJA NEGRA (Gray={g_med:.1f}) -> Recogiendo!", flush=True)
                        ejecutar_recoger("AUTO")
                else:
                    consec_negra = 0
            else:
                consec_negra = 0

            vis = frame.copy()
            col_box = (0, 0, 255) if color_txt == "NEGRA" else ((0, 220, 0) if color_txt == "BLANCA" else (0, 200, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col_box, 2)
            if consec_negra > 0:
                prog = min(1.0, consec_negra / float(args.frames))
                cv2.rectangle(vis, (x1, max(0, y1 - 12)), (x1 + int((x2 - x1) * prog), max(0, y1 - 4)), (0, 0, 255), -1)

            cv2.rectangle(vis, (0, 0), (w, 78), (15, 23, 42), -1)
            modo_str = "REAL ABB" if args.real else "SIM RVIZ"
            cv2.putText(vis, f"{modo_str} | {paso_txt} | Ciclos: {ciclos}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)
            cv2.putText(vis, f"Gray={g_med:.1f} -> {color_txt} (Negro<={umb_negro:.0f})", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_box, 2)
            cv2.putText(vis, "[ESPACIO] Pausa  [M] Manual  [+/-] Umbral  [Q] Salir", (10, 71),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 220), 1)

            cv2.imshow("Solo Color + Recoger ABB IRB 120", vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                pausado = not pausado
            elif key in (ord("m"), ord("M")):
                ejecutar_recoger("MANUAL")
            elif key in (ord("+"), ord("=")):
                umb_negro = min(240.0, umb_negro + 5.0)
            elif key in (ord("-"), ord("_")):
                umb_negro = max(10.0, umb_negro - 5.0)
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        if abb:
            abb.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
