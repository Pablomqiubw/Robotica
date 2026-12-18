#!/usr/bin/env python3
"""
robot_vision_abb.py - Sistema Standalone de Vision + Robot ABB IRB 120 (SIN PLC).

Conecta directamente:
  - Camara USB (OpenCV) -> detecta CAJA NEGRA en zona calibrada (ROI)
  - Brazo ABB IRB 120 (ROS_TcpMover en 192.168.125.1:5005 + Pinza DO7 por RWS)

Uso:
  python robot_vision_abb.py                 # Modo REAL: Camara + Brazo ABB
  python robot_vision_abb.py --vel 60        # Modo REAL mas rapido
  python robot_vision_abb.py --sin-abb       # Modo PRUEBA sin brazo fisico (simula retiro)

Controles en la ventana de video:
  ESPACIO : Pausar / Reanudar deteccion automatica
  M       : Disparar 1 ciclo manual del brazo
  + / -   : Subir / bajar umbral de CAJA NEGRA en vivo
  R       : Reconectar al brazo ABB
  Q / ESC : Salir
"""
import argparse
import http.server
import socketserver
import threading
import time

import cv2
import numpy as np

from ciclo_alzar_botar_abb import ABBClient, ejecutar_ciclo

ABB_IP = "192.168.125.1"
ABB_PORT = 5005

# ROI calibrado en zona de lectura
ROI_Y1, ROI_Y2 = 205, 265
ROI_X1, ROI_X2 = 275, 370


class LiveWebViewer:
    """Transmite la vista anotada en http://localhost:<port>/."""

    def __init__(self, port=8080):
        self.port = port
        self.lock = threading.Lock()
        self.latest_jpg = None

    def update(self, frame_bgr):
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            with self.lock:
                self.latest_jpg = buf.tobytes()

    def start(self):
        viewer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/video":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with viewer.lock:
                                jpg = viewer.latest_jpg
                            if jpg:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                                )
                            time.sleep(0.05)
                    except Exception:
                        pass
                else:
                    html = (
                        b"<html><head><title>Vision + Robot ABB IRB 120</title></head>"
                        b'<body style="margin:0;background:#111;display:flex;justify-content:center;'
                        b'align-items:center;height:100vh">'
                        b'<img src="/video" style="max-width:100%;max-height:100%;border:3px solid #38bdf8">'
                        b"</body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(html)

        class _Srv(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        srv = _Srv(("0.0.0.0", self.port), _H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


def abrir_camara(cam_idx):
    """Abre la camara USB indicada o busca automaticamente entre indices 0..3."""
    indices = [cam_idx] if cam_idx >= 0 else [0, 1, 2, 3]
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, idx
            cap.release()
    return None, -1


def clasificar_gris(g, umb_negro, umb_blanco, s_med=0.0, umb_sat=35.0):
    if g <= umb_negro:
        return "NEGRA"
    if s_med >= umb_sat:
        return "INDECISA"
    if g >= umb_blanco:
        return "BLANCA"
    return "INDECISA"


def probar_abb(abb):
    try:
        abb.connect()
        abb.close()
        return True, "CONECTADO"
    except Exception as e:
        abb.close()
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Vision + Robot ABB IRB 120 (Sin PLC)")
    parser.add_argument("--abb-ip", default=ABB_IP, help="IP del controlador ABB IRC5")
    parser.add_argument("--abb-port", type=int, default=ABB_PORT, help="Puerto TCP de ROS_TcpMover")
    parser.add_argument("--do", default="DO7", help="Salida digital de la pinza (default DO7)")
    parser.add_argument("--cam", type=int, default=-1, help="Indice de camara USB (-1 = autodetectar)")
    parser.add_argument("--vel", type=float, default=45.0, help="Velocidad TCP ABB mm/s (5..150)")
    parser.add_argument("--ori", type=float, default=25.0, help="Velocidad orientacion ABB deg/s (5..60)")
    parser.add_argument("--umb-negro", type=float, default=120.0, help="Umbral gris <= CAJA NEGRA")
    parser.add_argument("--umb-blanco", type=float, default=165.0, help="Umbral gris >= CAJA BLANCA")
    parser.add_argument("--frames-confirm", type=int, default=8, help="Frames seguidos para confirmar")
    parser.add_argument("--cooldown", type=float, default=2.0, help="Espera tras cada retiro (s)")
    parser.add_argument("--sin-abb", action="store_true", help="Modo prueba sin brazo fisico")
    parser.add_argument("--sin-ventana", action="store_true", help="Sin ventana OpenCV (solo web/consola)")
    parser.add_argument("--web-port", type=int, default=8080, help="Puerto del visor web")
    args = parser.parse_args()

    # 1. Abrir camara USB
    cap, cam_idx = abrir_camara(args.cam)
    if cap is None:
        raise RuntimeError(
            "No se detecto ninguna camara USB disponible. Conecta la camara y vuelve a intentar."
        )
    print(f"[CAMARA] Abierta OK en indice {cam_idx}", flush=True)

    # 2. Preparar cliente ABB
    abb = ABBClient(ip=args.abb_ip, port=args.abb_port, gripper_do=args.do)
    abb_ok = False
    if args.sin_abb:
        print("[MODO] --sin-abb activo (simulacion de retiro de 2.5 s)", flush=True)
    else:
        print(f"[ABB] Verificando conexion con {args.abb_ip}:{args.abb_port}...", flush=True)
        abb_ok, msg = probar_abb(abb)
        if abb_ok:
            print(f"[ABB] Conectado OK! Vel={args.vel:.0f} mm/s | Pinza={args.do}", flush=True)
        else:
            print(f"[ABB] Aviso: brazo no responde aun ({msg})", flush=True)
            print("[ABB] La camara seguira abierta. Conecta el ABB y presiona 'R' para reconectar.", flush=True)

    # 3. Visor web en vivo
    web = LiveWebViewer(port=args.web_port)
    try:
        web.start()
        print(f"[WEB] Vista en vivo en http://localhost:{args.web_port}/", flush=True)
    except Exception as e:
        print(f"[WEB] Aviso puerto {args.web_port} ocupado ({e})", flush=True)

    print("==================================================================", flush=True)
    print("  VISION + ROBOT ABB IRB 120 (MODO SOLO ROBOTICA - SIN PLC)", flush=True)
    print(f"  Umbrales: NEGRA <= {args.umb_negro:.0f} | BLANCA >= {args.umb_blanco:.0f}", flush=True)
    print("  Teclas: [ESPACIO]=Pausa  [M]=Ciclo manual  [+/-]=Umbral  [R]=Reconectar ABB  [Q]=Salir", flush=True)
    print("==================================================================", flush=True)

    umb_negro = float(args.umb_negro)
    umb_blanco = float(args.umb_blanco)
    pausado = False
    moviendo_abb = False
    ciclos_ok = 0
    consec_negra = 0
    cooldown_hasta = 0.0
    estado_abb_txt = "SIMULACION" if args.sin_abb else ("LISTO" if abb_ok else "DESCONECTADO")

    def lanzar_retiro(origen="AUTO"):
        nonlocal moviendo_abb, ciclos_ok, cooldown_hasta, estado_abb_txt, abb_ok
        if moviendo_abb:
            return
        if not args.sin_abb and not abb_ok:
            print("[ABB] No conectado. Conecta el brazo y presiona 'R' para reconectar.", flush=True)
            return

        moviendo_abb = True
        estado_abb_txt = f"RETIRANDO ({origen})"

        def _worker():
            nonlocal moviendo_abb, ciclos_ok, cooldown_hasta, estado_abb_txt, abb_ok
            try:
                if args.sin_abb:
                    print(f"[ABB-SIM] ({origen}) Simulando ciclo alzar y botar (2.5 s)...", flush=True)
                    time.sleep(2.5)
                    ciclos_ok += 1
                    print(f"[ABB-SIM] Ciclo #{ciclos_ok} completado.", flush=True)
                else:
                    print(f"[ABB] ({origen}) Iniciando ciclo real de retiro...", flush=True)
                    abb.connect()
                    abb.set_speed(args.vel, args.ori)
                    ejecutar_ciclo(abb)
                    abb.close()
                    ciclos_ok += 1
                    print(f"[ABB] Ciclo #{ciclos_ok} completado!", flush=True)
                estado_abb_txt = "SIMULACION" if args.sin_abb else "LISTO"
            except Exception as e:
                print(f"[ABB] ERROR durante el ciclo: {e}", flush=True)
                abb.close()
                abb_ok = False
                estado_abb_txt = "ERROR / DESCONECTADO"
            finally:
                cooldown_hasta = time.time() + args.cooldown
                moviendo_abb = False

        threading.Thread(target=_worker, daemon=True).start()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            y1, y2 = min(ROI_Y1, h - 10), min(ROI_Y2, h)
            x1, x2 = min(ROI_X1, w - 10), min(ROI_X2, w)
            roi = frame[y1:y2, x1:x2]
            g_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
            s_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]))
            color_txt = clasificar_gris(g_med, umb_negro, umb_blanco, s_med)

            ahora = time.time()
            en_cooldown = ahora < cooldown_hasta

            # Logica de disparo automatico al detectar CAJA NEGRA estable
            if (not pausado) and (not moviendo_abb) and (not en_cooldown):
                if color_txt == "NEGRA":
                    consec_negra += 1
                    if consec_negra >= args.frames_confirm:
                        consec_negra = 0
                        print(f"[VISION] CAJA NEGRA confirmada (Gray={g_med:.1f}) -> Retirando!", flush=True)
                        lanzar_retiro("AUTO")
                else:
                    consec_negra = 0
            else:
                consec_negra = 0

            # Dibujar interfaz en vivo
            vis = frame.copy()
            if color_txt == "NEGRA":
                col_box = (0, 0, 255)
            elif color_txt == "BLANCA":
                col_box = (0, 220, 0)
            else:
                col_box = (0, 200, 255)

            cv2.rectangle(vis, (x1, y1), (x2, y2), col_box, 2)

            # Barra de progreso de confirmacion encima del ROI
            if consec_negra > 0:
                prog = min(1.0, consec_negra / float(args.frames_confirm))
                bar_w = int((x2 - x1) * prog)
                cv2.rectangle(vis, (x1, max(0, y1 - 12)), (x1 + bar_w, max(0, y1 - 4)), (0, 0, 255), -1)

            # Encabezado superior
            cv2.rectangle(vis, (0, 0), (w, 78), (15, 23, 42), -1)
            modo_str = "PAUSADO" if pausado else ("COOLDOWN" if en_cooldown else "AUTO")
            cv2.putText(
                vis,
                f"ABB: {estado_abb_txt} | Modo: {modo_str} | Ciclos: {ciclos_ok}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                f"Gray={g_med:.1f} -> {color_txt} (Umb Negro<={umb_negro:.0f})",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                col_box,
                2,
            )
            cv2.putText(
                vis,
                "[ESPACIO] Pausa  [M] Manual  [+/-] Umbral  [R] Reconectar  [Q] Salir",
                (10, 71),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 200, 220),
                1,
            )

            web.update(vis)

            if not args.sin_ventana:
                cv2.imshow("Vision + Robot ABB IRB 120 (Sin PLC)", vis)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == ord(" "):
                    pausado = not pausado
                    print(f"[CONTROL] Deteccion {'PAUSADA' if pausado else 'ACTIVA'}.", flush=True)
                elif key in (ord("m"), ord("M")):
                    lanzar_retiro("MANUAL")
                elif key in (ord("+"), ord("=")):
                    umb_negro = min(240.0, umb_negro + 5.0)
                    print(f"[UMBRAL] NEGRA <= {umb_negro:.0f}", flush=True)
                elif key in (ord("-"), ord("_")):
                    umb_negro = max(10.0, umb_negro - 5.0)
                    print(f"[UMBRAL] NEGRA <= {umb_negro:.0f}", flush=True)
                elif key in (ord("r"), ord("R")) and not args.sin_abb:
                    print("[ABB] Reintentando conexion...", flush=True)
                    abb_ok, msg = probar_abb(abb)
                    estado_abb_txt = "LISTO" if abb_ok else "DESCONECTADO"
                    print(f"[ABB] Resultado: {estado_abb_txt} ({msg})", flush=True)
            else:
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n[SISTEMA] Detenido por usuario.", flush=True)
    finally:
        abb.close()
        cap.release()
        if not args.sin_ventana:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
