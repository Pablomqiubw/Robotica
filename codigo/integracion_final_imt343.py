#!/usr/bin/env python3
"""
integracion_final_imt343.py - Integracion Completa en Vivo:
  Camara USB (OpenCV) + PLC S7-1200 (Modbus TCP 192.168.125.30:502) + Brazo ABB IRB 120 (192.168.125.1:5005)

Protocolo Modbus TCP (proyectoavanse5 - FC_Modbus):
  PC -> PLC (Holding Reg 0..6):
    Reg[0] = RB_Listo
    Reg[1] = RB_FueraDeZona
    Reg[2] = RB_ResNegro
    Reg[3] = RB_ResBlanco
    Reg[4] = RB_ResNoSeguro
    Reg[5] = RB_RetiroCompleto
    Reg[6] = RB_Vida (latido automatico 0 <-> 1 cada 0.45 s en hilo dedicado)

  PLC -> PC (Holding Reg 10..20):
    Reg[10] = PLC_CajaEnLectura (1 = tomar foto en Paso 3)
    Reg[11] = PLC_ModoCiclico
    Reg[12] = PLC_ResultadoRecibido
    Reg[13] = PLC_Emergencia
    Reg[14] = Paso
    Reg[15] = Estado (0=Listo, 1=Marcha, 2=Falla)
    Reg[16] = UltLectura (1=Negra, 2=Blanca, 3=Recirc)
    Reg[17] = Cont_Negras
    Reg[18] = Cont_Blancas
    Reg[19] = Cont_Recirc
    Reg[20] = CodColor

Uso:
  python integracion_final_imt343.py --sin-abb       # Prueba YA MISMO Camara + PLC + Mesa (sin brazo fisico)
  python integracion_final_imt343.py --vel 45        # Prueba FINAL COMPLETA con Camara + PLC + Brazo ABB
"""
import argparse
import http.server
import socket
import socketserver
import struct
import threading
import time

import cv2
import numpy as np

from ciclo_alzar_botar_abb import ABBClient, ejecutar_ciclo

PLC_IP = "192.168.125.30"
PLC_PORT = 502
ABB_IP = "192.168.125.1"
ABB_PORT = 5005

# ROI calibrado en zona de lectura CW (mismo que ciclo_alzar_botar_abb.py)
ROI_Y1, ROI_Y2 = 205, 265
ROI_X1, ROI_X2 = 275, 370


class LiveWebViewer:
    """Transmite la vista anotada en http://localhost:<port>/ para verla en el navegador."""

    def __init__(self, port=8080):
        self.port = port
        self.lock = threading.Lock()
        self.latest_jpg = None

    def update(self, frame_bgr):
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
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
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(0.03)
                    except Exception:
                        pass
                else:
                    html = (
                        b'<html><head><title>IMT-343 | Integracion en Vivo</title></head>'
                        b'<body style="margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh">'
                        b'<img src="/video" style="max-width:100%;max-height:100%;border:3px solid #38bdf8"></body></html>'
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


class ModbusPLC:
    """Cliente Modbus TCP minimalista y thread-safe usando solo socket/struct."""

    def __init__(self, ip=PLC_IP, port=PLC_PORT):
        self.ip = ip
        self.port = port
        self.lock = threading.Lock()
        self.sock = None
        self.tid = 1
        self.regs_out = [1, 1, 0, 0, 0, 0, 0]  # Reg[0..6]: Listo=1, FueraDeZona=1
        self.regs_in = [0] * 11                # Reg[10..20]
        self.connected = False
        self.running = True

    def _connect(self):
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = socket.create_connection((self.ip, self.port), timeout=2.5)
        self.connected = True

    def _transact(self, pdu):
        if not self.sock:
            self._connect()
        self.tid = (self.tid % 65000) + 1
        mbap = struct.pack(">HHHB", self.tid, 0, len(pdu) + 1, 1)
        self.sock.sendall(mbap + pdu)
        hdr = self._recv_exact(7)
        _, _, length, _ = struct.unpack(">HHHB", hdr)
        body = self._recv_exact(length - 1)
        return body

    def _recv_exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Socket Modbus cerrado por PLC")
            buf += chunk
        return buf

    def sync_once(self):
        """Escribe Reg[0..6] (FC 16) y lee Reg[10..20] (FC 03) sin bloquear el hilo de camara."""
        with self.lock:
            vals = list(self.regs_out)
        try:
            # Write multiple registers: start=0, qty=7
            pdu_w = struct.pack(">BHHB", 16, 0, 7, 14) + struct.pack(">7H", *vals)
            resp_w = self._transact(pdu_w)
            if len(resp_w) > 0 and (resp_w[0] & 0x80):
                raise RuntimeError(f"Excepcion Modbus FC16: {resp_w.hex()}")

            # Read holding registers: start=10, qty=11
            pdu_r = struct.pack(">BHH", 3, 10, 11)
            resp = self._transact(pdu_r)
            new_in = None
            if len(resp) >= 2 + 22 and resp[0] == 3:
                new_in = list(struct.unpack(">11H", resp[2:24]))
            elif len(resp) > 0 and (resp[0] & 0x80):
                raise RuntimeError(f"Excepcion Modbus FC03: {resp.hex()}")
            with self.lock:
                if new_in is not None:
                    self.regs_in = new_in
                self.connected = True
        except Exception as e:
            with self.lock:
                self.connected = False
            if self.sock:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
            print(f"[MODBUS] Reconectando con {self.ip}:{self.port}... ({e})", flush=True)

    def set_out(self, idx, val):
        with self.lock:
            self.regs_out[idx] = int(val)

    def get_in(self):
        with self.lock:
            return list(self.regs_in), self.connected

    def start_background_loop(self):
        def _loop():
            last_beat = 0.0
            while self.running:
                now = time.time()
                if now - last_beat >= 0.45:
                    with self.lock:
                        self.regs_out[6] ^= 1  # Latido RB_Vida (0 <-> 1)
                    last_beat = now
                self.sync_once()
                time.sleep(0.10)

        t = threading.Thread(target=_loop, daemon=True)
        t.start()
        return t

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass


def clasificar_gris(g, umb_negro, umb_blanco, s_med=0.0, umb_sat=35.0):
    if g <= umb_negro:
        return "NEGRA", 2
    if s_med >= umb_sat:
        return "INDECISA", 4
    if g >= umb_blanco:
        return "BLANCA", 3
    return "INDECISA", 4


def main():
    parser = argparse.ArgumentParser(description="Integracion Final IMT-343: Camara + PLC + ABB")
    parser.add_argument("--plc-ip", default=PLC_IP)
    parser.add_argument("--abb-ip", default=ABB_IP)
    parser.add_argument("--abb-port", type=int, default=ABB_PORT)
    parser.add_argument("--cam", type=int, default=0, help="Indice de camara USB (default 0)")
    parser.add_argument("--vel", type=float, default=45.0, help="Velocidad ABB TCP mm/s")
    parser.add_argument("--ori", type=float, default=25.0, help="Velocidad orientacion ABB")
    parser.add_argument("--umb-negro", type=float, default=120.0, help="Umbral gris <= NEGRA")
    parser.add_argument("--umb-blanco", type=float, default=165.0, help="Umbral gris >= BLANCA")
    parser.add_argument("--sin-abb", action="store_true", help="Simula retiro ABB (para probar solo Camara+PLC+Mesa)")
    parser.add_argument("--sin-ventana", action="store_true", help="Sin ventana OpenCV (solo consola)")
    args = parser.parse_args()

    # 1. Abrir Camara USB
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara USB indice {args.cam}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"[CAMARA] Abierta OK (idx={args.cam})", flush=True)

    # 2. Verificar ABB si no es --sin-abb
    abb = None
    if not args.sin_abb:
        abb = ABBClient(ip=args.abb_ip, port=args.abb_port, gripper_do="DO7")
        print(f"[ABB] Verificando conexion con {args.abb_ip}:{args.abb_port}...", flush=True)
        abb.connect()
        abb.close()
        print(f"[ABB] Conectado OK! Vel={args.vel} mm/s", flush=True)
    else:
        print("[MODO] --sin-abb activo (Camara + PLC + Mesa en vivo; retiro ABB simulado 2s)", flush=True)

    # 3. Iniciar visor web en vivo http://localhost:8080/
    web = LiveWebViewer(port=8080)
    try:
        web.start()
        print("[WEB] Vista en vivo abierta en http://localhost:8080/", flush=True)
    except Exception as e:
        print(f"[WEB] Aviso puerto 8080 ocupado ({e})", flush=True)

    # 4. Iniciar hilo Modbus TCP (latido RB_Vida constante incluso mientras el ABB se mueve)
    plc = ModbusPLC(ip=args.plc_ip, port=PLC_PORT)
    plc.start_background_loop()
    print(f"[PLC] Conectando Modbus TCP a {args.plc_ip}:{PLC_PORT}...", flush=True)
    print("==================================================================", flush=True)
    print("  SISTEMA INTEGRADO IMT-343 CORRIENDO", flush=True)
    print(f"  Umbrales: NEGRA <= {args.umb_negro:.0f} | INDECISA | BLANCA >= {args.umb_blanco:.0f}", flush=True)
    print("  Presiona 'Q' en la ventana (o Ctrl+C) para salir.", flush=True)
    print("==================================================================", flush=True)

    # Variables de estado del ciclo
    muestras_gris = []
    muestras_sat = []
    resultado_enviado = False
    retirando_abb = False

    def _run_abb_retiro():
        nonlocal retirando_abb
        try:
            plc.set_out(1, 0)  # RB_FueraDeZona = 0 (brazo entra a zona mesa)
            if args.sin_abb:
                print("[ABB-SIM] Retirando CAJA NEGRA (2.0 s)...", flush=True)
                time.sleep(2.0)
            else:
                print("[ABB] Ejecutando ciclo real de retiro de CAJA NEGRA...", flush=True)
                abb.connect()
                abb.set_speed(args.vel, args.ori)
                ejecutar_ciclo(abb)
                abb.close()
                print("[ABB] Retiro de CAJA NEGRA completado!", flush=True)
            plc.set_out(1, 1)  # RB_FueraDeZona = 1 (brazo de vuelta en Home)
            plc.set_out(5, 1)  # RB_RetiroCompleto = 1
            # Esperar a que PLC salga de Paso 4
            t0 = time.time()
            while time.time() - t0 < 5.0:
                rin, _ = plc.get_in()
                if rin[4] != 4:
                    break
                time.sleep(0.1)
            plc.set_out(5, 0)  # Limpiar RB_RetiroCompleto
        except Exception as e:
            print(f"[ABB] ERROR en ciclo de retiro: {e}", flush=True)
            plc.set_out(1, 1)
            plc.set_out(5, 0)
        finally:
            retirando_abb = False

    last_log_paso = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            h, w = frame.shape[:2]
            roi = frame[min(ROI_Y1, h - 10):min(ROI_Y2, h), min(ROI_X1, w - 10):min(ROI_X2, w)]
            g_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
            s_med = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]))
            color_txt, _ = clasificar_gris(g_med, args.umb_negro, args.umb_blanco, s_med)

            rin, mb_ok = plc.get_in()
            caja_en_lectura = rin[0]  # Reg[10]
            res_recibido    = rin[2]  # Reg[12]
            emergencia      = rin[3]  # Reg[13]
            paso            = rin[4]  # Reg[14]
            estado          = rin[5]  # Reg[15]
            c_neg, c_bla, c_rec = rin[7], rin[8], rin[9]  # Reg[17..19]

            if paso != last_log_paso:
                print(f"[PLC] Paso={paso} | Estado={estado} | Emerg={emergencia} | Negras={c_neg} Blancas={c_bla} Recirc={c_rec}", flush=True)
                last_log_paso = paso

            # 1) Handshake de lectura de color cuando PLC activa Reg[10] (PLC_CajaEnLectura = 1)
            if caja_en_lectura == 1 and not emergencia:
                if not resultado_enviado:
                    muestras_gris.append(g_med)
                    muestras_sat.append(s_med)
                    if len(muestras_gris) >= 8:
                        g_final = float(np.median(muestras_gris))
                        s_final = float(np.median(muestras_sat))
                        c_txt, r_idx = clasificar_gris(g_final, args.umb_negro, args.umb_blanco, s_final)
                        print(f"[CAMARA] Foto estable Gray={g_final:.1f} Sat={s_final:.1f} -> {c_txt} (Reg[{r_idx}]=1)", flush=True)
                        plc.set_out(2, 1 if r_idx == 2 else 0)
                        plc.set_out(3, 1 if r_idx == 3 else 0)
                        plc.set_out(4, 1 if r_idx == 4 else 0)
                        resultado_enviado = True
                elif res_recibido == 1:
                    # PLC ya confirmo lectura -> limpiar bits de resultado
                    plc.set_out(2, 0)
                    plc.set_out(3, 0)
                    plc.set_out(4, 0)
            else:
                if resultado_enviado or muestras_gris:
                    plc.set_out(2, 0)
                    plc.set_out(3, 0)
                    plc.set_out(4, 0)
                    muestras_gris.clear()
                    muestras_sat.clear()
                    resultado_enviado = False

            # 2) Handshake de retiro de CAJA NEGRA cuando PLC entra a Paso 4
            if paso == 4 and (not retirando_abb) and (not emergencia):
                retirando_abb = True
                threading.Thread(target=_run_abb_retiro, daemon=True).start()

            # 3) Vista en vivo (siempre en http://localhost:8080/ y opcional ventana OpenCV)
            vis = frame.copy()
            col_box = (0, 0, 255) if color_txt == "NEGRA" else ((0, 220, 0) if color_txt == "BLANCA" else (0, 200, 255))
            cv2.rectangle(vis, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), col_box, 2)
            cv2.rectangle(vis, (0, 0), (w, 68), (15, 23, 42), -1)
            mb_str = "PLC OK" if mb_ok else "PLC DESCONECTADO"
            cv2.putText(vis, f"{mb_str} | Paso:{paso} Est:{estado} | N:{c_neg} B:{c_bla} R:{c_rec}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cv2.putText(vis, f"Gray={g_med:.0f} Sat={s_med:.0f} -> {color_txt} | Lect:{caja_en_lectura} | ABB:{'ACTIVO' if retirando_abb else 'HOME'}",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col_box, 2)
            web.update(vis)
            if not args.sin_ventana:
                cv2.imshow("IMT-343 | Camara + PLC + Robot ABB (Q para salir)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[SISTEMA] Detenido por usuario.", flush=True)
    finally:
        plc.stop()
        cap.release()
        if not args.sin_ventana:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
