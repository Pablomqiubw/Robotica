#!/usr/bin/env python3
"""
camara_windows_bridge.py - Puente de camara Windows -> Ubuntu ROS (VirtualBox NAT).

Captura la camara conectada en Windows (ej. REDRAGON Live Camera o webcam integrada)
y transmite el video en vivo por HTTP MJPEG en el puerto 8080 para que Ubuntu ROS
lo consuma directamente en:
    http://10.0.2.2:8080/video

Si no hay camara fisica enchufada (o si se pasa --demo), genera una escena de mesa
simulada con objetos de colores y un objeto en movimiento para probar RViz sin camara.

Uso:
  python camara_windows_bridge.py
  python camara_windows_bridge.py --index 0 --port 8080
  python camara_windows_bridge.py --demo
"""
import argparse
import http.server
import math
import socketserver
import threading
import time

import cv2
import numpy as np


class CameraGrabber:
    def __init__(self, cam_index=-1, width=640, height=480, fps=20, force_demo=False):
        self.cam_index = cam_index
        self.width = int(width)
        self.height = int(height)
        self.fps = max(5, int(fps))
        self.force_demo = bool(force_demo)

        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.mode_text = 'Iniciando...'
        self.running = True
        self.cap = None
        self._last_probe = 0.0
        self._t0 = time.time()

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _try_open_camera(self):
        if self.force_demo:
            return None, 'DEMO (forzado)'
        indices = [self.cam_index] if self.cam_index >= 0 else [0, 1, 2, 3]
        for idx in indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, f'Camara fisica Windows (indice {idx})'
            cap.release()
        return None, 'DEMO (sin camara USB detectada; enchufa REDRAGON para cambiar automatico)'

    def _render_demo_frame(self):
        t = time.time() - self._t0
        img = np.full((self.height, self.width, 3), (228, 224, 218), dtype=np.uint8)
        # Borde de mesa simulada
        cv2.rectangle(img, (40, 40), (self.width - 40, self.height - 40), (160, 160, 160), 2)
        for gx in range(100, self.width - 40, 80):
            cv2.line(img, (gx, 40), (gx, self.height - 40), (210, 206, 200), 1)
        for gy in range(100, self.height - 40, 80):
            cv2.line(img, (40, gy), (self.width - 40, gy), (210, 206, 200), 1)

        # Objeto 1: Cubo ROJO fijo
        cv2.rectangle(img, (155, 165), (225, 235), (30, 30, 225), -1)
        cv2.rectangle(img, (155, 165), (225, 235), (15, 15, 150), 2)

        # Objeto 2: Cubo AZUL fijo
        cv2.rectangle(img, (425, 285), (495, 355), (220, 90, 20), -1)
        cv2.rectangle(img, (425, 285), (495, 355), (140, 50, 10), 2)

        # Objeto 3: Disco VERDE en movimiento suave
        cx = int(320 + 135 * math.cos(t * 0.7))
        cy = int(235 + 85 * math.sin(t * 1.1))
        cv2.circle(img, (cx, cy), 30, (40, 200, 40), -1)
        cv2.circle(img, (cx, cy), 30, (20, 120, 20), 2)

        # Objeto 4: Bloque AMARILLO fijo
        cv2.rectangle(img, (165, 325), (225, 385), (20, 215, 235), -1)

        cv2.putText(
            img,
            'MODO DEMO (sin camara USB) - Objetos color + verde movil',
            (18, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 40, 40),
            2,
        )
        return img

    def _loop(self):
        period = 1.0 / float(self.fps)
        while self.running:
            t_start = time.time()
            frame = None

            if self.cap is None and (not self.force_demo) and (t_start - self._last_probe > 3.0):
                self._last_probe = t_start
                cap, mode = self._try_open_camera()
                self.cap = cap
                if mode != self.mode_text:
                    self.mode_text = mode
                    print(f'[CamaraBridge] {mode}', flush=True)

            if self.cap is not None:
                ok, frm = self.cap.read()
                if ok and frm is not None and frm.size > 0:
                    if frm.shape[1] != self.width or frm.shape[0] != self.height:
                        frm = cv2.resize(frm, (self.width, self.height))
                    frame = frm
                else:
                    self.cap.release()
                    self.cap = None
                    self.mode_text = 'Camara desconectada -> pasando a DEMO'
                    print(f'[CamaraBridge] {self.mode_text}', flush=True)

            if frame is None:
                if self.force_demo and self.mode_text == 'Iniciando...':
                    self.mode_text = 'DEMO (forzado)'
                    print(f'[CamaraBridge] {self.mode_text}', flush=True)
                frame = self._render_demo_frame()

            ok, jpg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self.lock:
                    self.latest_jpeg = jpg.tobytes()

            dt = time.time() - t_start
            if dt < period:
                time.sleep(period - dt)

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(grabber):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                html = (
                    '<html><head><title>ABB IRB 120 - Puente Camara Windows</title></head>'
                    '<body style="background:#181818;color:#eee;font-family:sans-serif;text-align:center">'
                    f'<h2>Puente Camara Windows -> Ubuntu ROS</h2><p>{grabber.mode_text}</p>'
                    '<img src="/video" style="max-width:90%;border:2px solid #4caf50"/>'
                    '<p>URL dentro de Ubuntu ROS (VirtualBox NAT): <code>http://10.0.2.2:8080/video</code></p>'
                    '</body></html>'
                ).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path.startswith('/snapshot'):
                jpg = grabber.get_jpeg()
                if jpg is None:
                    self.send_error(503, 'Sin frame aun')
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path.startswith('/video'):
                self.send_response(200)
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while True:
                        jpg = grabber.get_jpeg()
                        if jpg is not None:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n')
                            self.wfile.write(f'Content-Length: {len(jpg)}\r\n\r\n'.encode('ascii'))
                            self.wfile.write(jpg)
                            self.wfile.write(b'\r\n')
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description='Puente MJPEG de camara Windows hacia Ubuntu ROS')
    parser.add_argument('--index', type=int, default=-1, help='Indice de camara (-1 = autodetectar)')
    parser.add_argument('--port', type=int, default=8080, help='Puerto HTTP (default 8080)')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--demo', action='store_true', help='Forzar mesa simulada con objetos')
    args = parser.parse_args()

    grabber = CameraGrabber(
        cam_index=args.index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        force_demo=args.demo,
    )
    server = ThreadingHTTPServer(('0.0.0.0', args.port), make_handler(grabber))
    print('==============================================================', flush=True)
    print('  PUENTE CAMARA WINDOWS -> UBUNTU ROS (ABB IRB 120)', flush=True)
    print(f'  Vista previa en Windows : http://localhost:{args.port}/', flush=True)
    print(f'  Stream para Ubuntu ROS  : http://10.0.2.2:{args.port}/video', flush=True)
    print('  Presiona Ctrl+C para cerrar.', flush=True)
    print('==============================================================', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        grabber.stop()
        server.server_close()


if __name__ == '__main__':
    main()
