"""Loopback service for the standalone live simulation."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Lock, Thread
import traceback
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("demo.html", "text/html"),
    "/demo": ("demo.html", "text/html"),
    "/demo/": ("demo.html", "text/html"),
    "/demo.css": ("demo.css", "text/css"),
    "/demo.js": ("demo.js", "text/javascript"),
    "/demo-motion.js": ("demo-motion.js", "text/javascript"),
}
DATASETS = ("ieee", "paysim")
STATE_LOCK = Lock()
STATE = {"status": "idle"}


def publish(**update):
    with STATE_LOCK:
        STATE.update(update)


def execute(dataset, data_root):
    try:
        from live_experiment import run_demo
        run_demo(dataset, publish, data_root=data_root)
    except FileNotFoundError:
        publish(status="error", message="Faltan CSV. Revisa las rutas de datos indicadas en el README.")
    except ValueError as exc:
        print(f"Demo: {exc}", flush=True)
        publish(status="error", message=str(exc))
    except Exception:
        traceback.print_exc()
        publish(status="error", message="La corrida se interrumpió. Revisa la terminal.")
    else:
        publish(status="complete")


def finite_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port, data_root):
        self.data_root = data_root
        super().__init__(("127.0.0.1", port), DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    @property
    def local_address(self):
        return f"127.0.0.1:{self.server.server_port}"

    def send_content(self, status, payload, mime):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, payload):
        body = json.dumps(finite_json(payload), ensure_ascii=False, allow_nan=False)
        self.send_content(status, body.encode("utf-8"), "application/json")

    def do_GET(self):
        if self.headers.get("Host") != self.local_address:
            return self.send_json(403, {"error": "Abre el URL local que aparece en la terminal."})
        path = urlsplit(self.path).path
        if path == "/api/demo/status":
            with STATE_LOCK:
                state = STATE.copy()
            return self.send_json(200, state)
        if path not in ASSETS:
            return self.send_json(404, {"error": "Recurso no encontrado."})
        filename, mime = ASSETS[path]
        self.send_content(200, (ROOT / "dashboard" / filename).read_bytes(), mime)

    def do_POST(self):
        path = urlsplit(self.path).path
        dataset = path.removeprefix("/api/demo/")
        if path != f"/api/demo/{dataset}" or dataset not in DATASETS:
            return self.send_json(404, {"error": "Dataset desconocido."})
        if (self.headers.get("Host") != self.local_address
                or self.headers.get("Origin") != f"http://{self.local_address}"
                or self.headers.get("X-Requested-With") != "FraudLab"):
            return self.send_json(403, {"error": "Abre la demo desde su dirección local."})
        with STATE_LOCK:
            busy = STATE["status"] == "running"
            if not busy:
                STATE.clear()
                STATE.update(status="running", dataset=dataset, phase=0, message="Iniciando corrida")
        if busy:
            return self.send_json(409, {"error": "Ya hay una corrida en curso."})
        Thread(target=execute, args=(dataset, self.server.data_root), daemon=True).start()
        return self.send_json(202, {"dataset": dataset})

    def log_message(self, format, *args):
        if self.path != "/api/demo/status":
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw",
                        help="Carpeta que contiene ieee_cis/ y paysim/")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("El puerto debe estar entre 1 y 65535.")
    with DemoServer(args.port, args.data_root.resolve()) as server:
        print(f"Simulación lista: http://127.0.0.1:{args.port}/demo", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
