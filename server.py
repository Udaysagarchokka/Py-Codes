# =============================================================
#  server.py  –  Run this on your PC (Python 3)
#
#  Requirements:
#    pip install Pillow
#
#  Usage:
#    1. Edit PHOTO_FOLDER below to point at your JPG folder
#    2. Run:  python server.py
#    3. ESP32 will connect and fetch images automatically
#
#  Just drop new JPGs into the folder – ESP32 picks them up
#  on its next refresh cycle (no restart needed).
# =============================================================

import os
import io
import json
import struct
import socket
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow not installed.  Run:  pip install Pillow")
    raise

# ---------------------------------------------------------------
#  CONFIG  –  edit these two lines
# ---------------------------------------------------------------
PHOTO_FOLDER = r"C:\Users\udays\OneDrive\Pictures\Camera Roll"  # folder containing your JPG images
PORT         = 8765           # must match SERVER_PORT in main.py
# ---------------------------------------------------------------

TARGET_W = 160
TARGET_H = 120
TARGET_RATIO = TARGET_W / TARGET_H
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

photo_dir = Path(PHOTO_FOLDER)
photo_dir.mkdir(exist_ok=True)


def get_image_list():
    files = sorted([
        f.name for f in photo_dir.iterdir()
        if f.suffix.lower() in EXTENSIONS
    ])
    return files


def image_to_rgb565(path):
    """Open any image, centre-crop, resize to 160x120, return raw RGB565 bytes."""
    img = Image.open(path).convert('RGB')
    w, h = img.size
    ratio = w / h

    if ratio > TARGET_RATIO:
        new_w = int(h * TARGET_RATIO)
        left  = (w - new_w) // 2
        img   = img.crop((left, 0, left + new_w, h))
    elif ratio < TARGET_RATIO:
        new_h = int(w / TARGET_RATIO)
        top   = (h - new_h) // 2
        img   = img.crop((0, top, w, top + new_h))

    img = img.resize((TARGET_W, TARGET_H), Image.LANCZOS)

    # Pack as RGB565 big-endian (matches ILI9341 blit_buffer expectation)
    buf = bytearray(TARGET_W * TARGET_H * 2)
    pos = 0
    pixels = img.load()
    for row in range(TARGET_H):
        for col in range(TARGET_W):
            r, g, b = pixels[col, row]
            rgb565 = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
            buf[pos]     = rgb565 >> 8
            buf[pos + 1] = rgb565 & 0xFF
            pos += 2
    return bytes(buf)


class PhotoHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        print(f"  [{self.address_string()}] {fmt % args}")

    def do_GET(self):
        path = self.path.split('?')[0]

        # GET /list  ->  JSON array of filenames
        if path == '/list':
            files = get_image_list()
            body  = json.dumps(files).encode()
            self.send_response(200)
            self.send_header('Content-Type',   'application/json')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        # GET /image/<filename>  ->  raw RGB565 bytes (160*120*2 = 38400 bytes)
        elif path.startswith('/image/'):
            filename = path[len('/image/'):]
            filepath = photo_dir / filename
            if not filepath.exists() or filepath.suffix.lower() not in EXTENSIONS:
                self.send_response(404); self.end_headers()
                return
            try:
                data = image_to_rgb565(filepath)
                self.send_response(200)
                self.send_header('Content-Type',   'application/octet-stream')
                self.send_header('Content-Length', len(data))
                self.end_headers()
                self.wfile.write(data)
                print(f"  Served {filename} ({len(data)} bytes)")
            except Exception as e:
                print(f"  ERROR serving {filename}: {e}")
                self.send_response(500); self.end_headers()

        else:
            self.send_response(404); self.end_headers()


if __name__ == '__main__':
    print("=" * 50)
    print("  Smart Photo Frame  –  PC Image Server")
    print("=" * 50)
    print(f"  Photo folder : {photo_dir.resolve()}")
    print(f"  Listening on : 0.0.0.0:{PORT}")
    print(f"  Images found : {len(get_image_list())}")
    print()
    print("  Drop JPGs into the photo folder – ESP32 will")
    print("  pick them up automatically on next refresh.")
    print()
    print("  Press Ctrl+C to stop.")
    print("=" * 50)
    server = HTTPServer(('0.0.0.0', PORT), PhotoHandler)
    server.serve_forever()