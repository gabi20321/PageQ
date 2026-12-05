"""PageQ: scaner de documente cu webcam-ul. Porneste camera, arata starea R/Y/G si exporta paginile in PDF."""
import os
import time
from collections import deque

import cv2

from document_dec import DocumentScanner, enhance_scan, select_best
from session import ScanSession

CAMERA_INDEX = 0
CAMERA_RESOLUTIONS = ((1920, 1080), (1280, 720))  # incercate in ordine; prima acceptata de camera ramane
BURST_WINDOW_S = 1.2  # la captura alegem cel mai bun cadru din ultimele atatea secunde
SCANS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scans")
KEY_ENTER, KEY_SPACE, KEY_BACKSPACE, KEY_ESC = 13, 32, 8, 27
HELP_TEXT = "SPACE/ENTER captura | BACKSPACE sterge | S export PDF | ESC anuleaza | Q iesire"


class ScannerApp:
    def __init__(self):
        self.scanner = DocumentScanner()
        self.session = ScanSession(SCANS_DIR)
        self.burst = deque(maxlen=60)  # cadrele bune recente: (timp, scanare, claritate, fractie_piele)
        self.running = True
        self.actions = {
            KEY_SPACE: self.capture_page,
            KEY_ENTER: self.capture_page,
            KEY_BACKSPACE: self.remove_last_page,
            ord("s"): self.export_session,
            ord("S"): self.export_session,
            KEY_ESC: self.cancel_session,
            ord("q"): self.quit,
            ord("Q"): self.quit,
        }

    def on_frame(self, frame):
        result = self.scanner.process(frame)
        if result.scan is not None:
            self.burst.append((time.time(), result.scan, result.sharpness, result.skin))

        draw_session_info(result.display, len(self.session))
        cv2.imshow("PageQ", result.display)
        preview = result.scan if result.scan is not None else (self.burst[-1][1] if self.burst else None)
        if preview is not None:
            cv2.imshow("Previzualizare Scanare", preview)

    def on_key(self, key):
        action = self.actions.get(key)
        if action:
            action()

    def capture_page(self):
        #cel mai clar cadru cu cele mai putine degete din ultima fereastra de timp
        now = time.time()
        recent = [(scan, sharp, skin) for t, scan, sharp, skin in self.burst if now - t <= BURST_WINDOW_S]
        if not recent:
            print("Foaia nu este inca suficient de clara pentru captura.")
            return
        try:
            self.session.add(enhance_scan(select_best(recent)))
            print(f"Pagina {len(self.session)} adaugata in sesiune.")
        except IOError as e:
            print(f"Eroare la salvare: {e}")

    def remove_last_page(self):
        if self.session.remove_last():
            print(f"Ultima pagina stearsa. Pagini ramase: {len(self.session)}")

    def export_session(self):
        try:
            pdf_path = self.session.export_pdf()
        except Exception as e:
            #sesiunea ramane deschisa cu paginile in memorie, se poate reincerca
            print(f"Eroare la exportul PDF: {e}")
            return
        if pdf_path is None:
            print("Sesiunea nu are pagini de exportat.")
            return
        print(f"PDF exportat ({len(self.session)} pagini): {pdf_path}")
        self.session = ScanSession(SCANS_DIR)

    def cancel_session(self):
        self.session = ScanSession(SCANS_DIR)
        print("Sesiune anulata.")

    def quit(self):
        self.running = False


def draw_session_info(frame, page_count):
    #pagina care urmeaza sa fie capturata, totalul de pagini din sesiune si tastele
    h = frame.shape[0]
    cv2.putText(frame, f"Pagina {page_count + 1} | Total pagini: {page_count}", (10, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, HELP_TEXT, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    #MJPG inainte de rezolutie: necomprimat (YUY2), 1080p cade sub 10 FPS pe majoritatea webcam-urilor USB
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    for width, height in CAMERA_RESOLUTIONS:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width:
            break
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # ignorat de camerele/driverele fara autofocus
    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    return cap


def main():
    app = ScannerApp()
    cap = open_camera()
    try:
        while app.running:
            ok, frame = cap.read()
            if not ok:
                print("Eroare la citirea camerei!")
                break
            app.on_frame(frame)
            app.on_key(cv2.waitKey(1) & 0xFF)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
