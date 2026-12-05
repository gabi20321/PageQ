import os
import time
from collections import deque
import cv2
from document_dec import process_frame, select_best
from session import ScanSession

BURST_WINDOW_S = 1.2  # la captura alegem cel mai bun cadru din ultimele atatea secunde
KEY_ENTER, KEY_SPACE, KEY_BACKSPACE, KEY_ESC = 13, 32, 8, 27

def draw_session_info(frame, session):
    #pagina care urmeaza sa fie capturata si totalul de pagini din sesiune, plus tastele
    h = frame.shape[0]
    cv2.putText(frame, f"Pagina {len(session) + 1} | Total pagini: {len(session)}", (10, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "SPACE/ENTER captura | BACKSPACE sterge | S export PDF | ESC anuleaza | Q iesire", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def main():
    #cream folderul pentru salvari locale daca nu exista
    scans_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scans")
    os.makedirs(scans_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # ignorat de camerele/driverele fara autofocus

    #buffer temporal cu cadrele bune recente: (timp, scanare, claritate, fractie_piele)
    burst = deque(maxlen=60)
    session = ScanSession(scans_dir)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Eroare la citirea camerei!")
                break

            display_frame, status, scanned_doc, sharpness, skin = process_frame(frame)

            if scanned_doc is not None and status in ("G", "Y"):
                burst.append((time.time(), scanned_doc, sharpness, skin))

            draw_session_info(display_frame, session)
            cv2.imshow("PageQ", display_frame)

            preview = scanned_doc if scanned_doc is not None else (burst[-1][1] if burst else None)
            if preview is not None:
                cv2.imshow("Previzualizare Scanare", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (KEY_SPACE, KEY_ENTER):
                #cel mai clar cadru cu cele mai putine degete din ultima fereastra de timp
                now = time.time()
                recent = [(doc, sh, sk) for t, doc, sh, sk in burst if now - t <= BURST_WINDOW_S]
                if recent:
                    try:
                        print(f"Pagina {len(session) + 1} salvata: {session.add(select_best(recent))}")
                    except IOError as e:
                        print(f"Eroare la salvare: {e}")
                else:
                    print("Foaia nu este inca suficient de clara pentru captura.")
            elif key == KEY_BACKSPACE:
                if session.remove_last():
                    print(f"Ultima pagina stearsa. Pagini ramase: {len(session)}")
            elif key in (ord('s'), ord('S')):
                try:
                    pdf_path = session.export_pdf()
                except Exception as e:
                    #sesiunea ramane deschisa si PNG-urile raman pe disc, se poate reincerca
                    print(f"Eroare la exportul PDF: {e}")
                    continue
                if pdf_path:
                    print(f"PDF exportat ({len(session)} pagini): {pdf_path}")
                    session = ScanSession(scans_dir)
                else:
                    print("Sesiunea nu are pagini de exportat.")
            elif key == KEY_ESC:
                session.discard()
                print("Sesiune anulata.")
                session = ScanSession(scans_dir)
            elif key in (ord('q'), ord('Q')):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
