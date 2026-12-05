import os
import time
import cv2
import img2pdf

A4_LAYOUT = img2pdf.get_layout_fun((img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297)))

class ScanSession:
    """Sesiune multi-pagina: fiecare captura e o pagina tinuta in memorie; la final totul devine un singur PDF."""

    def __init__(self, scans_dir):
        self.scans_dir = scans_dir
        now = time.time()
        #milisecundele evita ca o sesiune noua, pornita imediat dupa export, sa scrie peste PDF-ul vechi
        self.name = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now % 1 * 1000):03d}"
        self.pages = []  # PNG-uri codate in memorie (fara pierderi), puse in PDF fara recomprimare

    def __len__(self):
        return len(self.pages)

    def add(self, image):
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise IOError("Nu am putut coda pagina ca PNG")
        self.pages.append(png.tobytes())

    def remove_last(self):
        if not self.pages:
            return False
        self.pages.pop()
        return True

    def export_pdf(self):
        if not self.pages:
            return None
        os.makedirs(self.scans_dir, exist_ok=True)
        pdf_path = os.path.join(self.scans_dir, f"scan_{self.name}.pdf")
        with open(pdf_path, "wb") as f:
            f.write(img2pdf.convert(self.pages, layout_fun=A4_LAYOUT))
        return pdf_path
