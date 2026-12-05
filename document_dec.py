"""Detectia foii in cadrul de la webcam, scorul de claritate si starea R/Y/G.

Fluxul pentru un cadru (DocumentScanner.process):
    1. gasim foaia: masca de hartie + muchii Canny -> candidati -> filtre -> cel mai bun -> 4 colturi
    2. stabilizam colturile intre cadre (netezire, tolerare a pierderilor scurte)
    3. indreptam foaia in A4 si calculam claritatea
    4. stabilim starea R/Y/G si desenam overlay-ul cu mesajele pentru utilizator
"""
from collections import deque
from typing import NamedTuple, Optional

import cv2
import numpy as np

# --- Configurare ---
# Scanarea
BORDER_CROP = 0.015         # fractia taiata din fiecare latura dupa warp: ascunde marginea neregulata a foii, nu si degetele
SCAN_SIZE = (700, 990)      # dimensiunea minima a paginii scanate (latime, inaltime); foile mai mari raman la rezolutia nativa
A4_RATIO = 2 ** 0.5         # inaltime / latime pentru A4
DETECT_WIDTH = 1280         # cadrele mai late sunt micsorate pentru detectie (pragurile sunt calibrate pe 720p si FPS ramane fluid)
CORNER_WINDOW = 5           # jumatatea ferestrei cornerSubPix, in pixeli ai cadrului de detectie
# Imbunatatirea paginii capturate (enhance_scan), doar la captura
PAPER_WHITE = 245           # luminanta L (0-255) spre care e adusa hartia; 255 = alb pur, mai mic = mai natural
MAX_LIGHT_GAIN = 2.0        # cat de mult poate fi luminata o zona umbrita; mai mic = pozele intunecate de pe foaie nu se spala
DENOISE_STRENGTH = 3        # h pentru fastNlMeansDenoisingColored; mai mare = mai neted, dar literele fine se inmoaie
SHARPEN_AMOUNT = 0.6        # intensitatea unsharp mask pe luminanta; 0 = dezactivat, >1 = halouri
SHARPEN_SIGMA = 1.0         # raza unsharp mask; mai mare accentueaza contururi groase, mai mica doar detaliile fine
# Selectia foii
MIN_SHEET_AREA = 0.15       # fractia minima din cadru ocupata de foaie; sub ea e obiect din fundal sau prea mica
MAX_SHEET_AREA = 0.85       # peste ea candidatul e tot cadrul, nu o foaie
MIN_EDGE_DENSITY = 0.01     # fractia minima de muchii in interiorul unui candidat; sub ea e perete gol, nu foaie cu text
MIN_SHEET_CONTRAST = 30     # cu cat (0-255) trebuie foaia sa fie mai luminoasa decat zona din jurul ei
MIN_RECTANGULARITY = 0.72   # aria infasuratorii / aria dreptunghiului minim
ASPECT_RANGE = (1.1, 2.1)   # raportul laturilor acceptat (A4 = 1.41)
# Starea R/Y/G dupa claritate (get_blur_score, mediata pe ultimele cadre)
TENENGRAD_SCALE = 70.0      # Tenengrad / varianta Laplacian pe text clar; aduce media lor geometrica pe scara pragurilor de mai jos
COHERENCE_FREE = 0.3        # coerenta gradientilor tolerata fara penalizare (text ~0.1, blur de miscare ~0.7)
BLUR_RED = 12               # sub el: rosu, imagine blurata
SHARP_GREEN = 35            # peste el: verde
SHARP_GREEN_HOLD = 25       # prag mai mic cand suntem deja pe verde, ca sa nu palpaie intre verde si galben
# Stabilizarea intre cadre
LOST_FRAMES_TOLERANCE = 5   # cate cadre pastram foaia veche cand detectia o pierde scurt
# Indicatorul de conditii
DARK_THRESHOLD = 70         # luminozitate medie a ROI (0-255) sub care afisam "Prea intuneric"
MOTION_THRESHOLD = 8.0      # diferenta medie absoluta intre cadre consecutive peste care afisam "Prea multa miscare"

# Mesajele si culorile (BGR) pentru fiecare stare
STATUS_STYLE = {
    "R": ("BLURAT - Misca mai incet", (0, 0, 255)),
    "Y": ("APROAPE - Tine nemiscat", (0, 255, 255)),
    "G": ("PERFECT - Scanare gata", (0, 255, 0)),
}
SEARCHING_MESSAGE = "CAUTARE FOAIE - Tine foaia aproape, pe fundal inchis"
WARNING_COLOR = (0, 165, 255)

_RECT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


class FrameResult(NamedTuple):
    display: np.ndarray            # cadrul cu overlay-ul desenat (la rezolutia de detectie)
    status: str                    # "R", "Y" sau "G"
    scan: Optional[np.ndarray]     # foaia indreptata (doar pe Y/G), altfel None
    sharpness: float               # claritatea mediata
    skin: float                    # fractia de piele din interiorul foii


# --- Geometrie ---

def order_points(pts):
    #ordonarea colturilor: stanga-sus, dreapta-sus, dreapta-jos, stanga-jos
    pts = np.array(pts, dtype="float32")
    y_sorted = pts[np.argsort(pts[:, 1]), :]
    top = y_sorted[:2, :]
    bottom = y_sorted[2:, :]
    tl, tr = top[np.argsort(top[:, 0]), :]
    bl, br = bottom[np.argsort(bottom[:, 0]), :]
    return np.array([tl, tr, br, bl], dtype="float32")


def four_point_transform(image, pts):
    #indreapta foaia in format A4 si taie marginea, unde stau degetele care o tin
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)), 1)
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)), 1)

    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(rect, dst), (width, height))
    if width > height * 1.15:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    h, w = warped.shape[:2]
    dy, dx = int(h * BORDER_CROP), int(w * BORDER_CROP)
    crop = warped[dy:h - dy, dx:w - dx]
    #rezolutia nativa a decupajului, adusa la proportia A4, dar nu sub SCAN_SIZE
    out_h = max(SCAN_SIZE[1], crop.shape[0], round(crop.shape[1] * A4_RATIO))
    out_w = round(out_h / A4_RATIO)
    upscale = out_w * out_h > crop.shape[0] * crop.shape[1]
    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4 if upscale else cv2.INTER_AREA)


def refine_corners(gray, pts, window):
    #colturile la precizie sub-pixel, ca liniile textului sa iasa drepte dupa warp
    h, w = gray.shape[:2]
    pts = np.clip(pts, window, (w - 1 - window, h - 1 - window)).astype(np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)
    return cv2.cornerSubPix(gray, pts, (window, window), (-1, -1), criteria).reshape(4, 2)


def _intersect(s1, s2):
    #intersectia a doua drepte date prin segmente (x1, y1, x2, y2), in coordonate omogene
    l1 = np.cross([s1[0], s1[1], 1.0], [s1[2], s1[3], 1.0])
    l2 = np.cross([s2[0], s2[1], 1.0], [s2[2], s2[3], 1.0])
    x, y, w = np.cross(l1, l2)
    return None if abs(w) < 1e-9 else (x / w, y / w)


def hough_corners(edges, min_area=8000):
    #fallback: colturile din liniile Hough, cand conturul nu da 4 colturi
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=40, maxLineGap=20)
    if lines is None or len(lines) < 4:
        return None
    segs = lines.reshape(-1, 4).astype(np.float32)
    ang = np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])
    #unghi dublat ca 0 si 180 de grade sa fie aceeasi directie; k-means imparte in doua familii
    feats = np.stack([np.cos(2 * ang), np.sin(2 * ang)], axis=1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3)
    _, labels, centers = cv2.kmeans(feats, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    sides = []
    for k in range(2):
        fam = segs[labels == k]
        if len(fam) < 2:
            return None
        theta = np.arctan2(centers[k][1], centers[k][0]) / 2
        normal = np.array([-np.sin(theta), np.cos(theta)])
        #pozitia fiecarui segment perpendicular pe directia familiei; laturile foii sunt extremele
        offs = ((fam[:, :2] + fam[:, 2:]) / 2) @ normal
        if offs.max() - offs.min() < 20:
            return None
        sides.append((fam[np.argmin(offs)], fam[np.argmax(offs)]))

    corners = [_intersect(a, b) for a in sides[0] for b in sides[1]]
    if any(c is None for c in corners):
        return None
    pts = order_points(corners)
    h, w = edges.shape[:2]
    inside = np.all((pts[:, 0] > -0.05 * w) & (pts[:, 0] < 1.05 * w) & (pts[:, 1] > -0.05 * h) & (pts[:, 1] < 1.05 * h))
    quad = pts.reshape(4, 1, 2)
    if not inside or not cv2.isContourConvex(quad) or cv2.contourArea(quad) < min_area:
        return None
    return pts


# --- Masuratori pe imagine ---

def _central_roi(gray):
    #zona centrala de 80%, ca rama foii si degetele sa nu influenteze masuratorile
    h, w = gray.shape[:2]
    roi = gray[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    return roi if roi.size else gray


def get_blur_score(image):
    #claritatea pe zona centrala: media geometrica Laplacian/Tenengrad, penalizata pentru blur de miscare si zone arse
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    roi = _central_roi(gray)
    #ambele cresc cu patratul contrastului; compensam contrastul mic din lumina slaba,
    #limitat la 2x ca sa nu amplificam zgomotul unei foi goale
    lo, hi = np.percentile(roi, (2, 98))
    gain = float(np.clip(150.0 / max(hi - lo, 1.0), 1.0, 2.0))
    laplacian = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    sharpness = (laplacian * (jxx + jyy) / TENENGRAD_SCALE) ** 0.5 * gain ** 2
    #blurul de miscare sterge gradientii pe o singura directie: coerenta tensorului de structura creste
    coherence = ((jxx - jyy) ** 2 + 4 * jxy ** 2) ** 0.5 / max(jxx + jyy, 1e-9)
    motion_factor = min(1.0, (1.0 - coherence) / (1.0 - COHERENCE_FREE))
    #textul "ars" de supraexpunere: pixelii saturati nu mai au detaliu
    exposure_factor = 1.0 - float(np.count_nonzero(roi >= 250)) / roi.size
    return sharpness * motion_factor * exposure_factor


def skin_mask(frame_bgr):
    #interval euristic de piele in YCrCb (Cr 135-180, Cb 85-135), curatat de zgomot si extins peste contur
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.dilate(mask, kernel, iterations=2)


def skin_fraction(frame_bgr, quad_mask):
    #fractia de piele din interiorul documentului detectat
    area = cv2.countNonZero(quad_mask)
    if area == 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(skin_mask(frame_bgr), quad_mask)) / area


def select_best(burst):
    #burst: lista de (scan, claritate, fractie_piele); cadrul clar si fara degete castiga
    best = max(burst, key=lambda c: c[1] * (1 - c[2]))
    if best[1] * (1 - best[2]) <= 0:
        #toate scorurile sunt nule (ex. piele peste tot): alegem cadrul cu cea mai putina piele
        best = min(burst, key=lambda c: c[2])
    return best[0]


def enhance_scan(image):
    """Pagina capturata, curatata natural: zgomot redus, iluminare uniforma, hartie alba, text clar; culorile cernelii raman."""
    denoised = cv2.fastNlMeansDenoisingColored(image, None, DENOISE_STRENGTH, DENOISE_STRENGTH, 7, 21)
    lum, a, b = cv2.split(cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB))
    lum = lum.astype(np.float32)

    #fundalul (hartia fara text): closing sterge scrisul inchis; pe imaginea micsorata de 4x e rapid si neted
    h, w = lum.shape
    small = cv2.resize(lum, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    k = max(3, min(small.shape) // 15 | 1)  # mai mare decat literele, mai mic decat umbrele
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), min(h, w) / 50)

    #division normalization: umbrele dispar, contrastul relativ al cernelii fata de hartie ramane
    gain = np.clip(PAPER_WHITE / np.maximum(background, 1.0), 1.0 / MAX_LIGHT_GAIN, MAX_LIGHT_GAIN)
    lum = lum * gain
    #unsharp mask doar pe luminanta: text mai crisp fara franjuri colorate
    lum += SHARPEN_AMOUNT * (lum - cv2.GaussianBlur(lum, (0, 0), SHARPEN_SIGMA))
    lum = np.clip(lum, 0, 255).astype(np.uint8)

    #balansul de alb: hartia (pixelii aproape de fundal) devine neutra; acelasi offset pentru toata pagina
    paper = lum >= PAPER_WHITE - 15
    if paper.any():
        a, b = (np.clip(c.astype(np.int16) + int(128 - np.median(c[paper])), 0, 255).astype(np.uint8) for c in (a, b))
    return cv2.cvtColor(cv2.merge((lum, a, b)), cv2.COLOR_LAB2BGR)


# --- Detectia foii ---

def _paper_mask(frame):
    #hartia e luminoasa si putin saturata
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    #pragul de luminozitate e relativ la cele mai luminoase zone din scena (foaia), ca sa mearga si in lumina slaba;
    #in lumina buna ramane 150
    v_thr = int(np.clip(0.75 * np.percentile(hsv[:, :, 2], 95), 50, 150))
    mask = cv2.inRange(hsv, (0, 0, v_thr), (180, 65, 255))
    #pielea deschisa e si ea luminoasa si putin saturata; o scoatem ca mana sa nu fie luata drept foaie
    return cv2.bitwise_and(mask, cv2.bitwise_not(skin_mask(frame)))


def _edge_map(gray_blur):
    #pragurile Canny scad proportional cu luminozitatea scenei, altfel in intuneric marginile foii dispar
    gain = min(1.0, float(np.median(gray_blur)) / 128.0 + 0.1)
    return cv2.Canny(gray_blur, 40 * gain, 120 * gain)


def _candidate_contours(mask, edges):
    #taiem masca de hartie cu muchiile, ca foaia sa se separe de un perete alb din spate
    edges_dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    split = cv2.bitwise_and(mask, cv2.bitwise_not(edges_dilated))
    split = cv2.morphologyEx(split, cv2.MORPH_OPEN, _RECT_KERNEL)
    split = cv2.morphologyEx(split, cv2.MORPH_CLOSE, _RECT_KERNEL)

    contours, _ = cv2.findContours(split, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(contours, key=cv2.contourArea, reverse=True)[:8]


def _score_candidate(contour, gray, edges, prev_pts):
    """Scorul unui contur ca foaie, sau None daca nu poate fi foaia. Intoarce (scor, infasuratoare, dreptunghi_minim)."""
    h_frame, w_frame = gray.shape[:2]
    frame_area = h_frame * w_frame

    #obiectele din fundal sunt departe si mici; foaia de scanat e tinuta aproape de camera
    area = cv2.contourArea(contour)
    if not MIN_SHEET_AREA * frame_area <= area <= MAX_SHEET_AREA * frame_area:
        return None

    #infasuratoarea acopera degetele care tin foaia
    hull = cv2.convexHull(contour)
    rect_min = cv2.minAreaRect(hull)
    (rcx, rcy), (rw, rh), _ = rect_min
    if rw == 0 or rh == 0:
        return None

    #forma trebuie sa fie dreptunghiulara si cu proportii de foaie
    rectangularity = cv2.contourArea(hull) / (rw * rh)
    aspect = max(rw, rh) / min(rw, rh)
    if rectangularity < MIN_RECTANGULARITY or not ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]:
        return None

    #un perete sau o usa trec de la o margine a cadrului la alta; o foaie tinuta in mana atinge cel mult una
    x, y, bw, bh = cv2.boundingRect(hull)
    borders_touched = (x <= 4) + (y <= 4) + (x + bw >= w_frame - 4) + (y + bh >= h_frame - 4)
    if borders_touched >= 2:
        return None

    #o foaie are continut (text); un perete gol nu are muchii in interior
    filled = np.zeros_like(edges)
    cv2.drawContours(filled, [hull], -1, 255, -1)
    inner = cv2.erode(filled, _RECT_KERNEL, iterations=3)
    inner_px = cv2.countNonZero(inner)
    if inner_px == 0 or cv2.countNonZero(cv2.bitwise_and(edges, inner)) / inner_px < MIN_EDGE_DENSITY:
        return None

    #foaia tinuta in fata camerei e clar mai luminoasa decat ce e imediat in jurul ei;
    #o bucata de perete sau mobila din fundal are vecini la fel de luminosi
    ring = cv2.subtract(cv2.dilate(filled, _RECT_KERNEL, iterations=6), filled)
    if cv2.mean(gray, filled)[0] - cv2.mean(gray, ring)[0] < MIN_SHEET_CONTRAST:
        return None

    #prioritate pentru foi mari, dreptunghiulare, din centrul cadrului
    cx, cy = w_frame / 2.0, h_frame / 2.0
    dist_center = np.hypot(rcx - cx, rcy - cy) / np.hypot(cx, cy)
    center_weight = max(0.2, 1.0 - 0.75 * dist_center)
    border_factor = 0.45 if borders_touched else 1.0
    score = (area / frame_area) * rectangularity * center_weight * border_factor
    #ramanem pe foaia din cadrul anterior daca e tot acolo, ca detectia sa nu sara intre obiecte
    if prev_pts is not None and np.hypot(*(np.mean(prev_pts, axis=0) - (rcx, rcy))) < 80:
        score *= 2.0
    return score, hull, rect_min


def _sheet_corners(hull, rect_min, edges):
    #colturile din conturul simplificat; altfel din liniile Hough; altfel dreptunghiul minim
    approx = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
    if len(approx) == 4:
        return order_points(approx.reshape(4, 2).astype("float32"))
    #Hough doar pe muchiile din banda din jurul conturului, ca sa nu prinda fundalul
    band = np.zeros_like(edges)
    cv2.drawContours(band, [hull], -1, 255, thickness=25)
    pts = hough_corners(cv2.bitwise_and(edges, band))
    return pts if pts is not None else order_points(cv2.boxPoints(rect_min))


def find_sheet(frame, gray, gray_blur, prev_pts=None):
    """Cele 4 colturi ale foii din cadru, sau None daca nu e nicio foaie."""
    edges = _edge_map(gray_blur)
    candidates = [_score_candidate(c, gray, edges, prev_pts) for c in _candidate_contours(_paper_mask(frame), edges)]
    candidates = [c for c in candidates if c is not None]
    if not candidates:
        return None
    _, hull, rect_min = max(candidates, key=lambda c: c[0])
    return _sheet_corners(hull, rect_min, edges)


# --- Procesarea fluxului video ---

class DocumentScanner:
    """Proceseaza cadrele consecutive de la camera; tine minte ce e nevoie intre cadre."""

    def __init__(self):
        self.blur_history = deque(maxlen=3)  # media ultimelor cadre, ca scorul sa nu sara
        self.prev_pts = None
        self.lost_frames = 0
        self.last_status = "R"
        self.prev_gray = None

    def process(self, frame):
        #detectia ruleaza pe un cadru de cel mult DETECT_WIDTH; scanarea foloseste pixelii cadrului complet
        scale = min(1.0, DETECT_WIDTH / frame.shape[1])
        full = frame
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        pts = self._stabilize(find_sheet(frame, gray, gray_blur, self.prev_pts))

        status, scan, sharpness, skin = "R", None, 0.0, 0.0
        brightness = float(gray.mean())
        if pts is not None:
            quad_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillConvexPoly(quad_mask, pts.astype(np.int32), 255)
            skin = skin_fraction(frame, quad_mask)
            full_pts = refine_corners(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY), pts / scale, round(CORNER_WINDOW / scale))
            warped = four_point_transform(full, full_pts)
            brightness = float(_central_roi(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)).mean())
            self.blur_history.append(get_blur_score(warped))
            sharpness = sum(self.blur_history) / len(self.blur_history)
            status = self._classify(sharpness)
            if status != "R":
                scan = warped
        self.last_status = status

        motion = 0.0 if self.prev_gray is None else float(cv2.absdiff(gray_blur, self.prev_gray).mean())
        self.prev_gray = gray_blur

        display = draw_overlay(frame.copy(), pts, status, sharpness, brightness, motion)
        return FrameResult(display, status, scan, sharpness, skin)

    def _stabilize(self, pts):
        #netezim colturile ca sa nu tremure conturul si tinem cateva cadre foaia daca se pierde scurt
        if pts is not None:
            self.lost_frames = 0
            if self.prev_pts is not None and np.mean(np.linalg.norm(pts - self.prev_pts, axis=1)) < 45:
                pts = 0.7 * self.prev_pts + 0.3 * pts
            self.prev_pts = pts
            return pts
        if self.prev_pts is not None and self.lost_frames < LOST_FRAMES_TOLERANCE:
            self.lost_frames += 1
            return self.prev_pts
        self.prev_pts = None
        self.blur_history.clear()
        return None

    def _classify(self, sharpness):
        if sharpness < BLUR_RED:
            return "R"
        threshold = SHARP_GREEN_HOLD if self.last_status == "G" else SHARP_GREEN
        return "G" if sharpness > threshold else "Y"


def draw_overlay(display, pts, status, sharpness, brightness, motion):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if pts is None:
        cv2.putText(display, SEARCHING_MESSAGE, (10, 30), font, 0.7, STATUS_STYLE["R"][1], 2)
    else:
        message, color = STATUS_STYLE[status]
        cv2.putText(display, message, (10, 30), font, 0.7, color, 2)
        cv2.drawContours(display, [pts.astype(np.int32).reshape(4, 1, 2)], -1, color, 3)
    cv2.putText(display, f"Claritate: {int(sharpness)}", (10, 60), font, 0.6, (255, 255, 255), 2)

    #indicator de conditii, separat de R/Y/G: explica de ce scanarea poate iesi slab
    warnings = []
    if brightness < DARK_THRESHOLD:
        warnings.append("PREA INTUNERIC - Adauga lumina")
    if motion > MOTION_THRESHOLD:
        warnings.append("PREA MULTA MISCARE - Tine camera stabil")
    for i, text in enumerate(warnings):
        cv2.putText(display, text, (10, 90 + 28 * i), font, 0.6, WARNING_COLOR, 2)
    return display
