import cv2
import numpy as np
from collections import deque

# --- Configurare ---
BORDER_CROP = 0.04       # fractia taiata din fiecare latura dupa warp, ca sa dispara degetele de pe margine
ILLUM_BLUR_KSIZE = 51    # kernel (px, impar) pentru estimarea iluminarii de fundal la eliminarea umbrelor
DARK_THRESHOLD = 70      # luminozitate medie a ROI (0-255) sub care afisam "Prea intuneric"
MOTION_THRESHOLD = 8.0   # diferenta medie absoluta intre cadre consecutive peste care afisam "Prea multa miscare"

def get_blur_score(image):
    #calc claritatea imaginii
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    h, w = gray.shape[:2]
    #ignora marginile de 10% ca sa nu influenteze rama foii
    roi = gray[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    if roi.size == 0:
        roi = gray
    #varianta Laplacian creste cu patratul contrastului; compensam contrastul mic din lumina slaba,
    #limitat la 2x ca sa nu amplificam zgomotul unei foi goale
    lo, hi = np.percentile(roi, (2, 98))
    gain = float(np.clip(150.0 / max(hi - lo, 1.0), 1.0, 2.0))
    return float(cv2.Laplacian(roi, cv2.CV_64F).var()) * gain ** 2

def order_points(pts):
    #ordonarea de la stanga->dreapta sus->jos
    pts = np.array(pts, dtype="float32")
    y_sorted = pts[np.argsort(pts[:, 1]), :]
    top = y_sorted[:2, :]
    bottom = y_sorted[2:, :]
    tl, tr = top[np.argsort(top[:, 0]), :]
    bl, br = bottom[np.argsort(bottom[:, 0]), :]
    return np.array([tl, tr, br, bl], dtype="float32")

def four_point_transform(image, pts):
    #decupare si indreptarea partiala a unei foi pentru a parea scanata plat
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB), 1)

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB), 1)

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    if maxWidth > maxHeight * 1.15:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    #taiem marginea foii, unde stau degetele care o tin
    h, w = warped.shape[:2]
    dy, dx = int(h * BORDER_CROP), int(w * BORDER_CROP)
    warped = warped[dy:h - dy, dx:w - dx]
    return cv2.resize(warped, (700, 990), interpolation=cv2.INTER_CUBIC)

def normalize_illumination(gray):
    #impartim la fundalul estimat (blur mare) ca sa dispara umbrele si gradientul de lumina
    bg = cv2.GaussianBlur(gray, (ILLUM_BLUR_KSIZE, ILLUM_BLUR_KSIZE), 0)
    return cv2.normalize(cv2.divide(gray, bg, scale=255), None, 0, 255, cv2.NORM_MINMAX)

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

def enhance_scan(image):
    #contrast local si accentuare pentru o scanare mai clara
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    #iluminarea se egalizeaza inainte de CLAHE, altfel CLAHE amplifica umbrele
    l = normalize_illumination(l)
    l = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(l)
    #culori mai putin murdare pe hartie
    a = cv2.addWeighted(a, 0.6, np.full_like(a, 128), 0.4, 0)
    b = cv2.addWeighted(b, 0.6, np.full_like(b, 128), 0.4, 0)
    image = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(image, (0, 0), 1.6)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

def process_frame(frame):
    #proceseaza videoului
    if not hasattr(process_frame, "state"):
        process_frame.state = {
            "blur_history": deque(maxlen=3),
            "prev_pts": None,
            "lost_frames": 0,
            "last_status": "R",
            "prev_gray": None
        }
    st = process_frame.state
    original = frame.copy()
    h_frame, w_frame = frame.shape[:2]
    frame_area = h_frame * w_frame

    #masca pentru hartie: luminos si cu saturatie mica, restul fundalului si mana sunt ignorate
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    #pragul de luminozitate e relativ la cele mai luminoase zone din scena (foaia), ca sa mearga si in lumina slaba;
    #in lumina buna ramane 150, ca inainte
    v_thr = int(np.clip(0.75 * np.percentile(hsv[:, :, 2], 95), 50, 150))
    mask = cv2.inRange(hsv, (0, 0, v_thr), (180, 65, 255))

    #taiem cu muchiile canny ca sa separam foaia de peretele alb din spate
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray_full, (5, 5), 0)
    #pragurile Canny scad proportional cu luminozitatea scenei, altfel in intuneric marginile foii dispar
    edge_gain = min(1.0, float(np.median(gray_blur)) / 128.0 + 0.1)
    edges = cv2.Canny(gray_blur, 40 * edge_gain, 120 * edge_gain)
    edges_dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    mask_split = cv2.bitwise_and(mask, cv2.bitwise_not(edges_dilated))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask_clean = cv2.morphologyEx(mask_split, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    pts = None
    best_score = -1.0
    cx_frame, cy_frame = w_frame / 2.0, h_frame / 2.0
    max_dist = np.hypot(cx_frame, cy_frame)

    for c in contours:
        area = cv2.contourArea(c)
        #prea mic sau prea mare (perete, cadru intreg) nu e foaie
        if area < 8000 or area > 0.85 * frame_area:
            continue

        #infasuratoarea acopera degetele care tin foaia
        hull = cv2.convexHull(c)
        rect_min = cv2.minAreaRect(hull)
        (rcx, rcy), (rw, rh), _ = rect_min
        if rw == 0 or rh == 0:
            continue

        #forma trebuie sa fie dreptunghiulara si cu proportii de foaie
        rectangularity = cv2.contourArea(hull) / (rw * rh)
        aspect = max(rw, rh) / min(rw, rh)
        if rectangularity < 0.72 or aspect > 2.1 or aspect < 1.1:
            continue

        #penalizare daca atinge marginile cadrului (perete sau monitor in fundal)
        x, y, bw, bh = cv2.boundingRect(hull)
        touches_border = (x <= 4) or (y <= 4) or (x + bw >= w_frame - 4) or (y + bh >= h_frame - 4)
        border_factor = 0.45 if touches_border else 1.0

        #prioritate pentru zona din centrul cadrului si forma dreptunghiulara
        dist_center = np.hypot(rcx - cx_frame, rcy - cy_frame) / max_dist
        center_weight = max(0.2, 1.0 - 0.75 * dist_center)
        cand_score = (area / frame_area) * rectangularity * center_weight * border_factor

        if cand_score > best_score:
            best_score = cand_score
            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.035 * peri, True)
            if len(approx) == 4:
                pts = order_points(approx.reshape(4, 2).astype("float32"))
            else:
                #Hough doar pe muchiile din banda din jurul conturului, ca sa nu prinda fundalul
                band = np.zeros_like(edges)
                cv2.drawContours(band, [hull], -1, 255, thickness=25)
                pts = hough_corners(cv2.bitwise_and(edges, band))
                if pts is None:
                    pts = order_points(cv2.boxPoints(rect_min))

    #netezire colturi ca sa nu tremure conturul, si tinere cateva cadre daca foaia se pierde scurt
    if pts is not None:
        st["lost_frames"] = 0
        if st["prev_pts"] is not None and np.mean(np.linalg.norm(pts - st["prev_pts"], axis=1)) < 45:
            pts = 0.7 * st["prev_pts"] + 0.3 * pts
        st["prev_pts"] = pts
    elif st["prev_pts"] is not None and st["lost_frames"] < 5:
        st["lost_frames"] += 1
        pts = st["prev_pts"]
    else:
        st["prev_pts"] = None
        st["blur_history"].clear()

    status = "R" #implicit rosu
    scanned_image = None
    blur_score = 0.0
    skin = 0.0
    brightness = float(gray_full.mean())

    if pts is not None:
        quad_mask = np.zeros(gray_full.shape, dtype=np.uint8)
        cv2.fillConvexPoly(quad_mask, pts.astype(np.int32), 255)
        skin = skin_fraction(frame, quad_mask)
        warped_raw = four_point_transform(frame, pts)
        #luminozitatea pe aceeasi ROI centrala (80%) folosita la claritate
        wh, ww = warped_raw.shape[:2]
        brightness = float(cv2.cvtColor(warped_raw, cv2.COLOR_BGR2GRAY)[int(wh * 0.1):int(wh * 0.9), int(ww * 0.1):int(ww * 0.9)].mean())
        #media ultimelor cadre ca scorul sa nu sara de la un cadru la altul
        st["blur_history"].append(get_blur_score(warped_raw))
        blur_score = sum(st["blur_history"]) / len(st["blur_history"])

        if blur_score < 12:
            status = "R"
            culoare = (0, 0, 255)
            cv2.putText(original, "BLURAT - Misca mai incet", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, culoare, 2)
        else:
            #prag mai jos cand e deja verde ca sa nu palpaie intre verde si galben
            prag = 25 if st["last_status"] == "G" else 35
            if blur_score > prag:
                status = "G" # verde clar
                culoare = (0, 255, 0)
                cv2.putText(original, "PERFECT - Scanare gata", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, culoare, 2)
                scanned_image = enhance_scan(warped_raw)
            else:
                status = "Y" # galben trebuie tinut pt focus
                scanned_image = enhance_scan(warped_raw)
                culoare = (0, 255, 255)
                cv2.putText(original, "APROAPE - Tine nemiscat", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, culoare, 2)

        cv2.drawContours(original, [pts.astype(np.int32).reshape(4, 1, 2)], -1, culoare, 3)
    else:
        cv2.putText(original, "CAUTARE FOAIE...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    st["last_status"] = status
    cv2.putText(original, f"Claritate: {int(blur_score)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    #indicator de conditii, separat de R/Y/G: explica de ce scanarea poate iesi slab
    motion = 0.0 if st["prev_gray"] is None else float(cv2.absdiff(gray_blur, st["prev_gray"]).mean())
    st["prev_gray"] = gray_blur
    warnings = []
    if brightness < DARK_THRESHOLD:
        warnings.append("PREA INTUNERIC - Adauga lumina")
    if motion > MOTION_THRESHOLD:
        warnings.append("PREA MULTA MISCARE - Tine camera stabil")
    for i, text in enumerate(warnings):
        cv2.putText(original, text, (10, 90 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    return original, status, scanned_image, blur_score, skin