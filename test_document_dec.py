#verificari rapide pe imagini sintetice: python test_document_dec.py
import tempfile
import cv2
import numpy as np
from session import ScanSession
from document_dec import (hough_corners, skin_fraction, select_best, four_point_transform, refine_corners,
                          get_blur_score, enhance_scan, DocumentScanner, A4_RATIO)

def test_hough_corners_finds_rotated_sheet():
    edges = np.zeros((480, 640), np.uint8)
    quad = np.array([[200, 80], [430, 110], [400, 420], [170, 390]], np.int32)
    cv2.polylines(edges, [quad], True, 255, 2)
    pts = hough_corners(edges)
    assert pts is not None
    assert np.abs(pts - quad[[0, 1, 2, 3]]).max() < 6, pts

def test_hough_corners_rejects_noise():
    assert hough_corners(np.zeros((480, 640), np.uint8)) is None

def test_skin_fraction():
    frame = np.full((200, 200, 3), 255, np.uint8)
    frame[:, :100] = (120, 150, 210)  # BGR ton de piele: Cr~160, Cb~105
    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, 50:150] = 255
    assert 0.4 < skin_fraction(frame, mask) < 0.7
    assert skin_fraction(np.full_like(frame, 255), mask) == 0.0

def test_select_best():
    assert select_best([("clar_cu_degete", 100, 0.5), ("putin_mai_neclar", 80, 0.0)]) == "putin_mai_neclar"
    assert select_best([("a", 50, 1.0), ("b", 50, 1.0)]) in ("a", "b")
    assert select_best([("a", 0, 0.3), ("b", 0, 0.1)]) == "b"

def test_border_crop_removes_edge():
    img = np.full((990, 700, 3), 255, np.uint8)
    img[:10] = 0  # banda neagra subtire pe marginea de sus (marginea foii)
    out = four_point_transform(img, [[0, 0], [699, 0], [699, 989], [0, 989]])
    assert out.shape == (990, 700, 3) and out[:5].min() > 200

def test_scan_keeps_native_resolution_in_a4_ratio():
    for size, landscape in (((990, 700), False), ((2000, 1500), False), ((1500, 2000), True)):
        img = np.full(size + (3,), 200, np.uint8)
        h, w = size
        out = four_point_transform(img, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        assert out.shape[0] >= 990 and out.shape[0] >= 0.9 * max(h, w), (size, out.shape)
        assert abs(out.shape[0] / out.shape[1] - A4_RATIO) < 0.01, out.shape

def test_refine_corners_reaches_subpixel_corner():
    gray = np.zeros((400, 400), np.uint8)
    gray[100:300, 120:320] = 255
    true = np.array([[120, 100], [319, 100], [319, 299], [120, 299]], np.float32)
    refined = refine_corners(gray, true + 2.5, 5)
    assert np.abs(refined - true).max() < 1.0, refined

def _text_page():
    page = np.full((990, 700, 3), 225, np.uint8)
    for y in range(80, 900, 40):
        cv2.putText(page, "lorem ipsum dolor sit", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    return page

def test_blur_score_penalizes_motion_and_overexposure():
    page = _text_page()
    sharp = get_blur_score(page)
    assert get_blur_score(cv2.filter2D(page, -1, np.ones((1, 9)) / 9)) < 0.5 * sharp
    burnt = cv2.convertScaleAbs(page, alpha=1.0, beta=60)  # hartia saturata la 255
    assert get_blur_score(burnt) < 0.5 * sharp

def test_enhance_scan_evens_light_keeps_text_and_color():
    rng = np.random.default_rng(0)
    page = _text_page().astype(np.float32)
    page *= np.linspace(0.6, 1.0, 700, dtype=np.float32)[None, :, None]  # umbra spre stanga
    cv2.circle(page, (550, 900), 40, (40, 40, 200), -1)  # stampila rosie
    page = np.clip(page + rng.normal(0, 4, page.shape), 0, 255).astype(np.uint8)
    out = enhance_scan(page)

    gray_in, gray_out = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (page, out))
    blank_left, blank_right = (slice(925, 985), slice(10, 60)), (slice(925, 985), slice(640, 690))
    #iluminare uniforma: hartia din umbra e aproape la fel de alba ca restul
    assert abs(float(gray_out[blank_left].mean()) - float(gray_out[blank_right].mean())) < 8
    #zgomotul de pe hartie nu e amplificat
    assert gray_out[blank_right].std() <= gray_in[blank_right].std()
    #textul isi pastreaza contrastul fata de hartie
    ink = gray_in < 100
    assert np.median(gray_out[~ink]) - np.median(gray_out[ink]) >= np.median(gray_in[~ink]) - np.median(gray_in[ink])
    #culorile raman: stampila tot rosie
    b, g, r = out[900, 550].astype(int)
    assert r > g + 80 and r > b + 80, (b, g, r)
    assert out.shape == page.shape

def _run(n, frame):
    #acelasi cadru de n ori printr-un scaner nou (detectia se stabilizeaza in cateva cadre); intoarce ultimul rezultat
    scanner = DocumentScanner()
    for _ in range(n):
        result = scanner.process(frame)
    return result

def test_scanner_result_contract():
    frame = np.full((720, 1280, 3), 20, np.uint8)
    display, status, scan, sharpness, skin = _run(2, frame)
    assert status == "R" and scan is None and display.shape == frame.shape

def _sheet_frame(paper, background, scale=1.0):
    #foaie A4 cu text, usor rotita, pe un fundal uniform; scale < 1 o face mica, ca un obiect din fundal
    frame = np.full((720, 1280, 3), background, np.uint8)
    quad = np.array([[470, 40], [820, 65], [795, 690], [445, 665]], np.float32)
    quad = ((quad - (640, 360)) * scale + (640, 360)).astype(np.int32)
    cv2.fillConvexPoly(frame, quad, (paper, paper, paper))
    x0 = int(quad[:, 0].min()) + 30
    for y in range(int(quad[:, 1].min()) + 50, int(quad[:, 1].max()) - 30, int(25 * scale)):
        cv2.putText(frame, "lorem ipsum dolor", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (paper // 4,) * 3, 1)
    return frame

def test_saved_scan_is_unfiltered_webcam_crop():
    #scanarea e chiar pixelii camerei: o foaie uniforma de 230 ramane 230, fara contrast/accentuare adaugate
    _, _, scan, _, _ = _run(4, _sheet_frame(230, 40))
    assert scan is not None and np.median(scan) == 230

def test_small_background_sheet_is_ignored():
    #acelasi dreptunghi alb cu text, dar mic (departe, in fundal), nu e luat drept foaie
    _, status, scan, _, _ = _run(3, _sheet_frame(230, 40, scale=0.35))
    assert status == "R" and scan is None

def test_patch_as_bright_as_surroundings_is_ignored():
    #zona alba cu "text" pe un perete galbui la fel de luminos: nu iese in evidenta, deci nu e foaie tinuta in fata camerei
    frame = _sheet_frame(200, 0)
    frame[np.all(frame == 0, axis=2)] = (120, 200, 220)
    _, status, scan, _, _ = _run(3, frame)
    assert status == "R" and scan is None

def test_sheet_detected_at_1080p():
    frame = cv2.resize(_sheet_frame(230, 40), (1920, 1080), interpolation=cv2.INTER_CUBIC)
    display, status, scan, _, _ = _run(4, frame)
    assert status in ("Y", "G") and scan is not None and display.shape == (720, 1280, 3)
    assert abs(scan.shape[0] / scan.shape[1] - A4_RATIO) < 0.01

def test_sheet_detected_in_bright_and_dim_light():
    for paper, background in ((230, 60), (110, 25)):
        _, status, scan, sharpness, _ = _run(4, _sheet_frame(paper, background))
        assert status in ("Y", "G") and scan is not None, (paper, status, sharpness)

def test_textured_wall_is_not_a_sheet():
    #perete alb texturat de sus pana jos in cadru, ca in cadrele reale de la camera
    frame = np.full((720, 1280, 3), 40, np.uint8)
    rng = np.random.default_rng(0)
    frame[:, 50:430] = rng.integers(200, 255, (720, 380, 1), dtype=np.uint8)
    _, status, scan, _, _ = _run(3, frame)
    assert status == "R" and scan is None

def _page(i):
    img = np.full((990, 700, 3), 255, np.uint8)
    cv2.putText(img, str(i), (300, 500), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 0), 8)
    return img

def test_session_exports_three_page_pdf():
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as root:
        session = ScanSession(root)
        for i in range(3):
            session.add(_page(i))
        reader = PdfReader(session.export_pdf())
        assert len(reader.pages) == 3
        w, h = float(reader.pages[0].mediabox.width), float(reader.pages[0].mediabox.height)
        assert abs(w - 595.3) < 1 and abs(h - 841.9) < 1  # A4 in puncte

def test_session_remove_last_updates_count():
    with tempfile.TemporaryDirectory() as root:
        session = ScanSession(root)
        session.add(_page(1))
        session.add(_page(2))
        assert session.remove_last() and len(session) == 1
        assert session.remove_last() and len(session) == 0
        assert not session.remove_last()

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
