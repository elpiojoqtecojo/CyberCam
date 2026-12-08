import cv2
import numpy as np
import math
from collections import deque


def _generar_rueda_16_colores():
    """Genera 16 colores neón ultra-saturados recorriendo los 360° del espectro."""
    hsv_colores = np.zeros((1, 16, 3), dtype=np.uint8)
    for i in range(16):
        hsv_colores[0, i] = [int(round(i * 180.0 / 16.0)) % 180, 255, 255]
    bgr_colores = cv2.cvtColor(hsv_colores, cv2.COLOR_HSV2BGR)[0]
    return [tuple(int(c) for c in bgr) for bgr in bgr_colores]


class ZonaEfecto:
    def __init__(self, x1, y1, x2, y2, modo="sandevistan"):
        self.x1 = int(min(x1, x2))
        self.y1 = int(min(y1, y2))
        self.x2 = int(max(x1, x2))
        self.y2 = int(max(y1, y2))
        self.modo = modo
        self.fijada = False
        self.flash_bloqueo = 0

        self.clones_fijos = deque(maxlen=42)
        self.ultimo_centroide = None
        self.color_idx = 0

        self.prev_gray_crop = None
        self.motion_hold_crop = None

        self.k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        self.paleta_sandevistan = _generar_rueda_16_colores()

    def _crear_clon_coloreado(self, recorte_bgr, c_idx):
        color_neon = np.array(self.paleta_sandevistan[c_idx % len(self.paleta_sandevistan)], dtype=np.float32)
        gris = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        sombra = color_neon * 0.42
        luz = np.clip(color_neon * 1.25, 0, 255)
        contraste = np.clip((gris - 0.10) * 1.45, 0.0, 1.0)[:, :, np.newaxis]
        return (sombra + contraste * (luz - sombra)).astype(np.uint8)

    def iniciar_sesion_sandevistan(self, frame_actual):
        self.clones_fijos.clear()
        self.ultimo_centroide = None
        self.color_idx = 0
        self.prev_gray_crop = None
        self.motion_hold_crop = None

        h, w, _ = frame_actual.shape
        x1 = max(0, min(w - 1, self.x1))
        y1 = max(0, min(h - 1, self.y1))
        x2 = max(0, min(w, self.x2))
        y2 = max(0, min(h, self.y2))

        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            recorte_init = frame_actual[y1:y2, x1:x2].copy()
            blur_init = cv2.GaussianBlur(recorte_init, (5, 5), 0)
            self.clones_fijos.append({
                "lab": cv2.cvtColor(blur_init, cv2.COLOR_BGR2LAB).astype(np.float32),
                "clon_bgr": self._crear_clon_coloreado(recorte_init, self.color_idx),
            })
            self.color_idx += 1

    def actualizar_coords(self, x1, y1, x2, y2):
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        half_w = max(45.0, abs(x2 - x1) * 0.5)
        half_h = max(45.0, abs(y2 - y1) * 0.5)

        self.x1 = int(round(cx - half_w))
        self.y1 = int(round(cy - half_h))
        self.x2 = int(round(cx + half_w))
        self.y2 = int(round(cy + half_h))

    def aplicar(self, frame, manos=None):
        h, w, _ = frame.shape
        x1 = max(0, min(w - 1, self.x1))
        y1 = max(0, min(h - 1, self.y1))
        x2 = max(0, min(w, self.x2))
        y2 = max(0, min(h, self.y2))

        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            recorte = frame[y1:y2, x1:x2]
            if recorte.size > 0:
                if self.modo == "sandevistan":
                    frame[y1:y2, x1:x2] = self._render_sandevistan(recorte, x1, y1, manos)
                elif self.modo == "termico":
                    frame[y1:y2, x1:x2] = cv2.applyColorMap(recorte, cv2.COLORMAP_INFERNO)
                elif self.modo == "comic":
                    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
                    bordes = cv2.adaptiveThreshold(
                        cv2.medianBlur(gris, 5), 255,
                        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
                    )
                    color_suave = cv2.GaussianBlur(recorte, (5, 5), 0)
                    frame[y1:y2, x1:x2] = cv2.bitwise_and(color_suave, color_suave, mask=bordes)

            grosor = 2
            if self.flash_bloqueo > 0:
                grosor = 4
                self.flash_bloqueo -= 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), grosor, cv2.LINE_AA)

        return frame

    def _render_sandevistan(self, recorte_vivo, x1, y1, manos):
        if not self.fijada:
            return recorte_vivo

        rh, rw, _ = recorte_vivo.shape
        blur_vivo = cv2.GaussianBlur(recorte_vivo, (5, 5), 0)
        lab_vivo = cv2.cvtColor(blur_vivo, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray_vivo = cv2.cvtColor(blur_vivo, cv2.COLOR_BGR2GRAY)

        if self.prev_gray_crop is None or self.prev_gray_crop.shape != gray_vivo.shape:
            self.prev_gray_crop = gray_vivo.copy()
            self.motion_hold_crop = np.zeros_like(gray_vivo)
            return recorte_vivo

        # 1. Detectamos movimiento real entre fotogramas (ignora fondo estático al 100%)
        diff_mov = cv2.absdiff(gray_vivo, self.prev_gray_crop)
        self.prev_gray_crop = gray_vivo.copy()

        mov_ahora = (diff_mov > 16).astype(np.uint8) * 255
        mov_ahora = cv2.morphologyEx(mov_ahora, cv2.MORPH_OPEN, self.k_small, iterations=1)
        mov_ahora = cv2.dilate(mov_ahora, self.k_large, iterations=1)

        # Mantenemos memoria breve del movimiento en vivo para que la mano/cuerpo en marcha esté siempre delante
        self.motion_hold_crop = np.maximum(cv2.subtract(self.motion_hold_crop, 45), mov_ahora)

        # 2. Capturamos una nueva pose congelada SOLO si hay movimiento real y el centro de movimiento avanza >= 16 px
        px_mov = cv2.countNonZero(mov_ahora)
        if px_mov >= 450:
            M = cv2.moments(mov_ahora)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]

                if self.ultimo_centroide is None:
                    self.ultimo_centroide = (cx, cy)
                elif math.hypot(cx - self.ultimo_centroide[0], cy - self.ultimo_centroide[1]) >= 16.0:
                    self.clones_fijos.append({
                        "lab": lab_vivo.copy(),
                        "clon_bgr": self._crear_clon_coloreado(recorte_vivo, self.color_idx),
                    })
                    self.color_idx += 1
                    self.ultimo_centroide = (cx, cy)

        if not self.clones_fijos:
            return recorte_vivo

        canvas = recorte_vivo.copy()

        # 3. Pintamos cada clon congelado SOLO en los píxeles donde cambió respecto a la escena actual
        # (el fondo estático de la habitación es idéntico en ambos y queda intacto sin manchas)
        for clon in self.clones_fijos:
            lab_pasado = clon["lab"]
            if lab_pasado.shape[:2] != (rh, rw):
                continue

            dl = np.abs(lab_pasado[:, :, 0] - lab_vivo[:, :, 0]) * 0.55
            da = np.abs(lab_pasado[:, :, 1] - lab_vivo[:, :, 1]) * 1.50
            db = np.abs(lab_pasado[:, :, 2] - lab_vivo[:, :, 2]) * 1.50
            mask_diff = ((dl + da + db) > 26.0).astype(np.uint8) * 255

            mask_diff = cv2.morphologyEx(mask_diff, cv2.MORPH_OPEN, self.k_small, iterations=1)
            mask_diff = cv2.morphologyEx(mask_diff, cv2.MORPH_CLOSE, self.k_large, iterations=1)

            contornos, _ = cv2.findContours(mask_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask_limpia = np.zeros((rh, rw), dtype=np.uint8)
            for c in contornos:
                if cv2.contourArea(c) >= 350:
                    cv2.drawContours(mask_limpia, [c], -1, 255, -1)

            sel = mask_limpia > 0
            if np.any(sel):
                canvas[sel] = clon["clon_bgr"][sel]

        # 4. Prioridad absoluta de primer plano en vivo (tu cuerpo en movimiento + manos IA siempre encima al 100%)
        live_fg = self.motion_hold_crop.copy()
        if manos:
            for m in manos:
                lm = m.get("landmarks")
                if lm is not None and len(lm) >= 21:
                    pts_local = lm.copy()
                    pts_local[:, 0] -= x1
                    pts_local[:, 1] -= y1
                    hull = cv2.convexHull(pts_local)
                    cv2.fillConvexPoly(live_fg, hull, 255)
                    cv2.polylines(live_fg, [hull], True, 255, 12)

        live_sel = live_fg > 0
        if np.any(live_sel):
            canvas[live_sel] = recorte_vivo[live_sel]

        return canvas