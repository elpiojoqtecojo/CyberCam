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

        # Poses congeladas en coordenadas globales (no dependen del tamaño del cuadro y van a 60 FPS)
        self.clones_fijos = deque(maxlen=45)
        self.ultimo_centroide = None
        self.color_idx = 0

        # Modelo de fondo selectivo en CIELAB (320x180)
        self.bg_lab = None
        self.prev_gray_small = None
        self.motion_hold_small = None
        self.static_timer = None

        self.k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.paleta_sandevistan = _generar_rueda_16_colores()

    def _crear_clon_coloreado(self, recorte_bgr, c_idx):
        color_neon = np.array(self.paleta_sandevistan[c_idx % len(self.paleta_sandevistan)], dtype=np.float32)
        gris = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        sombra = color_neon * 0.42
        luz = np.clip(color_neon * 1.25, 0, 255)
        contraste = np.clip((gris - 0.10) * 1.45, 0.0, 1.0)[:, :, np.newaxis]
        return (sombra + contraste * (luz - sombra)).astype(np.uint8)

    def _actualizar_segmentacion_global(self, frame, manos=None, cara_norm=None):
        """Calcula la máscara anti-aliased de primer plano (cuerpo + cara + manos) sin falsos positivos de pared."""
        h, w, _ = frame.shape
        sw, sh = 320, 180
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

        if self.bg_lab is None:
            self.bg_lab = lab.copy()
            self.prev_gray_small = gray.copy()
            self.motion_hold_small = np.zeros((sh, sw), dtype=np.uint8)
            self.static_timer = np.zeros((sh, sw), dtype=np.uint8)

        diff_step = cv2.absdiff(gray, self.prev_gray_small)
        self.prev_gray_small = gray.copy()

        # 1. Movimiento instantáneo en vivo
        mov_ahora = (diff_step > 13).astype(np.uint8) * 255
        mov_ahora = cv2.dilate(mov_ahora, self.k_small, iterations=1)
        self.motion_hold_small = np.maximum(cv2.subtract(self.motion_hold_small, 36), mov_ahora)

        # 2. Diferencia cromática frente al fondo (bajo peso en L para ignorar cambios de exposición de webcam)
        dl = np.abs(lab[:, :, 0] - self.bg_lab[:, :, 0]) * 0.42
        da = np.abs(lab[:, :, 1] - self.bg_lab[:, :, 1]) * 1.65
        db = np.abs(lab[:, :, 2] - self.bg_lab[:, :, 2]) * 1.65
        mask_bg = ((dl + da + db) > 25.0).astype(np.uint8) * 255

        # 3. Anclaje anatómico de cabeza/torso y manos IA para evitar cualquier duda al cruzar la mano por la cara
        mask_anclas = np.zeros((sh, sw), dtype=np.uint8)
        if cara_norm is not None:
            fx, fy, fw, fh = cara_norm
            cx_f = int(round((fx + fw * 0.5) * sw))
            cy_f = int(round((fy + fh * 0.55) * sh))
            rx_f = max(10, int(round(fw * 0.65 * sw)))
            ry_f = max(12, int(round(fh * 0.80 * sh)))
            cv2.ellipse(mask_anclas, (cx_f, cy_f), (rx_f, ry_f), 0, 0, 360, 255, -1)
            # Cuello y parte superior de hombros debajo de la cara
            y_hombros = min(sh, int(round((fy + fh * 1.75) * sh)))
            cv2.rectangle(
                mask_anclas,
                (max(0, cx_f - int(rx_f * 1.45)), cy_f),
                (min(sw, cx_f + int(rx_f * 1.45)), y_hombros),
                255,
                -1,
            )

        if manos:
            sx, sy = sw / float(w), sh / float(h)
            for m in manos:
                lm = m.get("landmarks")
                if lm is not None and len(lm) >= 21:
                    pts_s = np.round(lm * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
                    hull = cv2.convexHull(pts_s)
                    cv2.fillConvexPoly(mask_anclas, hull, 255)
                    cv2.polylines(mask_anclas, [hull], True, 255, 4)

        fg_raw = cv2.bitwise_or(mask_bg, self.motion_hold_small)
        fg_raw = cv2.bitwise_or(fg_raw, mask_anclas)

        fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, self.k_small, iterations=1)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, self.k_large, iterations=2)

        contornos, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        silueta_small = np.zeros((sh, sw), dtype=np.uint8)
        for c in contornos:
            if cv2.contourArea(c) >= 220:
                cv2.drawContours(silueta_small, [c], -1, 255, -1)

        # 4. Actualizamos el fondo SOLO fuera de la silueta humana (jamás absorbe tu cara ni tu cuerpo)
        quieto = diff_step < 4
        self.static_timer = np.where(quieto, np.minimum(255, self.static_timer + 1), 0)

        fuera_persona = cv2.bitwise_not(cv2.dilate(silueta_small, self.k_large, iterations=1))
        cv2.accumulateWeighted(lab, self.bg_lab, 0.015, mask=fuera_persona)

        pared_descubierta = cv2.bitwise_and(fuera_persona, (self.static_timer >= 14).astype(np.uint8) * 255)
        cv2.accumulateWeighted(lab, self.bg_lab, 0.22, mask=pared_descubierta)

        # Escalamos con bordes suaves anti-aliased
        alpha_full = cv2.resize(silueta_small, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha_full = cv2.GaussianBlur(alpha_full, (7, 7), 0)
        alpha_full = np.clip((alpha_full.astype(np.int16) - 64) * 2, 0, 255).astype(np.uint8)

        mov_full = cv2.resize(mov_ahora, (w, h), interpolation=cv2.INTER_NEAREST)
        return alpha_full, mov_full

    def _capturar_clon_en_portal(self, frame_vivo, alpha_full, x1, y1, x2, y2):
        alpha_portal = alpha_full[y1:y2, x1:x2]
        mask_bin = (alpha_portal > 127).astype(np.uint8)
        if cv2.countNonZero(mask_bin) < 900:
            return False

        rx, ry, rw, rh = cv2.boundingRect(mask_bin)
        if rw < 14 or rh < 14:
            return False

        gx, gy = x1 + rx, y1 + ry
        recorte_tight = frame_vivo[gy:gy + rh, gx:gx + rw]
        alpha_tight = alpha_full[gy:gy + rh, gx:gx + rw].copy()
        clon_bgr = self._crear_clon_coloreado(recorte_tight, self.color_idx)

        self.clones_fijos.append({
            "gx": gx,
            "gy": gy,
            "gw": rw,
            "gh": rh,
            "bgr": clon_bgr,
            "alpha": alpha_tight,
        })
        self.color_idx += 1
        return True

    def iniciar_sesion_sandevistan(self, frame_actual, manos=None, cara_norm=None):
        """Congela tu pose inicial exacta en el momento en que bloqueas el cuadro."""
        self.clones_fijos.clear()
        self.ultimo_centroide = None
        self.color_idx = 0

        h, w, _ = frame_actual.shape
        x1 = max(0, min(w - 1, self.x1))
        y1 = max(0, min(h - 1, self.y1))
        x2 = max(0, min(w, self.x2))
        y2 = max(0, min(h, self.y2))

        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            alpha_full, _ = self._actualizar_segmentacion_global(frame_actual, manos=manos, cara_norm=cara_norm)
            self._capturar_clon_en_portal(frame_actual, alpha_full, x1, y1, x2, y2)

    def actualizar_coords(self, x1, y1, x2, y2):
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        half_w = max(45.0, abs(x2 - x1) * 0.5)
        half_h = max(45.0, abs(y2 - y1) * 0.5)

        self.x1 = int(round(cx - half_w))
        self.y1 = int(round(cy - half_h))
        self.x2 = int(round(cx + half_w))
        self.y2 = int(round(cy + half_h))

    def aplicar(self, frame, manos=None, cara_norm=None):
        h, w, _ = frame.shape
        x1 = max(0, min(w - 1, self.x1))
        y1 = max(0, min(h - 1, self.y1))
        x2 = max(0, min(w, self.x2))
        y2 = max(0, min(h, self.y2))

        if self.modo == "sandevistan":
            alpha_full, mov_full = self._actualizar_segmentacion_global(frame, manos=manos, cara_norm=cara_norm)
        else:
            alpha_full, mov_full = None, None

        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            recorte = frame[y1:y2, x1:x2]
            if recorte.size > 0:
                if self.modo == "sandevistan":
                    frame[y1:y2, x1:x2] = self._render_sandevistan(frame, recorte, alpha_full, mov_full, x1, y1, x2, y2)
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

    def _render_sandevistan(self, frame_vivo, recorte_vivo, alpha_full, mov_full, x1, y1, x2, y2):
        if not self.fijada:
            return recorte_vivo

        # 1. Solo registramos una nueva pose congelada cuando hay movimiento real dentro del cuadro (>= 14 px)
        mov_portal = mov_full[y1:y2, x1:x2]
        if cv2.countNonZero(mov_portal) >= 350:
            M = cv2.moments(mov_portal)
            if M["m00"] > 0:
                cx = x1 + (M["m10"] / M["m00"])
                cy = y1 + (M["m01"] / M["m00"])
                if self.ultimo_centroide is None:
                    self.ultimo_centroide = (cx, cy)
                elif math.hypot(cx - self.ultimo_centroide[0], cy - self.ultimo_centroide[1]) >= 14.0:
                    if self._capturar_clon_en_portal(frame_vivo, alpha_full, x1, y1, x2, y2):
                        self.ultimo_centroide = (cx, cy)

        if not self.clones_fijos:
            return recorte_vivo

        canvas = recorte_vivo.copy()

        # 2. Pintamos todas las poses congeladas en uint16 rápido dentro de su intersección con el portal
        for clon in self.clones_fijos:
            gx, gy, gw, gh = clon["gx"], clon["gy"], clon["gw"], clon["gh"]
            ix1 = max(x1, gx)
            iy1 = max(y1, gy)
            ix2 = min(x2, gx + gw)
            iy2 = min(y2, gy + gh)

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            cx1, cy1 = ix1 - gx, iy1 - gy
            cx2, cy2 = ix2 - gx, iy2 - gy
            px1, py1 = ix1 - x1, iy1 - y1
            px2, py2 = ix2 - x1, iy2 - y1

            a = clon["alpha"][cy1:cy2, cx1:cx2, np.newaxis].astype(np.uint16)
            src = clon["bgr"][cy1:cy2, cx1:cx2].astype(np.uint16)
            dst = canvas[py1:py2, px1:px2].astype(np.uint16)
            canvas[py1:py2, px1:px2] = ((src * a + dst * (255 - a)) >> 8).astype(np.uint8)

        # 3. Tu cuerpo, cara y manos en vivo se dibujan SIEMPRE ENCIMA al 100% (cero indecisiones)
        a_vivo = alpha_full[y1:y2, x1:x2, np.newaxis].astype(np.uint16)
        src_vivo = recorte_vivo.astype(np.uint16)
        dst_canvas = canvas.astype(np.uint16)
        canvas = ((src_vivo * a_vivo + dst_canvas * (255 - a_vivo)) >> 8).astype(np.uint8)

        return canvas