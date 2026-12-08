import cv2
import numpy as np
import math
import os
import time
import urllib.request


MODELO_ONNX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "handpose_mediapipe.onnx")
URLS_MODELO = [
    "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx",
]


class OneEuroFilter:
    """Filtro adaptativo: elimina temblor en reposo y responde sin latencia al mover."""
    def __init__(self, min_cutoff=2.2, beta=0.14, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, pt):
        t = time.perf_counter()
        x = np.array(pt, dtype=np.float64)

        if self.t_prev is None:
            self.t_prev = t
            self.x_prev = x
            self.dx_prev = np.zeros(2, dtype=np.float64)
            return (int(round(x[0])), int(round(x[1])))

        dt = max(1e-4, t - self.t_prev)
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return (int(round(x_hat[0])), int(round(x_hat[1])))


class AIHandTrack:
    """Seguimiento neuronal persistente de 21 articulaciones por mano."""
    def __init__(self, track_id, landmarks_21):
        self.id = track_id
        self.landmarks = landmarks_21
        self.palm_prev = landmarks_21[9].copy()
        self.vel = np.zeros(2, dtype=np.float32)

        self.f_thumb = OneEuroFilter(min_cutoff=2.0, beta=0.12)
        self.f_index = OneEuroFilter(min_cutoff=2.6, beta=0.16)

        self.thumb_tip = self.f_thumb.filter(landmarks_21[4])
        self.index_tip = self.f_index.filter(landmarks_21[8])

        self.pinching = False
        self.pinch_frames = 0
        self.release_frames = 0
        self.missing_frames = 0

    def actualizar(self, landmarks_21):
        nueva_palma = landmarks_21[9]
        self.vel = self.vel * 0.30 + (nueva_palma - self.palm_prev) * 0.70
        self.palm_prev = nueva_palma.copy()

        self.landmarks = landmarks_21
        self.missing_frames = 0

        self.thumb_tip = self.f_thumb.filter(landmarks_21[4])
        self.index_tip = self.f_index.filter(landmarks_21[8])

        palm_scale = max(20.0, float(np.linalg.norm(landmarks_21[9] - landmarks_21[0])))
        d_tip = float(np.linalg.norm(landmarks_21[4] - landmarks_21[8]))
        ratio = d_tip / palm_scale

        if not self.pinching:
            if ratio < 0.25:
                self.pinch_frames += 1
                self.release_frames = 0
                if self.pinch_frames >= 2:
                    self.pinching = True
            else:
                self.pinch_frames = 0
        else:
            if ratio > 0.37:
                self.release_frames += 1
                self.pinch_frames = 0
                if self.release_frames >= 2:
                    self.pinching = False
            else:
                self.release_frames = 0

    def obtener_roi_siguiente(self, w, h):
        # Escala anclada a la palma (no se encoge al cerrar el pellizco) + expansión si hubo desenfoque
        palm_scale = max(28.0, float(np.linalg.norm(self.landmarks[9] - self.landmarks[0])))
        expansion_perdida = 1.0 + (self.missing_frames * 0.08)
        lado = max(195.0, min(float(min(w, h)), palm_scale * 5.4 * expansion_perdida))

        cx = float(self.landmarks[9][0]) + float(self.vel[0]) * 1.05
        cy = float(self.landmarks[9][1]) + float(self.vel[1]) * 1.05

        x1 = int(round(cx - lado * 0.5))
        y1 = int(round(cy - lado * 0.5))
        return x1, y1, int(round(lado))


class DetectorGestos:
    def __init__(self):
        self.mostrar_debug = False
        self.net = self._cargar_modelo_ia()

        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
        self.lower_ycrcb = np.array([0, 130, 75], dtype=np.uint8)
        self.upper_ycrcb = np.array([255, 178, 130], dtype=np.uint8)
        self.lower_hsv = np.array([0, 28, 45], dtype=np.uint8)
        self.upper_hsv = np.array([26, 235, 255], dtype=np.uint8)
        self.calibrado = False

        self.k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.prev_small_gray = None

        if hasattr(cv2, "data"):
            base_xml = cv2.data.haarcascades
        else:
            base_xml = os.path.join(os.path.dirname(cv2.__file__), "data")

        self.face_frontal = cv2.CascadeClassifier(os.path.join(base_xml, "haarcascade_frontalface_default.xml"))
        self.face_profile = cv2.CascadeClassifier(os.path.join(base_xml, "haarcascade_profileface.xml"))

        self.ultima_cara = None  # (fx, fy, fw, fh) en escala 240x135
        self.ttl_cara = 0
        self.tracks = {}
        self.next_id = 1
        self.frame_count = 0
        self.zona_escaneo = 0

    def _cargar_modelo_ia(self):
        if not os.path.exists(MODELO_ONNX):
            print("[IA] Descargando modelo neuronal de 21 puntos...", flush=True)
            tmp_path = MODELO_ONNX + ".tmp"
            for url in URLS_MODELO:
                try:
                    with urllib.request.urlopen(url, timeout=10) as resp, open(tmp_path, "wb") as out:
                        out.write(resp.read())
                    os.replace(tmp_path, MODELO_ONNX)
                    break
                except Exception:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

        if os.path.exists(MODELO_ONNX):
            return cv2.dnn.readNetFromONNX(MODELO_ONNX)
        return None

    def calibrar_piel(self, frame):
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2
        muestra = frame[cy - 30:cy + 30, cx - 30:cx + 30]

        ycrcb = cv2.cvtColor(muestra, cv2.COLOR_BGR2YCrCb)
        q20, q80 = np.percentile(ycrcb.reshape(-1, 3), [20, 80], axis=0)
        self.lower_ycrcb = np.array([0, max(0, q20[1] - 14), max(0, q20[2] - 14)], dtype=np.uint8)
        self.upper_ycrcb = np.array([255, min(255, q80[1] + 14), min(255, q80[2] + 14)], dtype=np.uint8)

        hsv = cv2.cvtColor(muestra, cv2.COLOR_BGR2HSV)
        qh20, qh80 = np.percentile(hsv.reshape(-1, 3), [20, 80], axis=0)
        self.lower_hsv = np.array([max(0, qh20[0] - 12), max(18, qh20[1] - 45), max(30, qh20[2] - 60)], dtype=np.uint8)
        self.upper_hsv = np.array([min(180, qh80[0] + 12), min(255, qh80[1] + 45), 255], dtype=np.uint8)
        self.calibrado = True

    def _en_zona_cabeza(self, pt_xy, w, h):
        if self.ultima_cara is None:
            return False
        fx, fy, fw, fh = self.ultima_cara
        sx, sy = w / 240.0, h / 135.0
        hx1 = (fx - fw * 0.35) * sx
        hx2 = (fx + fw * 1.35) * sx
        hy2 = (fy + fh * 1.45) * sy
        return (hx1 <= pt_xy[0] <= hx2) and (0.0 <= pt_xy[1] <= hy2)

    def _anatomia_valida(self, pts_21, w, h):
        if self._en_zona_cabeza(pts_21[9], w, h):
            return False
        palm = float(np.linalg.norm(pts_21[9] - pts_21[0]))
        if palm < 18.0 or palm > 340.0:
            return False
        ancho_nudillos = float(np.linalg.norm(pts_21[5] - pts_21[17]))
        ratio = ancho_nudillos / palm
        return 0.28 <= ratio <= 1.70

    def _inferir_21_puntos(self, frame, x1, y1, lado, conf_min=0.55):
        if self.net is None or lado < 36:
            return 0.0, None

        h, w, _ = frame.shape
        x2, y2 = x1 + lado, y1 + lado

        crop = np.zeros((lado, lado, 3), dtype=np.uint8)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        if sx2 <= sx1 or sy2 <= sy1:
            return 0.0, None

        crop[(sy1 - y1):(sy2 - y1), (sx1 - x1):(sx2 - x1)] = frame[sy1:sy2, sx1:sx2]

        img_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0)[np.newaxis, ...]

        self.net.setInput(blob)
        nombres = self.net.getUnconnectedOutLayersNames()
        salidas = self.net.forward(nombres)

        landmarks_raw = None
        conf = 0.0

        for nombre, out in zip(nombres, salidas):
            flat = out.reshape(-1)
            if flat.size == 63 and float(np.max(np.abs(flat))) > 3.0:
                landmarks_raw = flat.reshape(21, 3)
            elif flat.size == 1:
                if "conf" in nombre.lower() or conf == 0.0:
                    conf = float(flat[0])

        if landmarks_raw is None or conf < conf_min:
            return conf, None

        pts_21 = np.zeros((21, 2), dtype=np.float32)
        pts_21[:, 0] = x1 + (landmarks_raw[:, 0] / 224.0) * lado
        pts_21[:, 1] = y1 + (landmarks_raw[:, 1] / 224.0) * lado

        if not self._anatomia_valida(pts_21, w, h):
            return 0.0, None

        return conf, pts_21

    def _actualizar_mascara_cara(self, gray):
        if self.frame_count % 6 == 1:
            caras = []
            if not self.face_frontal.empty():
                f = self.face_frontal.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
                if len(f) > 0:
                    caras.extend(f)
            if not caras and not self.face_profile.empty():
                p = self.face_profile.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
                if len(p) > 0:
                    caras.extend(p)

            if caras:
                self.ultima_cara = max(caras, key=lambda c: c[2] * c[3])
                self.ttl_cara = 45
            elif self.ttl_cara > 0:
                self.ttl_cara -= 1
            else:
                self.ultima_cara = None
        elif self.ttl_cara > 0:
            self.ttl_cara -= 1

    def obtener_cara_normalizada(self):
        """Devuelve (fx, fy, fw, fh) normalizado [0..1] para que efectos.py proteja rostro y cabeza."""
        if self.ultima_cara is None:
            return None
        fx, fy, fw, fh = self.ultima_cara
        return (fx / 240.0, fy / 135.0, fw / 240.0, fh / 135.0)

    def _buscar_rois_nuevas(self, frame, excluir_tracks):
        h, w, _ = frame.shape
        pw, ph = 240, 135
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
        sx, sy = w / float(pw), h / float(ph)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self._actualizar_mascara_cara(gray)

        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        ycrcb_norm = cv2.merge([self.clahe.apply(y_ch), cr_ch, cb_ch])
        mask_ycrcb = cv2.inRange(ycrcb_norm, self.lower_ycrcb, self.upper_ycrcb)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        if self.calibrado:
            mask_hsv = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
        else:
            m1 = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
            m2 = cv2.inRange(hsv, np.array([165, 28, 45], dtype=np.uint8), np.array([180, 235, 255], dtype=np.uint8))
            mask_hsv = cv2.bitwise_or(m1, m2)

        mask_piel = cv2.bitwise_and(mask_ycrcb, mask_hsv)

        if self.prev_small_gray is None:
            self.prev_small_gray = gray.copy()
            mask_mov = np.zeros_like(gray)
        else:
            diff = cv2.absdiff(gray, self.prev_small_gray)
            self.prev_small_gray = gray.copy()
            mask_mov = (diff > 18).astype(np.uint8) * 255

        mask = cv2.bitwise_or(mask_piel, mask_mov)

        if self.ultima_cara is not None:
            fx, fy, fw, fh = self.ultima_cara
            mask[0:min(ph, int(fy + fh * 1.65)), max(0, int(fx - fw * 0.45)):min(pw, int(fx + fw * 1.45))] = 0

        for tr in excluir_tracks:
            rx1, ry1, lado = tr.obtener_roi_siguiente(w, h)
            mask[
                max(0, int(ry1 / sy)):min(ph, int((ry1 + lado) / sy)),
                max(0, int(rx1 / sx)):min(pw, int((rx1 + lado) / sx)),
            ] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_med, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidatos = [c for c in contours if 110 < cv2.contourArea(c) < (pw * ph * 0.32)]
        candidatos.sort(key=cv2.contourArea, reverse=True)

        rois = []
        for c in candidatos[:2]:
            bx, by, bw, bh = cv2.boundingRect(c)
            cx = (bx + bw * 0.5) * sx
            cy = (by + bh * 0.42) * sy
            lado = max(bw * sx, bh * sy) * 1.85
            lado = max(180.0, min(float(min(w, h)), lado))
            rois.append((int(round(cx - lado * 0.5)), int(round(cy - lado * 0.5)), int(round(lado))))

        if len(rois) == 0:
            lado_std = int(round(h * 0.55))
            zonas_std = [
                (int(w * 0.05), int(h * 0.22), lado_std),
                (int(w * 0.95) - lado_std, int(h * 0.22), lado_std),
                (int(w * 0.50) - lado_std // 2, int(h * 0.26), lado_std),
            ]
            rois.append(zonas_std[self.zona_escaneo % len(zonas_std)])
            self.zona_escaneo += 1

        return rois

    def procesar(self, frame):
        h, w, _ = frame.shape
        self.frame_count += 1

        ids_borrar = []
        for t_id, tr in list(self.tracks.items()):
            rx1, ry1, lado = tr.obtener_roi_siguiente(w, h)
            if self.mostrar_debug:
                cv2.rectangle(frame, (rx1, ry1), (rx1 + lado, ry1 + lado), (120, 120, 130), 1)

            _, pts_21 = self._inferir_21_puntos(frame, rx1, ry1, lado, conf_min=0.38)
            if pts_21 is not None:
                tr.actualizar(pts_21)
            else:
                tr.missing_frames += 1
                if tr.missing_frames > 12:
                    ids_borrar.append(t_id)

        for t_id in ids_borrar:
            del self.tracks[t_id]

        intervalo = 2 if len(self.tracks) < 2 else 8
        if len(self.tracks) < 2 and (self.frame_count % intervalo == 0):
            for rx1, ry1, lado in self._buscar_rois_nuevas(frame, list(self.tracks.values())):
                if len(self.tracks) >= 2:
                    break
                if self.mostrar_debug:
                    cv2.rectangle(frame, (rx1, ry1), (rx1 + lado, ry1 + lado), (80, 180, 255), 1)

                _, pts_21 = self._inferir_21_puntos(frame, rx1, ry1, lado, conf_min=0.58)
                if pts_21 is not None:
                    nuevo_centro = pts_21[9]
                    duplicado = any(
                        float(np.linalg.norm(nuevo_centro - tr.landmarks[9])) < 85.0
                        for tr in self.tracks.values()
                    )
                    if not duplicado:
                        nuevo_track = AIHandTrack(self.next_id, pts_21)
                        self.next_id += 1
                        self.tracks[nuevo_track.id] = nuevo_track

        resultados = []
        for tr in sorted(self.tracks.values(), key=lambda t: t.index_tip[0]):
            lm = tr.landmarks.astype(np.int32)
            ix, iy = tr.index_tip
            tx, ty = tr.thumb_tip

            for cadena in [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8)]:
                for a, b in zip(cadena[:-1], cadena[1:]):
                    cv2.line(frame, tuple(lm[a]), tuple(lm[b]), (205, 205, 215), 1, cv2.LINE_AA)

            if self.mostrar_debug:
                for p in lm:
                    cv2.circle(frame, tuple(p), 2, (255, 255, 255), -1)

            if tr.pinching:
                cv2.circle(frame, (ix, iy), 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), 16, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.line(frame, (tx, ty), (ix, iy), (225, 225, 235), 1, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), 10, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, (tx, ty), 4, (190, 190, 200), -1, cv2.LINE_AA)

            resultados.append({
                "id": tr.id,
                "indice": tr.index_tip,
                "pulgar": tr.thumb_tip,
                "pellizco": tr.pinching,
                "landmarks": lm,
            })

        return resultados