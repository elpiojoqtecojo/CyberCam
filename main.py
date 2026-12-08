import cv2
import numpy as np
import time
import ctypes
from gestos import DetectorGestos
from efectos import ZonaEfecto

try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass


KERNEL_NITIDEZ = np.array([
    [0.0, -0.35, 0.0],
    [-0.35, 2.40, -0.35],
    [0.0, -0.35, 0.0],
], dtype=np.float32)


def abrir_camara():
    opciones = [("DirectShow", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("Default", cv2.CAP_ANY)]
    for _, backend in opciones:
        cap = cv2.VideoCapture(0, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(0)
        if not cap.isOpened():
            continue

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        cap.set(cv2.CAP_PROP_FPS, 60)

        for _ in range(20):
            ret, frame = cap.read()
            if ret and frame is not None and np.mean(frame) > 4.0:
                return cap
            time.sleep(0.03)
        cap.release()
    return None


def dibujar_hud_minimal(frame, modo_actual, zona_activa, debug_activo, estado_texto, fps):
    h, w, _ = frame.shape
    botones = []

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (14, 14, 18), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    modos = [("sandevistan", "[1] Sandevistan"), ("termico", "[2] Termico"), ("comic", "[3] Comic")]
    x_pos = 14
    for clave, texto in modos:
        ancho = 140 if clave == "sandevistan" else 108
        activo = (modo_actual == clave)
        color_borde = (255, 255, 255) if activo else (80, 80, 90)
        color_texto = (255, 255, 255) if activo else (165, 165, 175)
        cv2.rectangle(frame, (x_pos, 8), (x_pos + ancho, 36), color_borde, 2 if activo else 1)
        cv2.putText(frame, texto, (x_pos + 9, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color_texto, 1, cv2.LINE_AA)
        botones.append((x_pos, 8, x_pos + ancho, 36, clave))
        x_pos += ancho + 6

    if zona_activa is None:
        etiqueta_estado = "SIN CUADRO"
        col_estado = (130, 130, 145)
    elif zona_activa.fijada:
        etiqueta_estado = "FIJADO"
        col_estado = (255, 255, 255)
    else:
        etiqueta_estado = "AJUSTANDO"
        col_estado = (190, 190, 205)

    cv2.putText(frame, f"[{etiqueta_estado}]", (x_pos + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col_estado, 1, cv2.LINE_AA)

    acciones = [
        ("calibrar", "[K] Piel", 80, False),
        ("debug", "[D] Vision", 90, debug_activo),
        ("borrar", "[C] Borrar", 94, False),
        ("full", "[F] Full", 76, False),
        ("salir", "[Q] Salir", 80, False),
    ]
    x_der = w - 14
    for accion, texto, ancho, resaltado in reversed(acciones):
        x1 = x_der - ancho
        borde = (255, 255, 255) if resaltado else (80, 80, 90)
        txt = (255, 255, 255) if resaltado else (200, 200, 210)
        cv2.rectangle(frame, (x1, 8), (x_der, 36), borde, 2 if resaltado else 1)
        cv2.putText(frame, texto, (x1 + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.41, txt, 1, cv2.LINE_AA)
        botones.append((x1, 8, x_der, 36, accion))
        x_der = x1 - 6

    cv2.putText(frame, estado_texto, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{int(fps)} FPS", (w - 78, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 180), 1, cv2.LINE_AA)
    return botones


def main():
    cap = abrir_camara()
    if cap is None:
        print("Error: No se pudo abrir la webcam.", flush=True)
        return

    detector = DetectorGestos()
    ventana = "CyberCam Studio"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ventana, 1280, 720)
    pantalla_completa = False

    zona_activa = None
    frames_doble_pinch = 0
    cooldown_bloqueo = 0

    estado = {
        "modo": "sandevistan",
        "mostrar_hud": True,
        "salir": False,
        "botones": [],
        "toggle_full": False,
        "cuenta_calibrar": 0,
    }

    def cambiar_modo(nuevo_modo):
        estado["modo"] = nuevo_modo
        if zona_activa is not None:
            zona_activa.modo = nuevo_modo

    def al_hacer_clic(event, x, y, flags, param):
        nonlocal zona_activa
        if event == cv2.EVENT_LBUTTONDOWN and estado["mostrar_hud"]:
            for (bx1, by1, bx2, by2, accion) in estado["botones"]:
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    if accion in ("sandevistan", "termico", "comic"):
                        cambiar_modo(accion)
                    elif accion == "calibrar":
                        estado["cuenta_calibrar"] = 35
                    elif accion == "debug":
                        detector.mostrar_debug = not detector.mostrar_debug
                    elif accion == "borrar":
                        zona_activa = None
                    elif accion == "full":
                        estado["toggle_full"] = True
                    elif accion == "salir":
                        estado["salir"] = True

    cv2.setMouseCallback(ventana, al_hacer_clic)

    primer_frame = True
    fallos_camara = 0
    t_prev = time.perf_counter()
    fps_suave = 30.0

    while not estado["salir"]:
        ret, frame = cap.read()
        if not ret or frame is None:
            fallos_camara += 1
            if fallos_camara > 25:
                cap.release()
                cap = abrir_camara()
                fallos_camara = 0
                if cap is None:
                    break
            continue
        fallos_camara = 0

        t_now = time.perf_counter()
        fps_inst = 1.0 / max(1e-4, t_now - t_prev)
        fps_suave = fps_suave * 0.85 + fps_inst * 0.15
        t_prev = t_now

        if frame.shape[1] != 960 or frame.shape[0] != 540:
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
        frame = cv2.flip(frame, 1)

        frame = cv2.filter2D(frame, -1, KERNEL_NITIDEZ)
        h, w, _ = frame.shape

        if cooldown_bloqueo > 0:
            cooldown_bloqueo -= 1

        if estado["cuenta_calibrar"] > 0:
            estado["cuenta_calibrar"] -= 1
            cv2.rectangle(frame, (w // 2 - 35, h // 2 - 35), (w // 2 + 35, h // 2 + 35), (255, 255, 255), 2)
            if estado["cuenta_calibrar"] == 0:
                detector.calibrar_piel(frame)

        frame_limpio = frame.copy()
        manos = detector.procesar(frame)
        cara_norm = detector.obtener_cara_normalizada()

        # Congelamos coordenadas en cuanto empiezas a pellizcar para que no se mueva mientras cierras la otra mano
        alguna_pellizcando = any(m["pellizco"] for m in manos)
        ambas_pellizcando = (len(manos) >= 2 and manos[0]["pellizco"] and manos[1]["pellizco"])

        if len(manos) >= 2 and (zona_activa is None or not zona_activa.fijada) and not alguna_pellizcando:
            p1 = manos[0]["indice"]
            p2 = manos[1]["indice"]
            if zona_activa is None:
                zona_activa = ZonaEfecto(p1[0], p1[1], p2[0], p2[1], modo=estado["modo"])
            else:
                zona_activa.actualizar_coords(p1[0], p1[1], p2[0], p2[1])

        if zona_activa is not None and ambas_pellizcando and cooldown_bloqueo == 0:
            frames_doble_pinch += 1
            if frames_doble_pinch >= 2:
                zona_activa.fijada = not zona_activa.fijada
                zona_activa.flash_bloqueo = 8
                if zona_activa.fijada:
                    zona_activa.iniciar_sesion_sandevistan(frame_limpio, manos=manos, cara_norm=cara_norm)
                cooldown_bloqueo = 20
                frames_doble_pinch = 0
        else:
            frames_doble_pinch = 0

        if zona_activa is None:
            estado_texto = "Levanta ambos dedos indices para abrir el cuadro blanco"
        elif not zona_activa.fijada:
            estado_texto = "Esquinas en tus indices | Pellizca AMBAS manos para fijar"
        else:
            estado_texto = "Cuadro FIJADO | [C] Borrar cuadro | Pellizca AMBAS manos para reajustar"

        if estado["cuenta_calibrar"] > 0:
            estado_texto = "Pon la palma en el cuadro central para calibrar..."

        if zona_activa is not None:
            x1, y1 = max(0, zona_activa.x1), max(0, zona_activa.y1)
            x2, y2 = min(w, zona_activa.x2), min(h, zona_activa.y2)
            frame_efecto = zona_activa.aplicar(frame_limpio, manos=manos, cara_norm=cara_norm)
            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                frame[y1:y2, x1:x2] = frame_efecto[y1:y2, x1:x2]
                grosor = 4 if zona_activa.flash_bloqueo > 0 else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), grosor, cv2.LINE_AA)

        if estado["mostrar_hud"]:
            estado["botones"] = dibujar_hud_minimal(
                frame, estado["modo"], zona_activa, detector.mostrar_debug, estado_texto, fps_suave
            )

        cv2.imshow(ventana, frame)

        if primer_frame:
            cv2.setWindowProperty(ventana, cv2.WND_PROP_TOPMOST, 1)
            cv2.waitKey(1)
            cv2.setWindowProperty(ventana, cv2.WND_PROP_TOPMOST, 0)
            primer_frame = False

        if estado["toggle_full"]:
            estado["toggle_full"] = False
            pantalla_completa = not pantalla_completa
            prop = cv2.WINDOW_FULLSCREEN if pantalla_completa else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(ventana, cv2.WND_PROP_FULLSCREEN, prop)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord('q'), 27):
            break
        elif tecla == ord('c'):
            zona_activa = None
        elif tecla == ord('d'):
            detector.mostrar_debug = not detector.mostrar_debug
        elif tecla == ord('h'):
            estado["mostrar_hud"] = not estado["mostrar_hud"]
        elif tecla == ord('k'):
            estado["cuenta_calibrar"] = 35
        elif tecla == ord('f'):
            estado["toggle_full"] = True
        elif tecla == ord('1'):
            cambiar_modo("sandevistan")
        elif tecla == ord('2'):
            cambiar_modo("termico")
        elif tecla == ord('3'):
            cambiar_modo("comic")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()