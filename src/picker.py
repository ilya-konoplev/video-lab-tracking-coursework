"""Общий интерактивный выбор точек на кадре — схема «клик-зум-клик».

Работает на тачпаде (без колёсика и стрелок). На каждую точку — два клика:
грубый (приближает) и точный (ставит точку). Используется и для 4 углов листа
(a4_sheet), и для 2 концов эталонного отрезка (ruler_2point).
"""
from __future__ import annotations

import cv2
import numpy as np


def pick_points(video: str, n: int, labels: list[str]) -> list[tuple[float, float]]:
    """Открыть первый кадр видео и собрать n точек. Возвращает координаты
    в пикселях ОРИГИНАЛА (список длиной n или пустой, если отменено)."""
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"не удалось прочитать кадр из {video}")
        return []

    H, W = frame.shape[:2]
    WIN_H = 1000
    WIN_W = int(round(W / H * WIN_H))

    pts: list[tuple[float, float]] = []
    st = {"crop": (0, 0, W, H), "pending": None, "half": 90, "cursor": (0.0, 0.0)}

    def to_full(sx, sy):
        x0, y0, x1, y1 = st["crop"]
        return x0 + sx * (x1 - x0) / WIN_W, y0 + sy * (y1 - y0) / WIN_H

    def to_screen(fx, fy):
        x0, y0, x1, y1 = st["crop"]
        return (int(round((fx - x0) * WIN_W / (x1 - x0))),
                int(round((fy - y0) * WIN_H / (y1 - y0))))

    def on_mouse(event, x, y, flags, param):
        fx, fy = to_full(x, y)
        st["cursor"] = (fx, fy)
        if event == cv2.EVENT_LBUTTONDOWN:
            if st["pending"] is None and len(pts) < n:
                st["pending"] = (fx, fy)          # грубо -> приблизить
            elif st["pending"] is not None:
                pts.append((fx, fy))              # точно -> зафиксировать
                st["pending"] = None
                print(f"точка {len(pts)} ({labels[len(pts)-1]}): x={fx:.1f}, y={fy:.1f}")

    win = "клик грубо -> приблизит -> клик точно | +/- зона  u отмена  s готово  q выход"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    saved = False
    while True:
        if st["pending"] is None:
            rect = (0, 0, W, H)
        else:
            z = st["half"]
            cx, cy = st["pending"]
            x0 = int(np.clip(cx - z, 0, max(0, W - 2 * z)))
            y0 = int(np.clip(cy - z, 0, max(0, H - 2 * z)))
            rect = (x0, y0, min(W, x0 + 2 * z), min(H, y0 + 2 * z))
        st["crop"] = rect
        x0, y0, x1, y1 = rect
        interp = cv2.INTER_NEAREST if (x1 - x0) < W / 2 else cv2.INTER_LINEAR
        vis = cv2.resize(frame[y0:y1, x0:x1], (WIN_W, WIN_H), interpolation=interp)

        for i, (fx, fy) in enumerate(pts):
            if x0 <= fx <= x1 and y0 <= fy <= y1:
                p = to_screen(fx, fy)
                cv2.drawMarker(vis, p, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(vis, str(i + 1), (p[0] + 8, p[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(pts) >= 2 and st["pending"] is None:
            closed = len(pts) == 4
            cv2.polylines(vis, [np.array([to_screen(*p) for p in pts], np.int32)],
                          closed, (255, 0, 0), 1)
        if st["pending"] is not None:                     # прицел
            sx, sy = to_screen(*st["cursor"])
            cv2.line(vis, (sx, 0), (sx, WIN_H), (0, 255, 0), 1)
            cv2.line(vis, (0, sy), (WIN_W, sy), (0, 255, 0), 1)

        k = len(pts)
        if st["pending"] is None:
            hint = (f"кликни ГРУБО рядом с точкой {k+1}: {labels[k]}"
                    if k < n else f"{n} точек есть -> 's' готово")
        else:
            hint = f"кликни ТОЧНО: {labels[k]}   (+/- размер зоны)"
        cv2.putText(vis, hint, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.imshow(win, vis)

        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            break
        elif key in (ord("+"), ord("=")):
            st["half"] = max(30, st["half"] - 25)
        elif key == ord("-"):
            st["half"] = min(min(W, H) // 2, st["half"] + 25)
        elif key == ord("u"):
            if st["pending"] is not None:
                st["pending"] = None
            elif pts:
                pts.pop()
        elif key == ord("r"):
            pts.clear(); st["pending"] = None; print("сброс")
        elif key == ord("s"):
            if len(pts) != n:
                print(f"нужно ровно {n} точек"); continue
            saved = True
            break
    cv2.destroyAllWindows()
    return pts if saved else []
