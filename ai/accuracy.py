"""Точність підрахунку виробів на розмічених кадрах власного відео.

Запуск з кореня репозиторію: python ai/accuracy.py
Перший запуск зберігає кадри в data/eval/ і шаблон results/labels.csv;
після ручної розмітки другий запуск записує results/accuracy.csv.
"""
import csv
import os

import cv2

from detect import MODELS, ZONE, Detector, sample

FRAMES = 30                  # кадрів для перевірки
TOLERANCE = 1                # допустима похибка підрахунку, одиниць
LABELS, OUT = "results/labels.csv", "results/accuracy.csv"

frames = sample(FRAMES)
if not os.path.exists(LABELS):
    frames = [f.copy() for f in frames]   # рамка малюється лише на копіях
    os.makedirs("data/eval", exist_ok=True)
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = ZONE        # червона рамка - зона контролю
        cv2.rectangle(frame, (int(w * x0), int(h * y0)),
                      (int(w * x1), int(h * y1)), (0, 0, 255), 3)
        cv2.imwrite(f"data/eval/{i:02d}.jpg", frame)
    with open(LABELS, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [["frame", "people"]] + [[f"{i:02d}", ""] for i in range(FRAMES)])
    raise SystemExit(f"Впишіть кількість виробів на кожному кадрі в {LABELS}")

with open(LABELS, encoding="utf-8") as f:
    truth = [int(r["people"]) for r in csv.DictReader(f)]
counts = {v: [len(Detector(v)(fr)) for fr in frames] for v in MODELS}
rows = []
for variant, found in counts.items():
    err = [abs(n - t) for n, t in zip(found, truth)]
    same = [n == r for n, r in zip(found, counts["float32"])]
    rows.append({
        "model": variant, "frames": len(truth),
        "acc": round(sum(e <= TOLERANCE for e in err) / len(err), 3),
        "exact": round(sum(e == 0 for e in err) / len(err), 3),  # точний збіг
        "mae": round(sum(err) / len(err), 2),             # середня похибка
        "agree_f32": round(sum(same) / len(same), 3)})     # збіг із float32
    print(rows[-1])
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
