"""Виявлення виробів у зоні контролю: модель SSD-MobileNet v1 в ONNX Runtime.

Запуск з кореня репозиторію: python ai/detect.py   (перевірка моделі)
"""
import cv2
import numpy as np
import onnxruntime as ort

SRC = "data/source.mp4"
MODELS = {"float32": "ai/models/ssd_mobilenet_v1_12.onnx",
          "int8": "ai/models/ssd_mobilenet_v1_12_int8.onnx"}
SIZE = 300              # сторона входу моделі, пікселів
# Клас "виріб" відсутній у наборі COCO. CLASS_ID - клас COCO, який модель
# найстабільніше знаходить на ВАШИХ кадрах (визначається пробою, крок 1;
# обмеження - docs/inference.md, розділ "Точність").
CLASS_ID = 44
THRESHOLD = 0.3          # поріг упевненості - підберіть на своїх кадрах
# Зона контролю - вікно в середині стрічки, де виріб проходить перевірку:
# x0, y0, x1, y1 у частках кадру. Модель бачить лише це вікно, і саме в ньому
# ручна розмітка рахує вироби (docs/inference.md, розділ "Точність").
ZONE = (0.25, 0.20, 0.55, 0.85)


def zone(frame):
    """Вікно контролю: вирізка з кадру за ZONE."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = ZONE
    return frame[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]


def to_frame(box):
    """Рамка (y0, x0, y1, x1) у частках вікна -> у частках всього кадру."""
    x0, y0, x1, y1 = ZONE
    by0, bx0, by1, bx1 = box
    return (y0 + by0 * (y1 - y0), x0 + bx0 * (x1 - x0),
            y0 + by1 * (y1 - y0), x0 + bx1 * (x1 - x0))


class Detector:
    """Три етапи кадру аналізу: pre (t_пд), infer (t_м), post (t_пс)."""

    def __init__(self, variant="float32", threads=0):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads   # 0 - усі фізичні ядра
        self.sess = ort.InferenceSession(
            MODELS[variant], so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def pre(self, frame, crop=True):
        """Кадр BGR -> вирізка зони -> тензор uint8 1 x 300 x 300 x 3 (RGB).
        crop=False - кадр уже вирізано (так робить сервер у bench.py)."""
        if crop:
            frame = zone(frame)
        small = cv2.resize(frame, (SIZE, SIZE),
                            interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[np.newaxis]

    def infer(self, x):
        """Виведення: рамки, класи, упевненість, кількість виявлень."""
        return self.sess.run(None, {self.name: x})

    def post(self, out):
        """Рамки виробів (y0, x0, y1, x1 - частки кадру) понад поріг."""
        boxes, classes, scores = out[0][0], out[1][0], out[2][0]
        keep = (classes == CLASS_ID) & (scores >= THRESHOLD)
        return boxes[keep].tolist()      # частки вікна, не кадру

    def __call__(self, frame):
        """Рамки виробів у частках всього кадру."""
        return [to_frame(b) for b in self.post(self.infer(self.pre(frame)))]


def sample(count, shift=0.0):
    """count кадрів, рівномірно розподілених по відео; shift - зсув, 0..1."""
    cap = cv2.VideoCapture(SRC)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + shift) * total / count))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


if __name__ == "__main__":
    det = Detector()
    for t in det.sess.get_inputs() + det.sess.get_outputs():
        print(t.name, t.shape, t.type)
    print("Виробів у кадрах:", [len(det(f)) for f in sample(10)])
