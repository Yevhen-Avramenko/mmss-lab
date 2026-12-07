"""Конвеєр "декодування - перетворення - кодування" і вимірювання якості.

Запуск з кореня репозиторію: python pipeline/pipeline.py
Вхід:  data/source.mp4
Вихід: data/reference.mkv, data/out/*.mp4, results/encoding.csv, results/people.csv
"""
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, "ai")  # модуль ai/detect.py
from detect import ZONE, Detector  # noqa: E402

SRC = Path("data/source.mp4")
REF = Path("data/reference.mkv")  # еталон: перетворені кадри без втрат
OUT = Path("data/out")
CSV_FILE = Path("results/encoding.csv")

# Параметри перетворення - камера AOI над зоною контролю конвеєра
WIDTH, HEIGHT, FPS = 1280, 720, 30
SECONDS = 20                       # тривалість фрагмента для порівняння, с
DEPTH = 24                         # біт на піксель нестисненого кадру (BGR)
os.environ.setdefault("SVT_LOG", "1")  # без службових повідомлень SVT-AV1

# Алгоритмічні варіанти: назва, кодек, цільовий бітрейт
VARIANTS = [
    ("h264_1000k", "h264", "1000k"),
    ("h264_2000k", "h264", "2000k"),
    ("av1_1000k", "av1", "1000k"),
    ("av1_2000k", "av1", "2000k"),
]


MODEL, THREADS = "int8", 1     # після кроку 4 - варіант з ADR-0007
ANALYSIS_FPS = 10                 # f_a, кадр/с: бюджет 1/f_a = 100 мс = L_обр (NFR-01)
DETECTOR = Detector(MODEL, THREADS)
state = {"boxes": [], "rows": []}  # останній результат і журнал


def process(frame, t):
    """Виявлення виробів у зоні контролю (ЛР 4) на кадрі з камери, кадрування
    до зони контролю (ЛР 2) і накладання рамок та мітки часу."""
    h, w = frame.shape[:2]
    if round(t * FPS) % (FPS // ANALYSIS_FPS) == 0:    # кадр аналізу
        start = time.perf_counter()
        state["boxes"] = DETECTOR(frame)               # частки вихідного кадру
        state["rows"].append((f"{t:.2f}", len(state["boxes"]),
                              round(1000 * (time.perf_counter() - start))))
    x0, x1 = int(w * 0.12), int(w * 0.87)
    y0, y1 = int(h * 0.12), int(h * 0.87)
    frame = cv2.resize(frame[y0:y1, x0:x1], (w, h),
                       interpolation=cv2.INTER_LINEAR)

    def at(fx, fy):      # частки вихідного кадру -> піксель кадрованого
        return int((fx - 0.12) / 0.75 * w), int((fy - 0.12) / 0.75 * h)

    zx0, zy0, zx1, zy1 = ZONE                           # зона контролю
    cv2.rectangle(frame, at(zx0, zy0), at(zx1, zy1), (0, 0, 255), 2)
    for by0, bx0, by1, bx1 in state["boxes"]:           # рамки - між аналізами
        cv2.rectangle(frame, at(bx0, by0), at(bx1, by1), (0, 255, 0), 2)
    cv2.putText(frame, f"{t:6.2f} s  items: {len(state['boxes'])}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255),
                2, cv2.LINE_AA)
    return frame


def transform():
    """Декодування (OpenCV) - перетворення - еталон без втрат (FFmpeg)."""
    cap = cv2.VideoCapture(str(SRC))
    if not cap.isOpened():
        raise SystemExit(f"Не вдалося відкрити {SRC}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps < FPS:
        raise SystemExit(f"FPS = {FPS} більша за частоту джерела {src_fps}")
    step = src_fps / FPS
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", str(REF)],
        stdin=subprocess.PIPE)
    index, frames, next_index = 0, 0, 0.0
    while frames < SECONDS * FPS:
        ok, frame = cap.read()                    # декодування
        if not ok:
            break
        index += 1
        if index - 1 < next_index:                # зменшення частоти кадрів
            continue
        next_index += step
        frame = cv2.resize(frame, (WIDTH, HEIGHT),
                            interpolation=cv2.INTER_AREA)
        writer.stdin.write(process(frame, frames / FPS).tobytes())
        frames += 1
    cap.release()
    writer.stdin.close()
    writer.wait()
    return frames


def av1_encoder():
    """Обирає наявний кодер AV1: SVT-AV1, а якщо його немає - libaom."""
    names = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                            capture_output=True, text=True).stdout
    if "libsvtav1" in names:
        return ["-c:v", "libsvtav1", "-preset", "8"]
    if "libaom-av1" in names:
        return ["-c:v", "libaom-av1", "-cpu-used", "6", "-row-mt", "1"]
    raise SystemExit("У збірці FFmpeg немає кодера AV1")


def encode(codec, bitrate, out):
    """Кодування еталона одним варіантом; повертає час кодування, с."""
    args = (["-c:v", "libx264", "-preset", "medium"] if codec == "h264"
             else av1_encoder())
    start = time.perf_counter()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(REF),
                    *args, "-b:v", bitrate, "-an", str(out)], check=True)
    return time.perf_counter() - start


def quality(out):
    """PSNR (дБ) і SSIM закодованого файлу відносно еталона засобами FFmpeg."""
    result = {}
    for name, pattern in (("psnr", r"average:(\S+)"), ("ssim", r"All:(\S+)")):
        cmd = ["ffmpeg", "-hide_banner", "-i", str(out), "-i", str(REF),
               "-lavfi", name, "-f", "null", "-"]
        log = subprocess.run(cmd, capture_output=True, text=True).stderr
        result[name] = float(re.findall(pattern, log)[-1])
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    frames = transform()
    with open("results/people.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [("t_s", "people", "frame_ms")] + state["rows"])
    duration = frames / FPS
    raw_kbps = WIDTH * HEIGHT * FPS * DEPTH / 1000
    print(f"Еталон: {frames} кадрів, {duration:.1f} с, "
          f"{WIDTH}x{HEIGHT}, {FPS} кадр/с")
    rows = []
    for name, codec, bitrate in VARIANTS:
        out = OUT / f"{name}.mp4"
        seconds = encode(codec, bitrate, out)
        size = out.stat().st_size
        kbps = size * 8 / duration / 1000
        q = quality(out)
        rows.append({
            "variant": name, "codec": codec,
            "target_kbps": int(bitrate[:-1]), "size_kb": round(size / 1024),
            "actual_kbps": round(kbps), "compression": round(raw_kbps / kbps),
            "encode_s": round(seconds, 1), "psnr_db": round(q["psnr"], 2),
            "ssim": round(q["ssim"], 4)})
        print(rows[-1])
    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Результати: {CSV_FILE}")


if __name__ == "__main__":
    main()
