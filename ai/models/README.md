# Моделі ONNX

# Моделі ONNX

Файли `.onnx` у Git не додаються (`.gitignore`: `ai/models/*.onnx`).

## ssd_mobilenet_v1_12.onnx
- Задача: виявлення об'єктів, набір даних COCO (90 класів).
- Джерело: https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_12.onnx
- Ліцензія: MIT.
- opset: 12.
- Вхід: uint8, 1 x H x W x 3, RGB.
- Вихід: рамки, класи, упевненість, кількість виявлень.
- SHA-256: b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058

## Завантаження
```
ZOO=https://github.com/onnx/models/raw/main/validated/vision
DIR=object_detection_segmentation/ssd-mobilenetv1/model
curl -L -o ai/models/ssd_mobilenet_v1_12.onnx $ZOO/$DIR/ssd_mobilenet_v1_12.onnx
python -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" \
  ai/models/ssd_mobilenet_v1_12.onnx
```

## Квантована версія
`ssd_mobilenet_v1_12_int8.onnx` створюється локально сценарієм `ai/quantize.py` (статичне квантування, формат QDQ, лише згортки) і в Git також не додається.

## Класи
Клас "виріб" (пакет кави) відсутній у наборі COCO. Використовується клас COCO id 44 (bottle) - єдиний, який модель знаходить на кадрах власного відео (проба на 30 кадрах, `docs/inference.md`, розділ "Модель"). Це клас-замінник: модель бачить лише виріб у вікні контролю, обмеження точності названо в `docs/inference.md`, розділ "Точність".