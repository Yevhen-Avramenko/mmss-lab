# mmss-lab - Система контролю якості на виробничій лінії

Лабораторні роботи 1-4 з дисципліни «Архітектури мультимедійних та смартсистем» (КПІ ім. Ігоря Сікорського). Репозиторій - одна комплексна робота: від архітектурного опису (ЛР 1) до конвеєра з моделлю на периферії (ЛР 4).

## Про систему
Камера оптичної інспекції (AOI) виявляє дефекти виробів у реальному часі, акселерометр контролює вібрацію конвеєрного вузла, енкодер відстежує швидкість стрічки. Система керує пневматичним відбраковувачем і аварійною зупинкою конвеєра, а також надає оператору, інженеру якості та інженеру з обслуговування відповідну аналітику. Докладніше - у [docs/requirements.md](docs/requirements.md). Підсумковий архітектурний опис - [docs/architecture.md](docs/architecture.md).

## Структура репозиторію
```
mmss-lab/
├── README.md
├── ai/                    # ЛР 4: модель ONNX (detect, quantize, bench, accuracy, summary)
├── pipeline/              # ЛР 2, ЛР 4: конвеєр decode - transform - encode
├── stream/                # ЛР 2: HLS-драбина, плеєр
├── smart/                 # ЛР 3: сенсори, брокери, шлюз, підписник, навантаження
├── results/               # числа: encoding, qoe, load, inference, accuracy, placement
└── docs/
    ├── requirements.md, quality-scenarios.md   # ЛР 1
    ├── pipeline.md, qoe.md                     # ЛР 2
    ├── telemetry.md, deployment.md             # ЛР 3
    ├── inference.md                            # ЛР 4, заняття 1
    ├── architecture.md                         # ЛР 4, заняття 2: підсумковий опис
    ├── adr/                                    # 0001-0007
    └── diagrams/                               # context, components, deployment (.mmd і .svg)
```
Відео, кадри, бази даних і файли моделей у репозиторій не додаються (`.gitignore`: `data/`, `ai/models/*.onnx`, сегменти потоку).

## Встановлення
Потрібні Python 3.12 або новіший, FFmpeg, Docker з Docker Compose, Git. У Windows команди виконують у Git Bash.
```
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install -r pipeline/requirements.txt
pip install -r ai/requirements.txt
pip install paho-mqtt==2.1.0 matplotlib
```
Відео `data/source.mp4` - [Pexels 6444196](https://www.pexels.com/video/6444196/), підготовка описана в `docs/pipeline.md`.

Модель ONNX (файл у Git не додається, джерело, ліцензія й SHA-256 - `ai/models/README.md`):
```
ZOO=https://github.com/onnx/models/raw/main/validated/vision
DIR=object_detection_segmentation/ssd-mobilenetv1/model
curl -L -o ai/models/ssd_mobilenet_v1_12.onnx $ZOO/$DIR/ssd_mobilenet_v1_12.onnx
```

## Запуск складників
Усі команди - з кореня репозиторію, у середовищі `.venv`.

**ЛР 2 - конвеєр і потокове передавання**
```
python pipeline/pipeline.py             # еталон, 4 варіанти кодування, results/encoding.csv
bash stream/package.sh                  # HLS-драбина 720/480/360p
cd stream && python -m http.server 8000 # плеєр: http://localhost:8000/player.html
```

**ЛР 3 - канал телеметрії, розгортання edge-cloud**
```
export COMPOSE_FILE=smart/docker-compose.yml
docker compose up -d --build            # edge: брокер, сенсори, шлюз; cloud: брокер, підписник
docker compose exec -T collector python stats.py
bash smart/loadtest.sh && python smart/plot.py   # results/load.csv, results/latency.png
```

**ЛР 4 - модель на периферії**
```
python ai/detect.py                     # перевірка моделі
python ai/quantize.py                   # float32 -> int8
python pipeline/pipeline.py             # конвеєр з моделлю, results/people.csv
export EDGE_THREADS=1 UPLINK_KBPS=1000 RTT_MS=20
python ai/bench.py edge float32         # також edge int8, server float32, server int8
python ai/accuracy.py                   # results/accuracy.csv (після розмітки results/labels.csv)
python ai/summary.py                    # results/placement.csv
```
Файл `results/encoding.csv` виміряно в ЛР 2 до додавання рамок моделі; повторний запуск конвеєра його перезаписує.
