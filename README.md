# FaceQC — контроль качества изображения лица

Учебная программа обнаруживает лица с помощью YuNet, рассчитывает показатели качества и объясняет решение. Личность человека программа не устанавливает. Обработка выполняется локально.

## Запуск в Windows

Используйте Python 3.12 x64 с поддержкой Tkinter. Выполните команды из корня проекта в PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
.\start.cmd
~~~

Для повторного запуска откройте start.cmd. В окне появится портрет Грейс Хоппер. Откройте datasets/photos/Hopper_blur.jpg в том же профиле и сравните резкость. Для проверки своего файла нажмите «Открыть изображение».

## Командная строка и тесты

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py module/tests/test_faceqc.py
& $py module/tests/test_photos.py
& $py module/cli.py datasets/photos/Collins.jpg --profile registration --json report.json
& $py module/cli.py --dir datasets/photos --profile preview --csv preview.csv
& $py module/cli.py --dir datasets/photos --profile registration --csv registration.csv
~~~

В results/photos.csv и results/reg26.csv сохранены результаты двух профилей. Время обработки зависит от компьютера. Шесть кадров получены из двух портретов. Это демонстрация реакции на искажения. Для повторной подготовки копий запустите prepare_photos.py из корня проекта.

## Воспроизведение исходного эксперимента

В datasets/images находятся 150 синтетических изображений, в datasets/labels.csv — их разметка. Сценарий datasets/make_dataset.py создаёт этот набор заново. Для проверки готовых изображений достаточно выполнить команды ниже.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$env:FACEQC_LEGACY = "1"
try {
    & $py module/evaluate_dataset.py --labels datasets/labels.csv --split test --out local-results
} finally {
    Remove-Item Env:FACEQC_LEGACY
}
~~~

В results/results.csv приведены 75 решений, а в results/summary.json записаны результаты исходной версии на 75 тестовых примерах. Точность 94,67 % относится только к этому испытанию. Для фотографий используется другой детектор.

## Источники

- [YuNet, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), модель face_detection_yunet_2023mar.onnx сохранена под именем yunet.onnx. [Лицензия модели MIT](module/faceqc/YUNET_LICENSE).
- [Айлин Коллинз, NASA, коллекция scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
- [Грейс Хоппер, коллекция Matplotlib](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg).
