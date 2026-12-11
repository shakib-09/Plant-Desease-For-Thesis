# Plant Leaf Disease Detection & Advisory (local web app, CPU only)

Ensemble of ResNet50 + EfficientNetB4 + MobileNetV2 (PlantVillage, 38 classes) with Grad-CAM
explanations and treatment advice. No GPU needed.

## 1. Get the trained files from Kaggle
From your notebook's **Output** panel (`/kaggle/working`) download these two files and put them
in this folder, next to `app.py`:
- `ensemble.weights.h5`  (~180 MB)
- `class_names.json`

Folder should look like:
```
plant_app/
  app.py  model_def.py  gradcam.py  advisory.py  requirements.txt
  ensemble.weights.h5   class_names.json
```

## 2. Install (once)
Use **Python 3.11 or 3.12** (TensorFlow 2.20 does NOT support Python 3.14). Check with `python --version`.
In a terminal inside this folder:

**Windows**
```
py -3.12 -m venv venv      (or: py -3.11 -m venv venv)
venv\Scripts\activate
pip install -r requirements.txt
```
**macOS / Linux**
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
(Windows may also need the *Microsoft Visual C++ Redistributable*.)

## 3. Run
```
python app.py
```
Wait for "Model loaded and warmed up.", then open **http://127.0.0.1:7860** in your browser.

## Tips for your defense
- Start the app 5 minutes early and run one test image first.
- Untick **Show Grad-CAM heatmap** if the laptop feels slow; diagnosis becomes much faster.
- Keep a few test images ready (see `split_test.csv` from Kaggle) and record a backup screen video.
- Close other heavy programs; the app needs about 2-3 GB of RAM.

## Optional: temporary public link
`SHARE=1 python app.py` (Windows PowerShell: `$env:SHARE="1"; python app.py`) prints a
`gradio.live` link that works while the app is running.

## Troubleshooting
- **"No matching distribution found for tensorflow...":** your Python is too new (3.14). Install Python 3.12 from python.org, delete the `venv` folder and repeat step 2.
- **Weights fail to load / random predictions:** the architecture in `model_def.py` must match
  section 11 of the Kaggle notebook exactly. Send the error message for help.
- **`ModuleNotFoundError`:** activate the virtual environment, then re-run `pip install -r requirements.txt`.
- **Port busy:** close the other app, or run `GRADIO_SERVER_PORT=7861 python app.py`.
