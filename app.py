"""Plant Leaf Disease Detection & Advisory — Gradio web app (runs fine on CPU)."""
import json, os
import numpy as np
import tensorflow as tf
import gradio as gr

from model_def import load_ensemble, IMG_SIZE
from advisory import advice_for, split_label, DISCLAIMER
from gradcam import explain, overlay

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ASSETS = os.environ.get("PLANT_ASSETS", HERE)      # folder holding ensemble.weights.h5 + class_names.json
CLASS_NAMES = json.load(open(os.path.join(ASSETS, "class_names.json")))
ENS = load_ensemble(len(CLASS_NAMES), os.path.join(ASSETS, "ensemble.weights.h5"))
LOW_CONF = 0.70

# Warm-up so the first real diagnosis is not slow
explain(ENS, np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32"))
print("Model loaded and warmed up.")


def pretty(label):
    crop, disease = split_label(label)
    return f"{crop} — {disease}"


def predict(pil_img, show_heatmap=True):
    if pil_img is None:
        return None, None, "Please upload a clear photo of a single leaf."
    arr = np.asarray(pil_img.convert("RGB"), dtype="float32")
    x = tf.image.resize(arr[None], (IMG_SIZE, IMG_SIZE))        # same resize as in training

    if show_heatmap:
        probs, cam = explain(ENS, x)                            # slower: forward + backward pass
        heat = overlay(x[0].numpy().astype("uint8"), cam)
    else:
        probs = ENS.full(x, training=False).numpy()[0]          # fast: forward pass only
        heat = None

    order = probs.argsort()[::-1][:3]
    top3 = {pretty(CLASS_NAMES[i]): float(probs[i]) for i in order}
    crop, disease, tip = advice_for(CLASS_NAMES[order[0]])
    conf = float(probs[order[0]])

    md = f"### {crop} — {disease}\n**Confidence:** {conf:.1%}\n\n**Advice:** {tip}\n\n"
    if conf < LOW_CONF:
        md += ("⚠️ **Low confidence.** Retake the photo (one leaf, good light, plain background) "
               "or ask an agricultural expert.\n\n")
    md += f"*{DISCLAIMER}*"
    return top3, heat, md


with gr.Blocks(title="Plant Leaf Disease Detection") as demo:
    gr.Markdown("# 🌿 Plant Leaf Disease Detection & Advisory\n"
                "Ensemble of ResNet50 + EfficientNetB4 + MobileNetV2 trained on PlantVillage "
                "(38 classes). Upload a leaf photo to get a diagnosis, a heatmap of where the model "
                "looked, and treatment advice.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Leaf image")
            heat_chk = gr.Checkbox(value=True, label="Show Grad-CAM heatmap (slower on CPU)")
            btn = gr.Button("Diagnose", variant="primary")
        with gr.Column():
            lab = gr.Label(num_top_classes=3, label="Top predictions")
            cam_out = gr.Image(label="Grad-CAM: regions that influenced the decision")
    advice = gr.Markdown()
    gr.Markdown("**Limitations:** trained on lab-style PlantVillage images covering 14 crops; "
                "accuracy on field photos, other crops, or non-leaf images is not guaranteed.")
    btn.click(predict, [inp, heat_chk], [lab, cam_out, advice])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE") == "1")   # SHARE=1 -> temporary public link
