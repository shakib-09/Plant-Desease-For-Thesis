# Plant Leaf Disease Detection and Advisory System — Thesis Defence Overview

## 1. Project Summary

This project is a local, CPU-based web application that identifies plant-leaf diseases from an uploaded image. It combines three convolutional neural networks through an ensemble fusion head, shows a Grad-CAM explanation for the predicted class, and provides general disease-management advice.

The system is designed around:

- 14 crop categories, represented by 38 PlantVillage classes
- 224 × 224 RGB image input
- Ensemble learning using ResNet50, EfficientNetB4, and MobileNetV2
- Rule-based disease advisory
- A Gradio browser interface
- Local CPU inference without a GPU

The project aims to demonstrate how deep learning can support, but not replace, agricultural diagnosis.

---

## 2. Problem Statement

Plant diseases reduce crop yield and can spread rapidly when they are not detected early. Manual diagnosis depends on expert availability and can be inconsistent, especially for farmers in remote areas.

This system addresses the problem by accepting a leaf photograph and returning:

1. The top three probable disease or healthy states
2. A confidence percentage for the highest-ranked prediction
3. A visual explanation showing which leaf regions influenced the decision
4. General management or treatment advice
5. A warning when confidence is low

The objective is decision support, not fully autonomous diagnosis.

---

## 3. Intended Use and Scope

The application is intended for the 38 PlantVillage classes present in `class_names.json`:

- Apple
- Blueberry
- Cherry
- Corn or maize
- Grape
- Orange
- Peach
- Pepper or bell pepper
- Potato
- Raspberry
- Soybean
- Squash
- Strawberry
- Tomato

It covers diseases, pests, viral disorders, fungal disorders, bacterial disorders, nutrient or environmental conditions included in the PlantVillage label set, and healthy states.

The system does **not** guarantee reliable performance on:

- Crops outside the 38 supported labels
- Field photos with complex backgrounds
- Multiple overlapping leaves
- Poorly illuminated or blurred images
- Heavy weather effects or occlusion
- Real-world images that differ substantially from the PlantVillage training distribution

---

## 4. Dataset and Label Structure

The README identifies the training dataset as PlantVillage. PlantVillage commonly contains clean or laboratory-style leaf images, often with simple backgrounds and a single plant leaf.

Labels use the format:

```text
Crop___Disease or health state
```

Examples:

```text
Apple___Apple_scab
Tomato___Late_blight
Corn_(maize)___healthy
Grape___Esca_(Black_Measles)
```

The application cleans underscores and removes coding notation so that labels are easier to read. For example:

- `Apple___Apple_scab` becomes **Apple — Apple scab**
- `Corn_(maize)___healthy` becomes **Corn (maize) — Healthy**

The model does not classify arbitrary plant species outside this label set.

---

## 5. Supported Classes

The trained model contains 38 output classes:

1. Apple — Apple scab
2. Apple — Black rot
3. Apple — Cedar apple rust
4. Apple — Healthy
5. Blueberry — Healthy
6. Cherry — Powdery mildew
7. Cherry — Healthy
8. Corn — Cercospora leaf spot / Gray leaf spot
9. Corn — Common rust
10. Corn — Northern leaf blight
11. Corn — Healthy
12. Grape — Black rot
13. Grape — Esca / Black Measles
14. Grape — Leaf blight / Isariopsis leaf spot
15. Grape — Healthy
16. Orange — Haunglongbing / Citrus greening
17. Peach — Bacterial spot
18. Peach — Healthy
19. Pepper, bell — Bacterial spot
20. Pepper, bell — Healthy
21. Potato — Early blight
22. Potato — Late blight
23. Potato — Healthy
24. Raspberry — Healthy
25. Soybean — Healthy
26. Squash — Powdery mildew
27. Strawberry — Leaf scorch
28. Strawberry — Healthy
29. Tomato — Bacterial spot
30. Tomato — Early blight
31. Tomato — Late blight
32. Tomato — Leaf mold
33. Tomato — Septoria leaf spot
34. Tomato — Spider mites / Two-spotted spider mite
35. Tomato — Target spot
36. Tomato — Tomato yellow leaf curl virus
37. Tomato — Tomato mosaic virus
38. Tomato — Healthy

---

## 6. System Architecture

The processing pipeline is:

```text
Leaf image
   ↓
RGB conversion
   ↓
Resize to 224 × 224
   ↓
Three parallel CNN backbones
   ├── ResNet50 feature extraction
   ├── EfficientNetB4 feature extraction
   └── MobileNetV2 feature extraction
   ↓
Global average pooling
   ↓
Feature concatenation
   ↓
512-neuron fusion head
   ↓
Batch Normalization
   ↓
Dropout
   ↓
38-neuron softmax output
   ↓
Top-3 predictions + confidence
   ↓
Rule-based advice + optional Grad-CAM
```

This is a heterogenous ensemble because the three backbones use different network designs.

---

## 7. Role of the Main Technologies

### TensorFlow

TensorFlow 2.20.0 is the main deep-learning framework. It is used to:

- Define and run the neural networks
- Perform tensor operations
- Resize and process images
- Execute inference on CPU
- Compute gradients for Grad-CAM
- Load the trained ensemble weights

### Keras

Keras 3.13.2 provides the model API used to define:

- Input and output layers
- Sequential fusion-head layers
- Dense, Batch Normalization, and Dropout layers
- Concatenation and pooling operations
- Pretrained model backbone definitions

### Python

Python integrates all components, including image handling, model loading, prediction, UI logic, and advisory generation.

### NumPy

NumPy is used for:

- Image arrays
- Probability arrays
- Top-three class ranking
- Mathematical operations in Grad-CAM
- Heatmap combination and normalization

### Pillow

Pillow converts the uploaded image into a PIL RGB image so that Gradio input can be converted into a NumPy array.

### Matplotlib

Matplotlib supplies the `jet` colour map used to convert the Grad-CAM array into a visible heatmap.

### Gradio

Gradio provides the local web interface. It provides:

- An image upload control
- A heatmap option
- A diagnosis button
- Top-prediction display
- Heatmap image display
- Diagnosis and advice output

### Jupyter and Kaggle Notebook

The training process was performed separately in a Kaggle notebook, while this repository contains the inference application. The saved ensemble weights and class-name file are transferred from Kaggle to the local project.

---

## 8. Ensemble Backbone Models

### ResNet50

ResNet50 is a residual convolutional neural network. Residual connections allow gradients to pass through skip connections, making deeper networks easier to train.

In this project:

- It is reconstructed with `include_top=False`
- It is used as a feature extractor
- It has no pretrained weights at reconstruction time
- It produces a feature representation of length 2048 after global average pooling
- It uses the ResNet-specific preprocessing function

### EfficientNetB4

EfficientNetB4 uses compound scaling of network width, depth, and resolution.

In this project:

- It is used as a feature extractor
- It produces 1792 pooled features
- It expects 0–255 input values
- EfficientNet’s internal preprocessing/scaling is therefore not applied by an additional function

### MobileNetV2

MobileNetV2 is a lightweight architecture based on depthwise separable convolutions and inverted residual blocks.

In this project:

- It is optimized for reduced computational cost
- It produces 1280 pooled features
- It uses MobileNetV2-specific preprocessing
- It helps provide efficient visual features for the ensemble

---

## 9. Feature Fusion and Classification Head

Each backbone processes the same 224 × 224 image after its own preprocessing step.

The extracted feature vector sizes are:

- ResNet50: 2048
- EfficientNetB4: 1792
- MobileNetV2: 1280

The total concatenated feature size is:

```text
2048 + 1792 + 1280 = 5120 features
```

These features are passed through:

1. A Dense layer with 512 units and ReLU activation
2. Batch Normalization
3. Dropout with a probability of 0.4
4. A Dense layer with one output per disease class
5. Softmax activation

Softmax converts raw prediction scores into values that sum approximately to 1.0.

---

## 10. Ensemble Decision Method

The project does **not** average separate final probabilities. Instead, it extracts features independently from all three backbones and concatenates them before a learned fusion head performs classification.

This is a feature-level or late-feature-fusion ensemble.

Advantages include:

- Combining complementary visual representations
- Allowing the fusion head to learn relationships between backbone features
- Providing a single calibrated 38-class output
- Potentially improving robustness compared with relying on one backbone

---

## 11. Image Preprocessing

The prediction process is:

1. Check whether an image was uploaded
2. Convert the PIL image to RGB
3. Convert pixels into a float32 NumPy array
4. Resize the image to 224 × 224
5. Keep the pixel range at 0–255
6. Supply the tensor to the ensemble
7. Apply backbone-specific preprocessing inside the model

This keeps the inference preprocessing compatible with the training pipeline described in the README.

The current implementation does not include manual dataset augmentation during prediction.

---

## 12. Top-3 Prediction and Confidence

The softmax output contains 38 probabilities.

The application uses:

```python
order = probs.argsort()[::-1][:3]
```

This selects the three largest probability values.

The top result becomes:

- The diagnosed crop
- The diagnosed disease or healthy state
- The final advisory category
- The displayed confidence

The low-confidence threshold is 0.70 or 70%.

If the highest probability is below 70%, the interface advises the user to:

- Retake the photograph
- Capture one leaf
- Improve lighting
- Use a plain background
- Consult an agricultural expert

A 70% threshold does not prove that a prediction is correct. It is a user-safety and usability mechanism.

---

## 13. Grad-CAM Explainability

Grad-CAM means Gradient-weighted Class Activation Mapping.

It is used to show which image regions contribute most to the selected class prediction.

### Purpose

Grad-CAM helps answer:

- Did the model focus on the leaf lesion?
- Did it focus on a healthy leaf area?
- Did it use the background instead of the leaf?
- Does the prediction appear visually reasonable?

### Method in This Project

The project uses logits instead of softmax probabilities. Logits are raw class scores before softmax. They are used because softmax probabilities can become extremely close to 1 and may make gradient-based maps less informative.

For each backbone:

1. Extract feature maps
2. Compute the score for the predicted class
3. Calculate gradients of that score with respect to feature maps
4. Calculate the average gradient for every feature map channel
5. Weight feature maps by these averages
6. Apply ReLU so only positive contributions remain
7. Resize the heatmap to 224 × 224
8. Normalize the heatmap

The final heatmap is the mean of the three backbone heatmaps.

This means the visualization represents the ensemble’s decision, not a single model alone.

### Heatmap Overlay

The Grad-CAM heatmap is converted using the Matplotlib `jet` colour map:

- Blue and cooler areas normally indicate lower influence
- Red and warmer areas indicate stronger influence

The heatmap uses 45% overlay transparency with the original resized image.

This visualization is explanatory; it is not a disease segmentation or diagnosis by itself.

---

## 14. Rule-Based Advisory Module

The advisory module is implemented in `advisory.py`.

It uses the predicted PlantVillage label to map the disease name to general guidance.

The process is:

1. Split `Crop___Disease` into crop and disease strings
2. Normalize underscores and capitalization
3. Identify whether the result is healthy
4. Search the advice dictionary for a matching disease keyword
5. Return crop name, readable disease name, and advice

Keywords are checked from longest to shortest so more specific phrases take priority.

Examples:

- `healthy` returns healthy-plant maintenance advice
- `early_blight` returns fungal management advice
- `bacterial_spot` returns copper-bactericide and sanitation guidance
- `mosaic_virus` returns vector control and infected-plant removal advice
- `haunglongbing` returns guidance to remove infected trees and control psyllid vectors

If no exact keyword is found, the application returns a general recommendation to isolate affected plants and consult an agricultural expert.

This advisory module is rule-based and not produced by the neural network.

---

## 15. Disclaimer and Safety Policy

The project includes a visible disclaimer stating that treatment information is general guidance.

The disclaimer instructs users to confirm chemicals and doses with a local agricultural extension officer.

Defensive reasoning for this design:

- Incorrect chemical use can harm crops and the environment
- Regulations vary by country and locality
- Dosages depend on formulation and disease severity
- Viral diseases often require vector control rather than direct chemical treatment
- AI confidence is not a substitute for laboratory testing or expert diagnosis

---

## 16. Gradio Web Application

`app.py` initializes the application and performs the following steps:

1. Finds the project asset folder
2. Reads `class_names.json`
3. Builds the ensemble architecture
4. Loads `ensemble.weights.h5`
5. Warms up the model with a blank tensor
6. Creates the Gradio interface
7. Registers the prediction callback
8. Launches a local web server

The default address is:

```text
http://127.0.0.1:7860
```

The optional `SHARE=1` setting allows temporary public sharing through a Gradio link.

The app is designed for CPU inference, but Grad-CAM adds a backward pass and can be slower than simple forward inference.

---

## 17. Warm-up Mechanism

Before the web application accepts requests, it executes Grad-CAM on a zero tensor.

Purpose:

- Initialize TensorFlow operations
- Compile or build execution graphs
- Load required code paths
- Prevent the first uploaded image from feeling slow

The printed message is:

```text
Model loaded and warmed up.
```

This indicates that asset loading and initial model execution succeeded.

---

## 18. File-by-File Project Overview

### `app.py`

Main application entry point.

Responsibilities:

- Loads class names and model weights
- Converts input images
- Runs predictions
- Generates top-three outputs
- Selects the low-confidence warning
- Calls the Grad-CAM module
- Builds the Gradio interface
- Launches the web server

### `model_def.py`

Builds the model architecture and loads weights.

Responsibilities:

- Defines 224 × 224 input size
- Defines backbone names
- Defines backbone preprocessing
- Rebuilds ResNet50, EfficientNetB4, and MobileNetV2
- Builds global pooling and fusion layers
- Loads `ensemble.weights.h5`
- Supplies the full ensemble and individual backbones to Grad-CAM

### `gradcam.py`

Provides ensemble Grad-CAM implementation.

Responsibilities:

- Computes gradients from the three backbones
- Uses logits for class score calculation
- Generates and averages Grad-CAM maps
- Normalizes the heatmaps
- Converts logits to softmax probabilities
- Overlays the heatmap on the original image

### `advisory.py`

Provides rule-based recommendations.

Responsibilities:

- Separates crop and disease names
- Matches disease keywords
- Returns disease-specific guidance
- Supplies the system disclaimer

### `class_names.json`

Stores the 38 ordered class labels. Its label order must exactly match the output-neuron order used during training.

### `ensemble.weights.h5`

Contains the trained model weights. It includes learned parameters for the three backbones and fusion head.

### `requirements.txt`

Defines compatible dependencies:

- TensorFlow 2.20.0
- Keras 3.13.2
- Gradio 4.44 or newer
- NumPy 1.26 or newer
- Pillow
- Matplotlib

### `README.md`

Contains setup, execution, CPU requirements, troubleshooting, and defence tips.

### `thesis.md`

Contains this complete project and thesis-defence overview.

---

## 19. Setup and Deployment

A virtual environment is recommended.

Supported documented Python versions are Python 3.9–3.13. Python 3.14 is not supported by TensorFlow 2.20 in this setup.

Recommended Windows setup:

```powershell
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

The plain TensorFlow package is used for CPU-only operation. The application does not require CUDA or a GPU.

---

## 20. Hardware and Runtime Considerations

The README suggests approximately 2–3 GB of RAM for normal execution.

CPU inference can be slower because three large CNN backbones run for every image.

The optional Grad-CAM mode is slower because it requires:

- A forward pass
- Gradient computation
- Three feature-map gradient calculations
- Heatmap resizing and averaging
- Heatmap rendering

For faster diagnoses, the heatmap can be disabled. This uses only the ensemble forward pass.

---

## 21. Experimental Evaluation Status

The files in this project demonstrate a trained model and an inference system, but they do not contain a visible evaluation report in the local repository.

Therefore, the defence presentation should only state metrics if they are available from the Kaggle training notebook or another separate experiment record.

Useful metrics to present if available:

- Training accuracy
- Validation accuracy
- Test accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Per-class accuracy
- Ensemble versus individual-backbone comparison
- Inference time
- Memory usage
- Cross-validation or held-out-test procedure

Do not claim a specific accuracy unless it is verified from the training and testing records.

---

## 22. Strengths of the System

- Uses three diverse deep-learning architectures
- Performs feature-level fusion instead of simple random or basic probability averaging
- Provides a local web interface
- Works without a GPU
- Uses CPU-friendly Grad-CAM disabling as an optimization
- Provides top-three predictions instead of a single forced answer
- Includes a low-confidence warning
- Combines AI prediction with rule-based practical guidance
- Provides visual explanations through Grad-CAM
- Includes a visible medical/agricultural safety disclaimer
- Uses a clear 224 × 224 processing pipeline
- Keeps trained assets separate from source code

---

## 23. Limitations

- Trained on PlantVillage-style images, not necessarily real farm conditions
- Limited to 38 classes and 14 crop categories
- Cannot diagnose crops outside the training distribution reliably
- Real environmental factors may reduce accuracy
- Grad-CAM shows visual influence, not confirmed biological localization
- The advisory dictionary is static and not disease-treatment evidence from a real-time database
- The advice is general and may not match local regulations
- Confidence does not guarantee correctness
- No report of real-time field testing is included in the repository
- It does not perform crop management, disease severity measurement, or automated treatment
- Image quality and background strongly affect performance

---

## 24. Research Methodology for Defence

A defensible thesis narrative is:

1. Identify the crop disease diagnosis problem
2. Collect and preprocess PlantVillage images
3. Train or obtain three CNN backbones
4. Extract features using ResNet50, EfficientNetB4, and MobileNetV2
5. Concatenate feature representations
6. Train a 512-neuron fusion head with dropout and batch normalization
7. Convert the class index order through `class_names.json`
8. Save trained weights to `ensemble.weights.h5`
9. Rebuild the identical architecture for local inference
10. Build a Gradio application
11. Use top-three softmax probabilities for diagnosis
12. Apply a low-confidence threshold of 70%
13. Generate Grad-CAM explanations
14. Generate rule-based advice
15. Test with held-out or uploaded leaf images
16. Document accuracy and limitations

The architecture reconstruction is critical. It must match the training notebook exactly; otherwise weight loading may fail or produce incorrect predictions.

---

## 25. Why an Ensemble Was Used

An ensemble can combine complementary strengths:

- ResNet50 emphasizes deep residual feature learning
- EfficientNetB4 emphasizes compound-scaled feature efficiency
- MobileNetV2 emphasizes lightweight depthwise separable representations

Rather than averaging independent outputs, this project allows a trained Dense fusion head to learn how to combine all extracted feature types.

The defence explanation should emphasize that ensemble diversity is useful when the backbones make different kinds of errors or capture different spatial patterns.

---

## 26. Softmax, Logits, and Grad-CAM Distinction

### Softmax

Softmax is used for final probabilities. It converts logits into values that sum to approximately 1.0.

Example output interpretation:

- 82% Potato — Early blight
- 10% Potato — Healthy
- 5% Tomato — Late blight

### Logits

Logits are raw model scores before the softmax function.

This project uses logits for Grad-CAM because the gradient of a non-normalized class score is more stable than a probability that is almost 100%.

---

## 27. Preprocessing Differences

All images enter the system as 224 × 224 × 3 tensors.

After entering each backbone, different preprocessing is applied:

- ResNet50: ResNet50-specific preprocessing
- EfficientNetB4: No extra preprocessing; EfficientNet handles scaling internally
- MobileNetV2: MobileNetV2-specific preprocessing

These differences are essential and must remain aligned with training.

---

## 28. Deployment and Security Considerations

The default mode binds the application locally. The image is processed on the host machine and is not connected to an external diagnosis API in the provided code.

`SHARE=1` creates a temporary public Gradio link. The public-link mode should be used cautiously because:

- Uploaded images may leave the local device
- The link may be accessible outside the local network
- Data privacy requirements may apply
- Public demonstration links should not be used for sensitive user data

---

## 29. Recommended Defence Demonstration

A good live defence sequence is:

1. Start the application five minutes before the defence
2. Confirm that the terminal shows `Model loaded and warmed up.`
3. Open `http://127.0.0.1:7860`
4. Upload a clear image of a leaf from a supported class
5. Turn Grad-CAM on and explain the top-three predictions
6. Point out the confidence and low-confidence logic
7. Interpret the heatmap without calling it a biological ground-truth segmentation
8. Read the general advisory and disclaimer
9. Repeat with a healthy leaf to demonstrate healthy classification
10. If possible, show a low-confidence or out-of-distribution image
11. Explain that the model only covers PlantVillage-supported classes

Record a backup screen video because internet, TensorFlow, or browser failures may interrupt a live demonstration.

---

## 30. Expected Viva/Defence Questions and Answers

### Why did you choose an ensemble?

To combine the visual representations of three pretrained CNN architectures and allow a fusion head to learn how to integrate their features.

### Why did you not build one custom CNN from scratch?

Transfer-learning backbones use learned image representations from large datasets and allow a project to achieve stronger feature extraction with limited training resources. The exact training history is not present in this repository, but the architecture clearly uses feature extractor backbones and a custom fusion head.

### Why is the input 224 × 224?

It is a standard architecture-compatible image size in this implementation and is used consistently for resizing, backbone input, and heatmap generation.

### Why three backbones instead of simple probability averaging?

The project performs feature-level fusion. It concatenates backbone features and learns a final classifier, rather than simply averaging independent class probabilities.

### Why Global Average Pooling?

Global Average Pooling reduces spatial feature maps to compact feature vectors while reducing parameters and summarizing the spatial presence of learned features.

### Why Batch Normalization?

Batch Normalization stabilizes and normalizes fusion-layer activations during training. It also maintains moving statistics for inference.

### What does Dropout do?

Dropout randomly disables neurons during training. In this project, its 0.4 rate reduces overfitting in the Dense fusion head. It is inactive during inference.

### Is the model training with `training=False` at prediction time?

Yes. The backbones use `training=False` during forward inference and Grad-CAM. Dropout and Batch Normalization behave in inference mode through the head processing logic.

### Why does Grad-CAM require the heatmap option to be enabled?

Without Grad-CAM, the application only executes the forward pass. With Grad-CAM, it records feature maps and calculates gradients, making inference slower on CPU.

### What does the 70% threshold mean?

It is a confidence warning threshold. Predictions below 70% trigger a retake-photo and expert-consultation message.

### Does 70% mean 70% accurate?

No. It means the softmax probability of the highest predicted class is below 70%. It is not an independent estimate of real-world accuracy.

### Is the heatmap always correct?

No. It is a visualization of model influence and may highlight irrelevant background or be affected by model bias.

### Can the system prescribe medicine?

No. It provides general advice and asks the user to confirm chemicals and doses with a local expert.

### Can it work for any plant?

No. It is limited to the 38 PlantVillage class labels represented in `class_names.json`.

### Can it replace an agricultural expert?

No. It is decision support intended for rapid preliminary assessment.

### What is the main output of the project?

The system outputs top-three plant-disease predictions, confidence values, a Grad-CAM heatmap, and general crop-management advice.

### What is the difference between the ensemble head and the backbones?

The backbones extract visual features. The fusion head learns to classify the concatenated features into one of 38 classes.

### What is the number of fused features?

5120: 2048 from ResNet50 + 1792 from EfficientNetB4 + 1280 from MobileNetV2.

### What is the final output size?

38 softmax probabilities.

### What are the main risks?

Misclassification, out-of-distribution images, incorrect advice, and dependence on image quality.

### What future improvements are possible?

- Add a field-photo dataset
- Add severity estimation
- Add crop-specific geolocation recommendations
- Add regional regulation-aware chemical guidance
- Add a verified database or expert system
- Evaluate with precision, recall, F1-score, and confusion matrix
- Test the model on external datasets
- Add model quantization or pruning for mobile use
- Add object detection to locate leaves
- Add uncertainty estimation
- Add localization and offline mobile deployment

---

## 31. Comparison with a Single-Model Baseline

A complete thesis should compare the ensemble against each individual backbone if this testing was performed:

| Model | Reported Accuracy | Parameters | Inference Time | Advantages | Limitations |
|---|---:|---:|---:|---|---|
| ResNet50 | Add result | Add result | Add result | Deep residual feature learning | Heavier than MobileNetV2 |
| EfficientNetB4 | Add result | Add result | Add result | Efficient compound scaling | Heavier but accurate candidate |
| MobileNetV2 | Add result | Add result | Add result | Lightweight | May have fewer representational features |
| ResNet50 + EfficientNetB4 + MobileNetV2 ensemble | Add result | Add result | Add result | Diverse feature fusion | Three forward passes and more memory |

This table should only be filled using actual experiment records.

---

## 32. Suggested Thesis Diagram

```text
                   Uploaded Leaf Image
                         |
                         v
                RGB Conversion
                         |
                         v
              Resize to 224 × 224
                         |
      +------------------+------------------+
      |                                     |
      v                                     v
ResNet50 Preprocess                 EfficientNetB4 Preprocess
      |                                     |
      v                                     v
  ResNet50                             EfficientNetB4
      |                                     |
      v                                     v
Global Average Pooling               Global Average Pooling
  (2048 features)                      (1792 features)
      |                                     |
      +------------------+------------------+
                         |
                         v
                MobileNetV2 Preprocess
                         |
                         v
                  MobileNetV2
                         |
                         v
             Global Average Pooling
                 (1280 features)
                         |
                         v
              Concatenate 5120 Features
                         |
                         v
            Dense 512 + ReLU
                         |
                         v
             Batch Normalization
                         |
                         v
                  Dropout 0.4
                         |
                         v
               Dense 38 + Softmax
                         |
            +------------+------------+
            |                         |
            v                         v
      Top-3 Diagnosis          Optional Grad-CAM
            |                         |
            v                         v
      Advisory Rules            Heatmap Overlay
```

---

## 33. Final Defence Summary

This project combines transfer-learning CNN backbones, feature fusion, ensemble classification, visual explanation, and rule-based treatment guidance into a local web application.

Its strongest contribution is the complete integration of:

- Three heterogeneous CNN feature extractors
- A learned fusion head
- 38-class PlantVillage diagnosis
- Top-three prediction output
- Confidence warnings
- Ensemble Grad-CAM explanations
- General agricultural advisory
- A lightweight Gradio interface for local CPU use

The system is suitable as a preliminary plant-disease decision-support tool, but it should not be presented as a replacement for expert inspection, laboratory diagnosis, or local agricultural guidance.

The main limitation is dataset-domain mismatch: strong performance on PlantVillage-style images does not guarantee equal performance in uncontrolled farm environments.

The most important conclusion for the defence is:

> The application demonstrates an explainable, locally deployable machine-learning pipeline, but it is a decision-support system rather than a definitive medical or agricultural diagnosis tool.
