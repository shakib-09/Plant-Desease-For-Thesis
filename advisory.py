"""Rule-based treatment advisory (general guidance only)."""
ADVICE = {
 "healthy":        "No disease detected. Keep up good watering, spacing and nutrition; keep monitoring the crop.",
 "early_blight":   "Fungal disease. Remove and destroy infected leaves, avoid overhead irrigation, rotate crops, and use a recommended fungicide (e.g. chlorothalonil or copper-based) as advised locally.",
 "late_blight":    "Fast-spreading disease. Remove infected plants/leaves immediately, improve airflow, avoid wet foliage, and apply a locally recommended fungicide promptly.",
 "leaf_mold":      "Reduce humidity and improve ventilation, avoid wetting leaves, remove affected leaves, and use a recommended fungicide if severe.",
 "bacterial_spot": "Use disease-free seed, avoid working with wet plants, remove infected leaves, and apply copper-based bactericide per local guidance.",
 "septoria":       "Remove infected lower leaves, mulch to prevent soil splash, rotate crops, and apply a recommended fungicide.",
 "spider_mites":   "Spray with water to dislodge mites, use insecticidal soap or a recommended miticide, and avoid dusty, water-stressed conditions.",
 "target_spot":    "Remove infected debris, improve airflow, avoid overhead watering, and use a recommended fungicide.",
 "mosaic_virus":   "No cure. Remove and destroy infected plants, control aphids/whiteflies, disinfect tools, and use resistant varieties.",
 "yellow_leaf_curl": "Viral disease spread by whiteflies. Control whiteflies, remove infected plants, and use resistant varieties.",
 "scab":           "Remove fallen leaves/fruit, prune for airflow, and apply a recommended fungicide early in the season.",
 "black_rot":      "Prune and destroy infected parts, remove mummified fruit, ensure airflow, and apply a recommended fungicide.",
 "cedar_apple_rust": "Remove nearby juniper/cedar hosts if possible and apply a protective fungicide in spring.",
 "rust":           "Remove infected leaves, avoid overhead irrigation, use resistant varieties, and apply a recommended fungicide.",
 "common_rust":    "Plant resistant hybrids and apply a recommended fungicide if infection is early and severe.",
 "gray_leaf_spot": "Rotate crops, manage residue by tillage, use resistant hybrids, and apply a fungicide if pressure is high.",
 "northern_leaf_blight": "Use resistant hybrids, rotate crops, manage residue, and apply a fungicide if lesions appear early.",
 "powdery_mildew": "Improve airflow, avoid excess nitrogen, remove affected leaves, and use sulfur or a recommended fungicide.",
 "leaf_scorch":    "Remove infected leaves, water at the base, improve airflow, and apply a recommended fungicide.",
 "leaf_blight":    "Remove infected leaves, avoid overhead watering, improve airflow, and use a recommended fungicide.",
 "esca":           "Prune infected wood during dry weather, disinfect tools, and remove severely affected vines.",
 "haunglongbing":  "Citrus greening has no cure. Remove infected trees, control psyllid vectors, and use certified disease-free plants.",
}
DISCLAIMER = ("This is general guidance only. Confirm chemicals and doses with your local "
              "agricultural extension officer before applying anything.")


def split_label(label):
    crop, disease = label.split("___")
    return crop.replace("_", " "), disease.replace("_", " ").strip()


def advice_for(label):
    crop, disease = split_label(label)
    d = label.split("___")[1].lower().replace("(", "").replace(")", "")
    if d == "healthy":
        return crop, "Healthy", ADVICE["healthy"]
    for key in sorted(ADVICE, key=len, reverse=True):     # most specific key first
        if key in d:
            return crop, disease, ADVICE[key]
    return crop, disease, "Isolate affected plants, remove infected leaves, and consult an agricultural expert."
