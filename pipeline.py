# pipeline.py
import cv2
import numpy as np
from preprocess import full_preprocess
from field_extractor import auto_detect_fields
from ocr_engine import read_text
from cnn_digit import DigitCNN, predict_digit
import torch
from config import CONFIDENCE_THRESHOLD

# Load model once
digit_model = DigitCNN()
try:
    digit_model.load_state_dict(torch.load('models/digit_cnn.pth', map_location='cpu'))
    digit_model.eval()
except Exception as e:
    print("Warning: Model not loaded. Did you run train_digit.py?", e)

def process_form(filled_image_path, template_image_path=None):
    """
    Process a single form.
    """
    filled = cv2.imread(filled_image_path)
    
    # 1. Preprocess (Deskew & Binarize)
    cleaned_binary, corrected_img = full_preprocess(filled)

    # 2. Auto-detect fields
    crops = auto_detect_fields(corrected_img)

    results = {}

    # 3. Name: EasyOCR
    if "name" in crops:
        name_text, name_conf = read_text(crops["name"])
        results["name"] = {
            "value": name_text.strip(),
            "confidence": name_conf,
            "flagged": name_conf < CONFIDENCE_THRESHOLD
        }
    else:
        results["name"] = {"value": "", "confidence": 0.0, "flagged": True}

    # 4. Roll number: digit CNN
    if "roll_no" in crops:
        roll_text, roll_conf = recognize_digits(crops["roll_no"])
        results["roll_no"] = {
            "value": roll_text,
            "confidence": roll_conf,
            "flagged": roll_conf < CONFIDENCE_THRESHOLD
        }
    else:
         results["roll_no"] = {"value": "", "confidence": 0.0, "flagged": True}

    # 5. Marks: digit CNN
    if "marks" in crops:
        marks_text, marks_conf = recognize_digits(crops["marks"])
        results["marks"] = {
            "value": marks_text,
            "confidence": marks_conf,
            "flagged": marks_conf < CONFIDENCE_THRESHOLD
        }
    else:
         results["marks"] = {"value": "", "confidence": 0.0, "flagged": True}

    # 6. Date: EasyOCR
    if "date" in crops:
        date_text, date_conf = read_text(crops["date"])
        results["date"] = {
            "value": date_text.strip(),
            "confidence": date_conf,
            "flagged": date_conf < CONFIDENCE_THRESHOLD
        }
    else:
         results["date"] = {"value": "", "confidence": 0.0, "flagged": True}

    return results, corrected_img, crops


def recognize_digits(field_img):
    gray = cv2.cvtColor(field_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digit_imgs = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h < 10 or w < 3:  # Filter noise
            continue
        digit_imgs.append((x, gray[y:y+h, x:x+w]))

    digit_imgs.sort(key=lambda item: item[0])

    digits = []
    confs = []
    for _, dimg in digit_imgs:
        d, c = predict_digit(digit_model, dimg)
        digits.append(d)
        confs.append(c)

    text = "".join(digits)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return text, avg_conf


def validate_results(results):
    from config import VALIDATION_RULES
    for field, rule in VALIDATION_RULES.items():
        if field not in results:
            continue
        val = results[field]["value"]
        ok = True

        if rule["type"] == "digits":
            ok = val.isdigit() and rule.get("min_len", 0) <= len(val) <= rule.get("max_len", 999)
        elif rule["type"] == "numeric":
            try:
                num = float(val)
                ok = rule["min_val"] <= num <= rule["max_val"]
            except:
                ok = False
        elif rule["type"] == "regex":
            import re
            ok = bool(re.match(rule["pattern"], val))
        elif rule["type"] == "text":
            ok = len(val) >= rule.get("min_len", 1)

        if not ok:
            results[field]["flagged"] = True

    return results