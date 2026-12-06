# ocr_engine.py
import pytesseract
import easyocr

# Tesseract path 
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Initialize once (first run will download model)
reader = easyocr.Reader(['en'], gpu=False)
def read_text(image):
    """
    Input image region, return (text, average confidence).
    """
    results = reader.readtext(image)
    if not results:
        return "", 0.0

    texts = []
    confs = []
    for (bbox, text, conf) in results:
        texts.append(text)
        confs.append(conf)

    full_text = " ".join(texts)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    return full_text, avg_conf