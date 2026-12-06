# field_extractor.py
import cv2
import numpy as np

def auto_detect_fields(image):
    """
    Automatically find rectangular boxes in the form using contours.
    Returns a dictionary with cropped images based on top-to-bottom order.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Thresholding to find lines/boxes
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter based on size (adjust these if your form boxes are very small/large)
        if w > 150 and h > 40 and w < 800 and h < 150:
            boxes.append((x, y, w, h))
            
    # Sort boxes from Top to Bottom (based on Y coordinate)
    boxes.sort(key=lambda b: b[1])
    
    # If we found at least 4 boxes, assign them to fields
    fields = {}
    field_names = ["name", "roll_no", "marks", "date"]
    
    for i, box in enumerate(boxes[:4]):
        x, y, w, h = box
        # Crop the field (we add a little margin inside the box)
        margin = 5
        crop = image[y+margin:y+h-margin, x+margin:x+w-margin]
        fields[field_names[i]] = crop
        
    return fields