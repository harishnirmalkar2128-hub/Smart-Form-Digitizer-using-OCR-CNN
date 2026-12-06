# config.py

# Confidence threshold below which manual review is required
CONFIDENCE_THRESHOLD = 0.70

# Validation rules
VALIDATION_RULES = {
    "roll_no": {"type": "digits", "min_len": 4, "max_len": 12},
    "marks":   {"type": "numeric", "min_val": 0, "max_val": 100},
    "date":    {"type": "regex", "pattern": r"\d{2}/\d{2}/\d{4}"},
    "name":    {"type": "text", "min_len": 2},
}