# export.py
import pandas as pd
import os
from pipeline import process_form, validate_results

def export_batch(sample_dir, template_path, output_csv="batch_results.csv"):
    all_rows = []
    for fname in os.listdir(sample_dir):
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        path = os.path.join(sample_dir, fname)
        try:
            results, _, _ = process_form(path, template_path)
            results = validate_results(results)
            row = {"file": fname}
            for field, info in results.items():
                row[field] = info["value"]
                row[f"{field}_conf"] = info["confidence"]
                row[f"{field}_flagged"] = info["flagged"]
            all_rows.append(row)
        except Exception as e:
            print(f"Failed: {fname}, error: {e}")

    df = pd.DataFrame(all_rows)
    df.to_csv(output_csv, index=False)
    print(f"Exported {len(all_rows)} forms to {output_csv}")

if __name__ == "__main__":
    export_batch("data/samples", "data/template.png")