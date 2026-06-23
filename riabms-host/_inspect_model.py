import sys, pathlib, json
sys.path.insert(0, "src")
import joblib

meta = joblib.load("models/pretrained/soh_nasa_pcoe.meta.joblib")
print("feature_names:", json.dumps(meta.get("feature_names", []), indent=2))
print("training_date:", meta.get("training_date"))
print("training_data_sources:", meta.get("training_data_sources"))
print("model_class:", meta.get("model_class"))
