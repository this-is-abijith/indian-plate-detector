from roboflow import Roboflow
import shutil
import os

rf = Roboflow(api_key="iBANS8HKLCd3QyfO1fn8")

project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
version = project.version(4)
version.download("yolov8")

# Move the weights file into your model folder
src = "license-plate-recognition-rxg4e-4/weights/best.pt"
dst = "model/indian-plates.pt"

if os.path.exists(src):
    shutil.copy(src, dst)
    print("✅ Model saved to model/indian-plates.pt")
else:
    print("❌ Could not find weights file. Check the downloaded folder manually.")