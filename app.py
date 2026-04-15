from flask import Flask, render_template, request, redirect, url_for
import os
from detector import detect_plate
from database import init_db, save_detection, get_history, clear_all

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static/results", exist_ok=True)

init_db()

@app.route("/", methods=["GET", "POST"])
def index():
    plate = ""
    confidence = 0.0
    result_image = ""
    error = ""

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Please select an image."
        else:
            try:
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(filepath)

                plate, confidence, result_image = detect_plate(filepath)

                if not plate:
                    error = "No number plate detected. Try a clearer image."
                else:
                    save_detection(plate, confidence, result_image)

            except Exception as e:
                error = f"Detection failed: {str(e)}"

    return render_template("index.html",
                           plate=plate,
                           confidence=confidence,
                           result=result_image,
                           error=error)

@app.route("/history")
def history():
    rows = get_history()
    return render_template("history.html", rows=rows)

@app.route("/clear_history", methods=["POST"])
def clear_history():
    clear_all()
    return redirect(url_for("history"))

if __name__ == "__main__":
    app.run(debug=True)