from flask import Flask, render_template, request
import numpy as np
import pickle

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        sleep_quality = int(request.form["sleep_quality"])
        headache_frequency = int(request.form["headache_frequency"])
        academic_performance = int(request.form["academic_performance"])
        study_load = int(request.form["study_load"])
        extracurricular_frequency = int(request.form["extracurricular_frequency"])

        features = np.array([[
            sleep_quality,
            headache_frequency,
            academic_performance,
            study_load,
            extracurricular_frequency
        ]])

        pred = model.predict(features)[0]
        prediction = round(pred, 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
