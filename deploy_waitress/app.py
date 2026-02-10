from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
from waitress import serve


app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

LABELS = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    sl = float(request.form["sepal_length"])
    sw = float(request.form["sepal_width"])
    pl = float(request.form["petal_length"])
    pw = float(request.form["petal_width"])

    features = np.array([[sl, sw, pl, pw]])
    prediction = model.predict(features)[0]
    flower = LABELS[prediction]

    return render_template("index.html", prediction=flower)

if __name__ == "__main__":
    # app.run(host="0.0.0.0", port=5000, debug=True)
    serve(app, host="0.0.0.0", port=5000)
