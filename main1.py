import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

sc_model = joblib.load("scaled_model.pkl")
scaler = joblib.load("scaler1.pkl")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/submit", methods=["POST"])
def submit():
    try:
        data = [float(v) for v in request.form.values()]
    except ValueError:
        return "Please enter valid numeric values for all fields.", 400

    data_array = np.array([data])
    scaled_input = scaler.transform(data_array)
    result = sc_model.predict(scaled_input)

    return "Diabetic" if result[0] == 1 else "Non-Diabetic"


if __name__ == "__main__":
    app.run(debug=True)