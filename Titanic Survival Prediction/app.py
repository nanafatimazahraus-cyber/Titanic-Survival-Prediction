import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = r"C:\Users\UZER\OneDrive\Desktop\Titanic Survival Prediction\model.pkl"

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    pclass = int(request.form["pclass"])
    sex = request.form["sex"].lower()
    age = float(request.form["age"])
    sibsp = int(request.form["sibsp"])
    parch = int(request.form["parch"])
    fare = float(request.form["fare"])

    # This encoding must match the encoding used when training the model.
    sex_encoded = 0 if sex == "female" else 1

    features = np.array([[
        pclass,
        sex_encoded,
        age,
        sibsp,
        parch,
        fare
    ]])

    prediction = model.predict(features)[0]
    result = "Survived" if prediction == 1 else "Did not survive"

    return render_template(
        "result.html",
        pclass=pclass,
        sex=sex,
        age=age,
        sibsp=sibsp,
        parch=parch,
        fare=fare,
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)
