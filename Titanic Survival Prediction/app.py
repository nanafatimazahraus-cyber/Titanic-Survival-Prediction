import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)
MODEL_PATH = Path(__file__).with_name("model.pkl")
FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def load_model():
    """Load the trained model when a prediction is requested."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Required model file is missing: {MODEL_PATH.name}. "
            "Add the trained model.pkl to the repository root."
        )
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = {
            "Pclass": float(request.form["pclass"]),
            "Sex": float(request.form["sex"]),
            "Age": float(request.form["age"]),
            "SibSp": float(request.form["sibsp"]),
            "Parch": float(request.form["parch"]),
            "Fare": float(request.form["fare"]),
            "Embarked": float(request.form["embarked"]),
        }
        frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        model = load_model()
        prediction = int(model.predict(frame)[0])
    except FileNotFoundError as exc:
        return render_template("index.html", error=str(exc)), 503
    except (KeyError, TypeError, ValueError):
        return render_template(
            "index.html", error="Enter a valid number for every field."
        ), 400

    outcome = "Likely to survive" if prediction == 1 else "Unlikely to survive"
    return render_template("result.html", prediction=prediction, result=outcome)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
