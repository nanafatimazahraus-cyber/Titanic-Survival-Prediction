import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)
with Path(__file__).with_name("model.pkl").open("rb") as model_file:
    model = pickle.load(model_file)

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = {
        "Pclass": float(request.form["pclass"]),
        "Sex": float(request.form["sex"]),
        "Age": float(request.form["age"]),
        "SibSp": float(request.form["sibsp"]),
        "Parch": float(request.form["parch"]),
        "Fare": float(request.form["fare"]),
        "Embarked": float(request.form["embarked"]),
    }
    final_features = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(final_features)[0])
    return render_template('index.html', pred=prediction)
    

if __name__ == "__main__":
    app.run(debug=True)