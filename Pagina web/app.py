from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

app = Flask(__name__)

log_model = joblib.load("logistic_model.pkl")
nn_model = joblib.load("neural_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]

@app.route("/")
def home():
    return render_template("index.html")

def safe_transform(column_name, value):
    encoder = label_encoders[column_name]

    if value not in encoder.classes_:
        value = encoder.classes_[0]

    return encoder.transform([value])[0]

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = int(request.form["age"])
        workclass = request.form["workclass"]
        fnlwgt = int(request.form["fnlwgt"])
        education = request.form["education"]
        education_num = int(request.form["education_num"])
        marital = request.form["marital"]
        occupation = request.form["occupation"]
        relationship = request.form["relationship"]
        race = request.form["race"]
        sex = request.form["sex"]
        capital_gain = int(request.form["capital_gain"])
        capital_loss = int(request.form["capital_loss"])
        hours = int(request.form["hours"])
        native_country = request.form["native_country"]
        selected_model = request.form["model"]

        input_data = pd.DataFrame([{
            "age": age,
            "workclass": safe_transform("workclass", workclass),
            "fnlwgt": fnlwgt,
            "education": safe_transform("education", education),
            "education_num": education_num,
            "marital_status": safe_transform("marital_status", marital),
            "occupation": safe_transform("occupation", occupation),
            "relationship": safe_transform("relationship", relationship),
            "race": safe_transform("race", race),
            "sex": safe_transform("sex", sex),
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours,
            "native_country": safe_transform("native_country", native_country)
        }])

        input_data = scaler.transform(input_data)

        if selected_model == "logistic":
            model = log_model
            model_name = "Regresión Logística"

        elif selected_model == "neural":
            model = nn_model
            model_name = "Red Neuronal"

        else:
            pred_log = log_model.predict(input_data)[0]
            pred_nn = nn_model.predict(input_data)[0]

            return jsonify({
                "result": f"Regresión Logística: {'>50K' if pred_log == 1 else '<=50K'} | Red Neuronal: {'>50K' if pred_nn == 1 else '<=50K'}",
                "confidence": 100
            })

        prediction = model.predict(input_data)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_data)[0][1] * 100
        else:
            probability = 75

        if prediction == 1:
            result = f"{model_name}: Alta probabilidad de ingresos > 50K anuales"
        else:
            result = f"{model_name}: Mayor probabilidad de ingresos <= 50K anuales"

        return jsonify({
            "result": result,
            "confidence": round(float(probability), 2)
        })

    except Exception as e:
        return jsonify({
            "result": f"Error: {str(e)}",
            "confidence": 0
        })

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    try:
        file = request.files["file"]
        selected_model = request.form["model"]

        if not file:
            return jsonify({
                "error": "No se seleccionó archivo"
            })

        df = pd.read_csv(
            file,
            names=columns,
            skipinitialspace=True
        )

        df["income"] = df["income"].astype(str).str.strip()
        df["income"] = df["income"].apply(
            lambda x: 1 if ">50K" in x else 0
        )

        y_true = df["income"]
        X = df.drop("income", axis=1)

        categorical_columns = [
            "workclass",
            "education",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "native_country"
        ]

        for col in categorical_columns:
            X[col] = X[col].astype(str).str.strip()

            encoder = label_encoders[col]

            X[col] = X[col].apply(
                lambda x: x if x in encoder.classes_ else encoder.classes_[0]
            )

            X[col] = encoder.transform(X[col])

        X = scaler.transform(X)

        if selected_model == "logistic":
            y_pred = log_model.predict(X)

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            matrix = confusion_matrix(y_true, y_pred).tolist()

            return jsonify({
                "model": "Regresión Logística",
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "matrix": matrix
            })

        elif selected_model == "neural":
            y_pred = nn_model.predict(X)

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            matrix = confusion_matrix(y_true, y_pred).tolist()

            return jsonify({
                "model": "Red Neuronal",
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "matrix": matrix
            })

        else:
            y_pred_log = log_model.predict(X)
            y_pred_nn = nn_model.predict(X)

            # LOGÍSTICA
            acc_log = round(accuracy_score(y_true, y_pred_log) * 100, 2)
            prec_log = round(precision_score(y_true, y_pred_log, zero_division=0) * 100, 2)
            rec_log = round(recall_score(y_true, y_pred_log, zero_division=0) * 100, 2)
            matrix_log = confusion_matrix(y_true, y_pred_log).tolist()

            # RED NEURONAL
            acc_nn = round(accuracy_score(y_true, y_pred_nn) * 100, 2)
            prec_nn = round(precision_score(y_true, y_pred_nn, zero_division=0) * 100, 2)
            rec_nn = round(recall_score(y_true, y_pred_nn, zero_division=0) * 100, 2)
            matrix_nn = confusion_matrix(y_true, y_pred_nn).tolist()

            return jsonify({
                "model": "Comparación de Ambos Modelos",

                "accuracy_log": acc_log,
                "precision_log": prec_log,
                "recall_log": rec_log,
                "matrix_log": matrix_log,

                "accuracy_nn": acc_nn,
                "precision_nn": prec_nn,
                "recall_nn": rec_nn,
                "matrix_nn": matrix_nn
            })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)