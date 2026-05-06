import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.utils import resample
import joblib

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

df = pd.read_csv(
    "adult.csv",
    names=columns,
    skipinitialspace=True
)

print("Primeras filas del dataset:")
print(df.head())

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

# limpiar espacios
for col in categorical_columns:
    df[col] = df[col].astype(str).str.strip()

# reemplazar ? por la moda
for col in categorical_columns:
    if "?" in df[col].values:
        moda = df[col].mode()[0]
        df[col] = df[col].replace("?", moda)

# limpiar target
df["income"] = df["income"].astype(str).str.strip()

# convertir target a binario
df["income"] = df["income"].apply(
    lambda x: 1 if ">50K" in x else 0
)

print("\nDistribución original:")
print(df["income"].value_counts())

mayoria = df[df["income"] == 0]
minoria = df[df["income"] == 1]

minoria_balanceada = resample(
    minoria,
    replace=True,
    n_samples=len(mayoria),
    random_state=42
)

df = pd.concat([mayoria, minoria_balanceada])

print("\nDistribución balanceada:")
print(df["income"].value_counts())

label_encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nTipos de datos:")
print(df.dtypes)

print("\nCantidad de filas:", len(df))

X = df.drop("income", axis=1)
y = df["income"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

log_model = LogisticRegression(
    max_iter=3000
)

log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

print("\n==============================")
print("REGRESIÓN LOGÍSTICA")
print("==============================")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred_log))

nn_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    learning_rate="adaptive",
    max_iter=1500,
    random_state=42
)

nn_model.fit(X_train, y_train)

y_pred_nn = nn_model.predict(X_test)

print("\n==============================")
print("RED NEURONAL")
print("==============================")
print("Accuracy:", accuracy_score(y_test, y_pred_nn))
print("Precision:", precision_score(y_test, y_pred_nn))
print("Recall:", recall_score(y_test, y_pred_nn))
print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred_nn))

joblib.dump(log_model, "logistic_model.pkl")
joblib.dump(nn_model, "neural_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("\nModelos guardados correctamente:")
print("logistic_model.pkl")
print("neural_model.pkl")
print("scaler.pkl")
print("label_encoders.pkl")