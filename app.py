from flask import Flask, request, jsonify  # type: ignore
import joblib
import numpy as np
import pandas as pd

# créer l'application
app = Flask(__name__)

# charger le modèle
model = joblib.load("linear_regression_ftth.pkl")

@app.route("/")
def home():
    return "API de prédiction FTTH - OK"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # créer un DataFrame avec EXACTEMENT les mêmes colonnes
    X = pd.DataFrame([{
        "debut_deploiement": data["debut_deploiement"],
        "nombre_de_pm": data["nombre_de_pm"],
        "pm_a_terme": data["pm_a_terme"],
        "locaux_meilleure_estimation": data["locaux_meilleure_estimation"],
        "conseil_de_territoire": data["conseil_de_territoire"]
    }])

    prediction = model.predict(X)

    return jsonify({
        "duree_deploiement_annees": float(prediction[0])
    })


# @app.route("/predict", methods=["POST"])
# def predict():
#     data = request.get_json()

#     # récupérer les variables (dans le bon ordre)
#     debut_deploiement = data["debut_deploiement"]
#     locaux = data["locaux_meilleure_estimation"]
#     nombre_pm = data["nombre_de_pm"]
#     pm_a_terme = data["pm_a_terme"]
#     conseil = data["conseil_de_territoire"]

#     X = np.array([[ 
#         debut_deploiement,
#         locaux,
#         nombre_pm,
#         pm_a_terme,
#         conseil
#     ]])

#     prediction = model.predict(X)

#     return jsonify({
#         "duree_deploiement_annees": float(prediction[0])
#     })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
