# ===== 1. Importer les bibliothèques =====

import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# ===== 2. Lire et préparer les données =====

df = pd.read_csv("churn_data.csv")

# Transformer les catégories « abonnement » en colonnes 0/1
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

y = df["churn"]


# ===== 3. Entraîner le modèle =====

# random_state=42 : assurer la reproductibilité en CI
modele = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

modele.fit(X, y)


# ===== 4. Enregistrer le modèle dans le dossier model =====

# Supprimer l'ancien dossier avant chaque entraînement
# Indispensable pour les exécutions successives dans Jenkins
shutil.rmtree("model", ignore_errors=True)

# Enregistrer le modèle sans démarrer un serveur MLflow
mlflow.sklearn.save_model(
    modele,
    "model",
    serialization_format="cloudpickle"
)

print("Modèle entraîné et écrit dans le dossier model/")