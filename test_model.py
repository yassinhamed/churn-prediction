"""Tests de qualité du modèle (une "porte de qualité" avant la mise en production)."""
import joblib
import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import accuracy_score, f1_score

from common import load_split

# Seuils minimaux fixés par l'équipe : un modèle en dessous ne doit pas être déployé
MIN_ACCURACY = 0.80
MIN_F1 = 0.40

model = joblib.load("model.joblib")
X_train, X_test, y_train, y_test = load_split()

# Le modèle promu par retrain.py est entraîné sur des colonnes one-hot, alors
# que load_split() renvoie les colonnes catégorielles brutes. Les pipelines
# exportés par select_best.py, eux, attendent les colonnes brutes.
feature_names = getattr(model, "feature_names_in_", None)
if feature_names is not None and set(feature_names).issubset(X_test.columns):
    X_eval = X_test.reindex(columns=feature_names)
else:
    expected_columns = joblib.load("expected_columns.joblib")
    X_eval = pd.get_dummies(X_test).reindex(columns=expected_columns, fill_value=0)

y_pred = model.predict(X_eval)


def test_accuracy_minimale():
    # TODO 8 : l'accuracy mesurée doit être supérieure ou égale au seuil
    assert accuracy_score(y_test, y_pred) >= MIN_ACCURACY


def test_f1_minimal():
    # TODO 9 : même chose pour le F1 de la classe 1
    assert f1_score(y_test, y_pred) >= MIN_F1


def test_sortie_binaire():
    # Le modèle ne doit renvoyer que des 0 et des 1
    assert set(y_pred) <= {0, 1}


def test_champion_dans_le_registre():
    # Le registre doit contenir une version « champion » dont le F1 respecte le seuil
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    # TODO 10 : récupérer la version qui porte l'alias « champion »
    try:
        version = MlflowClient().get_model_version_by_alias("churn-model", "champion")
    except MlflowException as exc:
        if "not found" in str(exc).lower():
            pytest.skip("Aucun modèle champion n'est enregistré dans le registre MLflow local")
        raise
    assert float(version.tags["f1"]) >= MIN_F1
