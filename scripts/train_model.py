"""
Entraîne un modèle de churn démo et le sauvegarde dans model.pkl.
À lancer une fois : python scripts/train_model.py
"""
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(42)
n = 2000

tenure = rng.uniform(1, 72, n)
monthly_charges = rng.uniform(20, 120, n)
num_products = rng.integers(1, 5, n).astype(float)
has_support = rng.integers(0, 2, n).astype(float)

churn_prob = (
    0.6 * (1 - tenure / 72)
    + 0.3 * (monthly_charges / 120)
    - 0.2 * (num_products / 4)
    - 0.1 * has_support
    + rng.normal(0, 0.05, n)
)
y = (churn_prob > 0.4).astype(int)

X = np.column_stack([tenure, monthly_charges, num_products, has_support])

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", GradientBoostingClassifier(n_estimators=100, random_state=42)),
])
pipeline.fit(X, y)

joblib.dump(pipeline, "model.pkl")
print(f"Modèle entraîné et sauvegardé : model.pkl")
print(f"Features : tenure, monthly_charges, num_products, has_support")
print(f"Accuracy approx. : {pipeline.score(X, y):.2%}")
