# API Prédiction de Churn Client

API de Machine Learning pour prédire le risque de churn d'un client, construite avec **FastAPI** et déployée sur **Render**.

**Documentation & Test Live :** `https://mon-api-ml.onrender.com/docs`

## Stack

- **FastAPI** — framework API REST
- **Pydantic** — validation des données
- **scikit-learn** — modèle Gradient Boosting
- **uvicorn** — serveur ASGI production

## Lancer en local

```bash
pip install -r requirements.txt
python scripts/train_model.py     # génère model.pkl (une seule fois)
cp .env.example .env              # configurer la clé d'API (optionnel en local)
uvicorn main:app --reload
```

Ouvrez `http://localhost:8000/docs` pour la documentation interactive.

## Déploiement sur Render

1. Pusher ce repo sur GitHub (public)
2. [render.com](https://render.com) → **New > Web Service** → connecter le repo
3. Paramètres :
   - **Build Command** : `pip install -r requirements.txt && python scripts/train_model.py`
   - **Start Command** : `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Onglet **Environment** → ajouter `API_KEY_SECRET`
5. Cliquer **Create Web Service**

## Endpoints

| Méthode | URL | Auth | Description |
|---------|-----|------|-------------|
| GET | `/` | — | Infos API |
| GET | `/health` | — | Health check |
| POST | `/predict` | `X-API-Key` | Prédiction de churn |

## Tests

```bash
pytest tests/ -v
```

## Sécurité

- Aucun secret dans le code — variables d'environnement via `.env` (local) ou Render (prod)
- Endpoint `/predict` protégé par header `X-API-Key`
- Fichier `.env` dans `.gitignore`
