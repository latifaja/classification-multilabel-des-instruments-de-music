# Architecture du projet
![alt text](imageArchitecture.png)

# API Flask pour tester le modèle

## Installation

1. Créer et activer un environnement virtuel (recommandé).
2. Installer les dépendances :

```bash
pip install -r requirements-api.txt
```

> Si vous ne voulez pas installer la version GPU de TensorFlow, installez `tensorflow-cpu` à la place.

## Lancer l'API

```bash
python api.py
```

L'API écoute sur `http://0.0.0.0:5000`.

## Endpoints

- `GET /health` — vérifie si le serveur et le modèle sont chargés.
- `POST /predict` — envoyer un fichier audio (multipart/form-data, champ `file`) pour obtenir la prédiction.

Exemple curl :

```bash
curl -X POST -F "file=@/chemin/vers/exemple.ogg" http://localhost:5000/predict
```

La réponse renvoie `predictions` (liste brute retournée par le modèle) et `topk` (top-5 index/score).

## Notes

- Le pipeline utilise `SAMPLE_RATE=32000` et tronque/pad à `DURATION=10s`. Adaptez dans `api.py` si nécessaire selon le prétraitement attendu par le modèle.
- Le spectrogramme mel est converti en image (redimensionnée à `224x224`) puis converti en 3 canaux (RGB) en utilisant : `SAMPLE_RATE=22050`, `DURATION=3s`, `N_MELS=128`.
- L'API fournit désormais un mapping des indices vers les noms d'instruments (`instrument_names`, 20 classes). `topk` et `detected` renvoient `label` et `score` pour chaque prédiction.
