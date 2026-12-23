# Klassificering av handskrivna siffror (MNIST)

Projekt i kursen Artificiell intelligens. En random forest-modell tränas för att känna igen
handskrivna siffror i MNIST-datasetet, och modellen används i en Streamlit-app där man kan
rita eller ladda upp en siffra.

## Innehåll
- `mnist.ipynb` – dataanalys, modelljämförelse, finjustering och utvärdering
- `app.py` – Streamlit-app som använder den tränade modellen
- `mnist_model.pkl` – den tränade modellen
- `requirements.txt` – paket som behövs för att köra projektet

## Resultat
Random forest fick 96,7 procent accuracy på testdatan.

## Kör appen
```
pip install -r requirements.txt
streamlit run app.py
```