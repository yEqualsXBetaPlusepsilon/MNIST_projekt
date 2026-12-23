# Streamlit-app för att klassificera handskrivna siffror med den tränade modellen.
# Användaren ritar en siffra eller laddar upp en bild. Bilden görs om till samma
# format som MNIST (28x28, vit siffra på svart bakgrund, centrerad) och modellen
# gissar vilken siffra det är.

import numpy as np
import pandas as pd
import joblib
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


# Ladda modellen en gång och spara den i minnet, så att appen går snabbt
@st.cache_resource
def ladda_modell():
    return joblib.load("mnist_model.pkl")


def forbehandla(bild):
    """Gör om en gråskalebild (vit siffra på svart) till MNIST-format."""
    # Hitta området där siffran finns och klipp bort tom bakgrund
    rader = np.where(bild.max(axis=1) > 0)[0]
    kolumner = np.where(bild.max(axis=0) > 0)[0]
    if len(rader) == 0:
        return None
    siffra = bild[rader[0]:rader[-1] + 1, kolumner[0]:kolumner[-1] + 1]

    # Skala om så att största sidan blir 20 pixlar, som i MNIST
    h, w = siffra.shape
    skala = 20 / max(h, w)
    ny_w, ny_h = max(1, round(w * skala)), max(1, round(h * skala))
    siffra = np.array(Image.fromarray(siffra).resize((ny_w, ny_h), Image.LANCZOS))

    # Lägg siffran i mitten av en svart 28x28-bild
    mnist_bild = np.zeros((28, 28))
    topp, vanster = (28 - ny_h) // 2, (28 - ny_w) // 2
    mnist_bild[topp:topp + ny_h, vanster:vanster + ny_w] = siffra

    # Centrera efter siffrans tyngdpunkt, på samma sätt som MNIST är centrerat
    y, x = np.indices(mnist_bild.shape)
    total = mnist_bild.sum()
    dy = round(14 - (y * mnist_bild).sum() / total)
    dx = round(14 - (x * mnist_bild).sum() / total)
    mnist_bild = np.roll(mnist_bild, (dy, dx), axis=(0, 1))

    return mnist_bild


# Sidans innehåll
st.title("Sifferigenkänning med maskininlärning")
st.write("Rita en siffra (0–9) eller ladda upp en bild, så gissar modellen vilken siffra det är.")

modell = ladda_modell()
val = st.radio("Välj metod:", ["Rita en siffra", "Ladda upp en bild"])

bild = None

if val == "Rita en siffra":
    # Ritrutan har svart bakgrund och vit penna, precis som MNIST
    canvas = st_canvas(
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=280,
        height=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key="canvas",
    )
    if canvas.image_data is not None:
        bild = canvas.image_data[:, :, 0].astype(np.uint8)

else:
    fil = st.file_uploader("Ladda upp en bild", type=["png", "jpg", "jpeg"])
    if fil is not None:
        bild = np.array(Image.open(fil).convert("L"))
        # Om bakgrunden är ljus (svart penna på vitt papper) inverteras bilden
        if bild.mean() > 127:
            bild = 255 - bild
        # Ta bort svagt brus i bakgrunden
        bild[bild < 50] = 0

if bild is not None:
    mnist_bild = forbehandla(bild)
    if mnist_bild is not None:
        # Gör om bilden till en rad med 784 pixlar, som modellen tränades på
        x = mnist_bild.reshape(1, -1)
        prediktion = modell.predict(x)[0]
        sannolikheter = modell.predict_proba(x)[0]

        st.subheader(f"Modellen gissar: {prediktion}")
        st.write(f"Säkerhet: {sannolikheter.max():.0%}")

        kol1, kol2 = st.columns(2)
        with kol1:
            st.write("Bilden som modellen ser (28x28):")
            st.image(mnist_bild / 255, width=140, clamp=True)
        with kol2:
            st.write("Sannolikhet per siffra:")
            st.bar_chart(pd.DataFrame({"Sannolikhet": sannolikheter}, index=range(10)))