import streamlit as st
from src.infer import predict
from src.calorie_estimator import get_nutrition
from src.recommender import recommend_healthier

st.title("🍕 Food Nutrition Analyzer & Meal Recommender")

uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "png"])

if uploaded_file:
    with open("examples/temp.jpg", "wb") as f:
        f.write(uploaded_file.read())

    st.image("examples/temp.jpg", caption="Uploaded Food", use_column_width=True)
    label = predict("examples/temp.jpg")

    st.subheader(f"Prediction: Food class #{label}")
    nutrition = get_nutrition("Pizza")  # demo with Pizza for now
    st.write("Nutrition info:", nutrition)

    st.subheader("Healthier alternatives")
    st.write(recommend_healthier("Pizza"))
