import pandas as pd

def recommend_healthier(food_name):
    df = pd.read_csv("data/nutrition_db.csv")
    food = df[df['food'].str.lower() == food_name.lower()]
    if food.empty:
        return "Food not found in DB"

    calories = food["calories"].values[0]
    healthier = df[df["calories"] < calories].sort_values("calories").head(3)
    return healthier[["food", "calories"]].to_dict(orient="records")
