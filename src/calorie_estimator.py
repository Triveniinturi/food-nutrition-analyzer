import pandas as pd

def get_nutrition(food_name):
    df = pd.read_csv("data/nutrition_db.csv")
    food = df[df['food'].str.lower() == food_name.lower()]
    if not food.empty:
        return food.to_dict(orient="records")[0]
    else:
        return {"calories": None, "protein": None, "carbs": None, "fat": None}

