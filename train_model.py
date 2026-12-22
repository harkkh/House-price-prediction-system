"""Creates house_prices.csv (synthetic data), trains the model and saves model.pkl."""
import json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(42)
n = 1000
rates = {"City Center": 9000, "Urban": 6500, "Suburban": 4800, "Rural": 2800}  # INR per sq ft
area = rng.integers(500, 4001, n)
bed = np.clip(area // 700 + rng.integers(0, 2, n), 1, 6)
bath = np.clip(bed + rng.integers(-1, 2, n), 1, 5)
floors = rng.integers(1, 4, n)
age = rng.integers(0, 41, n)
loc = rng.choice(list(rates), n, p=[.2, .3, .35, .15])
park = rng.choice(["Yes", "No"], n, p=[.7, .3])
price = area * np.array([rates[x] for x in loc]) * (1 - 0.008 * age)
price += bed * 150000 + bath * 100000 + floors * 80000 + (park == "Yes") * 300000
price = (price * rng.normal(1, 0.07, n)).round(-3).astype(int)
df = pd.DataFrame(dict(area_sqft=area, bedrooms=bed, bathrooms=bath, floors=floors,
                       property_age=age, location=loc, parking=park, house_price=price))
df.to_csv("house_prices.csv", index=False)

X, y = df.drop(columns="house_price"), df.house_price
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
model = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"),
                                 ["location", "parking"])], remainder="passthrough")),
    ("rf", RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42))])
model.fit(Xtr, ytr)
pred = model.predict(Xte)
m = {"MAE": mean_absolute_error(yte, pred), "MSE": mean_squared_error(yte, pred),
     "R2": r2_score(yte, pred)}
joblib.dump(model, "model.pkl", compress=3)
json.dump(m, open("metrics.json", "w"))
print(m)

plt.figure(figsize=(7, 4)); sns.scatterplot(x=yte / 1e5, y=pred / 1e5)
plt.xlabel("Actual (lakh INR)"); plt.ylabel("Predicted (lakh INR)")
plt.title("Actual vs Predicted"); plt.tight_layout(); plt.savefig("evaluation.png", dpi=110)
