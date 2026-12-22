import json, joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt, seaborn as sns

st.set_page_config("House Price Prediction", "🏠", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.pkl"), pd.read_csv("house_prices.csv"), json.load(open("metrics.json"))

model, df, metrics = load()

def inr(v):
    s = str(int(round(v)))
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:]); head = head[:-2]
    return "₹" + ",".join(parts + [tail])

st.title("🏠 House Price Prediction System")
home, predict, charts, about = st.tabs(["Home", "Predict Price", "Visualizations", "About"])

with home:
    st.write("Estimate the selling price of a house with a Random Forest model.")
    a, b, c = st.columns(3)
    a.metric("Records", len(df)); b.metric("Median price", inr(df.house_price.median()))
    c.metric("R² score", f"{metrics['R2']:.3f}")

with predict:
    st.subheader("House Details")
    a, b = st.columns(2)
    area = a.number_input("Area (sq ft)", 500, 4000, 1500, 50)
    bed = a.slider("Bedrooms", 1, 6, 3)
    bath = a.slider("Bathrooms", 1, 5, 2)
    floors = b.slider("Floors", 1, 3, 1)
    age = b.slider("Property age (years)", 0, 40, 5)
    loc = b.selectbox("Location", sorted(df.location.unique()))
    park = b.radio("Parking", ["Yes", "No"], horizontal=True)
    if bed * 200 > area:
        st.error("Too many bedrooms for this area. Please check the values.")
    elif st.button("Predict House Price", type="primary"):
        row = pd.DataFrame([dict(area_sqft=area, bedrooms=bed, bathrooms=bath, floors=floors,
                                 property_age=age, location=loc, parking=park)])
        price = model.predict(row)[0]
        low, high = df.house_price.quantile([.33, .66])
        cat = "Budget" if price < low else "Mid-Range" if price < high else "Premium"
        st.success(f"Estimated price: {inr(price)}")
        x, y = st.columns(2)
        x.metric("Category", cat); y.metric("Price per sq ft", inr(price / area))
        med = df[df.location == loc].house_price.median()
        st.info(f"This is {abs(price / med - 1):.0%} {'above' if price > med else 'below'} "
                f"the median price in {loc} ({inr(med)}).")

with charts:
    a, b = st.columns(2)
    fig, ax = plt.subplots(); sns.scatterplot(df, x="area_sqft", y=df.house_price / 1e5, hue="location", ax=ax)
    ax.set(title="Area vs Price", ylabel="Price (lakh INR)"); a.pyplot(fig)
    fig, ax = plt.subplots(); sns.barplot(df, x="location", y=df.house_price / 1e5, ax=ax)
    ax.set(title="Average price by location", ylabel="Price (lakh INR)"); b.pyplot(fig)
    fig, ax = plt.subplots(); sns.histplot(df.house_price / 1e5, ax=ax)
    ax.set(title="Price distribution", xlabel="Price (lakh INR)"); a.pyplot(fig)
    b.image("evaluation.png")

with about:
    st.write("IBM AI & ML internship project. The dataset is synthetic and for education only, "
             "so predictions are not real market valuations.")
