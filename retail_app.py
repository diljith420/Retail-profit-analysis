import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Retail Profit Analysis", page_icon="🛒", layout="wide")
st.title("🛒 Retail Profit Analysis")
st.caption("Synthetic retail dataset - for learning only, not real business evidence.")

CSV_NAME = "Retail_Cleaned.csv"
NUM = ["quantity", "unit_price", "unit_cost", "discount_rate", "shipping_cost", "month", "year"]
CAT = ["region", "customer_segment", "sales_channel", "product_category"]
REQUIRED = ["order_date", "quantity", "unit_price", "unit_cost", "discount_rate", "shipping_cost",
            "sales_revenue", "profit"] + CAT


# ---------------------------------------------------------------- load data
if os.path.exists(CSV_NAME):
    raw = pd.read_csv(CSV_NAME)
else:
    uploaded = st.file_uploader(f"'{CSV_NAME}' not found in this folder. Upload your cleaned CSV:", type="csv")
    if uploaded is None:
        st.stop()
    raw = pd.read_csv(uploaded)

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(f"These columns are missing from the CSV: {missing}")
    st.stop()

df = raw.copy()
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
if "total_cost" in df.columns:  # repair any missing unit_cost from total_cost / quantity
    df["unit_cost"] = df["unit_cost"].fillna(df["total_cost"] / df["quantity"])
df["month"] = df["order_date"].dt.month
df["year"] = df["order_date"].dt.year
df = df.dropna(subset=["order_date", "profit"])


# ---------------------------------------------------------------- model
@st.cache_resource
def train_models(data):
    x = data[NUM + CAT]
    y = data["profit"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    def make_pipe(model):
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ])
        return Pipeline([("prep", prep), ("model", model)])

    models = {
        "Linear Regression": make_pipe(LinearRegression()),
        "Random Forest": make_pipe(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    }
    rows = []
    for name, pipe in models.items():
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        rows.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
            "R2": round(r2_score(y_test, pred), 3),
        })
    return models, pd.DataFrame(rows)


tab1, tab2, tab3 = st.tabs(["📊 Overview", "🤖 Model Results", "🏷️ Discount Scenario"])

# ================================================================ TAB 1
with tab1:
    revenue = df["sales_revenue"].sum()
    profit = df["profit"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"{revenue:,.0f}")
    c2.metric("Total Profit", f"{profit:,.0f}")
    c3.metric("Profit Margin", f"{(profit / revenue * 100) if revenue else 0:.1f}%")
    c4.metric("Loss-making Orders", f"{(df['profit'] < 0).mean() * 100:.1f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Profit by Product Category")
        st.bar_chart(df.groupby("product_category")["profit"].sum().sort_values(ascending=False))
    with right:
        st.subheader("Profit by Region")
        st.bar_chart(df.groupby("region")["profit"].sum().sort_values(ascending=False))

    st.subheader("Monthly Profit Trend")
    monthly = df.set_index("order_date")["profit"].resample("MS").sum()
    st.line_chart(monthly)

    st.subheader("Share of Loss-making Orders by Category")
    loss = (df.assign(loss=df["profit"] < 0)
              .groupby("product_category")["loss"].mean().mul(100).round(1)
              .sort_values(ascending=False).rename("% loss-making orders"))
    st.dataframe(loss, use_container_width=True)

# ================================================================ TAB 2
with tab2:
    st.subheader("Model Comparison (80/20 split)")
    with st.spinner("Training models..."):
        models, scores = train_models(df)
    st.dataframe(scores, use_container_width=True, hide_index=True)
    st.info(
        "Features are known before the order is placed (quantity, price, cost, discount, shipping, "
        "category, region, segment, channel, month, year). sales_revenue, total_cost and profit are "
        "excluded to avoid data leakage."
    )

# ================================================================ TAB 3
with tab3:
    st.subheader("What happens to profit if the discount changes?")
    st.caption("Everything is held constant except the discount. Units sold stay the same.")
    models, scores = train_models(df)
    rf = models["Random Forest"]

    a, b, c = st.columns(3)
    category = a.selectbox("Product category", sorted(df["product_category"].unique()))
    region = a.selectbox("Region", sorted(df["region"].unique()))
    segment = b.selectbox("Customer segment", sorted(df["customer_segment"].unique()))
    channel = b.selectbox("Sales channel", sorted(df["sales_channel"].unique()))
    quantity = c.number_input("Quantity", min_value=1, value=int(df["quantity"].median()))
    unit_price = c.number_input("Unit price", min_value=1.0, value=float(round(df["unit_price"].median(), 2)))
    unit_cost = c.number_input("Unit cost", min_value=0.0, value=float(round(df["unit_cost"].median(), 2)))
    shipping = c.number_input("Shipping cost", min_value=0.0, value=float(round(df["shipping_cost"].median(), 2)))
    month = a.slider("Month", 1, 12, 6)
    year = b.selectbox("Year", sorted(df["year"].dropna().astype(int).unique()))

    def scenario_row(d):
        return {"quantity": quantity, "unit_price": unit_price, "unit_cost": unit_cost,
                "discount_rate": d, "shipping_cost": shipping, "month": month, "year": year,
                "region": region, "customer_segment": segment,
                "sales_channel": channel, "product_category": category}

    def formula_profit(d):
        return quantity * unit_price * (1 - d) - quantity * unit_cost - shipping

    discounts = [0.0, 0.1, 0.2, 0.3]
    ml_pred = rf.predict(pd.DataFrame([scenario_row(d) for d in discounts]))
    table = pd.DataFrame({
        "Discount": [f"{int(d * 100)}%" for d in discounts],
        "ML estimate (Random Forest)": np.round(ml_pred, 2),
        "Exact formula": [round(formula_profit(d), 2) for d in discounts],
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.line_chart(table.set_index("Discount")[["ML estimate (Random Forest)", "Exact formula"]])

    custom = st.slider("Try your own discount", 0.0, 0.5, 0.15, 0.05)
    custom_ml = float(rf.predict(pd.DataFrame([scenario_row(custom)]))[0])
    m1, m2 = st.columns(2)
    m1.metric(f"ML profit at {custom:.0%}", f"{custom_ml:,.2f}")
    m2.metric(f"Formula profit at {custom:.0%}", f"{formula_profit(custom):,.2f}")
    if formula_profit(custom) < 0:
        st.warning("At this discount the order loses money.")
