# Retail Profit Analysis
## 🚀 Live Demo
**[Open Retail Profit Analysis →](https://retail-profit-analysis-fx3nrbwa3njdxx9xzctufx.streamlit.app/)**


A Streamlit web application for exploring synthetic retail order data, comparing regression models for profit prediction, and testing discount scenarios[cite: 1].

> **Disclaimer:** Synthetic retail dataset — for learning only, not real business evidence[cite: 1].

## Features

- **Overview:** Displays KPI metrics (total revenue, total profit, profit margin, loss-making order share), bar charts of profit by product category and region, monthly profit trends, and loss-making order percentages by category[cite: 1].
- **Model Results:** Trains and compares `LinearRegression` and `RandomForestRegressor` (80/20 train/test split) using `MAE`, `RMSE`, and `R2` with `ColumnTransformer` preprocessing (`SimpleImputer` + `OneHotEncoder`)[cite: 1].
- **Discount Scenario:** Compares Random Forest ML profit estimates against the exact profit formula across preset discounts (`0%`–`30%`) and a custom slider (`0%`–`50%`)[cite: 1].

## Project Files

- `retail_app.py` — Main Streamlit application[cite: 1].
- `RETAIL_PROJECT.ipynb` — Exploratory analysis, data cleaning, correlation checks, and model experimentation notebook[cite: 2].
- `Retail_Cleaned.csv` — Cleaned dataset (optional if uploaded interactively in the app)[cite: 1].
- `requirements.txt` — Python dependencies for local runs and Streamlit Community Cloud.

## Expected CSV Schema

`Retail_Cleaned.csv` (or an uploaded CSV) must include these columns[cite: 1]:

- **Required:** `order_date`, `quantity`, `unit_price`, `unit_cost`, `discount_rate`, `shipping_cost`, `sales_revenue`, `profit`, `region`, `customer_segment`, `sales_channel`, `product_category`[cite: 1]
- **Optional repair column:** `total_cost` (used to backfill missing `unit_cost` values via `total_cost / quantity`)[cite: 1]

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
