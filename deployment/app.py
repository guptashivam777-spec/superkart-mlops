"""
SuperKart Sales Forecast - Streamlit front end.
Loads the registered model from the Hugging Face model hub and predicts
product-store revenue for a single item or a whole CSV.
"""
import os

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_REPO = os.getenv("MODEL_REPO", "your-hf-username/superkart-sales-model")
MODEL_FILE = "best_superkart_model.joblib"
REFERENCE_YEAR = 2025  # must match prep.py

# The four SuperKart stores and their fixed attributes
STORES = {
    "OUT001": {"Store_Establishment_Year": 1987, "Store_Size": "High",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type1"},
    "OUT002": {"Store_Establishment_Year": 1998, "Store_Size": "Small",
               "Store_Location_City_Type": "Tier 3", "Store_Type": "Food Mart"},
    "OUT003": {"Store_Establishment_Year": 1999, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 1", "Store_Type": "Departmental Store"},
    "OUT004": {"Store_Establishment_Year": 2009, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type2"},
}
PRODUCT_TYPES = ["Fruits and Vegetables", "Snack Foods", "Frozen Foods", "Dairy",
                 "Household", "Baking Goods", "Canned", "Health and Hygiene", "Meat",
                 "Soft Drinks", "Breads", "Hard Drinks", "Others", "Starchy Foods",
                 "Breakfast", "Seafood"]


@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return joblib.load(path)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning used in training to raw SuperKart-style rows."""
    df = df.copy()
    if "Store_Id" in df.columns and "Store_Type" not in df.columns:
        df = df.join(df["Store_Id"].map(STORES).apply(pd.Series))
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})
    if "Store_Age" not in df.columns:
        df["Store_Age"] = REFERENCE_YEAR - df["Store_Establishment_Year"]
    drop = ["Product_Id", "Store_Id", "Store_Establishment_Year", "Product_Store_Sales_Total"]
    return df.drop(columns=[c for c in drop if c in df.columns])


st.set_page_config(page_title="SuperKart Sales Forecast", page_icon="🛒", layout="wide")
st.title("SuperKart Sales Forecast")
st.caption("Predicts total revenue for a product in a given store.")

model = load_model()
single_tab, batch_tab = st.tabs(["Single prediction", "Batch prediction (CSV)"])

# ---------------------------------------------------------------- single
with single_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Product")
        product_type = st.selectbox("Product type", PRODUCT_TYPES)
        sugar = st.selectbox("Sugar content", ["Low Sugar", "Regular", "No Sugar"])
        weight = st.number_input("Weight", min_value=4.0, max_value=22.0, value=12.66, step=0.1)
        mrp = st.number_input("MRP", min_value=31.0, max_value=266.0, value=146.74, step=1.0)
        area = st.slider("Allocated display area (share)", 0.004, 0.298, 0.056, step=0.001)
    with right:
        st.subheader("Store")
        store_id = st.selectbox("Store", list(STORES))
        store = STORES[store_id]
        st.write(f"**Type:** {store['Store_Type']}  \n"
                 f"**Size:** {store['Store_Size']}  \n"
                 f"**City tier:** {store['Store_Location_City_Type']}  \n"
                 f"**Established:** {store['Store_Establishment_Year']}")

    # collect inputs into a single-row dataframe
    input_df = pd.DataFrame([{
        "Product_Weight": weight,
        "Product_Sugar_Content": sugar,
        "Product_Allocated_Area": area,
        "Product_Type": product_type,
        "Product_MRP": mrp,
        **store,
    }])
    st.markdown("**Model input**")
    st.dataframe(input_df, hide_index=True)

    if st.button("Predict revenue", type="primary"):
        prediction = float(model.predict(prepare_features(input_df))[0])
        st.metric("Forecast product-store revenue", f"{prediction:,.2f}")

# ---------------------------------------------------------------- batch
with batch_tab:
    st.write("Upload a CSV in the original SuperKart format (Store_Id alone is enough "
             "for store details). The target column is ignored if present.")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        raw = pd.read_csv(upload)
        result = raw.copy()
        result["Predicted_Sales"] = model.predict(prepare_features(raw)).round(2)
        st.dataframe(result.head(50), hide_index=True)
        st.metric("Total forecast revenue", f"{result['Predicted_Sales'].sum():,.0f}")
        st.download_button("Download predictions", result.to_csv(index=False),
                           file_name="superkart_predictions.csv", mime="text/csv")
