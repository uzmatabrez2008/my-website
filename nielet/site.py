# Product Recommendation System - Website Version
# NIELIT Internship Project

import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Product Recommendation", page_icon="🛒", layout="wide")
st.title("🛒 Product Recommendation System")
st.write("Select any product and get similar product recommendations instantly.")
st.markdown("---")

# ---------------- DATASET ----------------
data = {
    "Product": [
        "iPhone 14", "Samsung Galaxy S23", "OnePlus 11", "Redmi Note 12",
        "MacBook Air M2", "HP Pavilion Laptop", "Dell Inspiron 15", "Lenovo IdeaPad",
        "Sony WH-1000XM5", "AirPods Pro 2", "Boat Airdopes", "JBL Tune 760",
        "Logitech Mouse", "HP Wireless Mouse", "Dell Keyboard", "Zebronics Keyboard",
        "iPad Air", "Samsung Tab S8", "Apple Watch Series 8", "Noise ColorFit Pro"
    ],
    "Category": [
        "Mobile", "Mobile", "Mobile", "Mobile",
        "Laptop", "Laptop", "Laptop", "Laptop",
        "Audio", "Audio", "Audio", "Audio",
        "Peripherals", "Peripherals", "Peripherals", "Peripherals",
        "Tablet", "Tablet", "Wearable", "Wearable"
    ],
    "Brand": [
        "Apple", "Samsung", "OnePlus", "Redmi",
        "Apple", "HP", "Dell", "Lenovo",
        "Sony", "Apple", "Boat", "JBL",
        "Logitech", "HP", "Dell", "Zebronics",
        "Apple", "Samsung", "Apple", "Noise"
    ],
    "Price": [
        69999, 74999, 56999, 17999,
        99900, 62990, 58990, 52990,
        29990, 19999, 1499, 4999,
        1495, 799, 1299, 999,
        59900, 52999, 45900, 2999
    ],
    "Rating": [
        4.8, 4.7, 4.6, 4.3,
        4.9, 4.5, 4.4, 4.3,
        4.8, 4.7, 4.2, 4.4,
        4.5, 4.1, 4.3, 4.0,
        4.8, 4.6, 4.7, 4.1
    ],
    "Popularity": [
        95, 92, 88, 90,
        94, 85, 82, 80,
        93, 95, 89, 84,
        86, 78, 75, 70,
        91, 87, 90, 82
    ]
}

df = pd.DataFrame(data)

# ---------------- MODEL ----------------
le_cat = LabelEncoder()
le_brand = LabelEncoder()
df["Category_enc"] = le_cat.fit_transform(df["Category"])
df["Brand_enc"] = le_brand.fit_transform(df["Brand"])

features = df[["Price", "Rating", "Popularity", "Category_enc", "Brand_enc"]]
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

model = NearestNeighbors(n_neighbors=5, metric='cosine')
model.fit(features_scaled)

# ---------------- WEBSITE UI ----------------
selected_product = st.selectbox("Choose a Product:", df["Product"].tolist())

if st.button("Get Recommendations"):
    index = df[df["Product"] == selected_product].index[0]
    distances, indices = model.kneighbors([features_scaled[index]])

    st.subheader(f"Because you liked '{selected_product}', you may also like:")
    st.markdown("---")

    cols = st.columns(4)
    count = 0
    for i, dist in zip(indices[0], distances[0]):
        if df.loc[i, "Product"] != selected_product and count < 4:
            similarity = round((1 - dist) * 100, 1)
            with cols[count]:
                st.markdown(f"### {df.loc[i, 'Product']}")
                st.write(f"**Category:** {df.loc[i, 'Category']}")
                st.write(f"**Brand:** {df.loc[i, 'Brand']}")
                st.write(f"**Price:** Rs. {df.loc[i, 'Price']}")
                st.write(f"**Rating:** ⭐ {df.loc[i, 'Rating']}")
                st.success(f"Similarity: {similarity}%")
            count += 1

st.markdown("---")
st.write("Developed by [uzma tabrez] | NIELIT Internship Project")