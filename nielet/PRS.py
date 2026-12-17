# Product Recommendation System
# NIELIT Internship Project
# Technique: Content-Based Filtering using KNN + Cosine Similarity

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ---------------- 1. DATASET ----------------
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

# ---------------- 2. DATA PREPROCESSING ----------------
le_cat = LabelEncoder()
le_brand = LabelEncoder()
df["Category_enc"] = le_cat.fit_transform(df["Category"])
df["Brand_enc"] = le_brand.fit_transform(df["Brand"])

features = df[["Price", "Rating", "Popularity", "Category_enc", "Brand_enc"]]
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

# ---------------- 3. MODEL TRAINING ----------------
model = NearestNeighbors(n_neighbors=6, metric='cosine')
model.fit(features_scaled)

# ---------------- 4. HELPER FUNCTION ----------------
def clean_text(text):
    # Removes space and makes everything small
    # "iPhone 14" -> "iphone14", "IPHONE14" -> "iphone14"
    return text.lower().replace(" ", "").strip()

# Create a clean version of product names for matching
df["Product_clean"] = df["Product"].apply(clean_text)

# ---------------- 5. RECOMMENDATION FUNCTION ----------------
def recommend(product_name, n=4):
    clean_input = clean_text(product_name)
    match = df[df["Product_clean"] == clean_input]

    if match.empty:
        print(f"\n'{product_name}' not found. Please try from the list above.")
        return

    index = match.index[0]
    distances, indices = model.kneighbors([features_scaled[index]])

    print(f"\nCustomers who liked '{df.loc[index, 'Product']}' also liked:\n")
    print(f"{'Product':<25} {'Category':<12} {'Price':<10} {'Rating':<8} {'Similarity'}")
    print("-" * 75)

    count = 0
    for i, dist in zip(indices[0], distances[0]):
        if df.loc[i, "Product"] != df.loc[index, "Product"] and count < n:
            similarity = round((1 - dist) * 100, 1)
            print(f"{df.loc[i, 'Product']:<25} {df.loc[i, 'Category']:<12} Rs.{df.loc[i, 'Price']:<9} {df.loc[i, 'Rating']:<8} {similarity}%")
            count += 1

# ---------------- 6. MAIN MENU ----------------
if __name__ == "__main__":
    print("="*60)
    print("   PRODUCT RECOMMENDATION SYSTEM | NIELIT")
    print("="*60)
    print("\nAvailable Products:")
    for i, p in enumerate(df["Product"], 1):
        print(f"{i}. {p}")

    while True:
        choice = input("\nEnter product name (press 'q' to exit): ")
        if choice.lower().strip() == 'q':
            print("Thank You!")
            break
        recommend(choice, n=4)