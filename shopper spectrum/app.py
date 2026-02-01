import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Load pre-trained models
try:
    with open('kmeans.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError as e:
    st.error(f"Pre-trained model file not found: {e}. Please ensure 'kmeans.pkl' and 'scaler.pkl' are in the same directory as app.py.")
    st.stop()

# Load and preprocess dataset
try:
    df = pd.read_csv('online_retail.csv')
    # Assuming standard Online Retail dataset columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
    df = df.dropna(subset=['CustomerID', 'StockCode', 'Description'])
    df['CustomerID'] = df['CustomerID'].astype(int)
    df['Quantity'] = df['Quantity'].astype(int)
    df['UnitPrice'] = df['UnitPrice'].astype(float)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # Create user-item matrix for collaborative filtering
    user_item = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity', aggfunc='sum').fillna(0)
    
    # Compute cosine similarity between items
    item_similarity = cosine_similarity(user_item.T)
    item_similarity_df = pd.DataFrame(item_similarity, index=user_item.columns, columns=user_item.columns)
    
    # Create product name mapping
    product_names = df[['StockCode', 'Description']].drop_duplicates().set_index('StockCode')['Description'].to_dict()
    
except FileNotFoundError:
    st.error("Dataset file 'online_retail.csv' not found. Please ensure it is in the same directory as app.py.")
    st.stop()

# Streamlit App
st.title("Shopper Spectrum")

tab1, tab2 = st.tabs(["Product Recommendation", "Customer Segmentation"])

with tab1:
    st.header("Product Recommendation")
    st.write("Select a product to get top 5 similar products based on item-based collaborative filtering using cosine similarity.")
    
    product_input = st.selectbox("Select a product", list(product_names.values()))
    
    if st.button("Get Recommendations"):
        # Find StockCode for the selected product
        stock_code = [k for k, v in product_names.items() if v == product_input][0]
        
        # Get top 5 similar items (excluding itself)
        similar_items = item_similarity_df[stock_code].sort_values(ascending=False)[1:6]
        
        st.write("Top 5 similar products:")
        for idx, score in similar_items.items():
            st.write(f"- {product_names[idx]} (Similarity Score: {score:.2f})")

with tab2:
    st.header("Customer Segmentation")
    st.write("Enter RFM values to predict customer segment using KMeans clustering.")
    
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=0)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0, value=0)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=0.0)
    
    if st.button("Predict Segment"):
        # Prepare input data
        input_data = np.array([[recency, frequency, monetary]])
        
        # Scale the data
        scaled_data = scaler.transform(input_data)
        
        # Predict cluster
        cluster = kmeans.predict(scaled_data)[0]
        
        # Map cluster to segment label
        labels = {
            0: 'High-Value',
            1: 'Regular',
            2: 'Occasional',
            3: 'At-Risk'
        }
        
        st.write(f"Predicted Segment: {labels.get(cluster, 'Unknown')}")