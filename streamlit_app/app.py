import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.inference import predict

# Title and Header
st.title('Prediction of Backorders in Inventory Management')
st.header('A Random Forest model trained with a balanced subsample class weight')
st.markdown('created by: **Mudimala Yeshwanth Goud**')

# File Upload
st.subheader("Upload a CSV file")
uploaded_file = st.file_uploader("Choose a file...", type=['csv'])

# If file uploaded
if uploaded_file is not None:
    # Read the uploaded file
    dataframe = pd.read_csv(uploaded_file)
    
    # Display first five rows
    st.write("Loading... Displaying first five rows")
    st.dataframe(data=dataframe.head(), width=730, height=200)
    
    # Correlation Matrix
    st.write("Correlation Matrix")
    fig, ax = plt.subplots()
    numeric_df = dataframe.select_dtypes(include=['float64', 'int64'])
    if not numeric_df.empty:
        sns.heatmap(numeric_df.corr(), ax=ax)
        plt.title('Correlation Matrix')
        st.pyplot(fig)
    else:
        st.write("No numeric columns found for correlation matrix.")
    
    # Predictions
    # Predictions
    st.subheader("Prediction Results")
    
    # We pass the full dataframe to inference, which handles preprocessing
    predictions = predict(dataframe) 
    
    # Create a nice results DataFrame
    results_df = pd.DataFrame(predictions, columns=['Prediction'])
    results_df['Status'] = results_df['Prediction'].map({1: '⚠️ Backorder', 0: '✅ Normal'})
    
    # If 'sku' exists in the original data, add it to results for context
    if 'sku' in dataframe.columns:
        results_df.insert(0, 'Product ID (SKU)', dataframe['sku'])
    
    # Summary Metrics
    total = len(results_df)
    backorders_count = len(results_df[results_df['Prediction'] == 1])
    normal_count = total - backorders_count
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Items", total)
    col2.metric("Normal", normal_count)
    col3.metric("Backorders Detected", backorders_count, delta_color="inverse")

    # Display helpful logic
    if backorders_count > 0:
        st.warning(f"🚨 **Found {backorders_count} potential backorders!** Review them below.")
        # Show backorders first or filtered
        st.dataframe(results_df[results_df['Prediction'] == 1])
        
        st.write("---")
        if st.checkbox("Show all results (including normal items)"):
             st.dataframe(results_df)
    else:
        st.success("🎉 Good news! No backorders predicted in this dataset.")
        if st.checkbox("Show full results"):
             st.dataframe(results_df)
             
    st.write('Predictions Complete.')
