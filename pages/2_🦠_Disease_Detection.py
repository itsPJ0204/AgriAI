"""
Disease Detection Page - Simplified
====================================
Image-based crop disease detection and pesticide recommendations.
"""

import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
from agri_utils import (
    load_disease_model,
    predict_disease_from_image,
    get_pesticide_recommendation,
)


def main():
    st.set_page_config(
        page_title="Disease Detection - AgriAI",
        page_icon="🦠",
        layout="wide",
    )
    
    st.title("🦠 Disease Detection")
    
    # Load model
    model_info = load_disease_model()
    model = model_info.get("model")

    if model_info.get("status") == "success":
        st.success("Disease model loaded successfully")
        st.caption(f"Model path: {model_info.get('path')}")
    else:
        st.warning(model_info.get("message", "Disease model could not be loaded."))
        st.caption(f"Attempted path: {model_info.get('path', 'unknown')}")
    
    st.markdown("---")
    
    # Two-column layout
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("📸 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose a leaf/crop image (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="disease_uploader",
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True, caption="Uploaded image")
            st.session_state["disease_image"] = image
            st.session_state["image_name"] = uploaded_file.name
    
    with col2:
        st.subheader("📋 Settings")
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.3,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help="Minimum confidence to report a disease",
        )
        
        st.markdown("**Sample crops**")
        st.info("Rice, Corn, Wheat, Tomato, Potato, Chili")
    
    st.markdown("---")
    
    # Detection button
    if st.button("🔍 Detect Disease", use_container_width=True, key="detect_btn"):
        if "disease_image" not in st.session_state:
            st.error("Please upload an image first")
        else:
            with st.spinner("Analyzing image..."):
                image = st.session_state["disease_image"]
                
                results = predict_disease_from_image(
                    model,
                    image,
                    class_names=model_info.get("class_names"),
                )
            
            st.session_state["disease_results"] = results
            st.session_state["confidence_threshold"] = confidence_threshold
            st.success("✅ Detection complete!")
    
    st.markdown("---")
    
    # Display Results
    if "disease_results" in st.session_state:
        st.subheader("📋 Results")
        
        results = st.session_state["disease_results"]
        disease = results["disease"]
        confidence = results["confidence"]
        
        col_r1, col_r2 = st.columns(2, gap="large")
        
        with col_r1:
            st.write("**Detected Disease**")
            st.subheader(disease)
            st.write(f"Confidence: {confidence*100:.1f}%")
        
        with col_r2:
            st.write("**Risk Level**")
            if confidence > 0.7:
                st.error("🔴 High Risk - Immediate action needed")
            elif confidence > 0.5:
                st.warning("🟡 Medium Risk - Monitor closely")
            else:
                st.success("🟢 Low Risk - Continue observation")
        
        st.markdown("---")
        
        # Pesticide recommendations
        st.subheader("💊 Recommended Pesticides")
        
        pesticides = get_pesticide_recommendation(disease)
        
        for i, pesticide in enumerate(pesticides[:3], 1):
            st.write(f"**{i}. {pesticide['name']}**")
            st.write(f"- Type: {pesticide['type']}")
            st.write(f"- Dosage: {pesticide['dosage']}")
            
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write(f"- Application: {pesticide['application']}")
            with col_p2:
                st.write(f"- Interval: {pesticide['interval']}")
            st.divider()
        
        st.markdown("---")
        
        # Summary table
        summary_data = {
            "Metric": ["Disease", "Confidence", "Risk Level", "Top Pesticide"],
            "Value": [
                disease,
                f"{confidence*100:.1f}%",
                "High" if confidence > 0.7 else "Medium" if confidence > 0.5 else "Low",
                pesticides[0]["name"] if pesticides else "Unknown",
            ]
        }
        
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
