"""
Spectral Analysis Page
======================
Hyperspectral-based crop prediction and health assessment.
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
from agri_utils import (
    load_hyperspectral_model,
    load_disease_model,
    compute_ndvi,
    compute_ndre,
    predict_crop_and_health,
    predict_disease_from_image,
    generate_health_summary,
    DISEASE_REMEDY_MAP,
)


def main():
    st.set_page_config(
        page_title="Spectral Analysis - AgriAI",
        page_icon="🔬",
        layout="wide",
    )
    
    st.title("🔬 Spectral Analysis")
    
    # Load models
    model_info = load_hyperspectral_model()
    model = model_info.get("model")
    
    disease_model_info = load_disease_model()
    disease_model = disease_model_info.get("model")
    disease_classes = disease_model_info.get("class_names")
    
    st.markdown("---")
    
    # Image Upload Section for Crop Health Analysis
    st.subheader("📸 Crop Image Analysis")
    
    col_upload1, col_upload2 = st.columns([2, 1])
    
    with col_upload1:
        uploaded_image = st.file_uploader(
            "Upload a crop leaf image for health analysis",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed"
        )
    
    if uploaded_image is not None:
        # Display uploaded image
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded Crop Image", width=300)
        
        # Predict disease/health from image
        if st.button("🔍 Analyze Image Health", key="image_analysis_btn"):
            with st.spinner("Analyzing crop image..."):
                disease_result = predict_disease_from_image(
                    disease_model,
                    image,
                    class_names=disease_classes
                )
            
            st.session_state["disease_result"] = disease_result
            st.success("✅ Image analysis complete!")
    
    # Display Disease/Health Analysis Results
    if "disease_result" in st.session_state:
        disease_result = st.session_state["disease_result"]
        
        st.markdown("---")
        st.subheader("🏥 Crop Health Assessment")
        
        col_health1, col_health2 = st.columns(2)
        
        with col_health1:
            disease_name = disease_result.get("disease", "Unknown")
            confidence = disease_result.get("confidence", 0.0)
            
            if disease_name.lower() == "healthy" or disease_name.lower() == "normal":
                st.success(f"🟢 **Status: Healthy**")
                health_score = 1.0
            elif confidence > 0.7:
                st.error(f"🔴 **Detected: {disease_name}**")
                health_score = 1.0 - confidence
            elif confidence > 0.5:
                st.warning(f"🟡 **Detected: {disease_name}**")
                health_score = 1.0 - confidence
            else:
                st.info(f"❓ **Uncertain Detection: {disease_name}**")
                health_score = 1.0 - confidence
            
            st.write(f"**Confidence:** {confidence*100:.1f}%")
        
        with col_health2:
            # Show disease/health mapping
            if disease_name in DISEASE_REMEDY_MAP:
                st.subheader(f"💊 Remedies for {disease_name}")
                remedies = DISEASE_REMEDY_MAP[disease_name]
                for i, remedy in enumerate(remedies, 1):
                    st.write(f"{i}. {remedy}")
            else:
                st.info("No specific remedies found for this condition.")
        
        st.markdown("---")
    
    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.subheader("📊 Input Data")
        
        # Soil Parameters
        st.markdown("**Soil (NPK)**")
        n_value = st.slider("Nitrogen (N) mg/kg", 0.0, 100.0, 50.0, step=1.0)
        p_value = st.slider("Phosphorus (P) mg/kg", 0.0, 100.0, 25.0, step=1.0)
        k_value = st.slider("Potassium (K) mg/kg", 0.0, 100.0, 40.0, step=1.0)
        
        st.markdown("**Spectral Reflectance**")
        nir_value = st.slider("NIR (~800nm)", 0.0, 1.0, 0.5, step=0.05)
        red_value = st.slider("Red (~670nm)", 0.0, 1.0, 0.2, step=0.05)
        red_edge_value = st.slider("Red-Edge (~720nm)", 0.0, 1.0, 0.35, step=0.05)
    
    with col2:
        st.subheader("📈 Indices")
        
        ndvi = compute_ndvi(nir_value, red_value)
        ndre = compute_ndre(nir_value, red_edge_value)
        
        col_idx1, col_idx2 = st.columns(2)
        with col_idx1:
            st.metric("NDVI", f"{ndvi:.3f}")
        with col_idx2:
            st.metric("NDRE", f"{ndre:.3f}")
        
        # Simple status
        if ndvi > 0.6:
            st.success("✅ Good vegetation health")
        elif ndvi > 0.3:
            st.warning("⚠️ Moderate vegetation")
        else:
            st.error("🔴 Poor vegetation")
    
    st.markdown("---")
    
    # Analysis Button
    if st.button("🔍 Analyze", use_container_width=True, key="analyze_btn"):
        with st.spinner("Analyzing..."):
            results = predict_crop_and_health(
                model,
                nir=nir_value,
                red=red_value,
                red_edge=red_edge_value,
            )
        
        st.session_state["spectral_results"] = results
        st.session_state["ndvi"] = ndvi
        st.session_state["ndre"] = ndre
        st.session_state["soil_data"] = {"N": n_value, "P": p_value, "K": k_value}
        st.success("✅ Analysis complete!")
    
    st.markdown("---")
    
    # Display Results
    if "spectral_results" in st.session_state:
        st.subheader("📋 Results")
        
        results = st.session_state["spectral_results"]
        ndvi = st.session_state.get("ndvi", 0)
        
        col_r1, col_r2 = st.columns(2, gap="large")
        
        with col_r1:
            st.write("**Predicted Crop**")
            st.subheader(results["crop"])
            st.write(f"Confidence: {results['crop_confidence']*100:.0f}%")
        
        with col_r2:
            st.write("**Health Status**")
            if results["health_confidence"] > 0.6:
                st.success(f"🟢 {results['health']}")
            elif results["health_confidence"] > 0.4:
                st.warning(f"🟡 {results['health']}")
            else:
                st.error(f"🔴 {results['health']}")
            st.write(f"Score: {results['health_confidence']*100:.0f}%")
        
        st.markdown("---")
        
        # Summary table
        summary_df = pd.DataFrame({
            "Metric": ["Crop", "Health", "NDVI", "NDRE", "Nitrogen", "Phosphorus", "Potassium"],
            "Value": [
                results["crop"],
                results["health"],
                f"{ndvi:.4f}",
                f"{st.session_state.get('ndre', 0):.4f}",
                f"{st.session_state['soil_data']['N']:.1f} mg/kg",
                f"{st.session_state['soil_data']['P']:.1f} mg/kg",
                f"{st.session_state['soil_data']['K']:.1f} mg/kg",
            ]
        })
        
        st.dataframe(summary_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
