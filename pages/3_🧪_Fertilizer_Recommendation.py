"""
Fertilizer Recommendation Page - Simplified
============================================
ML-based fertilizer prediction and nutrient analysis.
"""

import streamlit as st
import pandas as pd
from agri_utils import (
    load_fertilizer_model,
    predict_fertilizer,
)


def main():
    st.set_page_config(
        page_title="Fertilizer Recommendation - AgriAI",
        page_icon="🧪",
        layout="wide",
    )
    
    st.title("🧪 Fertilizer Recommendation")
    st.write("Enter your soil and crop conditions below to get a model-driven fertilizer recommendation.")
    
    model_info = load_fertilizer_model()
    model = model_info.get("model")
    
    if model_info.get("status") == "success":
        st.success("Fertilizer model loaded successfully")
        st.caption(f"Model path: {model_info.get('path')}")
    else:
        st.warning(model_info.get("message", "Fertilizer model could not be loaded."))
        st.caption(f"Attempted path: {model_info.get('path', 'unknown')}")
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("📊 Soil & Environment")
        n_level = st.slider("Nitrogen (N) mg/kg", 0.0, 100.0, 50.0, step=1.0)
        p_level = st.slider("Phosphorus (P) mg/kg", 0.0, 100.0, 25.0, step=1.0)
        k_level = st.slider("Potassium (K) mg/kg", 0.0, 100.0, 40.0, step=1.0)
        temperature = st.slider("Temperature (°C)", 10.0, 45.0, 28.0, step=0.5)
        humidity = st.slider("Humidity (%)", 10.0, 100.0, 55.0, step=1.0)
        moisture = st.slider("Moisture (%)", 0.0, 100.0, 30.0, step=1.0)
    
    with col2:
        st.subheader("🌾 Crop Profile")
        crop = st.selectbox(
            "Crop Type",
            ["Rice", "Corn", "Wheat", "Tomato", "Potato", "Chili"],
        )
        soil_type = st.selectbox(
            "Soil Type",
            ["Sandy", "Loamy", "Black", "Clay"],
        )
        stage = st.selectbox(
            "Growth Stage",
            ["Seedling", "Vegetative", "Flowering", "Fruiting", "Maturity"],
        )

    st.markdown("---")
    
    if st.button("💡 Get Recommendation", use_container_width=True, key="recommend_btn"):
        with st.spinner("Generating recommendation..."):
            results = predict_fertilizer(
                model,
                n=n_level,
                p=p_level,
                k=k_level,
                crop=crop,
                soil_type=soil_type,
                temperature=temperature,
                humidity=humidity,
                moisture=moisture,
            )

        st.session_state["fertilizer_results"] = results
        st.session_state["crop_info"] = {
            "crop": crop,
            "soil_type": soil_type,
            "stage": stage,
            "temperature": temperature,
            "humidity": humidity,
            "moisture": moisture,
        }
        st.success("✅ Recommendation ready!")

    if "fertilizer_results" in st.session_state:
        st.subheader("📋 Results")
        results = st.session_state["fertilizer_results"]
        crop_info = st.session_state["crop_info"]

        col_r1, col_r2 = st.columns(2, gap="large")
        with col_r1:
            st.write("**Recommended Fertilizer**")
            st.subheader(results["fertilizer"])
            st.write(f"Confidence: {results['confidence']*100:.1f}%")

        with col_r2:
            st.write("**Current Soil Status**")
            st.metric("Nitrogen", f"{n_level:.1f} mg/kg")
            st.metric("Phosphorus", f"{p_level:.1f} mg/kg")
            st.metric("Potassium", f"{k_level:.1f} mg/kg")
            st.metric("Humidity", f"{crop_info['humidity']:.0f}%")
            st.metric("Moisture", f"{crop_info['moisture']:.0f}%")

        st.markdown("---")
        st.subheader("📝 Recommendation Details")
        st.write(f"**Fertilizer Type:** {results['fertilizer']}")
        st.write(f"**Crop:** {crop_info['crop']}")
        st.write(f"**Growth Stage:** {crop_info['stage']}")
        st.write(f"**Soil Type:** {crop_info['soil_type']}")
        st.write(f"**Temperature:** {crop_info['temperature']:.1f} °C")
        st.write(f"**Humidity:** {crop_info['humidity']:.0f}%")
        st.write(f"**Moisture:** {crop_info['moisture']:.0f}%")
        st.write(f"**Ratio:** {results.get('ratio', 'N/A')}")

        st.markdown("---")
        summary_data = {
            "Parameter": ["Recommended Fertilizer", "Crop", "Stage", "Soil Type", "Confidence"],
            "Value": [
                results["fertilizer"],
                crop_info['crop'],
                crop_info['stage'],
                crop_info['soil_type'],
                f"{results['confidence']*100:.1f}%",
            ],
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
