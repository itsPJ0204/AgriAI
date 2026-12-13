"""
Crop Yield Prediction Page
===========================
ML-based crop yield prediction using environmental and farming data.
"""

import streamlit as st
import pandas as pd
from agri_utils import load_yield_model, predict_yield


def main():
    st.set_page_config(
        page_title="Crop Yield Prediction - AgriAI",
        page_icon="🌱",
        layout="wide",
    )

    st.title("🌱 Crop Yield Prediction")
    st.write(
        "Predict crop yield based on environmental conditions, farming inputs, and historical data."
    )

    model_info = load_yield_model()
    model = model_info.get("model")

    if model_info.get("status") == "success":
        st.success("Yield prediction model loaded successfully")
        st.caption(f"Model path: {model_info.get('path')}")
    else:
        st.warning(
            model_info.get("message", "Yield model could not be loaded. Using defaults.")
        )

    st.markdown("---")

    # Get available crops and areas from the model
    crop_list = ["Rice", "Wheat", "Maize", "Soybeans", "Potatoes",
                 "Cassava", "Sweet potatoes", "Yams", "Plantains and others",
                 "Sorghum"]
    area_list = []
    if model is not None and isinstance(model, dict):
        crop_list = model.get("crop_list", crop_list)
        area_list = model.get("area_list", area_list)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("🌾 Crop & Region")
        crop = st.selectbox("Crop Type", crop_list, key="yield_crop")

        if area_list:
            area = st.selectbox("Region / Country", area_list, key="yield_area")
        else:
            area = st.text_input("Region / Country (optional)", value="India", key="yield_area_text")

        year = st.number_input("Year", min_value=1990, max_value=2030, value=2024, step=1)

    with col2:
        st.subheader("🌤 Environment & Inputs")
        rainfall = st.slider(
            "Average Rainfall (mm/year)", 0.0, 3000.0, 1000.0, step=10.0
        )
        temperature = st.slider(
            "Average Temperature (°C)", 0.0, 45.0, 25.0, step=0.5
        )
        pesticides = st.slider(
            "Pesticides Usage (tonnes)", 0.0, 200000.0, 10000.0, step=500.0
        )

    st.markdown("---")

    if st.button("📊 Predict Yield", use_container_width=True, key="predict_yield_btn"):
        with st.spinner("Calculating yield prediction..."):
            results = predict_yield(
                model,
                crop=crop,
                area=area if area else None,
                rainfall=rainfall,
                temperature=temperature,
                pesticides=pesticides,
                year=year,
            )

        st.session_state["yield_results"] = results
        st.session_state["yield_inputs"] = {
            "crop": crop,
            "area": area,
            "rainfall": rainfall,
            "temperature": temperature,
            "pesticides": pesticides,
            "year": year,
        }
        if results.get("error"):
            st.warning(f"Prediction note: {results['error']}")
        else:
            st.success("✅ Yield prediction ready!")

    if "yield_results" in st.session_state:
        results = st.session_state["yield_results"]
        inputs = st.session_state["yield_inputs"]

        st.subheader("📋 Prediction Results")

        col_r1, col_r2, col_r3 = st.columns(3, gap="large")

        with col_r1:
            st.metric(
                "Predicted Yield",
                f"{results['yield_hg_ha']:,.1f} hg/ha",
                delta=f"{results['yield_tons_ha']:.2f} tons/ha",
            )

        with col_r2:
            rating_colors = {
                "Excellent": "🟢",
                "High": "🔵",
                "Medium": "🟡",
                "Low": "🔴",
                "Unknown": "⚪",
            }
            emoji = rating_colors.get(results["rating"], "⚪")
            st.metric("Yield Rating", f"{emoji} {results['rating']}")

        with col_r3:
            st.metric("Confidence", f"{results['confidence'] * 100:.0f}%")

        st.markdown("---")

        st.subheader("📝 Prediction Details")
        detail_data = {
            "Parameter": [
                "Crop", "Region", "Year", "Rainfall (mm/yr)",
                "Temperature (°C)", "Pesticides (tonnes)",
                "Predicted Yield (hg/ha)", "Predicted Yield (tons/ha)", "Rating",
            ],
            "Value": [
                inputs["crop"],
                inputs.get("area", "N/A"),
                str(inputs["year"]),
                f"{inputs['rainfall']:.0f}",
                f"{inputs['temperature']:.1f}",
                f"{inputs['pesticides']:.0f}",
                f"{results['yield_hg_ha']:,.1f}",
                f"{results['yield_tons_ha']:.2f}",
                results["rating"],
            ],
        }
        st.dataframe(
            pd.DataFrame(detail_data),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
