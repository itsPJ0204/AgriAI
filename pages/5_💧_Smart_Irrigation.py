"""
Smart Irrigation Recommendation Page
=====================================
ML + rule-based irrigation recommendation system with water scheduling.
"""

import streamlit as st
import pandas as pd
from agri_utils import load_irrigation_model, predict_irrigation


def main():
    st.set_page_config(
        page_title="Smart Irrigation - AgriAI",
        page_icon="💧",
        layout="wide",
    )

    st.title("💧 Smart Irrigation Recommendation")
    st.write(
        "Get intelligent irrigation recommendations based on soil conditions, "
        "weather data, and crop water requirements."
    )

    model_info = load_irrigation_model()
    model = model_info.get("model")

    if model_info.get("status") == "success":
        st.success("Irrigation model loaded successfully")
        st.caption(f"Model path: {model_info.get('path')}")
    else:
        st.warning(
            model_info.get(
                "message", "Irrigation model could not be loaded. Using rule-based system."
            )
        )

    st.markdown("---")

    crop_list = [
        "Rice", "Wheat", "Corn", "Maize", "Cotton", "Sugarcane",
        "Potato", "Tomato", "Banana", "Mango", "Grapes", "Apple",
        "Orange", "Coconut", "Coffee", "Soybean", "Lentil", "Chickpea",
        "Jute", "Watermelon", "Muskmelon", "Papaya", "Chili",
    ]

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("🌾 Crop & Soil")
        crop = st.selectbox("Crop Type", crop_list, key="irr_crop")
        soil_type = st.selectbox(
            "Soil Type", ["Sandy", "Loamy", "Clay", "Black", "Red"], key="irr_soil"
        )
        growth_stage = st.selectbox(
            "Growth Stage",
            ["Seedling", "Vegetative", "Flowering", "Fruiting", "Maturity"],
            key="irr_stage",
        )
        moisture = st.slider(
            "Current Soil Moisture (%)", 0.0, 100.0, 40.0, step=1.0, key="irr_moisture"
        )

    with col2:
        st.subheader("🌤 Weather & Nutrients")
        temperature = st.slider(
            "Temperature (°C)", 5.0, 50.0, 30.0, step=0.5, key="irr_temp"
        )
        humidity = st.slider(
            "Humidity (%)", 10.0, 100.0, 60.0, step=1.0, key="irr_humidity"
        )
        rainfall = st.slider(
            "Recent Rainfall (mm/month)", 0.0, 500.0, 100.0, step=5.0, key="irr_rain"
        )
        ph = st.slider("Soil pH", 3.0, 10.0, 6.5, step=0.1, key="irr_ph")

    with st.expander("🧪 Soil Nutrients (Optional)", expanded=False):
        ncol1, ncol2, ncol3 = st.columns(3)
        n = ncol1.slider("Nitrogen (N)", 0.0, 140.0, 50.0, step=1.0, key="irr_n")
        p = ncol2.slider("Phosphorus (P)", 0.0, 140.0, 30.0, step=1.0, key="irr_p")
        k = ncol3.slider("Potassium (K)", 0.0, 200.0, 40.0, step=1.0, key="irr_k")

    st.markdown("---")

    if st.button(
        "💧 Get Irrigation Recommendation",
        use_container_width=True,
        key="predict_irr_btn",
    ):
        with st.spinner("Analyzing conditions..."):
            results = predict_irrigation(
                model,
                crop=crop,
                temperature=temperature,
                humidity=humidity,
                moisture=moisture,
                rainfall=rainfall,
                soil_type=soil_type,
                growth_stage=growth_stage,
                n=n,
                p=p,
                k=k,
                ph=ph,
            )

        st.session_state["irrigation_results"] = results
        st.session_state["irrigation_inputs"] = {
            "crop": crop,
            "soil_type": soil_type,
            "growth_stage": growth_stage,
            "moisture": moisture,
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
        }
        st.success("✅ Irrigation recommendation ready!")

    if "irrigation_results" in st.session_state:
        results = st.session_state["irrigation_results"]
        inputs = st.session_state["irrigation_inputs"]

        st.subheader("📋 Irrigation Recommendation")

        # Action banner
        action = results["action"]
        urgency = results["urgency"]

        if action == "Irrigate Now":
            st.error(f"🚨 **{action}** — Urgency: {urgency}")
        elif action == "Schedule Irrigation":
            st.warning(f"⏰ **{action}** — Urgency: {urgency}")
        else:
            st.success(f"✅ **{action}** — Urgency: {urgency}")

        # Key metrics
        col_r1, col_r2, col_r3, col_r4 = st.columns(4, gap="large")

        with col_r1:
            st.metric(
                "Water to Apply",
                f"{results['water_amount_mm']:.1f} mm",
                delta=f"{results['liters_per_hectare']:,.0f} L/ha",
            )

        with col_r2:
            st.metric(
                "Daily Water Need",
                f"{results['daily_water_need_mm']:.1f} mm/day",
            )

        with col_r3:
            st.metric(
                "Water Deficit",
                f"{results['water_deficit_mm']:.1f} mm/day",
            )

        with col_r4:
            st.metric("Next Irrigation", results["next_irrigation"])

        st.markdown("---")

        # Moisture gauge
        st.subheader("💧 Soil Moisture Status")
        moisture_val = inputs["moisture"]
        if moisture_val < 20:
            moisture_status = "🔴 Critically Low"
            bar_color = "red"
        elif moisture_val < 35:
            moisture_status = "🟠 Low"
            bar_color = "orange"
        elif moisture_val < 55:
            moisture_status = "🟡 Moderate"
            bar_color = "yellow"
        elif moisture_val < 75:
            moisture_status = "🟢 Good"
            bar_color = "green"
        else:
            moisture_status = "🔵 Saturated"
            bar_color = "blue"

        st.write(f"**Soil Moisture:** {moisture_val:.0f}% — {moisture_status}")
        st.progress(moisture_val / 100.0)

        st.markdown("---")

        # Detail table
        st.subheader("📝 Recommendation Details")
        detail_data = {
            "Parameter": [
                "Action", "Irrigation Class", "Urgency",
                "Water Amount (mm)", "Water Amount (L/ha)",
                "Daily Water Need (mm)", "Water Deficit (mm/day)",
                "Next Irrigation", "Model Confidence",
                "Crop", "Soil Type", "Growth Stage",
            ],
            "Value": [
                results["action"],
                results["irrigation_class"],
                results["urgency"],
                f"{results['water_amount_mm']:.1f}",
                f"{results['liters_per_hectare']:,.0f}",
                f"{results['daily_water_need_mm']:.1f}",
                f"{results['water_deficit_mm']:.1f}",
                results["next_irrigation"],
                f"{results['confidence'] * 100:.0f}%",
                inputs["crop"],
                inputs["soil_type"],
                inputs["growth_stage"],
            ],
        }
        st.dataframe(
            pd.DataFrame(detail_data),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
