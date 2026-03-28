"""
Agricultural AI System - Main Dashboard
========================================
Lightweight Streamlit interface for crop health, disease detection, and fertilizer recommendations.
"""

import streamlit as st
import os

st.set_page_config(
    page_title="AgriAI - Agricultural Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #f7fafc;
        padding: 1.25rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main():
    st.title("🌾 AgriAI - Agricultural Intelligence")
    st.write("A demo-ready interface for crop spectral analysis, disease detection, and fertilizer recommendation.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Modules", "3", "Ready")
    col2.metric("Pages", "4", "Streamlit")
    col3.metric("Demo", "Enabled", "Interactive")

    st.markdown("---")

    st.header("What this app does")
    st.write(
        "Use the sidebar pages to upload leaf images for disease detection, provide soil/spectral inputs for crop health analysis, and request fertilizer recommendations." 
    )

    feature_cols = st.columns(3)
    feature_cols[0].info("🔬 Hyperspectral analysis with crop and health predictions.")
    feature_cols[1].info("🦠 Disease detection with leaf image upload and confidence scoring.")
    feature_cols[2].info("🧪 Fertilizer recommendation driven by soil and crop features.")

    st.markdown("---")
    st.header("Model Status")

    try:
        from agri_utils import load_hyperspectral_model, load_disease_model, load_fertilizer_model

        hyper_status = load_hyperspectral_model()
        disease_status = load_disease_model()
        fert_status = load_fertilizer_model()

        if hyper_status["status"] == "success":
            st.success("✅ Hyperspectral model is loaded and ready.")
            st.caption(f"Path: {hyper_status.get('path')}")
        else:
            st.warning(f"⚠️ Hyperspectral model issue: {hyper_status.get('message', hyper_status.get('status'))}")

        if disease_status["status"] == "success":
            st.success("✅ Disease model is loaded and ready.")
            st.caption(f"Path: {disease_status.get('path')}")
        else:
            st.warning(f"⚠️ Disease model issue: {disease_status.get('message', disease_status.get('status'))}")

        if fert_status["status"] == "success":
            st.success("✅ Fertilizer model is loaded and ready.")
            st.caption(f"Path: {fert_status.get('path')}")
        else:
            st.warning(f"⚠️ Fertilizer model issue: {fert_status.get('message', fert_status.get('status'))}")
    except Exception as ex:
        st.error(f"❌ Could not load model utilities: {ex}")

    st.markdown("---")
    st.header("Demo Instructions")
    st.write("Select a page from the sidebar, enter your inputs, and press the action button to see predictions instantly.")


if __name__ == "__main__":
    main()

