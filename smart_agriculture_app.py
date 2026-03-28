"""
smart_agriculture_app.py
-------------------------
Streamlit-based smart agriculture system for paddy fields.

Integrates:
- Hyperspectral 3D CNN (crop + health)
- MobileNetV2 image disease model
- RandomForest fertilizer recommendation

Usage:
    streamlit run smart_agriculture_app.py
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tempfile

# Import our pipeline
from smart_agriculture_pipeline import predict_agriculture

# Page configuration
st.set_page_config(
    page_title="🌾 Smart Agriculture AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #f0f8f0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2E8B57;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        text-transform: uppercase;
    }
    .error-message {
        background-color: #ffe6e6;
        color: #cc0000;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #cc0000;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">🌾 Smart Agriculture AI System</div>', unsafe_allow_html=True)
    st.markdown("### AI-Powered Paddy Field Analysis for Precision Farming")

    # Sidebar for inputs
    st.sidebar.header("📊 Input Parameters")

    # Soil parameters
    st.sidebar.subheader("🌱 Soil Analysis")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        n_soil = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=30.0, step=0.1)
        p_soil = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=6.5, step=0.1)
    with col2:
        k_soil = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=22.0, step=0.1)
        moisture = st.number_input("Moisture (%)", min_value=0.0, max_value=100.0, value=42.0, step=0.1)

    # Spectral parameters
    st.sidebar.subheader("📈 Spectral Data")
    col3, col4 = st.sidebar.columns(2)
    with col3:
        nir_value = st.number_input("NIR Reflectance", min_value=0.0, max_value=1.0, value=0.8, step=0.01)
        red_value = st.number_input("Red Reflectance", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
    with col4:
        rededge_value = st.number_input("RedEdge Reflectance", min_value=0.0, max_value=1.0, value=0.3, step=0.01)

    # Image upload
    st.sidebar.subheader("📷 Leaf Image")
    uploaded_file = st.sidebar.file_uploader(
        "Upload rice leaf image",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of the rice leaf for disease detection"
    )

    # Sample data button
    if st.sidebar.button("🔄 Load Sample Data", type="secondary"):
        # Load sample spectral data (131 bands)
        sample_spectral = np.linspace(0.02, 0.98, 131, dtype=np.float32)
        st.session_state.sample_spectral = sample_spectral
        st.sidebar.success("Sample spectral data loaded!")

    # Main content area
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("🔍 Analysis Results")

        # Prediction button
        if st.button("🚀 Run AI Analysis", type="primary", use_container_width=True):
            try:
                # Prepare inputs
                spectral_data = getattr(st.session_state, 'sample_spectral',
                                      np.array([red_value, nir_value, rededge_value], dtype=np.float32))

                soil_data = {
                    "N": n_soil,
                    "P": p_soil,
                    "K": k_soil,
                    "moisture": moisture / 100.0  # Convert to fraction
                }

                # Handle image
                if uploaded_file is not None:
                    # Save uploaded image to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        image_path = tmp_file.name
                else:
                    # Use sample image if available
                    sample_image_path = os.path.join(os.path.dirname(__file__), "sample_leaf.jpg")
                    if os.path.exists(sample_image_path):
                        image_path = sample_image_path
                        st.info("ℹ️ Using sample leaf image (no upload provided)")
                    else:
                        st.error("❌ Please upload a leaf image or ensure sample_leaf.jpg exists")
                        return

                # Run prediction
                with st.spinner("🤖 AI analyzing your paddy field..."):
                    result = predict_agriculture(
                        spectral_data=spectral_data,
                        image_path=image_path,
                        soil_data=soil_data
                    )

                # Display results
                display_results(result)

                # Clean up temp file
                if uploaded_file is not None and os.path.exists(image_path):
                    os.unlink(image_path)

            except Exception as e:
                st.markdown(f"""
                <div class="error-message">
                    <strong>❌ Analysis Error:</strong> {str(e)}
                    <br><small>Please check your inputs and ensure all model files are present.</small>
                </div>
                """, unsafe_allow_html=True)

    with col_right:
        st.subheader("📋 Quick Stats")

        # Display current inputs
        st.markdown("**Soil Parameters:**")
        st.write(f"N: {n_soil:.1f}, P: {p_soil:.1f}, K: {k_soil:.1f}")
        st.write(f"Moisture: {moisture:.1f}%")

        st.markdown("**Spectral Values:**")
        st.write(f"NIR: {nir_value:.3f}, Red: {red_value:.3f}")
        st.write(f"RedEdge: {rededge_value:.3f}")

        # Computed indices preview
        ndvi = (nir_value - red_value) / (nir_value + red_value) if (nir_value + red_value) > 0 else 0
        ndre = (nir_value - rededge_value) / (nir_value + rededge_value) if (nir_value + rededge_value) > 0 else 0

        st.markdown("**Computed Indices:**")
        st.metric("NDVI", f"{ndvi:.3f}")
        st.metric("NDRE", f"{ndre:.3f}")

        # Image preview
        if uploaded_file is not None:
            st.markdown("**Uploaded Image:**")
            image = Image.open(uploaded_file)
            st.image(image, caption="Leaf Image", width=200)
        else:
            st.markdown("**Image Status:**")
            st.info("No image uploaded\n(using sample if available)")

def display_results(result):
    """Display prediction results in a formatted way."""

    # Crop and Health
    st.markdown("""
    <div class="result-card">
        <h3>🌾 Crop Analysis</h3>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Crop Type", result['crop'])
    with col2:
        health_color = "🟢" if result['health'] == "Healthy" else "🔴"
        st.metric("Health Status", f"{health_color} {result['health']}")

    # Disease Detection
    st.markdown("""
    <div class="result-card">
        <h3>🦠 Disease Detection</h3>
    </div>
    """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    with col3:
        disease_color = "🟢" if result['disease'].lower() == "healthy" else "🔴"
        st.metric("Disease", f"{disease_color} {result['disease']}")
    with col4:
        st.metric("Confidence", f"{result['disease_confidence']:.1%}")

    # Vegetation Indices
    st.markdown("""
    <div class="result-card">
        <h3>📊 Vegetation Indices</h3>
    </div>
    """, unsafe_allow_html=True)

    col5, col6 = st.columns(2)
    with col5:
        ndvi_color = "🟢" if result['ndvi'] > 0.6 else "🟡" if result['ndvi'] > 0.3 else "🔴"
        st.metric("NDVI", f"{ndvi_color} {result['ndvi']:.3f}")
    with col6:
        ndre_color = "🟢" if result['ndre'] > 0.4 else "🟡" if result['ndre'] > 0.2 else "🔴"
        st.metric("NDRE", f"{ndre_color} {result['ndre']:.3f}")

    # Recommendations
    st.markdown("""
    <div class="result-card">
        <h3>💡 Recommendations</h3>
    </div>
    """, unsafe_allow_html=True)

    col7, col8 = st.columns(2)
    with col7:
        st.metric("Fertilizer", result['fertilizer'])
    with col8:
        pesticide_color = "🟢" if "no pesticide" in result['pesticide'].lower() else "🟠"
        st.metric("Pesticide", f"{pesticide_color} {result['pesticide']}")

    # Summary
    st.success("✅ Analysis Complete! Use these insights for precision farming decisions.")

if __name__ == "__main__":
    main()