import streamlit as st
import pandas as pd
from components.ai_summarizer import generate_bilingual_summary

st.set_page_config(
    page_title="AgriAI - Unified Farm Report",
    page_icon="🌾",
    layout="wide"
)

# Custom CSS to make sure boxes don't overlap and texts look clean
st.markdown("""
<style>
.report-card {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 20px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    margin-bottom: 20px;
    border: 1px solid #e0e0e0;
}
.report-header {
    font-size: 1.2rem;
    font-weight: 600;
    color: #2c3e50;
    margin-bottom: 10px;
    border-bottom: 2px solid #3498db;
    padding-bottom: 5px;
}
.value-highlight {
    font-size: 1.5rem;
    font-weight: bold;
    color: #27ae60;
}
.warning-highlight {
    font-size: 1.5rem;
    font-weight: bold;
    color: #e74c3c;
}
.neutral-highlight {
    font-size: 1.5rem;
    font-weight: bold;
    color: #f39c12;
}
</style>
""", unsafe_allow_html=True)

if "unified_results" not in st.session_state or st.session_state.unified_results is None:
    st.warning("No analysis results found. Please go to the Main Dashboard and run an analysis first.")
    if st.button("Go to Dashboard"):
        st.switch_page("app.py")
    st.stop()

results = st.session_state.unified_results
farmer_info = results.get("farmer", {})
spectral = results.get("spectral", {})
nutrients = results.get("extracted_nutrients", {})
disease = results.get("disease", {})
fertilizer = results.get("fertilizer", {})
irrigation = results.get("irrigation", {})
yield_res = results.get("yield", {})

st.title(f"🌾 Farm Report — {farmer_info.get('farm', 'Unknown Field')}")
st.caption(f"Generated at: {results.get('generated_at', 'Unknown')} | Farmer: {farmer_info.get('name', 'Unknown')}")

# OVERVIEW BANNER
health_color = "🟢" if spectral.get('health') == "Healthy" else "🔴"
st.info(f"**Crop Type:** {farmer_info.get('crop')} | **Health Status:** {health_color} {spectral.get('health', 'Unknown')} | **Disease Detected:** {disease.get('disease', 'None')}")

# AI SUMMARY SECTION
st.markdown("### 🤖 AI Action Plan & Summary")

# Bilingual Toggle
lang_col1, lang_col2 = st.columns([1, 4])
with lang_col1:
    summary_lang = st.radio("Language / भाषा", ["English", "Hindi"], horizontal=True)

with st.spinner("Generating personalized AI summary..."):
    # Generate or retrieve cached summary
    cache_key = f"ai_summary_{summary_lang}"
    if cache_key not in st.session_state:
        # Call gemini
        summary_text = generate_bilingual_summary(results, language=summary_lang)
        st.session_state[cache_key] = summary_text
    else:
        summary_text = st.session_state[cache_key]

st.markdown(f"<div class='report-card'>{summary_text}</div>", unsafe_allow_html=True)

routing = results.get("routing", {})
warnings = routing.get("warnings", [])
suggestions = routing.get("suggestions", [])

if warnings or suggestions:
    with st.expander("⚠️ Image Analysis Feedback", expanded=True):
        for w in warnings:
            st.warning(w)
        for s in suggestions:
            st.info(s)

# DETAILED METRICS
st.markdown("### 📊 Detailed Analysis Breakdown")

row1_col1, row1_col2, row1_col3 = st.columns(3)

with row1_col1:
    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    st.markdown("<div class='report-header'>🔬 Spectral & Nutrients (From Image)</div>", unsafe_allow_html=True)
    img_type = spectral.get("image_type", "unknown")
    if img_type == "hyperspectral_false_color":
        st.caption("🛰️ Detected: False-color hyperspectral image (CIR mapping applied)")
    else:
        st.caption("📷 Detected: Standard RGB leaf photograph")
    st.write(f"**NDVI:** {spectral.get('ndvi', 0):.3f}")
    st.write(f"**NDRE:** {spectral.get('ndre', 0):.3f}")
    st.write(f"**Est. Nitrogen (N):** {nutrients.get('n', 0):.1f} kg/ha")
    st.write(f"**Est. Phosphorus (P):** {nutrients.get('p', 0):.1f} kg/ha")
    st.write(f"**Est. Potassium (K):** {nutrients.get('k', 0):.1f} kg/ha")
    st.markdown("</div>", unsafe_allow_html=True)

with row1_col2:
    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    leaf_count = routing.get('leaf_count', 0)
    title = f"🦠 Disease Diagnosis ({leaf_count} sample{'s' if leaf_count != 1 else ''})"
    st.markdown(f"<div class='report-header'>{title}</div>", unsafe_allow_html=True)
    
    if disease.get("error"):
        st.warning(disease["error"])
    else:
        d_name = disease.get('disease', 'Unknown')
        d_conf = disease.get('confidence', 0) * 100
        color_class = 'warning-highlight' if d_name != 'Healthy' and d_name != 'Unknown' else 'value-highlight'
        st.markdown(f"<span class='{color_class}'>{d_name}</span>", unsafe_allow_html=True)
        st.write(f"**Confidence:** {d_conf:.1f}%")
        
        if leaf_count > 1 and disease.get("agreement"):
            st.write(f"**Agreement:** {disease['agreement']}")
        if disease.get("conflict"):
            st.caption(f"⚠️ {disease.get('conflict_note')}")
        
        with st.expander("Show Recommended Remedies"):
            for rem in disease.get("remedies", []):
                st.write(f"- {rem}")
    st.markdown("</div>", unsafe_allow_html=True)

with row1_col3:
    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    st.markdown("<div class='report-header'>🧪 Fertilizer Recommendation</div>", unsafe_allow_html=True)
    st.markdown(f"<span class='value-highlight'>{fertilizer.get('fertilizer', 'Unknown')}</span>", unsafe_allow_html=True)
    st.write(f"**Confidence:** {fertilizer.get('confidence', 0)*100:.1f}%")
    st.caption("Based on extracted NPK and soil properties.")
    st.markdown("</div>", unsafe_allow_html=True)

row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    st.markdown("<div class='report-header'>🌱 Yield Prediction</div>", unsafe_allow_html=True)
    st.markdown(f"<span class='value-highlight'>{yield_res.get('yield_tons_ha', 0)} tons/ha</span>", unsafe_allow_html=True)
    st.write(f"**Expected Rating:** {yield_res.get('rating', 'Unknown')}")
    st.write(f"Raw Output: {yield_res.get('yield_hg_ha', 0)} hg/ha")
    st.markdown("</div>", unsafe_allow_html=True)

with row2_col2:
    st.markdown("<div class='report-card'>", unsafe_allow_html=True)
    st.markdown("<div class='report-header'>💧 Smart Irrigation Schedule</div>", unsafe_allow_html=True)
    action = irrigation.get('action', 'Unknown')
    urgency = irrigation.get('urgency', 'Unknown')
    action_color = 'warning-highlight' if urgency == 'Critical' else 'value-highlight'
    
    st.markdown(f"<span class='{action_color}'>{action}</span>", unsafe_allow_html=True)
    st.write(f"**Water Required:** {irrigation.get('water_amount_mm', 0)} mm")
    st.write(f"**Urgency:** {urgency} | **When:** {irrigation.get('next_irrigation', 'N/A')}")
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()
colA, colB = st.columns(2)
with colA:
    if st.button("🔄 Run New Analysis"):
        st.session_state.unified_results = None
        # clear summary cache
        if "ai_summary_English" in st.session_state: del st.session_state["ai_summary_English"]
        if "ai_summary_Hindi" in st.session_state: del st.session_state["ai_summary_Hindi"]
        st.switch_page("app.py")
