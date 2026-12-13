"""
Agricultural AI System - Unified Dashboard
========================================
Main entry point for the farmer onboarding and unified farm analysis.
"""

import streamlit as st
import os
from datetime import datetime

# Component imports
from components.farmer_history import (
    load_history, get_field_profile, save_field_profile,
    rename_field_profile, delete_field_profile
)
from unified_pipeline import run_unified_analysis
from agri_utils import (
    load_hyperspectral_model, load_disease_model,
    load_fertilizer_model, load_yield_model, load_irrigation_model
)

st.set_page_config(
    page_title="AgriAI - Unified Farm Analysis",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CACHED MODEL LOADING ---
@st.cache_resource
def load_all_models():
    return {
        "hyperspectral": load_hyperspectral_model()["model"],
        "disease": load_disease_model()["model"],
        "fertilizer": load_fertilizer_model()["model"],
        "yield": load_yield_model()["model"],
        "irrigation": load_irrigation_model()["model"]
    }

models = load_all_models()

# --- INITIALIZE SESSION STATE ---
if "current_field" not in st.session_state:
    st.session_state.current_field = "New Field"
if "unified_results" not in st.session_state:
    st.session_state.unified_results = None

# --- SIDEBAR: FIELD HISTORY ---
st.sidebar.title("🌾 AgriAI")
st.sidebar.subheader("My Fields")

history = load_history()
field_names = list(history.keys())
field_names.append("New Field")

# Select active field
selected_field = st.sidebar.radio("Select a field:", field_names, index=field_names.index(st.session_state.current_field))

if selected_field != st.session_state.current_field:
    st.session_state.current_field = selected_field
    st.session_state.unified_results = None
    st.rerun()

# Field Management (Rename / Delete)
if selected_field != "New Field":
    st.sidebar.markdown("---")
    st.sidebar.subheader("Manage Field")
    new_name = st.sidebar.text_input("Rename Field", value=selected_field)
    if st.sidebar.button("Save Name") and new_name != selected_field and new_name:
        rename_field_profile(selected_field, new_name)
        st.session_state.current_field = new_name
        st.rerun()
    
    if st.sidebar.button("🗑️ Delete Field"):
        delete_field_profile(selected_field)
        st.session_state.current_field = "New Field"
        st.session_state.unified_results = None
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("Use the other pages for advanced per-module analysis.")

# --- MAIN APP AREA ---
st.title("🌱 Unified Farm Analysis")

if st.session_state.unified_results is not None:
    st.success("✅ Analysis complete! Check the Farm Report page in the sidebar.")
    if st.button("Run another analysis"):
        st.session_state.unified_results = None
        st.rerun()
else:
    st.write("Complete the steps below to generate a comprehensive AI report for your field.")
    
    # Load data if an existing field is selected
    field_data = get_field_profile(selected_field)
    
    # 3-STEP WIZARD UI
    tab1, tab2, tab3 = st.tabs(["🧑‍🌾 Step 1: Farm Profile", "📡 Step 2: Environmental Data", "📸 Step 3: Crop Image"])
    
    with tab1:
        st.subheader("Farm Details")
        farmer_name = st.text_input("Your Name", value=field_data.get("farmer_name", ""))
        
        # If "New Field", let them set a name for saving
        if selected_field == "New Field":
            farm_name = st.text_input("Field/Farm Name (to save history)", value="")
        else:
            farm_name = selected_field
            
        crop_col1, crop_col2 = st.columns(2)
        with crop_col1:
            crop_options = ["Rice", "Wheat", "Corn", "Cotton", "Soybean", "Sugarcane"]
            idx_crop = crop_options.index(field_data.get("crop", "Rice")) if field_data.get("crop") in crop_options else 0
            crop = st.selectbox("Crop Type", crop_options, index=idx_crop)
            
            region_options = ["India", "USA", "Brazil", "China"]
            idx_reg = region_options.index(field_data.get("region", "India")) if field_data.get("region") in region_options else 0
            region = st.selectbox("Region/Country", region_options, index=idx_reg)
            
            soil_options = ["Loamy", "Clay", "Sandy", "Silt"]
            idx_soil = soil_options.index(field_data.get("soil_type", "Loamy")) if field_data.get("soil_type") in soil_options else 0
            soil_type = st.selectbox("Soil Type", soil_options, index=idx_soil)
            
        with crop_col2:
            stage_options = ["Vegetative", "Flowering", "Fruiting", "Harvest"]
            idx_stage = stage_options.index(field_data.get("growth_stage", "Vegetative")) if field_data.get("growth_stage") in stage_options else 0
            growth_stage = st.selectbox("Growth Stage", stage_options, index=idx_stage)
            
            year = st.number_input("Current Year", min_value=2000, max_value=2100, value=field_data.get("year", datetime.now().year))
            pesticides = st.number_input("Pesticide Usage (last season in tonnes, optional)", min_value=0.0, value=field_data.get("pesticides", 100.0))
            
    with tab2:
        st.subheader("Environmental & Sensor Inputs")
        
        live_iot_mode = st.toggle("📡 Enable Live IoT Sensor Feed (Unity Simulator)", value=st.session_state.get("live_iot", False))
        st.session_state.live_iot = live_iot_mode
        
        import json
        import os
        
        if live_iot_mode:
            st.success("Live IoT feed is ACTIVE. Listening to Unity simulator...")
            
            # Read from JSON
            sim_data = {}
            if os.path.exists("latest_sensor_data.json"):
                try:
                    with open("latest_sensor_data.json", "r") as f:
                        sim_data = json.load(f)
                except:
                    pass
                    
            temperature = float(sim_data.get("temperature", field_data.get("temperature", 25.0)))
            humidity = float(sim_data.get("humidity", field_data.get("humidity", 60.0)))
            moisture = float(sim_data.get("moisture", field_data.get("moisture", 40.0)))
            rainfall = float(sim_data.get("rainfall", field_data.get("rainfall", 100.0)))
            ph = float(sim_data.get("ph", field_data.get("ph", 6.5)))
            
            nitrogen = float(sim_data.get("nitrogen", 40.0))
            phosphorus = float(sim_data.get("phosphorus", 20.0))
            potassium = float(sim_data.get("potassium", 30.0))
            
            st.session_state.sim_npk = {"nitrogen": nitrogen, "phosphorus": phosphorus, "potassium": potassium}
            
            env_col1, env_col2, env_col3 = st.columns(3)
            with env_col1:
                st.metric("Temperature (°C)", f"{temperature:.1f}")
                st.metric("Humidity (%)", f"{humidity:.1f}")
            with env_col2:
                st.metric("Soil Moisture (%)", f"{moisture:.1f}")
                st.metric("Recent Rainfall (mm)", f"{rainfall:.1f}")
                st.metric("Soil pH", f"{ph:.1f}")
            with env_col3:
                st.markdown("**Simulated Nutrients**")
                st.metric("Nitrogen (N)", f"{nitrogen:.1f}")
                st.metric("Phosphorus (P)", f"{phosphorus:.1f}")
                st.metric("Potassium (K)", f"{potassium:.1f}")
                
            if st.button("🔄 Pull Latest Sensor Data"):
                st.rerun()
                
        else:
            st.info("💡 Turn on the Live IoT feed above to automatically pull values from the Unity Simulation. Otherwise, input them manually.")
            
            env_col1, env_col2 = st.columns(2)
            with env_col1:
                temperature = st.slider("Temperature (°C) - Manual", 0.0, 50.0, float(field_data.get("temperature", 25.0)))
                humidity = st.slider("Humidity (%) - Manual", 0.0, 100.0, float(field_data.get("humidity", 60.0)))
                moisture = st.slider("Soil Moisture (%) - Manual", 0.0, 100.0, float(field_data.get("moisture", 40.0)))
                
            with env_col2:
                rainfall = st.slider("Recent Rainfall (mm) - Manual", 0.0, 500.0, float(field_data.get("rainfall", 100.0)))
                ph = st.slider("Soil pH - Manual", 0.0, 14.0, float(field_data.get("ph", 6.5)))
            
    with tab3:
        st.subheader("Upload Images (1-5)")
        st.write("You can upload different types of images (e.g., leaf close-ups, hyperspectral field maps). The system will automatically classify and route them.")
        uploaded_files = st.file_uploader("Choose images (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        
        if len(uploaded_files) > 5:
            st.warning("Maximum of 5 images allowed. Only the first 5 will be processed.")
            uploaded_files = uploaded_files[:5]
            
        # Store user overrides in session state if they change the dropdown
        if "image_overrides" not in st.session_state:
            st.session_state.image_overrides = {}
            
        image_inputs = []
        if uploaded_files:
            from PIL import Image
            from components.image_router import classify_image, IMAGE_TYPES
            
            st.markdown("### Image Preview & Classification")
            for idx, file in enumerate(uploaded_files):
                img = Image.open(file)
                auto_result = classify_image(img)
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(img, use_container_width=True)
                with col2:
                    st.write(f"**{file.name}**")
                    
                    # User override dropdown
                    type_options = list(IMAGE_TYPES.keys())
                    type_labels = [IMAGE_TYPES[k]["label"] for k in type_options]
                    
                    current_val = st.session_state.image_overrides.get(file.name, auto_result["type"])
                    current_idx = type_options.index(current_val) if current_val in type_options else type_options.index(auto_result["type"])
                    
                    selected_label = st.selectbox(
                        "Detected Type:", 
                        type_labels, 
                        index=current_idx, 
                        key=f"type_select_{file.name}_{idx}"
                    )
                    
                    selected_type = type_options[type_labels.index(selected_label)]
                    if selected_type != auto_result["type"]:
                        st.session_state.image_overrides[file.name] = selected_type
                    elif file.name in st.session_state.image_overrides:
                        # Reverted to auto
                        del st.session_state.image_overrides[file.name]
                        
                    st.caption(f"Modules: {', '.join(IMAGE_TYPES[selected_type]['modules'])}")
                    st.caption(f"Auto-confidence: {auto_result['confidence']*100:.1f}% | Reason: {auto_result['reasoning']}")
                    
                image_inputs.append({
                    "name": file.name,
                    "image": img,
                    "type_override": selected_type if selected_type != auto_result["type"] else None
                })
                st.markdown("---")
            
        if st.button("🔍 Analyse My Farm", type="primary", use_container_width=True):
            if not uploaded_files:
                st.error("Please upload at least one image in Step 3.")
            elif selected_field == "New Field" and not farm_name.strip():
                st.error("Please enter a Field/Farm Name in Step 1 to save your data.")
            else:
                with st.spinner("Analyzing spectral data, checking for diseases, and running predictions..."):
                    # Save profile first
                    save_name = farm_name if selected_field == "New Field" else selected_field
                    profile_to_save = {
                        "farmer_name": farmer_name,
                        "crop": crop, "region": region, "soil_type": soil_type,
                        "growth_stage": growth_stage, "year": year, "pesticides": pesticides,
                        "temperature": temperature, "humidity": humidity, "moisture": moisture,
                        "rainfall": rainfall, "ph": ph
                    }
                    save_field_profile(save_name, profile_to_save)
                    st.session_state.current_field = save_name
                    
                    # Force reload the pipeline to bypass Python's import cache
                    import unified_pipeline
                    import importlib
                    importlib.reload(unified_pipeline)
                    
                    # Run the pipeline
                    results = unified_pipeline.run_unified_analysis(
                        farmer_name=farmer_name, farm_name=save_name, crop=crop, region=region,
                        soil_type=soil_type, growth_stage=growth_stage, year=year,
                        temperature=temperature, humidity=humidity, moisture=moisture,
                        rainfall=rainfall, pesticides=pesticides, ph=ph,
                        images=image_inputs, models=models,
                        simulated_npk=st.session_state.get("sim_npk") if st.session_state.get("live_iot") else None
                    )
                    
                    st.session_state.unified_results = results
                    st.rerun()
