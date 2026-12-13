"""
Documentation & Help Page
=========================
Comprehensive guide to using the AgriAI system.
"""

import streamlit as st


def main():
    st.set_page_config(
        page_title="Help & Documentation - AgriAI",
        page_icon="📚",
        layout="wide",
    )
    
    st.title("📚 Help & Documentation")
    st.markdown("Complete guide to using the AgriAI Agricultural Intelligence System")
    
    st.markdown("---")
    
    # Navigation
    doc_tabs = st.tabs(
        [
            "🚀 Getting Started",
            "📖 User Guide",
            "🔬 Technical Details",
            "❓ FAQ",
            "⚠️ Troubleshooting",
        ]
    )
    
    with doc_tabs[0]:
        st.header("🚀 Getting Started")
        
        st.subheader("System Requirements")
        st.markdown(
            """
            **Hardware:**
            - CPU: Dual-core or better
            - RAM: 4GB minimum (8GB recommended)
            - Disk: 2GB free space for models
            
            **Software:**
            - Python 3.8+
            - TensorFlow 2.12+
            - Streamlit 1.28+
            """
        )
        
        st.subheader("Installation Steps")
        with st.expander("1. Clone/Download Repository"):
            st.code(
                """
git clone <repository-url>
cd AgriAI
                """,
                language="bash",
            )
        
        with st.expander("2. Install Dependencies"):
            st.code(
                """
pip install -r requirements.txt
                """,
                language="bash",
            )
        
        with st.expander("3. Download Models"):
            st.markdown(
                """
                Place trained models in `saved_model/` folder:
                - `hyperspectral_3dcnn.h5` - Crop/Health prediction
                - `disease_model.h5` - Disease detection
                - `fertilizer_model.pkl` - Fertilizer recommendation
                """
            )
        
        with st.expander("4. Run Application"):
            st.code(
                """
streamlit run app.py
                """,
                language="bash",
            )
        
        st.subheader("First Use Workflow")
        
        first_use_steps = {
            "Step": ["1", "2", "3", "4", "5"],
            "Action": [
                "Go to Spectral Analysis",
                "Input soil NPK values",
                "Enter spectral reflectance",
                "Click Analyze",
                "Review Results",
            ],
            "Expected Output": [
                "Spectral input page loaded",
                "UI shows sliders",
                "Values normalized",
                "Predictions generated",
                "Crop & health displayed",
            ],
        }
        
        import pandas as pd
        st.dataframe(pd.DataFrame(first_use_steps), use_container_width=True)
    
    with doc_tabs[1]:
        st.header("📖 User Guide")
        
        st.subheader("Module 1: Spectral Analysis")
        st.markdown(
            """
            **Purpose:** Predict crop type and health using soil and spectral data
            
            **Inputs:**
            - Nitrogen (N): 0-100 mg/kg
            - Phosphorus (P): 0-100 mg/kg
            - Potassium (K): 0-100 mg/kg
            - NIR Reflectance: 0-1
            - Red Reflectance: 0-1
            - Red-Edge Reflectance: 0-1
            
            **Outputs:**
            - Predicted crop type with confidence
            - Health status (Healthy/Unhealthy)
            - NDVI (Normalized Difference Vegetation Index)
            - NDRE (Normalized Difference Red Edge Index)
            
            **Interpretation:**
            - NDVI > 0.7: Very healthy vegetation
            - NDVI 0.5-0.7: Good vegetation
            - NDVI < 0.3: Poor/dead vegetation
            """
        )
        
        st.subheader("Module 2: Disease Detection")
        st.markdown(
            """
            **Purpose:** Identify crop diseases from leaf images
            
            **Supported Formats:**
            - PNG, JPG, JPEG
            - Recommended: 224x224 pixels
            
            **Best Practices:**
            - Clear, well-lit images
            - Affected area in focus
            - Minimal background
            - Recent photos preferred
            
            **Outputs:**
            - Detected disease name
            - Confidence score (0-1)
            - Recommended pesticides
            - Risk assessment
            - Treatment plan
            """
        )
        
        st.subheader("Module 3: Fertilizer Recommendation")
        st.markdown(
            """
            **Purpose:** Recommend optimal fertilizer based on soil analysis
            
            **Inputs:**
            - NPK levels in soil
            - Crop type
            - Soil type
            - Growing stage
            
            **Analysis:**
            - Nutrient balance assessment
            - Stage-specific recommendations
            - Cost analysis
            - Application schedule
            
            **Output Classes:**
            - Urea, DAP, Potash
            - Ammonium Sulfate, Ammonium Nitrate
            - Zinc Sulphate
            """
        )
        
        st.subheader("Module 4: Integrated Dashboard")
        st.markdown(
            """
            **Purpose:** View all analyses together and get comprehensive recommendations
            
            **Features:**
            - Real-time result synchronization
            - Cross-module insights
            - Integrated recommendations
            - Report generation
            - Data export options
            """
        )
    
    with doc_tabs[2]:
        st.header("🔬 Technical Details")
        
        st.subheader("Model Architecture")
        
        with st.expander("Hyperspectral 3D CNN"):
            st.markdown(
                """
                **Purpose:** Multi-task crop classification and health assessment
                
                **Architecture:**
                - Input: (1, 1, N_bands, 1)
                - Conv3D blocks: 32 → 64 → 128 filters
                - Output: Crop classification + Health regression
                - Regularization: L2 + Dropout + BatchNorm
                
                **Performance:**
                - Input normalization: Z-score scaling
                - Optimization: Adam optimizer
                - Loss: Categorical CE + Binary CE
                """
            )
        
        with st.expander("Disease Detection CNN"):
            st.markdown(
                """
                **Purpose:** Classify crop diseases from images
                
                **Architecture:**
                - Input: 224x224x3 RGB image
                - Base: ResNet50 or Custom CNN
                - Output: Disease classification
                - Classes: 10+ disease categories
                
                **Data Preprocessing:**
                - Normalization: ImageNet normalization
                - Augmentation: Rotation, zoom, brightness
                """
            )
        
        with st.expander("Fertilizer RandomForest"):
            st.markdown(
                """
                **Purpose:** Recommend fertilizer based on NPK levels
                
                **Features:**
                - Soil NPK composition
                - Crop type encoding
                - Growth stage encoding
                - Soil type classification
                
                **Hyperparameters:**
                - Trees: 100-200
                - Max depth: 15-25
                - Min samples split: 5-10
                """
            )
        
        st.subheader("Data Flow & Integration")
        st.text(
            """
            Input Data
                ↓
        ┌─────────────────────────────┐
        │  Spectral Analysis Module   │
        │  - NDVI/NDRE Computation    │
        │  - Crop Prediction          │
        │  - Health Assessment        │
        └─────────────────────────────┘
                ↓
        ┌─────────────────────────────┐
        │ Disease Detection Module    │
        │  - Image Processing        │
        │  - Disease Classification  │
        │  - Risk Assessment         │
        └─────────────────────────────┘
                ↓
        ┌─────────────────────────────┐
        │ Fertilizer Recommendation   │
        │  - Nutrient Analysis       │
        │  - Fertilizer Mapping      │
        │  - Application Schedule    │
        └─────────────────────────────┘
                ↓
        ┌─────────────────────────────┐
        │ Integrated Dashboard        │
        │  - Result Synthesis        │
        │  - Recommendations         │
        │  - Report Generation       │
        └─────────────────────────────┘
                ↓
        Final Recommendations & Actionable Insights
            """
        )
    
    with doc_tabs[3]:
        st.header("❓ Frequently Asked Questions")
        
        faqs = [
            ("What is NDVI?", 
             "NDVI (Normalized Difference Vegetation Index) measures vegetation health. Formula: (NIR - Red)/(NIR + Red). Range: -1 to 1."),
            
            ("What does a high NDVI mean?",
             "High NDVI (>0.6) indicates healthy, dense vegetation. Low NDVI (<0.3) suggests stressed or unhealthy plants."),
            
            ("How accurate are the predictions?",
             "Accuracy depends on model training data and input quality. Typically 85-95% for well-trained models."),
            
            ("Can I use raw RGB images?",
             "Yes! The image processing handles RGB normalization automatically. No special format needed."),
            
            ("What if my soil values are very different?",
             "The system can handle extreme values. Sliders go 0-100. For extreme cases, manual adjustment may be needed."),
            
            ("How often should I run analyses?",
             "Weekly for early detection of issues. Daily during critical growth stages. Monthly for routine monitoring."),
            
            ("Can I export the results?",
             "Yes! Use the Dashboard page to export individual or combined reports as text files."),
            
            ("What do I do if a model isn't loading?",
             "Ensure the model file is in 'saved_model/' folder. Check file permissions. See Troubleshooting section."),
        ]
        
        for question, answer in faqs:
            with st.expander(question):
                st.write(answer)
    
    with doc_tabs[4]:
        st.header("⚠️ Troubleshooting")
        
        st.subheader("Model Loading Issues")
        with st.expander("Model not found error"):
            st.markdown(
                """
                **Problem:** `FileNotFoundError: Model not found`
                
                **Solutions:**
                1. Check file exists: `saved_model/hyperspectral_3dcnn.h5`
                2. Verify file permissions: `chmod 644 saved_model/*.h5`
                3. Use absolute paths in config
                4. Reinstall models from source
                
                **Verify:**
                ```bash
                ls -la saved_model/
                ```
                """
            )
        
        st.subheader("Image Processing Issues")
        with st.expander("Image upload fails"):
            st.markdown(
                """
                **Problem:** Cannot upload or process images
                
                **Solutions:**
                1. Use supported formats: PNG, JPG, JPEG only
                2. Ensure file size < 50MB
                3. Check image is RGB (not RGBA or grayscale)
                4. Reduce resolution if > 15000x15000
                
                **Test Image:**
                Try with a standard test image first
                """
            )
        
        st.subheader("Memory Issues")
        with st.expander("Out of memory error"):
            st.markdown(
                """
                **Problem:** `MemoryError` or system crash
                
                **Solutions:**
                1. Reduce batch size
                2. Use GPU if available
                3. Close other applications
                4. Restart Streamlit server
                5. Use smaller images (224x224)
                
                **GPU Setup:**
                ```bash
                pip install tensorflow-gpu
                ```
                """
            )
        
        st.subheader("Performance Issues")
        with st.expander("Slow predictions"):
            st.markdown(
                """
                **Problem:** Inference takes too long
                
                **Solutions:**
                1. Enable GPU acceleration
                2. Reduce input image size
                3. Use batch processing
                4. Check CPU/Memory usage: `top` or Task Manager
                5. Restart browser/Streamlit
                
                **Monitor Performance:**
                ```bash
                # GPU monitoring
                nvidia-smi -l 1
                ```
                """
            )
    
    st.markdown("---")
    
    # Support Section
    st.subheader("🆘 Need Help?")
    
    support_cols = st.columns(3)
    
    with support_cols[0]:
        st.info(
            """
            **Documentation**
            
            Browse the guides above or check the README file
            """
        )
    
    with support_cols[1]:
        st.warning(
            """
            **Issues**
            
            Report bugs or issues on the project's issue tracker
            """
        )
    
    with support_cols[2]:
        st.success(
            """
            **Feedback**
            
            Share your feedback to help improve the system
            """
        )


if __name__ == "__main__":
    main()
