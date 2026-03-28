"""
Integrated Dashboard - Simplified
==================================
View all analyses together.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime


def main():
    st.set_page_config(
        page_title="Dashboard - AgriAI",
        page_icon="📊",
        layout="wide",
    )
    
    st.title("📊 Results Dashboard")
    
    st.markdown("---")
    
    # Check if any analyses have been done
    has_spectral = "spectral_results" in st.session_state
    has_disease = "disease_results" in st.session_state
    has_fertilizer = "fertilizer_results" in st.session_state
    
    if not (has_spectral or has_disease or has_fertilizer):
        st.info("👈 No analyses yet! Run an analysis from the sidebar pages.")
        return
    
    # Tab Layout
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Summary", "🔬 Spectral", "🦠 Disease", "🧪 Fertilizer"]
    )
    
    with tab1:
        st.subheader("Overall Summary")
        
        if has_spectral:
            st.write("**✅ Spectral Analysis** - Complete")
        if has_disease:
            st.write("**✅ Disease Detection** - Complete")
        if has_fertilizer:
            st.write("**✅ Fertilizer Recommendation** - Complete")
    
    with tab2:
        if has_spectral:
            st.subheader("Spectral Analysis Results")
            results = st.session_state["spectral_results"]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Crop", results["crop"])
            with col2:
                st.metric("Health", results["health"])
            with col3:
                st.metric("Confidence", f"{results['crop_confidence']*100:.0f}%")
            
            st.divider()
            
            ndvi = st.session_state.get("ndvi", 0)
            ndre = st.session_state.get("ndre", 0)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("NDVI", f"{ndvi:.4f}")
            with col2:
                st.metric("NDRE", f"{ndre:.4f}")
        else:
            st.info("No spectral analysis data available")
    
    with tab3:
        if has_disease:
            st.subheader("Disease Detection Results")
            results = st.session_state["disease_results"]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Disease", results["disease"])
            with col2:
                st.metric("Confidence", f"{results['confidence']*100:.0f}%")
            with col3:
                risk = "High" if results['confidence'] > 0.7 else "Medium" if results['confidence'] > 0.5 else "Low"
                st.metric("Risk", risk)
        else:
            st.info("No disease detection data available")
    
    with tab4:
        if has_fertilizer:
            st.subheader("Fertilizer Recommendation Results")
            results = st.session_state["fertilizer_results"]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Fertilizer", results["fertilizer"])
            with col2:
                st.metric("Confidence", f"{results['confidence']*100:.0f}%")
            with col3:
                st.metric("Ratio", results.get("ratio", "N/A"))
        else:
            st.info("No fertilizer recommendation data available")


if __name__ == "__main__":
    main()
