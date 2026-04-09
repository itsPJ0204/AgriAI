#!/usr/bin/env python
"""
Fix missing disease classes and diagnose model loading issues.
"""
import os
import pickle
import sys

# Add project to path
sys.path.insert(0, r'd:\AgriAI')

from agri_utils import DISEASE_PESTICIDE_MAP

print("=" * 60)
print("MODEL REPAIR UTILITY")
print("=" * 60)

# Step 1: Generate disease_classes.pkl
print("\n[1] Generating disease_classes.pkl...")
disease_classes = sorted(list(DISEASE_PESTICIDE_MAP.keys()))
class_indices = {disease: idx for idx, disease in enumerate(disease_classes)}

classes_pkl_path = r'd:\AgriAI\saved_model\disease_classes.pkl'
with open(classes_pkl_path, 'wb') as f:
    pickle.dump(class_indices, f)

print(f"    ✅ Created {classes_pkl_path}")
print(f"    Contains {len(class_indices)} disease classes")

# Step 2: Verify disease_classes.pkl can be loaded
print("\n[2] Verifying disease_classes.pkl...")
try:
    with open(classes_pkl_path, 'rb') as f:
        loaded_classes = pickle.load(f)
    print(f"    ✅ Loaded successfully: {len(loaded_classes)} classes")
    print(f"    First 3 classes: {list(loaded_classes.keys())[:3]}")
except Exception as e:
    print(f"    ❌ Error: {str(e)}")

# Step 3: Check fertilizer model
print("\n[3] Inspecting fertilizer_model.pkl...")
fertil_path = r'd:\AgriAI\saved_model\fertilizer_model.pkl'
if os.path.exists(fertil_path):
    size_kb = os.path.getsize(fertil_path) / 1024
    print(f"    File size: {size_kb:.1f} KB")
    
    try:
        with open(fertil_path, 'rb') as f:
            fert_model = pickle.load(f)
        print(f"    ✅ Loaded successfully")
        print(f"    Type: {type(fert_model)}")
        if isinstance(fert_model, dict):
            print(f"    Keys: {list(fert_model.keys())[:5]}")
    except Exception as e:
        print(f"    ❌ Error loading: {str(e)[:100]}")
else:
    print(f"    ❌ File not found")

# Step 4: Test disease model loading
print("\n[4] Testing disease model loading...")
try:
    import tensorflow as tf
    model_path = r'd:\AgriAI\saved_model\disease_model.keras'
    
    if os.path.exists(model_path):
        print(f"    Model file exists: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
        
        # Try with safe_mode=False
        try:
            model = tf.keras.models.load_model(model_path, safe_mode=False)
            print(f"    ✅ Loaded successfully with safe_mode=False")
            print(f"    Output shape: {model.output_shape}")
        except Exception as e:
            print(f"    ❌ Failed with safe_mode=False: {str(e)[:80]}")
    else:
        print(f"    ❌ Model file not found")
except Exception as e:
    print(f"    ❌ TensorFlow error: {str(e)[:100]}")

print("\n" + "=" * 60)
print("REPAIR COMPLETE")
print("=" * 60)
