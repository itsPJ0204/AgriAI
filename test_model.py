import numpy as np
import tensorflow as tf
from agri_utils import CROP_TYPES, load_hyperspectral_model

res = load_hyperspectral_model()
model = res['model']

def test_spectrum(b, g, r):
    print(f"\n--- Testing RGB(R={r:.2f}, G={g:.2f}, B={b:.2f}) ---")
    
    # 1. Original logic (B->NIR)
    full1 = np.ones(131, dtype=np.float32) * 0.3
    full1[50:60] = r
    full1[70:80] = g
    full1[100:110] = b
    out_crop, out_health = model.predict(full1.reshape(1,1,1,131,1), verbose=0)
    print(f"Original: {CROP_TYPES[np.argmax(out_crop[0])]} ({out_health[0,0]:.2f})")
    
    # 2. Heuristic NIR (NIR = G * 1.5)
    full2 = np.ones(131, dtype=np.float32) * 0.3
    full2[50:60] = r
    full2[70:80] = g
    full2[100:110] = min(1.0, g * 1.5)
    out_crop, out_health = model.predict(full2.reshape(1,1,1,131,1), verbose=0)
    print(f"Heuristic NIR: {CROP_TYPES[np.argmax(out_crop[0])]} ({out_health[0,0]:.2f})")

test_spectrum(0.2, 0.6, 0.3) # Healthy green
test_spectrum(0.4, 0.4, 0.5) # Brown/Dead
test_spectrum(0.1, 0.8, 0.2) # Very green
