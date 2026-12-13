import sys, pickle
from pathlib import Path
sys.path.insert(0, r'c:\Users\NASHRAH\Downloads\AgriAI')
from agri_utils import load_disease_model, _get_disease_preprocessor
from PIL import Image
import numpy as np

print('Loading model...')
info = load_disease_model(force_mapping=None)
model = info.get('model')
if model is None:
    raise RuntimeError('Disease model not loaded')

ish = model.input_shape
if isinstance(ish, tuple) and len(ish) >= 4:
    H, W = int(ish[1]), int(ish[2])
else:
    first = ish[0] if isinstance(ish, (list, tuple)) else None
    H, W = (int(first[1]), int(first[2])) if first else (224, 224)

out_dim = None
if hasattr(model, 'output_shape') and model.output_shape is not None:
    out_shape = model.output_shape
    if isinstance(out_shape, tuple) and len(out_shape) >= 2:
        out_dim = out_shape[1]
    else:
        first = out_shape[0] if isinstance(out_shape, (list, tuple)) else None
        out_dim = first[1] if isinstance(first, tuple) and len(first) >= 2 else None

print(f'model input {H}x{W}, output dim {out_dim}')
pre = _get_disease_preprocessor(model)
root = Path('data/train_images')
if not root.exists():
    raise FileNotFoundError('data/train_images folder missing')

counts = {}
labels = []
for folder in sorted([p for p in root.iterdir() if p.is_dir()]):
    label = folder.name
    labels.append(label)
    images = list(folder.glob('*.jpg')) + list(folder.glob('*.png'))
    if not images:
        continue
    for img_path in images[:5]:
        try:
            im = Image.open(img_path).convert('RGB')
            im = im.resize((W, H))
            arr = np.array(im, dtype=np.float32)
            arr = pre(arr)
            if arr.ndim == 3:
                arr = arr.reshape(1, H, W, 3)
            out = model.predict(arr, verbose=0)
            idx = int(np.argmax(out[0]))
            counts[(label, idx)] = counts.get((label, idx), 0) + 1
        except Exception as exc:
            print('skip', img_path, exc)

index_to_label = {}
for idx in range(out_dim):
    best_label, best_count = None, 0
    for label in labels:
        c = counts.get((label, idx), 0)
        if c > best_count:
            best_count = c
            best_label = label
    if best_label is not None:
        index_to_label[idx] = best_label

if len(index_to_label) != out_dim:
    print('Warning: could not infer all labels for every output index:', index_to_label)

label_to_index = {lab: idx for idx, lab in index_to_label.items()}
out_path = Path('saved_model') / 'disease_classes_finetuned.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(label_to_index, f)

print('Saved', out_path)
print('index_to_label:', index_to_label)
print('label_to_index size:', len(label_to_index))
