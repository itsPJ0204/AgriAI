import os
import pickle

path = os.path.join(os.path.dirname(__file__), 'saved_model', 'fertilizer_model.pkl')
print('exists', os.path.exists(path))
print('size', os.path.getsize(path) if os.path.exists(path) else 'missing')
with open(path, 'rb') as f:
    head = f.read(64)
print('head', head)
try:
    with open(path, 'rb') as f:
        data = pickle.load(f)
    print('pickled type', type(data), getattr(data, 'keys', lambda: None)())
except Exception as e:
    print('pickle error', type(e).__name__, str(e)[:200])
