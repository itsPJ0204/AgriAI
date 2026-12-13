import pickle

print('=== Yield Model Metrics ===')
try:
    with open('saved_model/yield_model.pkl', 'rb') as f:
        ym = pickle.load(f)
    print(f"Best Model: {ym.get('best_model_name', 'N/A')}")
    if 'comparison_results' in ym:
        for res in ym['comparison_results']:
            if res['Model'] == ym.get('best_model_name'):
                print(f"Test R2: {res['Test R2']}")
                print(f"Test MAE: {res['Test MAE']} hg/ha")
                print(f"Test RMSE: {res['Test RMSE']} hg/ha")
except Exception as e:
    print('Error:', e)

print('\n=== Irrigation Model Metrics ===')
try:
    with open('saved_model/irrigation_model.pkl', 'rb') as f:
        im = pickle.load(f)
    print(f"Best Model: {im.get('best_model_name', 'N/A')}")
    if 'comparison_results' in im:
        for res in im['comparison_results']:
            if res['Model'] == im.get('best_model_name'):
                print(f"Test Accuracy: {res['Test Acc']}")
                print(f"Test F1 Score: {res['Test F1']}")
except Exception as e:
    print('Error:', e)
