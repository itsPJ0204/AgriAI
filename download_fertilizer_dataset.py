import kagglehub
import os
import shutil

def download_dataset():
    print("Downloading nishchalchandel/fertilizer-recommendation from Kaggle...")
    path = kagglehub.dataset_download("nishchalchandel/fertilizer-recommendation")
    print("Downloaded to:", path)
    
    files = os.listdir(path)
    if not files:
        print("No files found in downloaded dataset.")
        return
        
    csv_file = [f for f in files if f.endswith('.csv')]
    if not csv_file:
        print("No CSV file found in downloaded dataset.")
        return
        
    source_path = os.path.join(path, csv_file[0])
    dest_path = os.path.join(os.path.dirname(__file__), "fertilizer_recommendation.csv")
    
    shutil.copy2(source_path, dest_path)
    print(f"Dataset successfully copied to: {dest_path}")

if __name__ == "__main__":
    download_dataset()
