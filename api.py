import json
import os
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AgriAI IoT Bridge")

# Define the expected data structure from Unity
class SensorPayload(BaseModel):
    box_name: str
    temperature: float
    humidity: float
    moisture: float
    rainfall: float
    ph: float
    nitrogen: float
    phosphorus: float
    potassium: float

DATA_FILE = "latest_sensor_data.json"

@app.post("/sensor-data")
async def update_sensor_data(data: SensorPayload):
    """
    Receives real-time sensor data from Unity and saves it to a local JSON file
    so Streamlit can read it instantly.
    """
    # Save the incoming data to a JSON file
    with open(DATA_FILE, "w") as f:
        json.dump(data.dict(), f)
    
    return {"status": "success", "message": "Data received and saved"}

@app.get("/sensor-data")
async def get_sensor_data():
    """Optional endpoint if Unity ever needs to read data back."""
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {"error": "No data available yet"}

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AgriAI IoT Bridge API on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
