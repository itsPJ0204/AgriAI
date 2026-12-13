import json
import os

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "..", "farm_history.json")

def load_history() -> dict:
    """Loads the farmer's history from the JSON file."""
    if not os.path.exists(HISTORY_FILE):
        return {}
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def save_history(history: dict):
    """Saves the farmer's history to the JSON file."""
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        print(f"Failed to save history: {e}")

def get_field_profile(field_name: str) -> dict:
    """Gets the profile for a specific field."""
    history = load_history()
    return history.get(field_name, {})

def save_field_profile(field_name: str, profile_data: dict):
    """Saves or updates a field profile."""
    history = load_history()
    history[field_name] = profile_data
    save_history(history)

def delete_field_profile(field_name: str):
    """Deletes a field profile."""
    history = load_history()
    if field_name in history:
        del history[field_name]
        save_history(history)

def rename_field_profile(old_name: str, new_name: str):
    """Renames an existing field profile."""
    history = load_history()
    if old_name in history and new_name not in history:
        history[new_name] = history.pop(old_name)
        save_history(history)
