import os
from google import genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def generate_bilingual_summary(report_data: dict, language: str = "English") -> str:
    """
    Takes the unified report data and generates a simple, actionable summary for the farmer.
    Uses the Gemini API to generate the summary in either English or Hindi.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Error: Gemini API key not found in .env file. Please add GEMINI_API_KEY."

    client = genai.Client(api_key=api_key)
    
    # We use a reliable free model, gemini-2.5-flash is fast and good for this.
    model_id = 'gemini-2.5-flash'

    prompt = f"""
    You are an expert agricultural AI assistant speaking directly to a farmer.
    I will provide you with the output from our AI analysis pipeline for their farm.
    Please write a simple, encouraging, and highly actionable summary of the results.
    Do not use overly technical jargon (like "ResNet50" or "RandomForest"). Focus on what the farmer should DO.
    
    Data:
    {report_data}
    
    Instructions:
    1. Greet the farmer (using their name if available).
    2. Give a 1-sentence overview of their farm's health.
    3. List 3-4 bullet points of immediate actions they should take based on the disease, fertilizer, and irrigation recommendations.
    4. Mention the predicted yield in a positive way.
    5. The final output MUST be entirely in {language}.
    """
    
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Sorry, there was an error generating the summary: {str(e)}"
