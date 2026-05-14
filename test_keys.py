import os
import requests
from dotenv import load_dotenv

# Path to your .env inside the tools folder
dotenv_path = os.path.join('.env')
load_dotenv(dotenv_path)

def test_openai():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key: return "OpenAI: Key not found in .env"
    
    url = "https://api.openai.com/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    response = requests.get(url, headers=headers)
    return "OpenAI: Working" if response.status_code == 200 else f"OpenAI: Failed ({response.status_code})"

def test_groq():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key: return "Groq: Key not found in .env"
    
    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    response = requests.get(url, headers=headers)
    return "Groq: Working" if response.status_code == 200 else f"Groq: Failed ({response.status_code})"

def test_anthropic():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key: return "Anthropic: Key not found in .env"
    
    url = "https://api.anthropic.com/v1/models"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01"
    }
    response = requests.get(url, headers=headers)
    return "Anthropic: Working" if response.status_code == 200 else f"Anthropic: Failed ({response.status_code})"

def test_gemini():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key: return "Gemini: Key not found in .env"
    
    # Simple model list call for Gemini
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    response = requests.get(url)
    return "Gemini: Working" if response.status_code == 200 else f"Gemini: Failed ({response.status_code})"

if __name__ == "__main__":
    print("--- API Key Health Check ---")
    print(test_openai())
    print(test_groq())
    print(test_anthropic())
    print(test_gemini())