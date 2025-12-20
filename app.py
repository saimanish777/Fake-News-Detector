import os
import json
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

generation_config = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

# --- CORRECTED LINE BELOW ---
# Changed model_name from "gemini-pro" to "models/gemini-2.5-pro"
model = genai.GenerativeModel(
    model_name="models/gemini-2.5-pro", # This is the new, working model name
    generation_config=generation_config,
    safety_settings=safety_settings
)
# --- END OF CORRECTION ---

# Temporary route to debug available models (OPTIONAL - you can remove this after testing)
@app.route('/debug_models')
def debug_models():
    try:
        models = genai.list_models()
        available_models = []
        for m in models:
            available_models.append({
                "name": m.name,
                "supported_generation_methods": list(m.supported_generation_methods)
            })
        return jsonify(available_models)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect_fake_news', methods=['POST'])
def detect_fake_news():
    data = request.get_json()
    news_text = data.get('news_text')

    if not news_text:
        return jsonify({"error": "No news text provided"}), 400

    # Placeholder for Google Fact Check API (optional)
    fact_check_results = {"status": "Fact Check API integration placeholder"}

    try:
        prompt = f"""Analyze the following news text for potential factual inaccuracies, logical fallacies, sensationalism, and biased language.
Provide a clear assessment of its credibility. If possible, identify specific elements that suggest it might be fake or misleading.
Respond in a structured JSON format with the following keys:
- "credibility_score": A float from 0.0 (highly fake) to 1.0 (highly credible).
- "reasoning": A concise explanation of why the news is deemed credible or not.
- "fake_news_indicators": A list of strings, each describing a specific indicator (e.g., "Sensationalist headline", "Lack of verifiable sources", "Emotional appeal").
- "suggested_actions": A list of strings with advice for the user (e.g., "Cross-reference with reputable sources", "Check publication date", "Look for author bias").

News Text: "{news_text}"

JSON Response:
"""

        gemini_response = model.generate_content(prompt)

        gemini_analysis = {}
        try:
            raw_text = gemini_response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[len("```json"):].strip()
            if raw_text.endswith("```"):
                raw_text = raw_text[:-len("```")].strip()

            gemini_analysis = json.loads(raw_text)

        except json.JSONDecodeError as e:
            gemini_analysis = {
                "credibility_score": 0.5,
                "reasoning": f"Gemini analysis could not be perfectly parsed. Raw response: {gemini_response.text}",
                "fake_news_indicators": ["Parsing error"],
                "suggested_actions": ["Review raw Gemini output"]
            }
            print(f"JSON parsing error from Gemini: {e}. Raw text: {gemini_response.text}")

    except Exception as e:
        gemini_analysis = {
            "credibility_score": 0.0,
            "reasoning": f"Gemini API call failed: {str(e)}",
            "fake_news_indicators": ["API error"],
            "suggested_actions": ["Try again later"]
        }
        print(f"Gemini API error: {e}")

    final_response = {
        "fact_check_api_results": fact_check_results,
        "gemini_api_analysis": gemini_analysis
    }

    return jsonify(final_response)

if __name__ == '__main__':
    app.run(debug=True)