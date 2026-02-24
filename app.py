from flask import Flask, render_template, request, jsonify
import google.generativeai as genai
import os
from dotenv import load_dotenv
import string
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

app = Flask(__name__)

# --- Gemini API Configuration and Model Initialization ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY is not set in the environment.")
    raise ValueError("GEMINI_API_KEY is missing.")

try:
    genai.configure(api_key=GEMINI_API_KEY)
    logger.info("Gemini API configured.")
except Exception as e:
    logger.error(f"Gemini configuration failed: {e}")
    raise

MODEL_NAME = "gemini-1.5-flash"
try:
    model = genai.GenerativeModel(MODEL_NAME)
    logger.info(f"Using model: {MODEL_NAME}")
except Exception as e:
    logger.critical(f"Failed to initialize model: {e}")
    raise

# --- Healthcare Chatbot Settings ---
# Updated greeting message to explicitly remove appointment mentions
GREETING_MESSAGE = "👩‍⚕️ Welcome to your personal Health Assistant! I'm here to provide information on health conditions, wellness tips, and general hospital services."

FAQs = {
    # General Hospital/Service FAQs (retained and expanded for non-appointment info)
    "what are the available specialties": "Our hospital offers various specialties including General Physicians, Dentists, Dermatologists, Pediatricians, and Cardiologists. We provide general information on these areas.",
    "do you offer telemedicine": "Yes, we offer telemedicine consultations for general health advice. Please visit our official website for details on how to use this service.",
    "what are your working hours": "Our general working hours are from 8 AM to 8 PM, Monday to Saturday. Emergency services are available 24/7.",
    "how do i get lab test results": "Lab test results are typically available within 24-48 hours. You will be notified when they are ready, and you can usually access them through our secure patient portal.",
    "do you have a pharmacy": "Yes, our hospital operates a 24/7 pharmacy on-site for your medication needs.",
     # Added

    # Basic Health & Wellness FAQs (all retained and slightly improved for clarity)
    "what is a vaccine": "A vaccine is a biological preparation that helps your body build immunity to a specific infectious disease. It works by exposing your immune system to a weakened or inactive form of the pathogen, allowing it to develop defenses without causing illness.",
    "how to maintain a healthy diet": "To maintain a healthy diet, focus on consuming a variety of fruits, vegetables, whole grains, lean proteins, and healthy fats. Limit processed foods, sugary drinks, and excessive saturated or trans fats.",
    "how much water should I drink daily": "A general recommendation is about 8 glasses (roughly 2 liters) of water per day for adults, but individual needs can vary based on activity level, climate, and overall health.",
    "what is hypertension": "Hypertension, or high blood pressure, is a condition where the force of blood against your artery walls is consistently too high. If untreated, it can lead to serious health problems like heart disease and stroke.",
    "what is a healthy weight": "A healthy weight is a weight that lowers your risk for health problems. It's often assessed using tools like BMI (Body Mass Index) and waist circumference, but individual factors vary.", # Added
}


# --- Flask Routes ---
@app.route("/")
def home():
    # Pass the greeting message to the HTML template
    return render_template("index.html", greeting=GREETING_MESSAGE)


@app.route("/ask", methods=["POST"])
def ask():
    if model is None:
        logger.error("Model not initialized.")
        return jsonify({"error": "Service unavailable."}), 503

    try:
        user_input = request.json.get("message")
        if not user_input or not isinstance(user_input, str):
            logger.warning("Invalid input.")
            return jsonify({"error": "Invalid message."}), 400

        # Normalize input for FAQ
        translator = str.maketrans("", "", string.punctuation)
        normalized_input = user_input.strip().lower().translate(translator)

        # Check for FAQ matches
        for question, answer in FAQs.items():
            normalized_question = question.lower().translate(translator)
            if normalized_input == normalized_question:
                logger.info(f"FAQ exact matched: {user_input}")
                return jsonify({"reply": answer})
            # Broader FAQ matching, but with a length check to prevent misfires
            if normalized_question in normalized_input and len(normalized_input) <= len(normalized_question) + 15:
                logger.info(f"FAQ phrase matched: {user_input} -> {question}")
                return jsonify({"reply": answer})

        # Gemini AI response if no FAQ is matched
        logger.info(f"Forwarding to Gemini: {user_input}")
        system_instruction = (
            "You are a professional and helpful Healthcare Assistant chatbot. "
            "Your sole purpose is to provide **general health information, wellness tips, and details about common hospital services**. "
            "You **MUST NOT** assist with booking, canceling, or rescheduling doctor appointments, or any other administrative tasks. "
            "Do NOT mention or refer to appointments in any way. "
        )

        response = model.generate_content(
            [
                {"role": "user", "parts": [system_instruction]},
                {"role": "user", "parts": [f"Question: {user_input}"]},
            ],
            generation_config={
                "temperature": 0.5,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": 2048,
            },
        )

        if response and response.text:
            logger.info("Response generated.")
            return jsonify({"reply": response.text})
        else:
            logger.warning("Empty response from Gemini.")
            return (
                jsonify(
                    {
                        "error": "Sorry, I couldn't generate a reply. Please rephrase your question or ask about general health."
                    }
                ),
                500,
            )

    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Something went wrong. Please try again later."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Flask app running on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)