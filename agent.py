import google.generativeai as genai

# Configure API
genai.configure(api_key="AIzaSyC3Em8LnQyrdv8mlHq-7NEA8OvaVj9xwtE")

# Load Gemini model — named gemini_model to avoid clashing with model.py imports
gemini_model = genai.GenerativeModel("gemini-2.5-flash")


def generate_marketing_strategy(revenue, roi, best_channel, worst_channel):
    """
    Call the Gemini AI agent and return a marketing strategy string.

    Args:
        revenue      (float): Predicted revenue from the ML model
        roi          (float): Marketing ROI percentage
        best_channel  (str):  Highest-performing ad channel
        worst_channel (str):  Lowest-performing ad channel

    Returns:
        str: AI-generated strategy text
    """
    prompt = f"""
You are an expert marketing strategist AI.

Analyze the following campaign results:
Predicted Revenue: Rs.{revenue:,.2f}
ROI: {roi:.2f}%
Best Performing Channel: {best_channel}
Worst Performing Channel: {worst_channel}

Provide:
1. Budget optimization suggestions
2. Marketing strategy improvements
3. Risk warnings
4. Short professional business insights

Keep the response professional, structured, and concise.
"""
    response = gemini_model.generate_content(prompt)
    return response.text