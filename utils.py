import os
import json
import streamlit as st
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get default Groq API Key
DEFAULT_GROQ_KEY = os.getenv("GROQ_API_KEY", "")

def get_api_key(api_choice):
    """Retrieves the API key for the chosen service from session state or environment."""
    if api_choice == "Groq":
        return st.session_state.get("groq_api_key") or DEFAULT_GROQ_KEY
    elif api_choice == "Gemini":
        return st.session_state.get("gemini_api_key") or os.getenv("GEMINI_API_KEY", "")
    elif api_choice == "OpenAI":
        return st.session_state.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")
    return ""

def query_llm(prompt, system_instruction=None, json_mode=False, api_choice="Groq", model=None):
    """
    Unified LLM router that calls Groq, Gemini, or OpenAI using direct REST API endpoints.
    This guarantees maximum reliability without library version conflicts.
    """
    api_key = get_api_key(api_choice)
    if not api_key:
        raise ValueError(f"API Key for {api_choice} is not configured. Please add it in the settings sidebar.")

    try:
        if api_choice == "Groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            # Use llama-3.3-70b-versatile as default for Groq
            selected_model = model or "llama-3.3-70b-versatile"
            
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": selected_model,
                "messages": messages,
                "temperature": 0.1
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}

            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            res_json = response.json()
            content = res_json["choices"][0]["message"]["content"]
            
            if json_mode:
                return json.loads(content)
            return content

        elif api_choice == "OpenAI":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            selected_model = model or "gpt-4o-mini"
            
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": selected_model,
                "messages": messages,
                "temperature": 0.1
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}

            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            res_json = response.json()
            content = res_json["choices"][0]["message"]["content"]
            
            if json_mode:
                return json.loads(content)
            return content

        elif api_choice == "Gemini":
            selected_model = model or "gemini-1.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{selected_model}:generateContent?key={api_key}"
            headers = {
                "Content-Type": "application/json"
            }
            
            contents_payload = []
            # Note: Gemini REST API system instruction is in a different block
            # If system instruction is provided, we format it separately
            payload = {}
            
            if system_instruction:
                payload["systemInstruction"] = {
                    "parts": [{"text": system_instruction}]
                }
                
            contents_payload.append({
                "parts": [{"text": prompt}]
            })
            payload["contents"] = contents_payload
            
            gen_config = {"temperature": 0.1}
            if json_mode:
                gen_config["responseMimeType"] = "application/json"
            payload["generationConfig"] = gen_config

            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            res_json = response.json()
            
            content = res_json["candidates"][0]["content"]["parts"][0]["text"]
            
            if json_mode:
                return json.loads(content)
            return content

    except Exception as e:
        raise Exception(f"LLM Query Failed ({api_choice}): {e}")

def apply_custom_css():
    """Injects high-end, responsive custom styling with glassmorphism support for dark/light themes."""
    theme_mode = st.session_state.get("theme", "Dark")
    
    if theme_mode == "Dark":
        bg_color = "#0B0F19"
        card_bg = "rgba(17, 24, 39, 0.7)"
        card_border = "rgba(255, 255, 255, 0.08)"
        text_color = "#E5E7EB"
        primary_color = "#6366F1"  # Indigo
        accent_color = "#10B981"   # Emerald Green
        secondary_text = "#9CA3AF"
        kpi_val_color = "#FFFFFF"
    else:
        bg_color = "#F9FAFB"
        card_bg = "rgba(255, 255, 255, 0.85)"
        card_border = "rgba(0, 0, 0, 0.08)"
        text_color = "#1F2937"
        primary_color = "#4F46E5"  # Deep Indigo
        accent_color = "#059669"   # Active Green
        secondary_text = "#4B5563"
        kpi_val_color = "#111827"

    css_code = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    
    .stApp {{
        background: {bg_color};
        color: {text_color};
    }}
    
    [data-testid="stSidebar"] {{
        background: {card_bg};
        backdrop-filter: blur(12px);
        border-right: 1px solid {card_border};
    }}
    
    /* Styled Executive Metric Cards */
    .metric-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.12);
    }}
    
    .metric-label {{
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {secondary_text};
        font-weight: 600;
        margin-bottom: 6px;
    }}
    
    .metric-value {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {kpi_val_color};
        line-height: 1.2;
    }}
    
    .metric-delta {{
        font-size: 0.85rem;
        font-weight: 500;
        margin-top: 4px;
    }}
    
    .metric-delta.positive {{
        color: {accent_color};
    }}
    
    .metric-delta.negative {{
        color: #EF4444;
    }}
    
    /* Section dividers */
    .section-header {{
        font-size: 1.4rem;
        font-weight: 700;
        margin: 20px 0 10px 0;
        border-left: 4px solid {primary_color};
        padding-left: 10px;
    }}
    
    /* Custom response box for NL Chat */
    .chat-response {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 12px;
        padding: 18px;
        margin-top: 10px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.02);
    }}
    
    </style>
    """
    st.markdown(css_code, unsafe_allow_html=True)
