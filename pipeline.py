import json
import time
import os
import sys
from openai import OpenAI

# --- Configuration ---
# LM Studio runs an OpenAI-compatible server on localhost by default
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"

INPUT_FILE = 'urd-bukhari.json'
OUTPUT_FILE = 'hindi_bukhari_local.json'

# Initialize the OpenAI client pointed at LM Studio
client = OpenAI(
    base_url=LM_STUDIO_BASE_URL,
    api_key="lm-studio"  # LM Studio doesn't need a real key, but the field is required
)

SYSTEM_INSTRUCTION = """You are a strict transliteration engine. 
Task: Transliterate the provided Urdu text into the Devanagari (Hindi) script.

Constraints:
1. PURE TRANSLITERATION ONLY. Do not translate or change a single word.
2. Accurately transliterate Arabic honorifics (e.g., صلی اللہ علیہ وسلم must be सल्लल्लाहु अलैहि वसल्लम, رضی اللہ عنہ must be रज़ी अल्लाहु अन्हु).
3. Ensure exact mapping of names without skipping or hallucinating characters.
4. Output ONLY the Devanagari text. No explanations."""


def load_json(filepath):
    """Loads a JSON file. Returns empty dict/list if not found."""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, filepath):
    """Safely writes data to a JSON file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def query_local_llm(urdu_text):
    """Sends the payload to the local LM Studio server."""
    try:
        response = client.chat.completions.create(
            model="local-model",  # LM Studio serves whatever model is loaded
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": urdu_text}
            ],
            temperature=0.0  # Zero creativity, maximum determinism
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"\n[Error] LM Studio API Call Failed: {e}")
        return None

def run_pipeline():
    print("Initializing Pipeline (LM Studio - Local Inference)...")
    
    input_data = load_json(INPUT_FILE)
    if not input_data or 'hadiths' not in input_data:
        print(f"[Error] Failed to load or parse '{INPUT_FILE}'.")
        sys.exit(1)
        
    hadiths_list = input_data['hadiths']
    total_hadiths = len(hadiths_list)
    print(f"Loaded {total_hadiths} narrations from source.")

    output_data = load_json(OUTPUT_FILE)
    if not output_data:
        output_data = {"metadata": input_data.get("metadata", {}), "translated_hadiths": {}}
    
    processed_count = len(output_data["translated_hadiths"])
    print(f"Found {processed_count} already processed in checkpoint.")

    for index, hadith in enumerate(hadiths_list):
        hadith_no = str(hadith.get('hadithnumber'))
        
        # Skip if already processed
        if hadith_no in output_data["translated_hadiths"]:
            continue
            
        urdu_text = hadith.get('text', '')
        if not urdu_text:
            continue

        print(f"Processing Hadith {hadith_no}/{total_hadiths}...", end="", flush=True)

        # Execute local inference call
        translated_text = query_local_llm(urdu_text)
        
        # Handle failure state safely
        if translated_text is None:
            print("\n[Halt] Saving current state before shutting down...")
            save_json(output_data, OUTPUT_FILE)
            sys.exit(1)
            
        # Update state
        output_data["translated_hadiths"][hadith_no] = {
            "hadithnumber": hadith.get('hadithnumber'),
            "arabicnumber": hadith.get('arabicnumber'),
            "original_urdu": urdu_text,
            "simplified_devanagari": translated_text
        }
        
        print(" Done.")
        
        # Save state periodically
        if index % 10 == 0:
            save_json(output_data, OUTPUT_FILE)
            
    # Final save when complete
    save_json(output_data, OUTPUT_FILE)
    print("\nPipeline execution complete.")

if __name__ == "__main__":
    run_pipeline()