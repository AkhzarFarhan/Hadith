import json
import os
import logging
import time
from aksharamukha import transliterate

# Configure logging for audit trails
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

INPUT_FILE = "urd-bukhari.json"
OUTPUT_FILE = "hindi_bukhari_local.json"
CHECKPOINT_INTERVAL = 50

def atomic_save(data, filepath):
    """
    Guarantees file integrity even during a power loss or SIGKILL.
    Includes Windows-resilient retry logic for transient file locks (WinError 5).
    """
    temp_filepath = filepath + ".tmp"
    with open(temp_filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            os.replace(temp_filepath, filepath)
            return  # Success, exit the function
        except PermissionError as e:
            if attempt < max_retries - 1:
                sleep_time = 0.1 * (2 ** attempt) # 0.1s, 0.2s, 0.4s...
                logging.warning(f"File locked, retrying save in {sleep_time}s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(sleep_time)
            else:
                logging.error(f"CRITICAL: Failed to replace {filepath} after {max_retries} attempts.")
                logging.error("Action required: Close any programs (like VS Code) that might have the file open.")
                raise e # Re-raise to halt execution and avoid silent data loss

def validate_transliteration(urdu_text, hindi_text):
    """
    Validation metric: Word count variance.
    Urdu and Hindi should theoretically have a 1:1 word mapping.
    If variance > 1 (accounting for punctuation spacing anomalies), flag it.
    """
    urdu_words = len(urdu_text.split())
    hindi_words = len(hindi_text.split())
    
    if abs(urdu_words - hindi_words) > 1:
        logging.warning(f"Word count mismatch! Urdu: {urdu_words}, Hindi: {hindi_words}")
        return False
    return True

def main():
    if not os.path.exists(INPUT_FILE):
        logging.error(f"{INPUT_FILE} not found.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        source_data = json.load(f)

    # Resume capability logic
    if os.path.exists(OUTPUT_FILE):
        logging.info(f"Found {OUTPUT_FILE}. Resuming from checkpoint...")
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            output_data = json.load(f)
    else:
        logging.info("Starting fresh transliteration pipeline...")
        output_data = source_data.copy()
        output_data["hadiths"] = []

    processed_ids = {h["hadithnumber"] for h in output_data["hadiths"]}
    total_hadiths = len(source_data["hadiths"])
    flagged_count = 0

    for i, hadith in enumerate(source_data["hadiths"]):
        hadith_id = hadith["hadithnumber"]
        
        if hadith_id in processed_ids:
            continue
        
        urdu_text = hadith.get("text", "")
        hindi_text = ""
        
        if urdu_text.strip():
            # Deterministic, extremely accurate transliteration
            hindi_text = transliterate.process('Urdu', 'Devanagari', urdu_text)
            
            # Deep Analysis: Check for structural drift
            if not validate_transliteration(urdu_text, hindi_text):
                flagged_count += 1
                logging.warning(f"Check Hadith ID {hadith_id} manually later.")
                
        processed_hadith = hadith.copy()
        processed_hadith["text"] = hindi_text
        output_data["hadiths"].append(processed_hadith)
        
        # Save state periodically
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            atomic_save(output_data, OUTPUT_FILE)
            logging.info(f"Checkpoint: {i+1}/{total_hadiths} processed.")

    atomic_save(output_data, OUTPUT_FILE)
    logging.info(f"Pipeline complete! {flagged_count} hadiths flagged for structural review.")

if __name__ == "__main__":
    main()