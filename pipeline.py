import json
import os
import sys
import time
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FILE = "urd-bukhari.json"
OUTPUT_FILE = "hindi_bukhari_local.json"
MODEL_NAME = "google/gemma-3-1b"  # Default model name
BASE_URL = "http://localhost:1234/v1"
API_KEY = "lm-studio"

# Concurrency level: Number of parallel requests to LM Studio.
# Adjust this based on your hardware and LM Studio settings (e.g. n_parallel).
# Set to 1 for strict sequential processing.
CONCURRENCY = 1

# Checkpoint frequency: Save progress to disk after every N hadiths.
# Set to 1 to save hadith-wise (immediately after each hadith is completed).
CHECKPOINT_INTERVAL = 1

# Max retries for API requests before pausing the script.
MAX_API_RETRIES = 5

# ==========================================
# SYSTEM PROMPT AND FEW-SHOT EXAMPLES
# ==========================================
SYSTEM_PROMPT = """You are an expert Urdu-to-Hindi transliteration engine specializing in Islamic Hadith literature.
Your sole task is to convert the given Urdu text (written in Perso-Arabic Nastaliq script) into Hindi script (Devanagari) phonetically.

CRITICAL RULES:
1. STATELESS EXECUTION: Treat each request as completely independent. Do not reference, store, or carry over any context, characters, or details from previous hadiths. Every input is an isolated task.
2. DO NOT translate words into Hindi synonyms or English words. You must preserve the Urdu/Arabic/Persian vocabulary exactly as it is spoken.
   - Keep Urdu vocabulary intact.
   - Example: Keep 'اللہ' as 'अल्लाह' (NOT 'ईश्वर' or 'भगवान').
   - Example: Keep 'حدیث' as 'हदीस' (NOT 'कथन' or 'Hadith').
   - Example: Keep 'کتاب' as 'किताब' (NOT 'पुस्तक' or 'Book').
   - Example: Keep 'عورت' as 'औरत' (NOT 'स्त्री' or 'Woman').
   - Example: Keep 'دنیا' as 'दुनिया' (NOT 'संसार' or 'World').
3. ONLY RETURN DEVANAGARI HINDI TEXT. Do not output any English letters, conversational filler, markdown formatting (like ```devanagari or ```hindi), explanations, quotes, or introductory/concluding text.
4. Use Devanagari NUKTAS (dots under characters) to represent specific Urdu/Arabic/Persian sounds accurately:
   - 'ز', 'ذ', 'ض', 'ظ' -> 'ज़' (za)
   - 'خ' -> 'ख़' (kha)
   - 'غ' -> 'ग़' (gha)
   - 'ق' -> 'क़' (qa)
   - 'ف' -> 'फ़' (fa)
   - Do NOT omit nuktas. They are critical for the correct spelling and pronunciation of Urdu words in Devanagari.

5. Islamic Names & Terminology Reference:
   - 'وحی' (Revelation) -> 'वही'
   - 'غار حرا' -> 'ग़ार-ए-हिरा'
   - 'جبرائیل' -> 'जिब्रईल' (or 'जिब्राईल')
   - 'خدیجہ' -> 'ख़दीजा'
   - 'عائشہ' -> 'आयशा'
   - 'ابوبکر' -> 'अबू बक्र'
   - 'عمر' -> 'उमर'
   - 'عثمان' -> 'उस्मान'
   - 'علی' -> 'अली'
   - 'بخاری' -> 'बुख़اری'
   - 'نبی کریم' -> 'नबी करीम'
   - 'رسول اللہ' -> 'रसूल अल्लाह'

6. Transliterate standard Islamic honorifics to their common phonetic Hindi representations:
   - 'صلی اللہ علیہ وسلم' -> 'सल्लल्लाहु अलैहि वसल्लम'
   - 'رضی اللہ عنہ' -> 'रज़ियल्लाहु अन्हु'
   - 'رضی اللہ عنہا' -> 'रज़ियल्लाहु अन्हा'
   - 'رحمۃ اللہ علیہ' -> 'रहमतुल्लाह अलैह'
   - 'رضی اللہ عنہم' -> 'रज़ियल्लाहु अन्हुम'
   - 'عزوجل' -> 'अज़्ज़ा व जल'

7. Maintain all punctuation, brackets, parentheses, and numbers exactly as they are in the input."""

FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": "ہم سے ابوالنعمان نے بیان کیا، انہوں نے کہا کہ ہم سے سفیان نے بیان کیا"
    },
    {
        "role": "assistant",
        "content": "हम से अबुल नुमान ने बयान किया, उन्होंने कहा कि हम से सुफ़यान ने बयान किया"
    },
    {
        "role": "user",
        "content": "رسول اللہ صلی اللہ علیہ وسلم نے فرمایا کہ تمام اعمال کا دارومدار نیت پر ہے"
    },
    {
        "role": "assistant",
        "content": "रसूल अल्लाह सल्लल्लाहु अलैहि वसल्लम ने फ़रमाया कि तमाम आमाल का दारोमदार नियत पर है"
    },
    {
        "role": "user",
        "content": "عمر بن خطاب رضی اللہ عنہ کی زبان سے سنا، وہ فرما رہے تھے کہ میں نے جناب رسول اللہ صلی اللہ علیہ وسلم سے سنا"
    },
    {
        "role": "assistant",
        "content": "उमर बिन ख़त्ताब रज़ियल्लाहु अन्हु की ज़बान से सुना, वह फ़रमा रहे थे कि मैंने जनाब रसूल अल्लाह सल्लल्लाहु अलैहि वसल्लम से सुना"
    },
    {
        "role": "user",
        "content": "پس اس کی ہجرت ( ترک وطن ) دولت دنیا حاصل کرنے کے لیے ہو یا کسی عورت سے شادی کی غرض ہو۔"
    },
    {
        "role": "assistant",
        "content": "पस उसकी हिजरत ( तर्क वतन ) दौलत दुनिया हासिल करने के लिए हो या किसी औरत से शादी की ग़र्ज़ हो।"
    }
]

# Initialize LM Studio local client
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# Thread-safe structures for tracking progress
processed_counter = 0
counter_lock = threading.Lock()
save_lock = threading.Lock()
shutdown_flag = threading.Event()


def atomic_save(data, filepath):
    """
    Saves data atomically to prevent corruption on crash or power loss.
    Handles Windows permission/file lock issues with exponential retry.
    """
    temp_filepath = filepath + ".tmp"
    with open(temp_filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    
    max_save_retries = 5
    for attempt in range(max_save_retries):
        try:
            os.replace(temp_filepath, filepath)
            return  # Successful save
        except PermissionError as e:
            if attempt < max_save_retries - 1:
                sleep_time = 0.1 * (2 ** attempt)
                time.sleep(sleep_time)
            else:
                print(f"\n[Error] Failed to replace {filepath} due to file lock. Make sure the file is not open in another program.")
                raise e


def clean_llm_response(text):
    """
    Cleans response text from the LLM. It extracts lines containing Devanagari
    characters, strips markdown wrappers, quotes, and removes any hallucinatory
    English prefix tags (e.g. 'Transliteration:', 'Hindi:') to ensure only the
    pure Hindi-transliterated text is returned.
    """
    if not text:
        return ""
    text = text.strip()
    
    # 1. Remove markdown code blocks if the model wrapped the response
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 3:
            content = parts[1]
            lines = content.split("\n")
            if lines:
                first_line = lines[0].strip().lower()
                # Discard language identifier like 'devanagari', 'hindi', 'text'
                if first_line in ["devanagari", "hindi", "text", "markdown", "sans-serif"]:
                    content = "\n".join(lines[1:])
            text = content.strip()
            
    # 2. Strip leading and trailing quotes if the model wrapped the output
    quotes = ('"', "'", '“', '”', '‘', '’')
    while len(text) > 1 and text[0] in quotes and text[-1] in quotes:
        text = text[1:-1].strip()
        
    # 3. Filter lines to keep only Devanagari text and strip leading English/Latin tags
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        # Check if the line contains Devanagari characters (range \u0900-\u097F)
        has_devanagari = any(ord(char) >= 0x0900 and ord(char) <= 0x097F for char in line)
        if has_devanagari:
            # Strip any leading Latin/English prefixes, colons, hyphens, and spaces
            line_cleaned = re.sub(r'^[a-zA-Z\s\-\:]+', '', line).strip()
            # Strip any trailing Latin chatter
            line_cleaned = re.sub(r'[a-zA-Z\s\-\:]+$', '', line_cleaned).strip()
            cleaned_lines.append(line_cleaned)
            
    if cleaned_lines:
        text = "\n".join(cleaned_lines).strip()
        
    return text.strip()


def detect_model(client_instance, default_model):
    """
    Queries LM Studio's loaded models. Falls back to default model name if query fails
    or if the specified default isn't loaded.
    """
    try:
        models_data = client_instance.models.list()
        if models_data and hasattr(models_data, 'data') and models_data.data:
            loaded_models = [m.id for m in models_data.data]
            print(f"Loaded models in LM Studio: {loaded_models}")
            if default_model in loaded_models:
                return default_model
            # Use the first loaded model as auto-detected model
            print(f"Model '{default_model}' not found in loaded list. Using '{loaded_models[0]}' instead.")
            return loaded_models[0]
    except Exception as e:
        print(f"Could not query loaded models from LM Studio: {e}")
    print(f"Proceeding with configured model: {default_model}")
    return default_model


def transliterate_text(client_instance, model_name, urdu_text):
    """
    Sends the transliteration request to LM Studio with exponential backoff.
    Raises an exception on critical failures to stop the pipeline safely.
    """
    if not urdu_text.strip():
        return ""
    
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(FEW_SHOT_MESSAGES)
    messages.append({"role": "user", "content": urdu_text})
    
    base_delay = 2
    for attempt in range(MAX_API_RETRIES):
        try:
            response = client_instance.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.1,  # Low temperature for precise translation
                max_tokens=4096,  # Support long hadiths
                timeout=180       # Generous timeout for local execution
            )
            raw_content = response.choices[0].message.content
            cleaned = clean_llm_response(raw_content)
            if cleaned:
                return cleaned
            elif raw_content:
                return raw_content.strip()
            raise ValueError("Model returned an empty completion.")
        except Exception as e:
            delay = base_delay * (2 ** attempt)
            print(f"\n[Warning] API Error on attempt {attempt + 1}/{MAX_API_RETRIES}: {e}")
            if attempt < MAX_API_RETRIES - 1:
                print(f"Retrying in {delay}s...")
                time.sleep(delay)
            else:
                print("CRITICAL: Maximum retries reached. Connection to LM Studio lost or model failed.")
                raise e


def worker(idx, hadith, client_instance, model_name, output_data, total_unprocessed):
    """
    Worker function executed by each thread to process a single Hadith.
    """
    if shutdown_flag.is_set():
        return
        
    try:
        urdu_text = hadith.get("text", "")
        hindi_text = transliterate_text(client_instance, model_name, urdu_text)
        
        # Update shared memory in-place
        output_data["hadiths"][idx]["text"] = hindi_text
        output_data["hadiths"][idx]["transliterated"] = True
        
        global processed_counter
        with counter_lock:
            processed_counter += 1
            current_count = processed_counter
            
        print(f"Progress: Processed Hadith {hadith.get('hadithnumber')} ({current_count}/{total_unprocessed})...")
        
        # Periodically save progress to file
        if current_count % CHECKPOINT_INTERVAL == 0:
            with save_lock:
                atomic_save(output_data, OUTPUT_FILE)
                print("Hadith-wise checkpoint saved.")
                
    except Exception as e:
        print(f"\n[CRITICAL] Error in thread processing Hadith {hadith.get('hadithnumber')}: {e}")
        shutdown_flag.set()
        raise e


def clean_final_output(data, filepath):
    """
    Cleans up the temporary 'transliterated' boolean key from the hadiths list
    and saves the final clean JSON.
    """
    cleaned_data = data.copy()
    cleaned_data["hadiths"] = []
    for h in data["hadiths"]:
        h_clean = h.copy()
        if "transliterated" in h_clean:
            del h_clean["transliterated"]
        cleaned_data["hadiths"].append(h_clean)
    atomic_save(cleaned_data, filepath)


def main():
    print("=== Hadith Transliteration Pipeline (Urdu to Hindi) ===")
    
    # 1. Load initial data
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please place it in the same directory.")
        sys.exit(1)

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        source_data = json.load(f)

    # 2. Resuming logic: Check if output file already exists
    if os.path.exists(OUTPUT_FILE):
        print(f"Found existing {OUTPUT_FILE}. Resuming from checkpoint...")
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            output_data = json.load(f)
    else:
        print("Starting fresh conversion...")
        output_data = source_data.copy()
        # Initialize output_data["hadiths"] with copies of source hadiths
        output_data["hadiths"] = [h.copy() for h in source_data["hadiths"]]

    # 3. Detect available model in LM Studio
    active_model = detect_model(client, MODEL_NAME)
    print(f"Using Model: {active_model}")

    # 4. Identify unprocessed hadiths
    unprocessed_indices = []
    for idx, hadith in enumerate(output_data["hadiths"]):
        if not hadith.get("transliterated", False):
            unprocessed_indices.append(idx)
            
    total_unprocessed = len(unprocessed_indices)
    if total_unprocessed == 0:
        print("All hadiths have already been transliterated successfully!")
        clean_final_output(output_data, OUTPUT_FILE)
        sys.exit(0)

    print(f"Total Hadiths to process: {total_unprocessed} (out of {len(source_data['hadiths'])})")
    print(f"Concurrency level set to: {CONCURRENCY}")
    
    # 5. Process loop using thread pool
    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = {
                executor.submit(
                    worker, idx, output_data["hadiths"][idx], client, active_model, output_data, total_unprocessed
                ): idx
                for idx in unprocessed_indices
            }
            
            for future in as_completed(futures):
                if shutdown_flag.is_set():
                    break
                try:
                    future.result()  # Propagates exceptions from threads
                except Exception:
                    # Critical error already flagged in worker
                    break
    except KeyboardInterrupt:
        print("\n[Interrupt] Pipeline paused by user. Saving current progress...")
        shutdown_flag.set()

    # 6. Save final state
    with save_lock:
        still_unprocessed = any(not h.get("transliterated", False) for h in output_data["hadiths"])
        if not still_unprocessed:
            print("All hadiths processed! Cleaning up output structure and saving...")
            clean_final_output(output_data, OUTPUT_FILE)
            print(f"Transliteration complete! Final file saved to: {OUTPUT_FILE}")
        else:
            atomic_save(output_data, OUTPUT_FILE)
            print(f"Progress saved. Processed {processed_counter} hadiths in this session.")
            print(f"Run the script again to resume from the checkpoint.")


if __name__ == "__main__":
    main()