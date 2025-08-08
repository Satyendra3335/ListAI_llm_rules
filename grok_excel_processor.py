import requests
import json
import os
from dotenv import load_dotenv
from tqdm import tqdm
import pandas as pd
import concurrent.futures

#  Load environment variables from .env file
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

#  File paths
INPUT_FILE = "InternalMapping.xlsx"
OUTPUT_FILE = "output.xlsx"

url = "https://api.x.ai/v1/chat/completions"

#  Function to send request using requests
def fetch_rule_from_model(input_text):
    payload = json.dumps({
      "messages": [
        {
          "role": "system",
          "content": "You are a helpful assistant that extracts rules from text."
        },
        {
          "role": "user",
          "content": f"why this matched and provide me rules if exists so that i can train my local LLM and if this is brand specffic also mention that? rules should be concise and understand {input_text}"
        }
      ],
      "model": "grok-4-latest",
      "stream": False,
      "temperature": 0
    })
    headers = {
      'Content-Type': 'application/json',
      'Authorization': f'Bearer {API_KEY}'
    }

    response = requests.post(url, headers=headers, data=payload)
    
    try:
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f" Exception: {e}")
        return "EXCEPTION"

# Function to process data from Excel
def process_batch(df, start_index=0):
    for i in tqdm(range(start_index, len(df)), desc=" Processing rows"):
        input_col = df.columns[0]  # Use the first column for input text
        input_text = str(df.at[i, input_col])
        if not input_text.strip():
            continue  # Skip empty rows

        rule = fetch_rule_from_model(input_text)
        df.at[i, "Rule"] = rule

        # Save after each row to keep progress
        df.to_excel(OUTPUT_FILE, index=False)


def process_batch_parallel(df, start_index, end_index):
    indices = list(range(start_index, end_index + 1))
    
    def process_row(i):
        supplier = str(df.at[i, 'Supplier'])
        supplier_item_id = str(df.at[i, 'SupplierItemID'])
        input_text = f"Supplier: {supplier}, Item: {supplier_item_id}"
        
        if not input_text.strip() or input_text == "Supplier: nan, Item: nan":
            return i, ""
        rule = fetch_rule_from_model(input_text)
        return i, rule

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_row, i): i for i in indices}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(indices), desc="🚀 Parallel Processing"):
            i, rule = future.result()
            df.at[i, "Rule"] = rule
            results.append(i)
    df.to_excel(OUTPUT_FILE, index=False)     
    print(f" Updated {len(results)} rows in output file.")


# ✅ Main              
def main():
    print("📥 Reading input file..")
    df = pd.read_excel(INPUT_FILE)
    if "Rule" not in df.columns:
        df["Rule"] = ""

    # --- Process all data in batches of 100, starting from a fixed row ---
    BATCH_SIZE = 100
    total_rows = len(df)
    start_index = 3000     # Force start from this row
    print(f"▶️ Starting from index {start_index} of {total_rows} rows")

    # Process in batches of 100
    for batch_start in range(start_index, total_rows, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE - 1, total_rows - 1)
        print(f"🚀 Processing batch: rows {batch_start} to {batch_end} ({batch_end - batch_start + 1} rows)")
        process_batch_parallel(df, batch_start, batch_end)
        print(f"✅ Completed batch {batch_start//BATCH_SIZE + 1}/{(total_rows - start_index + BATCH_SIZE - 1)//BATCH_SIZE}")
        print(f"📊 Progress: {batch_end + 1}/{total_rows} rows processed")
        print("-" * 50)

    print("✅ All processing complete! Output saved to:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
