import os
import sys
import pymongo
import requests
import re
import json
import logging
from bson import ObjectId
from dotenv import load_dotenv
import time

load_dotenv()

FAILED_LOG_FILE = "failed_docs.log"

# ---------------- CONFIG ----------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ DeepSeek API key not found. Please set it in .env file")

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
# ----------------------------------------

USER_PROMPT_TEMPLATE = """
Product Name: {product_name}

Category: {category}

Target Buyer: {target_buyer}

Raw Description:
{raw_description}

Attributes:
{attributes}

Technical Specification:
{technical_specification}

Key Differentiators:
{key_differentiators}
"""

def build_prompt(doc):
    product_name = doc.get("productName", "Unknown Product")
    category = doc.get("category", {}).get("name", "")
    target_buyer = "B2B buyers, importers, distributors, and wholesalers"

    raw_description = doc.get("productDescription", "")
    detailed_desc = doc.get("detailedDescription", "")
    applications = doc.get("productApplications", "")

    attributes = doc.get("attributes", [])
    attr_text = json.dumps(attributes, indent=2, ensure_ascii=False)

    technical_specification = attr_text
    key_differentiators = "Unique quality, reliability, customization options"

    context_block = USER_PROMPT_TEMPLATE.format(
        product_name=product_name,
        category=category,
        target_buyer=target_buyer,
        raw_description=raw_description,
        attributes=attr_text,
        technical_specification=technical_specification,
        key_differentiators=key_differentiators
    )

    return f"""
You are an expert copywriter and SEO strategist for SME B2B businesses.
Your job is to rewrite product descriptions for businesses listed on Pepagora.
    Here are the specific instructions:
    a) Understand the product—features, usage, specifications, target audience.
    b) Consider how top competitors describe similar products (Alibaba, IndiaMART, global marketplaces).
    c) Naturally include the most searched, relevant keywords for SEO.
    d) Use a human, simple, trust-building tone aimed at serious buyers.
    e) Ensure clarity, quality, usefulness; avoid fluff and heavy jargon.
    f) Highlight key features, benefits, and typical industries that use this product.
    g) Do not drop any details from the raw description; keep technical specs intact.
    h) Add strong buying signals—reliability, suitability, differentiators.
    i) The generated text must be plain text only, without markdown or special characters.
    
    Deliver the output as per the instructions:
    - productDescription → Maximum 250 characters, must be a single concise SEO-optimized paragraph.
    - productApplications → Must consist of exactly 2 short paragraphs followed by exactly 5 bullet points describing real-world applications. Do not merge paragraphs and bullets.
    - detailedDescription → Must consist of exactly 3 paragraphs followed by three separate bullet lists:
        Key Features: exactly 5 bullet points
        Applications: exactly 5 bullet points
        Benefits: exactly 5 bullet points
    - Each section must strictly follow this order: Paragraphs first, then bullet lists.
    - Do not combine sections or skip any section.
    - No markdown, no special characters, only plain text with alphabets, numbers, and punctuation.
    - Ensure valid JSON output always.

The tone must be professional, concise, and suitable for brochures, websites, and datasheets.

Context Information:

{context_block}

Existing productDescription:
{raw_description}

Existing productApplications:
{applications}

Existing detailedDescription:
{detailed_desc}

Now rewrite all three fields accordingly. Adhere to the instructions provided strictly. Return the response in strict JSON format:
 {{ 
    "productDescriptionUpdated": "...", 
    "productApplicationsUpdated": "...", 
    "detailedDescriptionUpdated": "..." 
}}
"""


def call_deepseek(prompt, retries=3, delay=5):
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(DEEPSEEK_URL, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            result_text = data["choices"][0]["message"]["content"]

            # Clean markdown fences if present
            cleaned_text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", result_text.strip())

            return json.loads(cleaned_text)

        except Exception as e:
            if attempt < retries:
                logging.warning(f"⚠️ Attempt {attempt} failed for DeepSeek: {e}. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                raise


def update_document(collection, doc_id, updates):
    collection.update_one({"_id": doc_id}, {"$set": updates})


def main():
    if len(sys.argv) != 3:
        print("Usage: python rephraseDesc.py <start_index> <end_index>")
        return

    start = int(sys.argv[1])
    end = int(sys.argv[2])

    # Setup logging per range
    log_file = f"logs_{start}_{end}.log"
    logging.basicConfig(
        filename=log_file,
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    client = pymongo.MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]

    total_docs = collection.count_documents({})
    logging.info(f"Found {total_docs} documents in collection")

    cursor = collection.find().sort("_id", 1).skip(start).limit(end - start)

    processed = 0
    for doc in cursor:

        logging.info(f"Processing doc {doc['_id']}...")
        try:
            prompt = build_prompt(doc)
            result = call_deepseek(prompt)
            field_map = {
                "productDescriptionUpdated": "productDescription",
                "productApplicationsUpdated": "productApplications",
                "detailedDescriptionUpdated": "detailedDescription"
            }

            updates = {}
            for new_field, original_field in field_map.items():
                new_value = result.get(new_field, "")
                if new_value:  # only update if model gave something
                    updates[original_field] = new_value

            if updates:
                collection.update_one({"_id": doc["_id"]}, {"$set": updates})
                logging.info(f"✅ Updated doc {doc['_id']}")
                processed += 1
            else:
                logging.warning(f"⚠️ No updates for doc {doc['_id']}")

        except Exception as e:
            logging.error(f"❌ Failed for doc {doc['_id']}: {e}")
            with open(FAILED_LOG_FILE, "a") as f:
                f.write(f"{str(doc['_id'])}\n")

    logging.info(f"🎉 Completed processing {processed} documents from index {start} to {end}")


if __name__ == "__main__":
    main()
