#!/usr/bin/env python3
"""
OCR extraction using Qwen3-VL-8B via VLLM RunPod endpoint.

Processes images from ./processed/, extracts name and phone number,
and updates ocr-results.csv columns H–M with results and accuracy comparison.

Requirements: pip install requests pandas
"""

import base64
import json
import os
import re
import sys
import time
import requests
import pandas as pd
from pathlib import Path

API_URL = "https://api.runpod.ai/v2/4hdkc3xuw88xah/runsync"
API_KEY = os.environ.get("RUNPOD_API_KEY", "")
MODEL = "Qwen/Qwen3-VL-8B-Instruct"

PROCESSED_DIR = Path(__file__).parent / "processed"
ORIGINAL_DIR = Path(__file__).parent / "images"
CSV_PATH = Path(__file__).parent / "ocr-results.csv"

# Try processed first, fall back to original if not found
USE_ORIGINAL = "--original" in sys.argv

SYSTEM_PROMPT = (
    "You are an expert OCR system for reading handwritten Indian children's drawing competition forms.\n\n"
    "CONTEXT: These are Reliance Nippon Life Insurance Drawing Competition entry forms filled by children (ages 3-12, from nursery to 8th class). "
    "The handwriting is often childish, messy, or barely legible. Parents sometimes fill forms for younger children.\n\n"
    "FORM LAYOUT (top to bottom):\n"
    "- Reliance Nippon Life Insurance header + Drawing Competition banner with children's photo\n"
    "- Date: ___\n"
    "- Name: ___ (STUDENT NAME — this is what you extract)\n"
    "- Father's Name: ___ (IGNORE this — do NOT confuse with student name)\n"
    "- School Name: ___ ... Occupation: ___\n"
    "- Residential Address: ___ ... Mobile no: ___ (PHONE NUMBER — this is what you extract)\n"
    "- Below is the child's drawing\n\n"
    "CRITICAL: The Mobile no field is on the RIGHT side of the form, often on the same line as School Name or Residential Address. "
    "The number may WRAP to the next line or continue below. ALWAYS check the line below 'Mobile no:' for additional digits.\n\n"
    "=== NAME EXTRACTION ===\n"
    "- Read ONLY from the 'Name:' field (second line of the form fields).\n"
    "- Do NOT read Father's Name (third line).\n"
    "- Preserve exact spelling. If in Devanagari, return Devanagari.\n"
    "- Include full name (first + middle + last/surname) if written.\n\n"
    "=== PHONE NUMBER EXTRACTION ===\n"
    "- Read from the 'Mobile no:' field on the right side.\n"
    "- IMPORTANT: The number often continues on the NEXT LINE below. Check carefully!\n"
    "- Return digits only.\n"
    "- If two separate phone numbers are written, separate with \\n.\n\n"
    "COMMON DIGIT CONFUSIONS IN CHILDREN'S HANDWRITING (watch for these):\n"
    "- 9 vs 8 vs 3: These look very similar in kids' writing. Check loops carefully.\n"
    "- 2 vs 3: Open vs closed top. Look at the stroke direction.\n"
    "- 1 vs 4 vs 7: Straight strokes. Check for serifs/angles.\n"
    "- 0 vs 6: Check if the loop closes at top or has a tail.\n"
    "- 5 vs S: Map S to 5.\n"
    "- P/p → 9, B → 8, O → 0, I/l → 1, Z → 2, G → 6, T → 7\n"
    "- Overwritten/corrected digits: If a digit was written over, read the final intended digit.\n\n"
    "INDIAN MOBILE NUMBER FORMAT (use as validation hint, NOT to modify digits):\n"
    "- Standard: 10 digits starting with 6, 7, 8, or 9\n"
    "- With country code: 12 digits starting with 91 (then 10 digits starting with 6-9)\n"
    "- If your reading gives a different count, RE-EXAMINE the image — you may have missed or merged digits.\n"
    "- Do NOT add or delete digits to force a valid format.\n\n"
    "=== CONFIDENCE SCORING ===\n\n"
    "Confidence = probability that your extracted value is EXACTLY correct (every character matches reality).\n\n"
    "phone_confidence — think about it this way:\n"
    "A phone number has 10 digits. If even ONE digit is uncertain, the whole number is likely wrong.\n"
    "For each digit, ask: 'Could this digit plausibly be a different digit?'\n"
    "Common ambiguities in handwriting: 5↔8, 8↔9, 2↔3, 1↔4↔7, 0↔6, 3↔8.\n\n"
    "SCORING RULES (follow strictly):\n"
    "- Count the number of ambiguous digits (digits where another reading is plausible).\n"
    "- 0 ambiguous digits AND adult/printed handwriting AND exactly 10 or 12 digits → 0.9\n"
    "- 0 ambiguous digits BUT children's handwriting → 0.75 (kids form digits inconsistently)\n"
    "- 1 ambiguous digit → 0.5 max\n"
    "- 2 ambiguous digits → 0.35 max\n"
    "- 3+ ambiguous digits → 0.2 max\n"
    "- Digit count is NOT 10 or 12 → 0.3 max (something was missed or added)\n"
    "- Number wraps across multiple lines → subtract 0.1 (easy to miss digits at line break)\n"
    "- Overwritten/corrected digits present → subtract 0.15 per overwritten digit\n"
    "- Smudged, faded, or partially cut off → 0.2 max\n\n"
    "name_confidence:\n"
    "- 0 ambiguous letters, adult handwriting → 0.9\n"
    "- 0 ambiguous letters, children's handwriting → 0.7\n"
    "- 1-2 ambiguous letters → 0.5\n"
    "- 3+ ambiguous letters → 0.3\n\n"
    "CRITICAL: Most of these forms are filled by children aged 3-12. "
    "Children's handwriting almost always has ambiguous digits. "
    "A phone_confidence of 0.8 or above should be EXTREMELY RARE — only for clearly printed or very neat adult handwriting.\n\n"
    "OUTPUT: Return ONLY a valid JSON object. No markdown fences, no thinking tags, no extra text."
)

USER_PROMPT = (
    "Extract the name and mobile number from this children's drawing competition form.\n\n"
    "STEP 1: Find the 'Name:' field (NOT Father's Name). Read the full name.\n"
    "STEP 2: Find the 'Mobile no:' field on the right side. Read ALL digits.\n"
    "  - CHECK the line BELOW for continuation digits (numbers often wrap to next line).\n"
    "  - Count your digits. Indian mobile = 10 digits (starting 6-9) or 12 digits (starting 91).\n"
    "  - If your count is wrong, re-examine the image before finalizing.\n"
    "STEP 3: For phone_confidence, examine EACH digit and count how many are ambiguous:\n"
    "  - An ambiguous digit is one that could plausibly be a different digit (e.g., 5 or 8, 9 or 8, 2 or 3).\n"
    "  - 0 ambiguous + children's handwriting → 0.75\n"
    "  - 1 ambiguous → 0.5 max\n"
    "  - 2 ambiguous → 0.35 max\n"
    "  - 3+ ambiguous → 0.2 max\n"
    "  - Digit count ≠ 10 or 12 → 0.3 max\n"
    "  - phone_confidence ≥ 0.8 is only for adult/printed handwriting with zero ambiguity.\n\n"
    "In the rationale, list which specific digit positions are ambiguous (e.g., 'digit 5 could be 8 or 9').\n\n"
    "Return ONLY this JSON:\n"
    '{"name": "...", "mobile": "...", "name_confidence": 0.0, "phone_confidence": 0.0, "rationale": "..."}'
)


def encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_vllm(base64_image: str, mime_type: str = "image/png") -> dict:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "input": {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_image}",
                            },
                        },
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "stream": False,
    }

    resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def parse_response(resp: dict) -> dict:
    """Extract structured fields from the RunPod/VLLM response."""
    try:
        content = resp["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        print(f"  ⚠ Unexpected response structure: {json.dumps(resp)[:300]}")
        return {}

    # Strip markdown code fences if present
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    # Try to find JSON in the content - handle <think> tags from Qwen3
    # Remove <think>...</think> blocks
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    content = content.strip()

    # Try to parse the full content first
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON object (handle nested braces in rationale)
    # Find the first { and try progressively larger substrings
    start = content.find("{")
    if start >= 0:
        # Try from the last } backwards
        for end in range(len(content) - 1, start, -1):
            if content[end] == "}":
                try:
                    return json.loads(content[start : end + 1])
                except json.JSONDecodeError:
                    continue

        # If JSON was truncated (no closing brace), try to salvage fields
        truncated = content[start:]
        result = {}
        for field in ["name", "mobile", "name_confidence", "phone_confidence"]:
            match = re.search(rf'"{field}"\s*:\s*"([^"]*)"', truncated)
            if match:
                result[field] = match.group(1)
            else:
                match = re.search(rf'"{field}"\s*:\s*([\d.]+)', truncated)
                if match:
                    result[field] = float(match.group(1))
        if result:
            return result

    print(f"  ⚠ Failed to parse JSON: {content[:200]}")
    return {}


def normalize_for_comparison(text: str) -> str:
    """Normalize text for case-insensitive comparison."""
    if not text:
        return ""
    return text.strip().lower()


def normalize_phone(phone: str) -> str:
    """Normalize phone for comparison - digits only, strip leading whitespace."""
    if not phone:
        return ""
    return re.sub(r"[^\d\n]", "", str(phone).strip())


def main():
    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)

    # Parse --only flag to process specific images
    only_images = set()
    for arg in sys.argv[1:]:
        if arg.startswith("--only="):
            only_images = set(arg.split("=", 1)[1].split(","))

    # Filter to data rows only (skip empty rows and summary)
    data_rows = []
    for idx, row in df.iterrows():
        img_name = str(row.get("Image_name", "")).strip()
        if img_name and img_name.startswith("IMG-"):
            if only_images and img_name not in only_images:
                continue
            data_rows.append(idx)

    print(f"Found {len(data_rows)} image rows to process.\n")

    for i, idx in enumerate(data_rows):
        img_name = df.at[idx, "Image_name"].strip()
        if USE_ORIGINAL:
            image_path = ORIGINAL_DIR / f"{img_name}.jpg"
            mime = "image/jpeg"
        else:
            image_path = PROCESSED_DIR / f"{img_name}_ocr.png"
            mime = "image/png"

        if not image_path.exists():
            print(f"  ✘ [{i+1}/{len(data_rows)}] {img_name} — image not found at {image_path}")
            continue

        print(f"  ▶ [{i+1}/{len(data_rows)}] Processing {img_name} ...", end=" ", flush=True)

        try:
            b64 = encode_image(image_path)
            resp = call_vllm(b64, mime)
            data = parse_response(resp)

            extracted_name = str(data.get("name", "")).strip()
            extracted_phone = str(data.get("mobile", "")).strip()
            name_conf = data.get("name_confidence", "")
            phone_conf = data.get("phone_confidence", "")

            # Write to columns H and I
            df.at[idx, "name_qwen"] = extracted_name
            df.at[idx, "phone_qwen"] = extracted_phone

            # Compare with manual values (columns B and C)
            manual_name = str(df.at[idx, "name_manual"]).strip()
            manual_phone = str(df.at[idx, "phone_manual"]).strip()

            name_match = normalize_for_comparison(extracted_name) == normalize_for_comparison(manual_name)
            phone_match = normalize_phone(extracted_phone) == normalize_phone(manual_phone)

            # Write accuracy columns J and K
            df.at[idx, "name_qwen_accurate"] = "yes" if name_match else "no"
            df.at[idx, "phone_qwen_accurate"] = "yes" if phone_match else "no"

            # Write confidence columns L and M
            df.at[idx, "name_qwen_confidence_score"] = str(name_conf)
            df.at[idx, "phone_qwen_confidence_score"] = str(phone_conf)

            status = "✔" if (name_match and phone_match) else "~"
            print(f"{status}  name={'✓' if name_match else '✗'}  phone={'✓' if phone_match else '✗'}  "
                  f"[{extracted_name} | {extracted_phone}]")

        except Exception as e:
            print(f"✘ Error: {e}")
            df.at[idx, "name_qwen"] = ""
            df.at[idx, "phone_qwen"] = ""
            df.at[idx, "name_qwen_accurate"] = "no"
            df.at[idx, "phone_qwen_accurate"] = "no"

        # Small delay to avoid rate limiting
        time.sleep(0.5)

    # Save results
    df.to_csv(CSV_PATH, index=False)

    # Print summary
    accurate_names = sum(1 for idx in data_rows if df.at[idx, "name_qwen_accurate"] == "yes")
    accurate_phones = sum(1 for idx in data_rows if df.at[idx, "phone_qwen_accurate"] == "yes")
    total = len(data_rows)

    print(f"\n{'='*60}")
    print(f"QWEN3-VL RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Total processed:    {total}")
    print(f"Name matches:       {accurate_names}/{total} ({100*accurate_names/total:.1f}%)")
    print(f"Phone matches:      {accurate_phones}/{total} ({100*accurate_phones/total:.1f}%)")
    print(f"{'='*60}")
    print(f"Results saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
