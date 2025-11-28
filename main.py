import os
import json
import logging
import requests
import io
from typing import List, Optional, Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image
from pdf2image import convert_from_bytes

# 1. Config
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("BajajExtractor")

GENAI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GENAI_API_KEY:
    # Fallback for Render if env var is missing in .env but present in system
    pass 
else:
    genai.configure(api_key=GENAI_API_KEY)

model = genai.GenerativeModel('gemini-1.5-flash')

app = FastAPI(title="Bajaj Health Claims API")

# 2. Schema
class TokenUsage(BaseModel):
    total_tokens: int
    input_tokens: int
    output_tokens: int

class BillItem(BaseModel):
    item_name: str = Field(..., description="Exactly as mentioned in the bill")
    item_amount: float = Field(..., description="Net Amount post discounts")
    item_rate: float = Field(..., description="Unit rate")
    item_quantity: float = Field(..., description="Quantity")

class PageItem(BaseModel):
    page_no: str
    page_type: Literal["Bill Detail", "Final Bill", "Pharmacy"]
    bill_items: List[BillItem]

class ExtractionData(BaseModel):
    pagewise_line_items: List[PageItem]
    total_item_count: int

class ExtractResponse(BaseModel):
    is_success: bool
    token_usage: TokenUsage
    data: Optional[ExtractionData] = None
    error: Optional[str] = None

class ExtractRequest(BaseModel):
    document: str

# 3. Logic
def clean_json_string(json_str: str) -> str:
    if "```json" in json_str:
        json_str = json_str.replace("```json", "").replace("```", "")
    return json_str.strip()

def analyze_page(image: Image.Image, page_num: int):
    prompt = """
    You are a medical claims data extractor.
    
    Task 1: Classify this page as exactly one of: "Bill Detail", "Final Bill", "Pharmacy".
    Task 2: Extract line items (medicines, tests, services).
    
    CRITICAL RULES:
    1. **Item Amount**: MUST be the NET AMOUNT (After Discount). 
       - Formula: Gross Amount - Discount = Net Amount.
       - If only "Amount" exists, use it.
    2. **Dates != Amounts**: NEVER extract a date (e.g., "2025", "12/11") as an amount.
    3. **IDs != Amounts**: NEVER extract an ID number (e.g., "9823") as an amount.
    4. **Ignore Totals**: Do NOT extract rows labeled "Total", "Subtotal", "Tax", or "Balance".
    
    Output strictly in this JSON format:
    {
        "page_type": "Bill Detail | Final Bill | Pharmacy",
        "items": [
            {
                "item_name": "string",
                "item_amount": float,
                "item_rate": float,
                "item_quantity": float
            }
        ]
    }
    """
    
    try:
        response = model.generate_content([prompt, image])
        
        usage = response.usage_metadata
        token_stats = {
            "prompt_tokens": usage.prompt_token_count,
            "candidates_tokens": usage.candidates_token_count,
            "total_tokens": usage.total_token_count
        }

        data = json.loads(clean_json_string(response.text))
        
        valid_items = []
        for item in data.get("items", []):
            try:
                amt = float(item.get("item_amount", 0))
                # Extra safety: Year filter (e.g. 2024, 2025)
                if 2020 <= amt <= 2030 and item.get("item_quantity") == 0: 
                    continue # Likely a date misread

                valid_items.append(BillItem(
                    item_name=str(item.get("item_name", "Unknown")),
                    item_amount=amt,
                    item_rate=float(item.get("item_rate", 0)),
                    item_quantity=float(item.get("item_quantity", 0))
                ))
            except:
                continue

        return valid_items, data.get("page_type", "Bill Detail"), token_stats

    except Exception as e:
        logger.error(f"Page {page_num} Error: {e}")
        return [], "Bill Detail", {"prompt_tokens":0, "candidates_tokens":0, "total_tokens":0}

@app.post("/extract-bill-data", response_model=ExtractResponse)
async def extract_bill_data(request: ExtractRequest):
    t_tokens = 0
    i_tokens = 0
    o_tokens = 0
    
    try:
        resp = requests.get(request.document)
        resp.raise_for_status()
        
        images = []
        if 'pdf' in resp.headers.get('Content-Type', '') or request.document.lower().endswith('.pdf'):
            images = convert_from_bytes(resp.content)
        else:
            images = [Image.open(io.BytesIO(resp.content))]
            
        pagewise = []
        total_count = 0
        
        for i, img in enumerate(images):
            items, p_type, stats = analyze_page(img, i+1)
            t_tokens += stats["total_tokens"]
            i_tokens += stats["prompt_tokens"]
            o_tokens += stats["candidates_tokens"]
            
            if items:
                pagewise.append(PageItem(page_no=str(i+1), page_type=p_type, bill_items=items))
                total_count += len(items)
        
        return ExtractResponse(
            is_success=True,
            token_usage=TokenUsage(total_tokens=t_tokens, input_tokens=i_tokens, output_tokens=o_tokens),
            data=ExtractionData(pagewise_line_items=pagewise, total_item_count=total_count)
        )

    except Exception as e:
        return ExtractResponse(
            is_success=False,
            token_usage=TokenUsage(total_tokens=0, input_tokens=0, output_tokens=0),
            error=str(e)
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)