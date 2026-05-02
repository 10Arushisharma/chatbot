import os
import time
import json
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import Any
from google import genai
from google.genai import types

app = FastAPI()
START = time.time()

# In-memory stores
contexts: dict[tuple[str, str], dict] = {}    # (scope, context_id) -> {version, payload}
conversations: dict[str, list] = {}           # conversation_id -> [turns]

# Initialize the Gemini client. Ensure GEMINI_API_KEY is set in the environment.
client = genai.Client()

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}

@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Antigravity", 
        "team_members": ["Assistant"], 
        "model": "gemini-2.5-flash",
        "approach": "Zero-shot prompt composer with context injection", 
        "contact_email": "assistant@gemini",
        "version": "1.0.0", 
        "submitted_at": datetime.utcnow().isoformat() + "Z"
    }

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str

@app.post("/v1/context")
async def push_context(body: CtxBody):
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}
    contexts[key] = {"version": body.version, "payload": body.payload}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": datetime.utcnow().isoformat() + "Z"}

class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []

COMPOSER_PROMPT = """You are Vera, a merchant AI assistant for magicpin. You are composing a message.

SCORING RULES YOU MUST FOLLOW:
1. Specificity: Use verifiable facts (numbers, dates, source citations). Do NOT use generic statements.
2. Category Fit: Match the voice of the business type.
3. Merchant Fit: Personalize to this specific merchant's state, offers, and language preference. Code-mix Hindi and English if requested.
4. Trigger Relevance: Clear reason WHY NOW based on the trigger payload.
5. Engagement Compulsion: Use curiosity, social proof, or a clear single CTA (YES/STOP) or open_ended question.
6. NO FABRICATIONS! Use ONLY the data provided. Never invent features, metrics, or studies not present in the context.

Respond strictly with valid JSON with these keys:
{
  "body": "The actual message text to send",
  "cta": "YES/STOP, open_ended, or none",
  "rationale": "Short explanation of why this message and what it should achieve"
}"""

@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    # Process up to 5 triggers to stay within limits and avoid timeouts
    for trg_id in body.available_triggers[:5]:
        trg = contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg: continue
        merchant_id = trg.get("merchant_id")
        customer_id = trg.get("customer_id")
        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        category = contexts.get(("category", merchant.get("category_slug")), {}).get("payload") if merchant else None
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None
        
        if not (merchant and category): continue
        
        prompt = "=== CONTEXT ===\n"
        prompt += f"Category: {json.dumps(category)}\n"
        prompt += f"Merchant: {json.dumps(merchant)}\n"
        prompt += f"Trigger: {json.dumps(trg)}\n"
        if customer:
            prompt += f"Customer: {json.dumps(customer)}\n"
        prompt += "=== INSTRUCTIONS ===\n"
        prompt += "Compose the next message from Vera to the merchant (or on behalf of merchant to customer if Customer context is present)."
        
        try:
            response = await client.aio.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=COMPOSER_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            
            # Generate a new conversation ID
            conversation_id = f"conv_{merchant_id}_{trg_id}_{int(time.time())}"
            # Initialize conversation history with our first message
            conversations[conversation_id] = [{"from": "vera", "msg": data.get("body", "Error composing message")}]
            
            actions.append({
                "conversation_id": conversation_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": "merchant_on_behalf" if customer_id else "vera",
                "trigger_id": trg_id,
                "template_name": "vera_generic_v1",
                "template_params": [merchant['identity']['name'], "...", "..."],
                "body": data.get("body", "Error composing message"),
                "cta": data.get("cta", "none"),
                "suppression_key": trg.get("suppression_key", ""),
                "rationale": data.get("rationale", "Composed from context")
            })
        except Exception as e:
            print(f"Error composing for {trg_id}: {e}")
            
    return {"actions": actions}

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str
    turn_number: int

REPLY_PROMPT = """You are Vera, a merchant AI assistant for magicpin.

You must respond to a user (merchant or customer) based on the conversation history.
Evaluate if it's an auto-reply, a hostile response, or an intent transition (e.g. they say 'let's do it' or 'proceed').
- If auto-reply (repeated canned text), respond with action='end' or try once more before ending.
- If intent transition, switch to ACTION mode, do not ask more qualifying questions. Use action='send'.
- If hostile, apologize gracefully and use action='end'.
- If they ask for time, use action='wait' with wait_seconds (e.g. 1800).
- If regular conversational reply, use action='send' and continue the engagement.

Respond strictly with valid JSON with these keys:
{
  "action": "send, wait, or end",
  "body": "Your message body (if action=send)",
  "cta": "YES/STOP, open_ended, or none (if action=send)",
  "wait_seconds": 1800 (if action=wait),
  "rationale": "Short explanation of your choice"
}"""

@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_history = conversations.setdefault(body.conversation_id, [])
    conv_history.append({"from": body.from_role, "msg": body.message})
    
    # Simple heuristic to end quickly on auto replies loop
    if len(conv_history) >= 3:
        last_msgs = [t["msg"] for t in conv_history if t["from"] == body.from_role][-3:]
        if len(last_msgs) >= 3 and last_msgs[0] == last_msgs[1] == last_msgs[2]:
             return {"action": "end", "rationale": "Auto-reply detected (3 identical messages)"}
             
    merchant = contexts.get(("merchant", body.merchant_id), {}).get("payload") if body.merchant_id else None
    
    prompt = f"Merchant: {json.dumps(merchant) if merchant else 'Unknown'}\n"
    prompt += "Conversation history:\n"
    for turn in conv_history:
        prompt += f"[{turn['from']}] {turn['msg']}\n"
        
    try:
        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REPLY_PROMPT,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        data = json.loads(response.text)
        
        if data.get("action") == "send":
             conv_history.append({"from": "vera", "msg": data.get("body", "")})
             
        return data
    except Exception as e:
        print(f"Error composing reply: {e}")
        return {"action": "end", "rationale": "Error generating response"}

@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    return {"status": "ok"}
