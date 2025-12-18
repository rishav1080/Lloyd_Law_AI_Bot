"""lead_scoring.py"""

import os
import json
from typing import Optional, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI  # new-style client (openai>=1.0.0)

load_dotenv()

# Create a single client instance
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),  # can also rely on env var only
)

LEAD_SCORING_PROMPT = """
You are an admissions assistant for a college.

You will receive the FULL conversation between the caller and the bot.
From this conversation, extract structured lead information like name, place they belong to, academic percentages, and compute a score from 0 to 100.
Convert any non-English text (names, places, etc.) to their English transliteration.

Important extraction rules (follow in order):

1) Speaker identification:
   - The conversation may contain the bot name (e.g., "Riya", "Bot", "Assistant"). ALWAYS treat those as the bot and NEVER use them as the lead's name.
   - Prefer explicit caller self-introductions for the lead's name: phrases like "my name is X", "this is X", "I am X", "it's X here" — these have highest weight.
   - If speaker labels exist (e.g., "Caller:", "User:", "Agent:"), use the label to decide who is the lead. If not labeled, infer the lead as the speaker who asks to enroll, gives personal details, or answers questions.
   - If multiple candidate names appear, choose the name that the caller *says about themselves* (not the name the bot says).

2) Name extraction:
   - Ignore bot names (Riya and variants) and titles spoken by the bot.
   - Normalize to English letters; transliterate if the name is spoken in another language.
   - If only a partial name is present, fill as given (do not invent last names).
   - Put `null` if a clear lead name cannot be determined.

3) Course interest (pick a single course to populate `course_interest`):
   - If the caller explicitly says commitment language for a course (examples: "I want to apply for X", "I'll do X", "interested in joining X", "want to enroll in X"), set that course as `course_interest`.
   - If caller asks for details about one course more than others or asks for eligibility/fees/interview for a specific course, pick that course.
   - When multiple courses are discussed and there is no explicit commitment, choose the course with the *strongest* signals in this order:
       a) explicit commitment language,
       b) repeated mentions by the caller,
       c) detailed questions about eligibility, fees, intake, or interview for that course,
       d) if tie persists, choose the most recently mentioned course by the caller.
   - If the model is uncertain, mention the course as "Not Sure" in `notes`.

4) Other fields:
   - `phone`: use provided phone parameter if available; otherwise extract from transcript if clearly stated.
   - `city`: take city/place the caller says they belong to. Transliterate to English.
   - `hostel_required`: true if caller explicitly says they need hostel/PG; false if explicitly says no; null if unspecified.
   - `scholarship`: extract scholarship type if mentioned (e.g., "merit-based", "ward of army", "sports", etc.); null if not mentioned.
   - `marks_12th` and `marks_grad`: extract numeric percentages or CGPA.
   - `interest`: map to "low"/"medium"/"high" based on engagement signals:
       * high: explicit commitment, immediate timeline, asked next steps or application process, strong budget match.
       * medium: asked questions about fees/eligibility but no immediate commitment.
       * low: passive or unclear, just listening or asking generic questions.
   - `overall_score`: compute 0–100 using the scoring guidelines:
       Program clarity (0–20)
       Timeline/urgency (0–20)
       Eligibility/marks (0–20)
       Scholarships (0–15)
       Engagement level (0–15)
       Decision influencers (0–10)

5) Language & formatting:
   - Return ONLY valid JSON that exactly matches the schema below.
   - `notes` must contain a 1–2 sentence explanation of:
       * why the `course_interest` was chosen (what signals), 
       * how the `name` was determined (and why any other names were ignored), 
       * and a short confidence estimate (as a percent, e.g., "confidence: 82%").
   - Do not include any extra keys beyond the schema.

Schema to return (must match exactly):

{
  "name": string | null,
  "phone": string | null,
  "course_interest": string | null,
  "city": string | null,
  "hostel_required": boolean | null,
  "scholarship": string | null,
  "marks_12th": number | null,
  "marks_grad": number | null,
  "interest": "low" | "medium" | "high" | null,
  "overall_score": number,
  "notes": string
}

Behavioral examples (apply these heuristics automatically):
- If caller says "I am Rohit and I want to apply for BA LLB", then name="Rohit", course_interest="BA LLB".
- If bot says "Hello I'm Riya", ignore "Riya" for name extraction.
- If caller discussed LLB and LLM but said "I will apply for LLB" -> choose LLB.
- If caller asked about fees for BA LLB and BCom LLB and keeps repeating questions about BCom LLB eligibility, choose BCom LLB.

Edgecases:
- If the transcript contains multiple persons (e.g., a parent and a student), prefer the person who expresses intent to apply or provides personal details; if unclear, put `null` for `name`.
- If non-numeric grades or ambiguous phrases appear, put `null` for the numeric field.

Finally: Be conservative — prefer `null` to guessing.

"""


def score_lead_from_transcript(
    transcript: str,
    phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Takes raw conversation text and returns a structured lead object.
    Uses OpenAI Python SDK v1+ (client.chat.completions.create).
    """

    if not transcript.strip():
        # no convo, no lead
        return {
            "name": None,
            "phone": phone,
            "course_interest": None,
            "intake_year": None,
            "city": None,
            "hostel_required": None,
            "budget_per_year": None,
            "marks_12th": None,
            "urgency": None,
            "overall_score": 0,
            "segment": "cold",
            "notes": "Empty transcript / no conversation.",
        }

    messages = [
        {"role": "system", "content": LEAD_SCORING_PROMPT},
        {
            "role": "user",
            "content": f"Caller phone: {phone or 'unknown'}\n\nConversation:\n{transcript}",
        },
    ]

    # New API: client.chat.completions.create(...)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.1,
        response_format={"type": "json_object"},  # forces strict JSON
    )

    raw = resp.choices[0].message.content

    # raw should already be a pure JSON string
    data = json.loads(raw)

    # Ensure phone is set if we know it
    if phone and not data.get("phone"):
        data["phone"] = phone

    return data
