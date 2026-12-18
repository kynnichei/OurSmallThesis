import os
import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

MODEL = "gemini-3.5-flash-lite"
RETRIES = 3

# The atomiser is rule-based, so the answer must be short, direct sentences that name both drugs.
SYSTEM_PROMPT = (
    "You are a clinical drug-information assistant. Given Drug 1, Drug 2 and a reference passage "
    "retrieved from the drug-interaction literature, answer how the two drugs interact when taken together. "
    "Base the answer on the reference passage.\n"
    "Format rules (the answer is parsed by a rule-based parser, so follow them exactly):\n"
    "- Exactly 4 sentences, 40-80 words in total, plain clinical register.\n"
    "- EVERY sentence names BOTH drugs, spelled exactly as given. Never use pronouns, plurals, "
    "abbreviations or phrases like 'this combination', 'both agents' or 'this exposure' instead of the names.\n"
    "- One checkable claim per sentence, built on a clear effect, mechanism or advice verb "
    "(for example increase, decrease, reduce, enhance, inhibit, prolong, raise, lower, avoid, monitor, require).\n"
    "- Short, direct sentences: subject, verb, object. No 'because', 'due to', 'since', 'while' or 'which' clauses.\n"
    "- Never mention 'the passage', 'the reference' or 'the text'. No citations, headings, lists, or disclaimers."
)
CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT, temperature=0.4, top_p=0.95, top_k=40, max_output_tokens=1024
)


@lru_cache(maxsize=1)
def _client():
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def generate_answer(drug1, drug2, premise):
    prompt = f"Drug 1: {drug1}\nDrug 2: {drug2}\nReference passage: {premise}\n\nWrite the interaction answer."
    for attempt in range(1, RETRIES + 1):
        try:
            response = _client().models.generate_content(model=MODEL, contents=prompt, config=CONFIG)
            return (response.text or "").strip()
        except errors.ServerError:
            if attempt == RETRIES:
                raise
            time.sleep(2 * attempt)
