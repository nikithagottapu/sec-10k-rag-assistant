import os
import sys
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key or api_key == "your_google_api_key_here":
    sys.exit("GOOGLE_API_KEY is missing or still the placeholder. Set it in .env.")

client = genai.Client(api_key=api_key)

start = time.perf_counter()
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Reply with the single word: ok",
)
elapsed = time.perf_counter() - start

print("Gemini responded:", response.text.strip())
print(f"Call took {elapsed:.2f}s")
