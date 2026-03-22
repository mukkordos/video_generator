import os
import replicate
from dotenv import load_dotenv

load_dotenv()

print("Listing popular video models...")
try:
    models = replicate.models.list()
    count = 0
    for m in models:
        # We manually filter for video in description or name
        if 'video' in m.name.lower() or (m.description and 'video' in m.description.lower()):
            print(f"{m.owner}/{m.name} - {m.description}")
            count += 1
            if count >= 30:
                break
except Exception as e:
    print("Error:", e)
