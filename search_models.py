import replicate
from dotenv import load_dotenv
import os

load_dotenv()

def search_and_print(query):
    try:
        results = replicate.models.search(query)
        print(f"--- Results for '{query}' ---")
        for model in results:
            print(f"Model: {model.owner}/{model.name}")
            try:
                latest = model.latest_version
                if latest:
                    print(f"  Latest Version: {latest.id}")
            except Exception as e:
                print(f"  Error fetching version: {e}")
            print("")
    except Exception as e:
        print(f"Error searching for {query}: {e}")

if __name__ == "__main__":
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("Error: REPLICATE_API_TOKEN not found in .env")
    else:
        search_and_print("musicgen")
        search_and_print("audioldm")
