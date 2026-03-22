import replicate
from dotenv import load_dotenv
import os

load_dotenv()

def get_latest_version(model_name):
    try:
        model = replicate.models.get(model_name)
        versions = model.versions.list()
        if versions:
            print(f"Latest version for {model_name}: {versions[0].id}")
        else:
            print(f"No versions found for {model_name}")
    except Exception as e:
        print(f"Error fetching {model_name}: {e}")

if __name__ == "__main__":
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("Error: REPLICATE_API_TOKEN not found in .env")
    else:
        print("Checking models...")
        print("Checking Minimax...")
        get_latest_version("minimax/video-01")
