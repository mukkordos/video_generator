import os
import replicate
from dotenv import load_dotenv

load_dotenv()

m = replicate.models.get("luma/ray")
try:
    schemas = m.latest_version.openapi_schema.get("components", {}).get("schemas", {}).get("Input", {}).get("properties", {})
    for k, v in schemas.items():
        print(f"{k}: {v.get('type')} - {v.get('description')}")
except Exception as e:
    print(f"Error parsing schema for luma/ray: {e}")
