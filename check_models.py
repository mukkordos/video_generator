import os
import replicate
from dotenv import load_dotenv

load_dotenv()

models_to_check = [
    "luma/ray",
    "luma/ray2",
    "kling-ai/kling-video",
    "minimax/video-01",
    "minimax/video-01-live",
    "haiper-ai/haiper-video-2",
    "tencent/hunyuan-video"
]

for m in models_to_check:
    try:
        model = replicate.models.get(m)
        print(f"{m} (User: {model.owner}, Name: {model.name})")
        version = getattr(model, 'latest_version', None)
        if version:
            print(f"  - Version ID: {version.id}")
        else:
            print(f"  - No latest_version found")
    except Exception as e:
        print(f"{m} error: {e}")
