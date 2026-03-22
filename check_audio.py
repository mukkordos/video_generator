import urllib.request
from moviepy.editor import VideoFileClip

url = "https://replicate.delivery/xezq/WFDe8j2sfEtAAUTvfIyFK1lZKnfiCIMxOy5912X27UKXxJ9YB/tmpnsrpnrcq.mp4"
urllib.request.urlretrieve(url, "test_audio.mp4")

clip = VideoFileClip("test_audio.mp4")
print("Has audio:", clip.audio is not None)
clip.close()
