from typing import Optional
from sqlmodel import Field, SQLModel
from datetime import datetime

class VideoGeneration(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    prompt: str
    replicate_id: str
    image_url: Optional[str] = None
    video_url: Optional[str] = None
    audio_url: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = "pending" # pending, processing, succeeded, failed
    upvoted: bool = Field(default=False)

class Analysis(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    generation_id: int = Field(foreign_key="videogeneration.id")
    raw_analysis: str
    metrics_json: str # Store JSON string of metrics
    created_at: datetime = Field(default_factory=datetime.utcnow)
