from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class TranscriptionLanguage(str, Enum):
    """Supported languages for transcription."""
    EN = "en"
    ES = "es"
    FR = "fr"
    DE = "de"
    IT = "it"
    PT = "pt"
    NL = "nl"
    JA = "ja"
    ZH = "zh"


class TranscriptionJobRequest(BaseModel):
    """Request model for transcription job."""
    language: TranscriptionLanguage = Field(
        default=TranscriptionLanguage.EN,
        description="Language code for transcription"
    )
    enable_diarization: bool = Field(
        default=True,
        description="Enable speaker diarization"
    )
    max_speakers: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum number of speakers to detect"
    )
    additional_options: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional transcription options"
    )


class WordResult(BaseModel):
    """Individual word result with timing and speaker."""
    name: str = Field(..., description="The transcribed word")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    start: float = Field(..., ge=0.0, description="Start time in seconds")
    end: float = Field(..., ge=0.0, description="End time in seconds")
    speaker: Optional[int] = Field(None, description="Speaker identifier")


class SentenceResult(BaseModel):
    """Sentence result with words and speaker."""
    text: str = Field(..., description="The transcribed sentence")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    start: float = Field(..., ge=0.0, description="Start time in seconds")
    end: float = Field(..., ge=0.0, description="End time in seconds")
    words: List[WordResult] = Field(..., description="Words in the sentence")
    speaker: Optional[int] = Field(None, description="Speaker identifier")


class TranscriptionJobResponse(BaseModel):
    """Response model for transcription job."""
    job_id: str = Field(..., description="Speechmatics job ID")
    status: str = Field(..., description="Job status")
    message: str = Field(..., description="Status message")


class TranscriptionResult(BaseModel):
    """Final transcription result with diarization."""
    job_id: str = Field(..., description="Speechmatics job ID")
    duration: float = Field(..., ge=0.0, description="Audio duration in seconds")
    format: str = Field(..., description="Audio format")
    language: str = Field(..., description="Transcription language")
    sentences: List[SentenceResult] = Field(..., description="Transcribed sentences")
    words: List[WordResult] = Field(..., description="All transcribed words")
    speakers: Optional[List[int]] = Field(None, description="Detected speaker IDs")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
