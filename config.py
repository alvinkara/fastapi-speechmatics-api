import os
from dotenv import load_dotenv
from typing import List


load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""
    
    # Speechmatics Configuration
    speechmatics_api_key: str = os.getenv("SPEECHMATICS_API_KEY", "")
    speechmatics_base_url: str = os.getenv("SPEECHMATICS_BASE_URL", "https://api.speechmatics.com/v2")
    
    # File Upload Configuration
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", 50))
    supported_audio_formats: List[str] = os.getenv("SUPPORTED_AUDIO_FORMATS", "wav,mp3,flac,m4a,ogg,webm").split(",")
    upload_dir: str = os.getenv("UPLOAD_DIR", "uploads")
    
    @property
    def max_file_size_bytes(self) -> int:
        """Convert MB to bytes for file size validation."""
        return self.max_file_size_mb * 1024 * 1024
    
    @property
    def headers(self) -> dict:
        """Default headers for Speechmatics API requests."""
        return {
            "Authorization": f"Bearer {self.speechmatics_api_key}",
            "Content-Type": "application/json"
        }


settings = Settings()
