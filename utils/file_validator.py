import os
import magic
from typing import Tuple, Optional
from fastapi import UploadFile, HTTPException
from config import settings


class FileValidator:
    """Utility class for validating uploaded audio files."""
    
    MIME_TYPE_MAPPING = {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/flac": "flac",
        "audio/x-flac": "flac",
        "audio/mp4": "m4a",
        "audio/x-m4a": "m4a",
        "audio/ogg": "ogg",
        "audio/webm": "webm",
    }
    
    @classmethod
    def validate_audio_file(cls, file: UploadFile) -> Tuple[bool, Optional[str]]:
        """
        Validate an uploaded audio file.
        
        Args:
            file: The uploaded file to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check file size
        if file.size and file.size > settings.max_file_size_bytes:
            return False, f"File size exceeds maximum limit of {settings.max_file_size_mb}MB"
        
        # Check file extension
        file_ext = os.path.splitext(file.filename)[1][1:].lower() if file.filename else ""
        if file_ext not in settings.supported_audio_formats:
            return False, f"Unsupported file format. Supported formats: {', '.join(settings.supported_audio_formats)}"
        
        # Check MIME type (if possible)
        try:
            # Read first 1024 bytes to detect MIME type
            file.file.seek(0)
            first_bytes = file.file.read(1024)
            file.file.seek(0)
            
            mime_type = magic.from_buffer(first_bytes, mime=True)
            detected_format = cls.MIME_TYPE_MAPPING.get(mime_type)
            
            if detected_format and detected_format != file_ext:
                return False, f"File extension ({file_ext}) doesn't match detected format ({detected_format})"
            
            if mime_type and not mime_type.startswith("audio/"):
                return False, "File is not a valid audio file"
                
        except Exception as e:
            # If MIME detection fails, continue with extension validation
            pass
        
        return True, None
    
    @classmethod
    def get_file_format(cls, file: UploadFile) -> str:
        """
        Get the standardized format of an audio file.
        
        Args:
            file: The uploaded file
            
        Returns:
            The standardized format (e.g., 'wav', 'mp3')
        """
        file_ext = os.path.splitext(file.filename)[1][1:].lower() if file.filename else ""
        return file_ext if file_ext in settings.supported_audio_formats else "unknown"
