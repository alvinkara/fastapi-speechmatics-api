import os
import logging
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import aiofiles
import tempfile


from schemas.transcription import (
    TranscriptionJobRequest,
    TranscriptionJobResponse,
    TranscriptionResult
)
from services.speechmatics_service import SpeechmaticsService
from utils.file_validator import FileValidator
from config import settings


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
api_key = os.getenv("SPEECHMATICS_API_KEY")
api_url = os.getenv("SPEECHMATICS_API_URL", "https://asr.api.speechmatics.com/v2")

logger.info(f"✅ Using API URL: {api_url}")
logger.info(f"✅ API Key present: {'Yes' if api_key else 'No'}")

if not api_key:
    logger.error("🛑 Missing SPEECHMATICS_API_KEY in environment!")


# Create FastAPI app
app = FastAPI(
    title="Audio Transcription API",
    description="API for transcribing audio files with speaker diarization using Speechmatics",
    version="1.0.0"
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Create upload directory if it doesn't exist
os.makedirs(settings.upload_dir, exist_ok=True)


# Initialize services
speechmatics_service = SpeechmaticsService()


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Audio Transcription API",
        "version": "1.0.0",
        "endpoints": {
            "transcribe": "/transcribe",
            "docs": "/docs"
        }
    }


@app.post("/transcribe", response_model=TranscriptionResult)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = "en",
    enable_diarization: Optional[bool] = True,
    max_speakers: Optional[int] = None
):
    """
    Transcribe an audio file with optional speaker diarization.
    
    Args:
        file: Audio file to transcribe (supported formats: wav, mp3, flac, m4a, ogg, webm)
        language: Language code (default: 'en')
        enable_diarization: Whether to enable speaker diarization (default: True)
        max_speakers: Maximum number of speakers to detect (optional)
        
    Returns:
        TranscriptionResult with the transcribed text and speaker information
        
    Raises:
        HTTPException: For validation errors or API failures
    """
    logger.info(f"Received transcription request for file: {file.filename}")
    
    # Validate the audio file
    is_valid, error_message = FileValidator.validate_audio_file(file)
    if not is_valid:
        logger.error(f"File validation failed: {error_message}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_message
        )
    
    # Get file format
    file_format = FileValidator.get_file_format(file)
    logger.info(f"File format detected: {file_format}")
    
    # Create transcription job request
    job_request = TranscriptionJobRequest(
        language=language,
        enable_diarization=enable_diarization,
        max_speakers=max_speakers
    )
    
    # Save uploaded file temporarily
    temp_file_path = None
    try:
        # Create a temporary file
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=f".{file_format}",
            dir=settings.upload_dir
        ) as temp_file:
            temp_file_path = temp_file.name
            
            # Save uploaded file to temporary location
            async with aiofiles.open(temp_file_path, 'wb') as out_file:
                content = await file.read()
                await out_file.write(content)
            
            logger.info(f"File saved temporarily at: {temp_file_path}")
            
            # Create transcription job
            job_response = await speechmatics_service.create_transcription_job(
                temp_file_path, 
                job_request
            )
            
            logger.info(f"Created transcription job: {job_response.job_id}")
            
            # Wait for job completion
            job_result = await speechmatics_service.wait_for_job_completion(
                job_response.job_id
            )

            # Create json file from job result
            json_file_path = os.path.join(
                settings.upload_dir,
                f"{job_response.job_id}.json"
            )
            async with aiofiles.open(json_file_path, 'w') as json_file:
                await json_file.write(str(job_result))
            
            logger.info(f"Job completed successfully: {job_response.job_id}")
            # Parse and return result
            transcription_result = speechmatics_service.parse_transcription_result(job_result)
            
            return transcription_result
            
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"Unexpected error during transcription: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during transcription"
        )
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file {temp_file_path}: {str(e)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom exception handler for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "status_code": exc.status_code,
                "message": exc.detail,
                "path": request.url.path
            }
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
