import os
import json
import asyncio
import httpx
from typing import Dict, Any, Optional, List
from fastapi import HTTPException, status
from schemas.transcription import (
    TranscriptionJobRequest, 
    TranscriptionJobResponse, 
    TranscriptionResult,
    WordResult,
    SentenceResult
)
from config import settings
import logging


logger = logging.getLogger(__name__)


class SpeechmaticsService:
    """Service for interacting with Speechmatics Batch API."""
    
    def __init__(self):
        self.base_url = settings.speechmatics_base_url
        self.headers = settings.headers
        self.timeout = 30.0  # Default timeout in seconds
    
    async def create_transcription_job(
        self, 
        file_path: str, 
        config: TranscriptionJobRequest
    ) -> TranscriptionJobResponse:
        """
        Create a new transcription job with Speechmatics.
        """
        # Validate the audio file 
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            error_msg = f"Audio file '{file_path}' does not exist or is empty"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg
            )
        
        # Build job configuration
        job_config = {
            "type": "transcription",
            "transcription_config": {
                "language": config.language.value,
                "operating_point": "enhanced",
                "punctuation_overrides": {
                    "permitted_marks": [",", ".", "?", "!", ":", ";"]
                }
            }
        }
        
        if config.enable_diarization:
            job_config["transcription_config"]["diarization"] = "speaker"
            if config.max_speakers:
                job_config["transcription_config"]["max_speakers"] = config.max_speakers
        
        if config.additional_options:
            job_config.update(config.additional_options)
        
        # Log the job configuration
        logger.debug(f"Job configuration: {json.dumps(job_config, indent=2)}")
        
        files = {
            "data_file": open(file_path, "rb"),
            "config": (None, json.dumps(job_config), 'application/json')
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                headers = self.headers.copy()
                headers.pop("Content-Type", None)
                
                response = await client.post(
                    f"{self.base_url}/jobs/",
                    headers=headers,
                    files=files
                )

                
                if response.status_code != 201:
                    logger.error(f"API response: {response.text}")
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail={"error": response.text}
                    )
                
                job_data = response.json() # {id : str}

                logger.info(f"Job created with ID: {job_data.get('id')} {job_data}")

                return TranscriptionJobResponse(
                    job_id=job_data["id"],
                    message="Job created successfully"
                )
                
        except httpx.TimeoutException:
            error_msg = "Request to Speechmatics API timed out"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=error_msg
            )
        except Exception as e:
            error_msg = f"Unexpected error creating job: {str(e)}"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=error_msg
            )
        finally:
            if "data_file" in files:
                files["data_file"].close()
    
    async def check_job_status(self, job_id: str) -> Dict[str, Any]:
        """
        Check the status of a transcription job.
        
        Args:
            job_id: The Speechmatics job ID
            
        Returns:
            Job status dictionary
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    f"{self.base_url}/jobs/{job_id}",
                    headers=self.headers
                )

                logger.info(f"Check job status response: {response.json()}")
                
                if response.status_code != 200:
                    error_msg = f"Failed to check job status: {response.text}"
                    logger.error(error_msg)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=error_msg
                    )
                
                return response.json()
                
        except httpx.TimeoutException:
            error_msg = "Request to Speechmatics API timed out"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=error_msg
            )
        except Exception as e:
            error_msg = f"Unexpected error checking job status: {str(e)}"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=error_msg
            )
    
    async def wait_for_job_completion(
        self, 
        job_id: str, 
        poll_interval: float = 2.0,
        max_wait_time: float = 300.0
    ) -> Dict[str, Any]:
        """
        Wait for a job to complete and return the result.
        
        Args:
            job_id: The Speechmatics job ID
            poll_interval: Time between status checks in seconds
            max_wait_time: Maximum time to wait in seconds
            
        Returns:
            Job result dictionary
        """
        elapsed_time = 0.0
        
        while elapsed_time < max_wait_time:
            status_data = await self.check_job_status(job_id)
            job_status = status_data.get("job", {}).get("status", "")
            
            if job_status == "done":
                return await self.get_job_result(job_id)
            elif job_status == "failed":
                error_msg = f"Job failed: {status_data.get('failure_reason', 'Unknown error')}"
                logger.error(error_msg)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=error_msg
                )
            elif job_status in ["running", "queued"]:
                await asyncio.sleep(poll_interval)
                elapsed_time += poll_interval
                continue
            else:
                error_msg = f"Unknown job status: {job_status}"
                logger.error(error_msg)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=error_msg
                )
        
        error_msg = f"Job did not complete within {max_wait_time} seconds"
        logger.error(error_msg)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=error_msg
        )
    
    async def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """
        Get the transcription result for a completed job.
        
        Args:
            job_id: The Speechmatics job ID
            
        Returns:
            Transcription result dictionary
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    f"{self.base_url}/jobs/{job_id}/transcript",
                    headers=self.headers
                )
                
                if response.status_code != 200:
                    error_msg = f"Failed to get job result: {response.text}"
                    logger.error(error_msg)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=error_msg
                    )
                
                return response.json()
                
        except httpx.TimeoutException:
            error_msg = "Request to Speechmatics API timed out"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=error_msg
            )
        except Exception as e:
            error_msg = f"Unexpected error getting job result: {str(e)}"
            logger.error(error_msg)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=error_msg
            )
    
    def parse_transcription_result(self, job_data: Dict[str, Any]) -> TranscriptionResult:
        """
        Parse Speechmatics API response into our TranscriptionResult model.
        
        Args:
            job_data: Raw job data from Speechmatics API
            
        Returns:
            Parsed TranscriptionResult
        """
        results = job_data.get("results", [])
        
        # Extract metadata
        metadata = job_data.get("metadata", {})
        job = job_data.get("job", {})
        job_id = job.get("id", "")
        duration = job.get("duration", 0)
        _, ext = os.path.splitext(job.get("data_name", "unknown"))
        format_type = ext
        language = metadata.get("transcription_config", {}).get("language", "unknown")

        # Parse all words
        words = []
        speakers = set()
        
        for result in results:
            if "alternatives" in result and result["alternatives"]:
                
                word = WordResult(
                    name=result["alternatives"][0].get("content", ""),
                    confidence=result["alternatives"][0].get("confidence", 0.0),
                    start=result.get("start_time", 0.0),
                    end=result.get("end_time", 0.0),
                    speaker=result["alternatives"][0].get("speaker")
                )
                words.append(word)
                if word.speaker is not None:
                    speakers.add(word.speaker)
        
        # Group words into sentences
        sentences = self._group_words_into_sentences(words)
        
        return TranscriptionResult(
            job_id=job_id,
            duration=duration,
            format=format_type,
            language=language,
            sentences=sentences,
            words=words,
            speakers=list(speakers) if speakers else None,
            metadata=metadata
        )
    
    def _group_words_into_sentences(self, words: List[WordResult]) -> List[SentenceResult]:
        """
        Group individual words into sentences based on punctuation.
        
        Args:
            words: List of word results
            
        Returns:
            List of sentence results
        """
        if not words:
            return []
        
        sentences = []
        current_sentence_words = []
        current_speaker = None
        
        for word in words:
            # Check if word ends a sentence
            is_sentence_end = word.name.endswith(('.', '?', '!'))
            
            # Check if speaker changed
            speaker_changed = current_speaker is not None and word.speaker != current_speaker
            
            # If sentence ended or speaker changed, create a sentence
            if (is_sentence_end or speaker_changed) and current_sentence_words:
                # Calculate sentence stats
                start_time = min(w.start for w in current_sentence_words)
                end_time = max(w.end for w in current_sentence_words)
                avg_confidence = sum(w.confidence for w in current_sentence_words) / len(current_sentence_words)
                
                sentence_text = " ".join(w.name for w in current_sentence_words)
                
                sentence = SentenceResult(
                    text=sentence_text,
                    confidence=avg_confidence,
                    start=start_time,
                    end=end_time,
                    words=current_sentence_words.copy(),
                    speaker=current_speaker
                )
                
                sentences.append(sentence)
                current_sentence_words = []
                
                # If only speaker changed (not sentence end), add current word to new sentence
                if speaker_changed and not is_sentence_end:
                    current_sentence_words.append(word)
                    current_speaker = word.speaker
            else:
                # Add word to current sentence
                current_sentence_words.append(word)
                if current_speaker is None:
                    current_speaker = word.speaker
        
        # Add any remaining words as a final sentence
        if current_sentence_words:
            start_time = min(w.start for w in current_sentence_words)
            end_time = max(w.end for w in current_sentence_words)
            avg_confidence = sum(w.confidence for w in current_sentence_words) / len(current_sentence_words)
            
            sentence_text = " ".join(w.name for w in current_sentence_words)
            
            sentence = SentenceResult(
                text=sentence_text,
                confidence=avg_confidence,
                start=start_time,
                end=end_time,
                words=current_sentence_words,
                speaker=current_speaker
            )
            
            sentences.append(sentence)
        
        return sentences

