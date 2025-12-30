import os
import sys
import torch
import cv2
import easyocr
from moviepy import VideoFileClip
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import json
from datetime import timedelta

class VideoTranscriber:
    def __init__(self, model_size="large-v3", device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model_size = model_size
        print(f"Using device: {self.device}")
        
    def extract_audio(self, video_path, audio_output_path):
        print(f"Extracting audio from {video_path}...")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_output_path, codec='pcm_s16le')
        return audio_output_path

    def transcribe(self, audio_path):
        print(f"Transcribing {audio_path}...")
        model = WhisperModel(self.model_size, device=self.device, compute_type="float16" if self.device == "cuda" else "int8")
        segments, info = model.transcribe(audio_path, beam_size=5, language="de")
        
        results = []
        for segment in segments:
            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })
        return results

    def diarize(self, audio_path, hf_token):
        print(f"Diarizing {audio_path}...")
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
        pipeline.to(torch.device(self.device))
        
        diarization = pipeline(audio_path)
        
        # Handle pyannote-audio 4.x DiarizeOutput
        if hasattr(diarization, "speaker_diarization"):
            diarization = diarization.speaker_diarization
        
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        return speaker_segments

    def save_results(self, data, output_path):
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    # Example usage (will be refined)
    pass
