import os
import argparse
from transcribe import VideoTranscriber
from ocr_utils import NameDetector
import json

def merge_results(transcripts, diarization):
    merged = []
    
    for segment in transcripts:
        mid_time = (segment['start'] + segment['end']) / 2
        
        # Find speaker at mid_time
        speaker = "Unknown"
        for turn in diarization:
            if turn['start'] <= mid_time <= turn['end']:
                speaker = turn['speaker']
                break
        
        merged.append({
            "start": segment['start'],
            "end": segment['end'],
            "speaker": speaker,
            "text": segment['text']
        })
    
    return merged

def main():
    parser = argparse.ArgumentParser(description="Transcribe video with speaker detection and OCR names.")
    parser.add_argument("video_path", help="Path to the video file")
    parser.add_argument("--hf_token", help="Hugging Face token for Pyannote", required=True)
    parser.add_argument("--ocr", action="store_true", help="Enable OCR name detection")
    
    args = parser.parse_args()
    
    video_path = args.video_path
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    audio_path = f"output/audio/{video_name}.wav"
    transcript_path = f"output/transcripts/{video_name}_raw.json"
    diarization_path = f"output/diarization/{video_name}.json"
    final_path = f"output/transcripts/{video_name}_final.json"
    ocr_path = f"output/ocr/{video_name}.json"
    
    transcriber = VideoTranscriber()
    
    # 1. Extract Audio
    if not os.path.exists(audio_path):
        transcriber.extract_audio(video_path, audio_path)
    
    # 2. Diarization
    if not os.path.exists(diarization_path):
        speaker_segments = transcriber.diarize(audio_path, args.hf_token)
        transcriber.save_results(speaker_segments, diarization_path)
    else:
        with open(diarization_path, 'r') as f:
            speaker_segments = json.load(f)
            
    # 3. Transcription
    if not os.path.exists(transcript_path):
        transcripts = transcriber.transcribe(audio_path)
        transcriber.save_results(transcripts, transcript_path)
    else:
        with open(transcript_path, 'r') as f:
            transcripts = json.load(f)
            
    # 4. OCR (Optional)
    if args.ocr:
        detector = NameDetector()
        ocr_results = detector.scan_video_for_names(video_path)
        with open(ocr_path, 'w') as f:
            json.dump(ocr_results, f, indent=4)
            
    # 5. Merge
    final_results = merge_results(transcripts, speaker_segments)
    
    # TODO: Correlate OCR names with speakers
    
    with open(final_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=4)
        
    # Generate human readable text
    with open(f"output/transcripts/{video_name}.txt", 'w', encoding='utf-8') as f:
        for entry in final_results:
            f.write(f"[{entry['start']:.2f} - {entry['end']:.2f}] {entry['speaker']}: {entry['text']}\n")

    print(f"Process complete. Final transcript at output/transcripts/{video_name}.txt")

if __name__ == "__main__":
    main()
