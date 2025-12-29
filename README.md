# Transcriber

A toolset for transcribing video and audio files from "Die Paartherapie" with speaker detection and OCR-based name identification.

## Setup

1. **Prerequisites**:
   - Python 3.10+
   - FFmpeg
   - (Optional) NVIDIA GPU for faster processing

2. **Installation**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install faster-whisper pyannote.audio easyocr opencv-python moviepy torch torchvision torchaudio
   ```

3. **Hugging Face Token**:
   Pyannote models require an access token from Hugging Face.
   - Accept terms for [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - Accept terms for [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - Create a token at [hf.co/settings/tokens](https://hf.co/settings/tokens).

## Usage

### Running the pipeline

1. **Activate Environment**:
   ```bash
   source venv/bin/activate
   ```

2. **Run Transcription**:
   ```bash
   python run_pipeline.py path/to/video.mp4 --hf_token YOUR_HF_TOKEN --ocr
   ```

### Arguments:
- `video_path`: Path to the input MP4 file.
- `--hf_token`: Your Hugging Face access token (required for diarization).
- `--ocr`: (Optional) Enable OCR to detect speaker names from video overlays.

### Output:
- `output/audio/`: Extracted WAV files.
- `output/transcripts/`: JSON and TXT transcripts with speaker labels and timestamps.
- `output/diarization/`: Raw diarization data.
- `output/ocr/`: Detected text from video frames.