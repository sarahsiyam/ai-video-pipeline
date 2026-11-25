# AI Video Pipeline

A multi-stage Arabic video transcription and editing pipeline.

The pipeline combines faster-whisper for segment timings with Cohere for
Arabic text refinement, merges the results, and creates a cut list for review.

## Pipeline

```text
video
  -> faster-whisper (timings)
  -> Cohere (text)
  -> transcript_final.json
  -> analyze.py
  -> cut_list.json
```

## Requirements

- Python 3.14 virtual environment
- FFmpeg and ffprobe
- Hugging Face access for the Cohere model
- A local `.venv`

Install Python dependencies in the virtual environment:

```bash
.venv/bin/pip install -r requirements.txt
```

Create a Hugging Face token on the account that has access to
`CohereLabs/cohere-transcribe-arabic-07-2026`, then authenticate:

```bash
.venv/bin/huggingface-cli login
```

## Run

Foreground run:

```bash
.venv/bin/python pipeline.py 1.mp4 --text-source cohere
```

Detached run:

```bash
./run_pipeline.sh 1.mp4 --text-source cohere
```

Whisper-only run:

```bash
.venv/bin/python pipeline.py 1.mp4 --text-source whisper
```

Rebuild only the merge and cut list without loading either model:

```bash
.venv/bin/python pipeline.py 1.mp4 --merge-only
```

Check files and imports without loading a model:

```bash
.venv/bin/python pipeline.py 1.mp4 --check
```

## Outputs

- `transcript_<video-name>_whisper.json`: Whisper timings and text
- `transcript_<video-name>_cohere.json`: Cohere-refined text
- `transcript_final.json`: Whisper timings and selected text
- `cut_list.json`: segments classified as keep or cut
- `cohere_cache_<video-name>.json`: resumable Cohere cache

If Cohere returns no text or text shorter than three characters, the merge
stage falls back to Whisper text. Segment timestamps are clipped to the real
video duration reported by ffprobe.

The cut analyzer identifies filler words, common model hallucinations, empty
text, and gaps longer than 1.2 seconds.
