import json, sys
from faster_whisper import WhisperModel
from video_utils import get_video_duration

video = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
model_name = sys.argv[2] if len(sys.argv) > 2 else "large-v3"
output_path = sys.argv[3] if len(sys.argv) > 3 else "transcript.json"

model = WhisperModel(model_name, device="cpu", compute_type="int8")
segments, info = model.transcribe(
    video,
    language="ar",
    vad_filter=True,
    beam_size=5,
    condition_on_previous_text=False,
    word_timestamps=True,
)

out = {"source": video, "model": model_name, "language": info.language, "segments": []}
duration = get_video_duration(video)
for s in segments:
    start = max(0.0, min(float(s.start), duration))
    end = max(start, min(float(s.end), duration))
    if end <= start:
        continue
    words = []
    for w in s.words or []:
        word_start = max(0.0, min(float(w.start), duration))
        word_end = max(word_start, min(float(w.end), duration))
        if word_end <= word_start:
            continue
        words.append({
            "start": round(word_start, 3),
            "end": round(word_end, 3),
            "word": w.word.strip(),
            "probability": round(float(w.probability), 3),
        })
    out["segments"].append({
        "start": start,
        "end": end,
        "text": s.text.strip(),
        "words": words,
    })

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"Done: {len(out['segments'])} segments, model={model_name}, output={output_path}")