import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from enrich import build_enrichment
from review import set_caption_status, validate_enrichment
from visual_plan import build_visual_plan


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
CUT_LIST_PATH = ROOT / "cut_list.json"
ENRICHMENT_PATH = ROOT / "enrichment.json"
TRANSCRIPT_PATH = ROOT / "transcript_final.json"
EXPORT_SCRIPT = ROOT / "export.py"
_FILE_LOCK = threading.RLock()

app = FastAPI(title="Arabic Cut Review")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SegmentUpdate(BaseModel):
    action: Literal["keep", "cut"]
    text: str


class CaptionUpdate(BaseModel):
    status: Literal["pending", "approved", "rejected"]


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Cannot read {path.name}: {error}",
        ) from error
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=500,
            detail=f"{path.name} must contain a JSON object",
        )
    return value


def _write_json(path: Path, value: dict) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(value, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Cannot save {path.name}: {error}",
        ) from error


def _unique_segment(segments: list, segment_id: str, key: str) -> dict:
    matches = [
        segment
        for segment in segments
        if isinstance(segment, dict) and str(segment.get(key, "")) == segment_id
    ]
    if not matches:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown segment_id: {segment_id}",
        )
    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate segment_id: {segment_id}",
        )
    return matches[0]


def _validate_segment_list(segments: list, key: str, filename: str) -> None:
    seen = set()
    for segment in segments:
        if not isinstance(segment, dict):
            raise HTTPException(
                status_code=500,
                detail=f"{filename} segments must be objects",
            )
        segment_id = str(segment.get(key, ""))
        if not segment_id or segment_id in seen:
            raise HTTPException(
                status_code=500,
                detail=f"{filename} contains missing or duplicate segment IDs",
            )
        seen.add(segment_id)


def _make_enrichment_segment(cut_list: dict, cut_segment: dict) -> dict:
    transcript = _read_json(TRANSCRIPT_PATH)
    transcript_segments = transcript.get("segments")
    if not isinstance(transcript_segments, list):
        raise HTTPException(
            status_code=500,
            detail="transcript_final.json must contain a segments array",
        )
    transcript_segment = _unique_segment(
        transcript_segments,
        str(cut_segment.get("id", "")),
        "id",
    )
    transcript_segment = dict(transcript_segment)
    transcript_segment["text"] = str(cut_segment.get("text", ""))
    transcript_segment["start"] = cut_segment["start"]
    transcript_segment["end"] = cut_segment["end"]

    active_cut_list = json.loads(json.dumps(cut_list))
    active_segment = _unique_segment(
        active_cut_list["segments"],
        str(cut_segment["id"]),
        "id",
    )
    active_segment["action"] = "keep"
    visual_plan = build_visual_plan(
        {"segments": [transcript_segment]},
        {"segments": [active_segment]},
    )
    if not visual_plan:
        raise HTTPException(
            status_code=500,
            detail=f"Cannot create enrichment for {cut_segment['id']}",
        )
    result = build_enrichment(
        {"segments": [transcript_segment]},
        visual_plan,
    )
    return result["segments"][0]


def _response_segment(cut_segment: dict, enrichment_by_id: dict) -> dict:
    segment_id = str(cut_segment.get("id", ""))
    enrichment_segment = enrichment_by_id.get(segment_id)
    caption = (
        enrichment_segment.get("caption")
        if isinstance(enrichment_segment, dict)
        else None
    )
    return {
        "id": segment_id,
        "start": cut_segment.get("start"),
        "end": cut_segment.get("end"),
        "text": cut_segment.get("text", ""),
        "action": cut_segment.get("action"),
        "reason": cut_segment.get("reason"),
        "review_required": bool(cut_segment.get("review_required")),
        "caption_status": caption.get("status") if isinstance(caption, dict) else None,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "cut_review.html")


@app.get("/api/segments")
def list_segments() -> dict:
    with _FILE_LOCK:
        cut_list = _read_json(CUT_LIST_PATH)
        cut_segments = cut_list.get("segments")
        if not isinstance(cut_segments, list):
            raise HTTPException(
                status_code=500,
                detail="cut_list.json must contain a segments array",
            )
        _validate_segment_list(cut_segments, "id", "cut_list.json")
        enrichment = _read_json(ENRICHMENT_PATH)
        enrichment_segments = validate_enrichment(enrichment)
        _validate_segment_list(
            enrichment_segments,
            "segment_id",
            "enrichment.json",
        )
        enrichment_by_id = {
            str(segment.get("segment_id", "")): segment
            for segment in enrichment_segments
        }
        return {
            "segments": [
                _response_segment(segment, enrichment_by_id)
                for segment in cut_segments
            ]
        }


@app.put("/api/segments/{segment_id}")
def update_segment(segment_id: str, update: SegmentUpdate) -> dict:
    with _FILE_LOCK:
        cut_list = _read_json(CUT_LIST_PATH)
        cut_segments = cut_list.get("segments")
        if not isinstance(cut_segments, list):
            raise HTTPException(
                status_code=500,
                detail="cut_list.json must contain a segments array",
            )
        _validate_segment_list(cut_segments, "id", "cut_list.json")
        cut_segment = _unique_segment(cut_segments, segment_id, "id")

        enrichment = _read_json(ENRICHMENT_PATH)
        enrichment_segments = validate_enrichment(enrichment)
        _validate_segment_list(
            enrichment_segments,
            "segment_id",
            "enrichment.json",
        )
        enrichment_matches = [
            segment
            for segment in enrichment_segments
            if str(segment.get("segment_id", "")) == segment_id
        ]
        if len(enrichment_matches) > 1:
            raise HTTPException(
                status_code=409,
                detail=f"Duplicate enrichment segment_id: {segment_id}",
            )

        cut_segment["action"] = update.action
        cut_segment["text"] = update.text
        if enrichment_matches:
            enrichment_segment = enrichment_matches[0]
            caption = enrichment_segment["caption"]
            caption_changed = caption.get("text") != update.text
            enrichment_segment["text"] = update.text
            caption["text"] = update.text
            if caption_changed:
                set_caption_status(enrichment_segments, segment_id, "pending")
        elif update.action == "keep":
            enrichment_segment = _make_enrichment_segment(cut_list, cut_segment)
            enrichment_segments.append(enrichment_segment)

        _write_json(CUT_LIST_PATH, cut_list)
        _write_json(ENRICHMENT_PATH, enrichment)
        return {
            "segment": _response_segment(
                cut_segment,
                {str(item.get("segment_id", "")): item for item in enrichment_segments},
            )
        }


@app.put("/api/segments/{segment_id}/caption")
def update_caption(segment_id: str, update: CaptionUpdate) -> dict:
    with _FILE_LOCK:
        enrichment = _read_json(ENRICHMENT_PATH)
        enrichment_segments = validate_enrichment(enrichment)
        _validate_segment_list(
            enrichment_segments,
            "segment_id",
            "enrichment.json",
        )
        _unique_segment(enrichment_segments, segment_id, "segment_id")
        set_caption_status(enrichment_segments, segment_id, update.status)
        _write_json(ENRICHMENT_PATH, enrichment)
        return {
            "segment_id": segment_id,
            "caption_status": update.status,
        }


@app.post("/api/export")
def run_export() -> dict:
    with _FILE_LOCK:
        cut_list = _read_json(CUT_LIST_PATH)
        source = cut_list.get("source")
        if not isinstance(source, str) or not source:
            raise HTTPException(
                status_code=500,
                detail="cut_list.json must identify its source video",
            )
        video = (ROOT / source).resolve()
        if not video.is_relative_to(ROOT) or not video.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Source video is missing or outside the project: {source}",
            )
        output = Path(tempfile.gettempdir()) / f"cut-review-export-{uuid4().hex}.mp4"
        command = [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--video",
            str(video),
            "--cut-list",
            str(CUT_LIST_PATH),
            "--enrichment",
            str(ENRICHMENT_PATH),
            "--transcript",
            str(TRANSCRIPT_PATH),
            "--output",
            str(output),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise HTTPException(
                status_code=504,
                detail="Export timed out after 30 minutes",
            ) from error
        except OSError as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not start export.py: {error}",
            ) from error
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            raise HTTPException(
                status_code=500,
                detail=f"Export failed (exit {result.returncode}): {detail[-6000:]}",
            )
        return {
            "success": True,
            "output": str(output),
            "message": result.stdout.strip(),
        }
