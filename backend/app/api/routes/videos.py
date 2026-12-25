import re
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.db_models import Video
from app.schemas.api_schemas import VideoResponse
from app.services.video_processor import process_video

router = APIRouter(prefix="/videos", tags=["videos"])

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB
STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MB
RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _file_chunk_iterator(
    path: Path, start: int, length: int, chunk_size: int = STREAM_CHUNK_SIZE
) -> Iterator[bytes]:
    remaining = length
    with path.open("rb") as f:
        f.seek(start)
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    match = RANGE_HEADER_RE.match(range_header.strip())
    if not match:
        raise ValueError("Invalid Range header format")

    start_str, end_str = match.groups()
    if start_str == "" and end_str == "":
        raise ValueError("Empty byte range")

    if start_str == "":
        # Suffix byte range: bytes=-N
        suffix_length = int(end_str)
        if suffix_length <= 0:
            raise ValueError("Invalid suffix length")
        start = max(file_size - suffix_length, 0)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str != "" else file_size - 1

    if start >= file_size or start < 0 or end < start:
        raise ValueError("Range out of bounds")

    end = min(end, file_size - 1)
    return start, end


@router.post(
    "/upload",
    response_model=VideoResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Video:
    original_filename = Path(file.filename or "upload.mp4").name
    ext = Path(original_filename).suffix.lower()
    if ext != ".mp4":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only MP4 video files (.mp4) are supported.",
        )

    settings.ensure_directories()
    video_id = uuid.uuid4()
    save_path = settings.VIDEOS_DIR / f"{video_id}.mp4"

    bytes_written = 0
    try:
        with save_path.open("wb") as buffer:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                buffer.write(chunk)
                bytes_written += len(chunk)
    except Exception as exc:
        if save_path.exists():
            save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded video: {exc}",
        ) from exc
    finally:
        await file.close()

    if bytes_written == 0:
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    video = Video(
        id=video_id,
        filename=original_filename,
        file_path=str(save_path),
        sample_fps=settings.SAMPLE_FPS,
        status="uploaded",
        total_detections=0,
    )
    db.add(video)
    db.commit()
    db.refresh(video)

    background_tasks.add_task(process_video, video.id)
    return video


@router.get("", response_model=list[VideoResponse])
def list_videos(db: Session = Depends(get_db)) -> list[Video]:
    stmt = select(Video).order_by(Video.uploaded_at.desc())
    return list(db.scalars(stmt).all())


@router.get("/{video_id}", response_model=VideoResponse)
def get_video(video_id: uuid.UUID, db: Session = Depends(get_db)) -> Video:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )
    return video


@router.post("/{video_id}/reprocess", response_model=VideoResponse)
def reprocess_video(
    video_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> Video:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )
    if video.status == "processing":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Video is already processing.",
        )

    video.sample_fps = settings.SAMPLE_FPS
    video.status = "uploaded"
    video.error_message = None
    db.commit()
    db.refresh(video)

    background_tasks.add_task(process_video, video.id)
    return video


@router.get("/{video_id}/stream")
def stream_video(
    video_id: uuid.UUID,
    request: Request,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    video_path = Path(video.file_path)
    if not video_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video file is missing from storage.",
        )

    file_size = video_path.stat().st_size
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video file is empty.",
        )

    range_header = request.headers.get("range")
    if not range_header:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        return StreamingResponse(
            _file_chunk_iterator(video_path, 0, file_size),
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers=headers,
        )

    try:
        start, end = _parse_range_header(range_header, file_size)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail=str(exc),
            headers={"Content-Range": f"bytes */{file_size}"},
        ) from exc

    content_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _file_chunk_iterator(video_path, start, content_length),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type="video/mp4",
        headers=headers,
    )


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(video_id: uuid.UUID, db: Session = Depends(get_db)) -> Response:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    # Remove files from disk (ignore missing files)
    video_path = Path(video.file_path)
    if video_path.exists():
        try:
            video_path.unlink()
        except OSError:
            pass

    if video.thumbnail_path:
        thumb_path = Path(video.thumbnail_path)
        if thumb_path.exists():
            try:
                thumb_path.unlink()
            except OSError:
                pass

    evidence_dir = settings.EVIDENCE_DIR / str(video_id)
    if evidence_dir.exists():
        shutil.rmtree(evidence_dir, ignore_errors=True)

    # Cascade delete DB row (FKs have ON DELETE CASCADE)
    db.delete(video)
    db.commit()

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{video_id}/thumbnail")
def get_video_thumbnail(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> FileResponse:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    if not video.thumbnail_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thumbnail not available yet.",
        )

    thumb_path = Path(video.thumbnail_path)
    if not thumb_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thumbnail file not found on disk.",
        )

    return FileResponse(path=thumb_path, media_type="image/jpeg")
