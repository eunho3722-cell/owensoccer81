import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from light_mr_engine import separate_mr_lightweight
from satb_transcriber import transcribe_audio_to_satb

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "mr_data"
CACHE_DIR = DATA_DIR / "cache"
JOBS_DIR = DATA_DIR / "jobs"
OUT_DIR = DATA_DIR / "outputs"
COOKIES_PATH = DATA_DIR / "cookies.txt"

for d in (DATA_DIR, CACHE_DIR, JOBS_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="쉬운 반주(MR) · 4성부 악보 모바일 앱웹")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs_lock = threading.Lock()
JOBS: Dict[str, dict] = {}


def has_ffmpeg_rubberband() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True, text=True, timeout=10,
        )
        return " rubberband " in (out.stdout or "")
    except Exception:
        return False


RUBBERBAND_OK = has_ffmpeg_rubberband()


def extract_youtube_id(url: str) -> Optional[str]:
    m = re.search(
        r"(?:youtube\.com/(?:watch\?v=|embed/|shorts/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})",
        url or "",
    )
    return m.group(1) if m else None


def safe_filename(name: str, fallback: str = "MR") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)[:60].strip(" .")
    return cleaned or fallback


def set_job(job_id: str, **updates):
    with jobs_lock:
        if job_id in JOBS:
            JOBS[job_id].update(updates)


def cleanup_old_files(max_items: int = 6):
    for folder in (OUT_DIR, CACHE_DIR):
        try:
            files = sorted(folder.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in files[max_items * 3:]:
                try:
                    old.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            pass


def encode_mp3(wav_path: Path, target_stem: str) -> Path:
    mp3_path = OUT_DIR / f"{target_stem}.mp3"
    if shutil.which("ffmpeg"):
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav_path),
                "-codec:a", "libmp3lame", "-b:a", "192k",
                str(mp3_path),
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 1000:
            return mp3_path
    fallback_wav = OUT_DIR / f"{target_stem}.wav"
    if wav_path.resolve() != fallback_wav.resolve():
        shutil.copy2(wav_path, fallback_wav)
    return fallback_wav


def pitch_shift_ffmpeg(src_wav: Path, semitones: int, out_wav: Path):
    if semitones == 0:
        shutil.copy2(src_wav, out_wav)
        return

    ratio = 2.0 ** (semitones / 12.0)
    if RUBBERBAND_OK:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_wav),
                "-af", f"rubberband=pitch={ratio:.6f}",
                "-ar", "44100",
                str(out_wav),
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000:
            return

    inv_ratio = 1.0 / ratio
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav),
            "-af", f"asetrate=44100*{ratio:.6f},aresample=44100,atempo={inv_ratio:.6f}",
            "-ar", "44100",
            str(out_wav),
        ],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not out_wav.exists():
        shutil.copy2(src_wav, out_wav)


def download_youtube_audio(vid: str, work_dir: Path):
    """Download YouTube audio with multi-client fallback for cloud IPs."""
    yt_url = f"https://www.youtube.com/watch?v={vid}"
    has_cookies = COOKIES_PATH.exists() and COOKIES_PATH.stat().st_size > 10

    strategies = []
    if has_cookies:
        strategies.append(["--cookies", str(COOKIES_PATH)])
    # Try multiple yt-dlp player clients automatically before failing
    strategies.extend([
        ["--extractor-args", "youtube:player_client=android_vr,tv_embedded,web"],
        ["--extractor-args", "youtube:player_client=ios,mweb"],
        [],
    ])

    last_err = ""
    for extra_args in strategies:
        for old in work_dir.glob("source*"):
            try:
                old.unlink()
            except Exception:
                pass
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist",
            "--no-warnings",
            "-f", "bestaudio/best",
            "-x", "--audio-format", "wav",
            "--audio-quality", "0",
            "--write-info-json",
            "-o", str(work_dir / "source.%(ext)s"),
            *extra_args,
            yt_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode == 0:
            source_wav = work_dir / "source.wav"
            if not source_wav.exists():
                cands = [p for p in work_dir.glob("source.*") if p.suffix.lower() not in (".json", ".part")]
                if cands:
                    source_wav = cands[0]
            if source_wav.exists() and source_wav.stat().st_size > 1000:
                title = f"유튜브 ({vid})"
                info_files = list(work_dir.glob("source*.info.json"))
                if info_files:
                    try:
                        info = json.loads(info_files[0].read_text(encoding="utf-8"))
                        title = info.get("title") or title
                    except Exception:
                        pass
                return source_wav, title
        last_err = (res.stderr or res.stdout or "").strip()

    if "not a bot" in last_err.lower() or "sign in" in last_err.lower():
        raise RuntimeError(
            "유튜브가 일시적으로 확인을 요청했습니다. 맨 아래 [운영자용 설정]에 cookies.txt를 한 번 등록하면 해결됩니다."
        )
    raise RuntimeError(f"유튜브에서 음원을 가져오지 못했습니다. 주소를 다시 확인해 주세요. ({last_err[-180:]})")


def get_or_build_score(source_key: str, cached_vox: Path, cached_acc: Path, title: str) -> dict:
    score_path = CACHE_DIR / f"{source_key}_score.json"
    if score_path.exists() and score_path.stat().st_size > 100:
        try:
            return json.loads(score_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    score = transcribe_audio_to_satb(
        vocals_wav=cached_vox if cached_vox.exists() else None,
        no_vocals_wav=cached_acc,
        title=title,
        max_bars=48,
    )
    score_path.write_text(json.dumps(score, ensure_ascii=False), encoding="utf-8")
    return score


def finish_transpose_stage(
    job_id: str,
    source_key: str,
    stem_wav: Path,
    title: str,
    semitones: int,
    key_label: str,
    score_data: Optional[dict],
    is_mono: bool,
    cached: bool,
):
    set_job(job_id, status="transposing", progress=88, step=f"{key_label} 키로 높낮이 맞추는 중...")
    out_token = f"{source_key}_s{semitones}"
    existing_mp3 = OUT_DIR / f"{out_token}.mp3"
    existing_wav = OUT_DIR / f"{out_token}.wav"

    if existing_mp3.exists() and existing_mp3.stat().st_size > 1000:
        final_file = existing_mp3
    elif existing_wav.exists() and existing_wav.stat().st_size > 1000:
        final_file = existing_wav
    else:
        tmp_wav = JOBS_DIR / f"{job_id}_shifted.wav"
        pitch_shift_ffmpeg(stem_wav, semitones, tmp_wav)
        set_job(job_id, progress=95, step="반주 파일 마무리 중...")
        final_file = encode_mp3(tmp_wav, out_token)
        try:
            tmp_wav.unlink(missing_ok=True)
        except Exception:
            pass

    ext = final_file.suffix
    orig_key = (score_data or {}).get("originalKey") or key_label
    dl_name = f"{safe_filename(title)}_{safe_filename(key_label, 'Key')}키_MR{ext}"
    set_job(
        job_id,
        status="done",
        progress=100,
        step="완료",
        title=title,
        source_key=source_key,
        original_key=orig_key,
        key_label=key_label,
        semitones=semitones,
        is_mono=is_mono,
        audio_url=f"/api/audio/{final_file.name}?name={quote(dl_name)}",
        filename=dl_name,
        score=score_data,
        cached=cached,
    )
    cleanup_old_files()
    gc.collect()


def worker_youtube_job(job_id: str, vid: str, semitones: int, key_label: Optional[str]):
    work_dir = JOBS_DIR / job_id
    try:
        source_key = f"yt_{vid}"
        cached_acc = CACHE_DIR / f"{source_key}_mr.wav"
        cached_vox = CACHE_DIR / f"{source_key}_vox.wav"
        meta_path = CACHE_DIR / f"{source_key}_meta.json"

        if cached_acc.exists() and cached_acc.stat().st_size > 1000:
            title = f"유튜브 ({vid})"
            is_mono = False
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    title = meta.get("title") or title
                    is_mono = bool(meta.get("is_mono", False))
                except Exception:
                    pass
            set_job(job_id, status="transcribing", title=title, progress=75, step="3/3 4성부 악보 불러오는 중...")
            score_data = get_or_build_score(source_key, cached_vox, cached_acc, title)
            lbl = key_label or score_data.get("originalKey", "C")
            finish_transpose_stage(job_id, source_key, cached_acc, title, semitones, lbl, score_data, is_mono, cached=True)
            return

        work_dir.mkdir(parents=True, exist_ok=True)
        set_job(job_id, status="downloading", progress=18, step="1/3 유튜브 링크에서 음원 자동 추출 중...")
        source_wav, title = download_youtube_audio(vid, work_dir)

        set_job(job_id, status="separating", title=title, progress=46, step="2/3 추출된 음원에서 목소리 빼고 MR 만드는 중...")
        mr_info = separate_mr_lightweight(source_wav, cached_acc, cached_vox)
        is_mono = bool(mr_info.get("is_mono", False))
        meta_path.write_text(json.dumps({"title": title, "vid": vid, "is_mono": is_mono}, ensure_ascii=False), encoding="utf-8")

        set_job(job_id, status="transcribing", title=title, progress=74, step="3/3 음원 분석해서 4성부 악보 그리는 중...")
        score_data = get_or_build_score(source_key, cached_vox, cached_acc, title)
        lbl = key_label or score_data.get("originalKey", "C")

        finish_transpose_stage(job_id, source_key, cached_acc, title, semitones, lbl, score_data, is_mono, cached=False)
    except Exception as e:
        set_job(job_id, status="error", progress=0, step="오류", error=str(e))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()


class ExtractReq(BaseModel):
    url: str
    semitones: int = 0
    key_label: Optional[str] = None


class TransposeReq(BaseModel):
    semitones: int
    key_label: str


@app.get("/api/health")
def api_health():
    return {
        "ok": True,
        "rubberband": RUBBERBAND_OK,
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "cookies": COOKIES_PATH.exists() and COOKIES_PATH.stat().st_size > 10,
        "engine": "yt-auto-mr+satb",
    }


@app.post("/api/jobs")
def create_youtube_job(req: ExtractReq):
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="올바른 유튜브 주소가 아닙니다.")
    if not (-12 <= req.semitones <= 12):
        raise HTTPException(status_code=400, detail="높낮이 조절 범위는 -12 ~ +12반음입니다.")

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 6,
            "step": "1/3 유튜브 음원 추출 준비 중...",
            "title": "",
            "error": None,
            "source_key": f"yt_{vid}",
            "semitones": req.semitones,
            "key_label": req.key_label or "",
            "is_mono": False,
            "score": None,
        }
    t = threading.Thread(
        target=worker_youtube_job,
        args=(job_id, vid, int(req.semitones), req.key_label),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/transpose")
def retranspose_job(job_id: str, req: TransposeReq):
    with jobs_lock:
        orig = JOBS.get(job_id)
    if not orig:
        raise HTTPException(status_code=404, detail="이전 반주 기록을 찾을 수 없습니다. 다시 만들어 주세요.")
    source_key = orig.get("source_key")
    cached_acc = CACHE_DIR / f"{source_key}_mr.wav"
    if not cached_acc.exists():
        raise HTTPException(status_code=404, detail="반주 캐시가 만료되었습니다. 다시 만들어 주세요.")
    title = orig.get("title") or "MR"
    score_data = orig.get("score")
    is_mono = bool(orig.get("is_mono", False))

    new_job_id = uuid.uuid4().hex[:12]
    out_token = f"{source_key}_s{req.semitones}"
    existing_mp3 = OUT_DIR / f"{out_token}.mp3"
    existing_wav = OUT_DIR / f"{out_token}.wav"

    with jobs_lock:
        JOBS[new_job_id] = {
            "job_id": new_job_id,
            "status": "transposing",
            "progress": 60,
            "step": f"{req.key_label} 키로 높낮이 바꾸는 중...",
            "title": title,
            "error": None,
            "source_key": source_key,
            "semitones": req.semitones,
            "key_label": req.key_label,
            "is_mono": is_mono,
            "score": score_data,
        }

    if existing_mp3.exists() or existing_wav.exists():
        finish_transpose_stage(new_job_id, source_key, cached_acc, title, int(req.semitones), req.key_label, score_data, is_mono, cached=True)
        with jobs_lock:
            return dict(JOBS[new_job_id])

    t = threading.Thread(
        target=finish_transpose_stage,
        args=(new_job_id, source_key, cached_acc, title, int(req.semitones), req.key_label, score_data, is_mono, True),
        daemon=True,
    )
    t.start()
    return {"job_id": new_job_id, "status": "transposing"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with jobs_lock:
        data = JOBS.get(job_id)
        if not data:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        return dict(data)


@app.post("/api/cookies")
async def upload_cookies(file: UploadFile = File(...)):
    content = await file.read()
    COOKIES_PATH.write_bytes(content)
    return {"ok": True, "bytes": len(content)}


@app.get("/api/audio/{filename}")
def get_audio(filename: str, name: Optional[str] = Query(None), download: int = Query(0)):
    if "/" in filename or ".." in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="잘못된 파일명입니다.")
    fpath = OUT_DIR / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    media_type = "audio/mpeg" if fpath.suffix.lower() == ".mp3" else "audio/wav"
    headers = {}
    if download:
        dl = name or filename
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(dl)}"
    return FileResponse(path=str(fpath), media_type=media_type, headers=headers)


@app.get("/manifest.json")
def serve_manifest():
    p = BASE_DIR / "manifest.json"
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")), media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    p = BASE_DIR / "sw.js"
    return Response(content=p.read_text(encoding="utf-8"), media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/icon.svg")
def serve_icon():
    p = BASE_DIR / "icon.svg"
    return Response(content=p.read_text(encoding="utf-8"), media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
def serve_index():
    idx = BASE_DIR / "index.html"
    return HTMLResponse(content=idx.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})