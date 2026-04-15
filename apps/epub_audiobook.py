"""EPUB to audiobook orchestration using the VieNeu-TTS core engine."""
from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import soundfile as sf
from sea_g2p import Normalizer

from vieneu_utils.core_utils import join_audio_chunks, split_text_into_chunks
from vieneu_utils.document_extractor import extract_epub_text
from vieneu_utils.section_splitter import flatten_book_hierarchy, split_text_into_book_sections

ProgressCallback = Optional[Callable[[str, int, int], None]]
ChapterCallback = Optional[Callable[["ChapterAudioResult"], None]]


@dataclass
class ChapterAudioResult:
    index: int
    title: str
    chunk_count: int
    duration_seconds: float
    output_path: str


@dataclass
class AudiobookSynthesisResult:
    source_epub: str
    output_dir: str
    full_audio_path: str
    metadata_path: str
    chapter_results: List[ChapterAudioResult]
    output_format: str


def slugify_filename(value: str, default: str = "chapter", max_length: int = 120) -> str:
    """Create a filesystem-safe slug from arbitrary chapter titles."""
    if not value:
        return default
    slug = re.sub(r"[^A-Za-z0-9]+", "-", value)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    if max_length and len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    return slug or default


def _ensure_numpy_audio(audio: Any) -> np.ndarray:
    if audio is None:
        return np.array([], dtype=np.float32)

    if isinstance(audio, np.ndarray):
        return audio.astype(np.float32, copy=False).flatten()

    try:
        import torch

        if isinstance(audio, torch.Tensor):
            return audio.detach().cpu().numpy().astype(np.float32).flatten()
    except ImportError:
        pass

    if hasattr(audio, "numpy"):
        return np.asarray(audio.numpy(), dtype=np.float32).flatten()

    return np.asarray(audio, dtype=np.float32).flatten()


def _select_supported_kwargs(callable_obj: Callable[..., Any], candidates: Dict[str, Any]) -> Dict[str, Any]:
    params = inspect.signature(callable_obj).parameters
    return {key: value for key, value in candidates.items() if key in params}


def _emit_progress(callback: ProgressCallback, message: str, done: int, total: int) -> None:
    if callback is None:
        return
    callback(message, done, total)


def _is_safe_for_normalizer(text: str) -> bool:
    """Heuristics to skip problematic segments that often trigger regex backtracking."""
    if not text:
        return False
    if len(text) > 1800:
        return False
    if re.search(r"[^\s]{96,}", text):
        return False
    if re.search(r"([^\w\s])\1{24,}", text):
        return False
    return True


def _safe_normalize_text(normalizer: Normalizer, text: str, max_chars_chunk: int) -> str:
    """
    Normalize text in small segments and gracefully fallback to raw text on panic.

    `sea_g2p` can raise `pyo3_runtime.PanicException` (BaseException subclass) when
    the underlying Rust regex engine hits backtracking limits on pathological input.
    """
    if not text:
        return ""

    normalized_parts: List[str] = []
    paragraph_segments = [seg.strip() for seg in re.split(r"\n\s*\n+", text) if seg.strip()]
    if not paragraph_segments:
        paragraph_segments = [text.strip()]

    normalize_segment_chars = max(700, int(max_chars_chunk) * 4)

    for paragraph in paragraph_segments:
        sub_segments = split_text_into_chunks(paragraph, max_chars=normalize_segment_chars)
        if not sub_segments:
            continue

        for segment in sub_segments:
            cleaned_segment = segment.strip()
            if not cleaned_segment:
                continue

            if not _is_safe_for_normalizer(cleaned_segment):
                normalized_parts.append(cleaned_segment)
                continue

            try:
                normalized_parts.append(normalizer.normalize(cleaned_segment))
            except BaseException:
                normalized_parts.append(cleaned_segment)

    return "\n\n".join(part for part in normalized_parts if part and part.strip())


def _resolve_ffmpeg_path() -> Optional[str]:
    """Resolve ffmpeg executable path from env or system PATH."""
    candidates = [
        os.environ.get("FFMPEG_PATH"),
        shutil.which("ffmpeg"),
    ]
    for candidate in candidates:
        if candidate:
            return candidate
    return None


def _convert_wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate_kbps: int) -> None:
    """Convert a WAV file into MP3 with ffmpeg."""
    ffmpeg_path = _resolve_ffmpeg_path()
    if not ffmpeg_path:
        raise RuntimeError(
            "Khong tim thay ffmpeg. Vui long cai ffmpeg hoac set bien moi truong FFMPEG_PATH."
        )

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        f"{int(bitrate_kbps)}k",
        str(mp3_path),
    ]

    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        stderr = (process.stderr or "").strip()
        raise RuntimeError(f"Khong the convert MP3: {stderr or 'Unknown ffmpeg error'}")


def _infer_chunk_audio(
    tts: Any,
    chunk_text: str,
    ref_codes: Any,
    ref_text: str,
    temperature: float,
    max_chars_chunk: int,
) -> np.ndarray:
    kwargs = _select_supported_kwargs(
        tts.infer,
        {
            "ref_codes": ref_codes,
            "ref_text": ref_text,
            "temperature": temperature,
            "max_chars": max_chars_chunk,
            "skip_normalize": True,
            "apply_watermark": True,
        },
    )
    audio = tts.infer(chunk_text, **kwargs)
    return _ensure_numpy_audio(audio)


def _infer_chunk_audio_batch(
    tts: Any,
    text_chunks: List[str],
    ref_codes: Any,
    ref_text: str,
    temperature: float,
    max_chars_chunk: int,
) -> List[np.ndarray]:
    if not hasattr(tts, "infer_batch") or len(text_chunks) <= 1:
        return []

    kwargs = _select_supported_kwargs(
        tts.infer_batch,
        {
            "ref_codes": ref_codes,
            "ref_text": ref_text,
            "temperature": temperature,
            "max_chars": max_chars_chunk,
            "skip_normalize": True,
            "apply_watermark": True,
        },
    )

    try:
        batch_audio = tts.infer_batch(text_chunks, **kwargs)
    except Exception:
        return []

    outputs: List[np.ndarray] = []
    for item in batch_audio:
        wav = _ensure_numpy_audio(item)
        if wav.size > 0:
            outputs.append(wav)
    return outputs


def synthesize_epub_to_audiobook(
    tts: Any,
    epub_path: str,
    voice_name: Optional[str] = None,
    ref_codes: Optional[Any] = None,
    ref_text: Optional[str] = None,
    output_dir: Optional[str] = None,
    temperature: float = 0.7,
    max_chars_chunk: int = 256,
    chunk_silence_s: float = 0.15,
    chapter_silence_s: float = 1.0,
    output_format: str = "wav",
    mp3_bitrate_kbps: int = 128,
    section_headings: Optional[Any] = None,
    progress_callback: ProgressCallback = None,
    chapter_callback: ChapterCallback = None,
) -> AudiobookSynthesisResult:
    """
    Convert an EPUB file into chapter WAV files and one merged audiobook WAV.

    The synthesis path always uses the active VieNeu-TTS core instance provided by caller.
    """
    if tts is None:
        raise ValueError("TTS engine is not initialized.")

    output_format = (output_format or "wav").strip().lower()
    if output_format not in {"wav", "mp3"}:
        raise ValueError("output_format chi ho tro 'wav' hoac 'mp3'.")

    source_epub = str(Path(epub_path).resolve())
    if output_dir:
        root_output_dir = Path(output_dir).resolve()
        root_output_dir.mkdir(parents=True, exist_ok=True)
    else:
        root_output_dir = Path(tempfile.mkdtemp(prefix="vieneu_epub_"))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = root_output_dir / f"audiobook_{timestamp}"
    chapter_dir = job_dir / "chapters"
    chapter_dir.mkdir(parents=True, exist_ok=True)

    _emit_progress(progress_callback, "Dang doc noi dung EPUB...", 0, 1)
    raw_text = extract_epub_text(source_epub)
    if not raw_text.strip():
        raise ValueError("EPUB khong co noi dung van ban de tong hop.")

    hierarchy = split_text_into_book_sections(raw_text, section_headings=section_headings)
    chapters = flatten_book_hierarchy(hierarchy)
    if not chapters:
        raise ValueError("Khong the tach chuong tu EPUB dau vao.")

    reference_mode = "custom" if ref_codes is not None else "preset"

    if ref_codes is None:
        if not voice_name:
            raise ValueError("Can voice_name hoac ref_codes de tong hop EPUB.")
        voice_data = tts.get_preset_voice(voice_name)
        ref_codes = voice_data["codes"]
        if not ref_text:
            ref_text = voice_data.get("text", "")
    else:
        try:
            import torch

            if isinstance(ref_codes, torch.Tensor):
                ref_codes = ref_codes.detach().cpu().numpy()
        except ImportError:
            pass

    ref_text = ref_text or ""

    text_normalizer = Normalizer()
    chapter_results: List[ChapterAudioResult] = []
    chapter_wavs: List[np.ndarray] = []

    total_chapters = len(chapters)
    for chapter_index, chapter in enumerate(chapters, start=1):
        title = (chapter.get("title") or f"Chapter {chapter_index}").strip()
        content = (chapter.get("content") or "").strip()
        if not content:
            continue

        _emit_progress(
            progress_callback,
            f"Dang tong hop chuong {chapter_index}/{total_chapters}: {title}",
            chapter_index - 1,
            total_chapters,
        )

        normalized_text = _safe_normalize_text(
            normalizer=text_normalizer,
            text=content,
            max_chars_chunk=max_chars_chunk,
        )
        text_chunks = split_text_into_chunks(normalized_text, max_chars=max_chars_chunk)
        if not text_chunks:
            continue

        chunk_wavs = _infer_chunk_audio_batch(
            tts,
            text_chunks,
            ref_codes=ref_codes,
            ref_text=ref_text,
            temperature=temperature,
            max_chars_chunk=max_chars_chunk,
        )

        if len(chunk_wavs) != len(text_chunks):
            chunk_wavs = []
            for chunk_text in text_chunks:
                wav = _infer_chunk_audio(
                    tts,
                    chunk_text,
                    ref_codes=ref_codes,
                    ref_text=ref_text,
                    temperature=temperature,
                    max_chars_chunk=max_chars_chunk,
                )
                if wav.size > 0:
                    chunk_wavs.append(wav)

        if not chunk_wavs:
            continue

        chapter_wav = join_audio_chunks(chunk_wavs, sr=24000, silence_p=chunk_silence_s)
        chapter_wav_path = chapter_dir / f"{chapter_index:03d}_{slugify_filename(title)}.wav"
        sf.write(str(chapter_wav_path), chapter_wav, 24000)

        chapter_output_path = chapter_wav_path
        if output_format == "mp3":
            chapter_mp3_path = chapter_dir / f"{chapter_index:03d}_{slugify_filename(title)}.mp3"
            _convert_wav_to_mp3(chapter_wav_path, chapter_mp3_path, mp3_bitrate_kbps)
            chapter_output_path = chapter_mp3_path
            chapter_wav_path.unlink(missing_ok=True)

        duration_seconds = round(float(chapter_wav.size) / 24000.0, 3)
        chapter_results.append(
            ChapterAudioResult(
                index=chapter_index,
                title=title,
                chunk_count=len(text_chunks),
                duration_seconds=duration_seconds,
                output_path=str(chapter_output_path),
            )
        )
        if chapter_callback is not None:
            chapter_callback(chapter_results[-1])
        chapter_wavs.append(chapter_wav)

        _emit_progress(
            progress_callback,
            f"Hoan tat chuong {chapter_index}/{total_chapters}: {title}",
            chapter_index,
            total_chapters,
        )

    if not chapter_wavs:
        raise RuntimeError("Khong sinh duoc audio nao tu EPUB.")

    _emit_progress(progress_callback, "Dang ghep audiobook tong...", total_chapters, total_chapters)
    full_audio = join_audio_chunks(chapter_wavs, sr=24000, silence_p=chapter_silence_s)
    full_wav_path = job_dir / "full_audiobook.wav"
    sf.write(str(full_wav_path), full_audio, 24000)

    full_audio_path = full_wav_path
    if output_format == "mp3":
        full_mp3_path = job_dir / "full_audiobook.mp3"
        _convert_wav_to_mp3(full_wav_path, full_mp3_path, mp3_bitrate_kbps)
        full_audio_path = full_mp3_path
        full_wav_path.unlink(missing_ok=True)

    metadata_path = job_dir / "metadata.json"
    metadata_payload = {
        "created_at": datetime.now().isoformat(),
        "source_epub": source_epub,
        "voice_name": voice_name,
        "reference_mode": reference_mode,
        "temperature": temperature,
        "max_chars_chunk": max_chars_chunk,
        "chunk_silence_s": chunk_silence_s,
        "chapter_silence_s": chapter_silence_s,
        "output_format": output_format,
        "mp3_bitrate_kbps": int(mp3_bitrate_kbps),
        "chapter_count": len(chapter_results),
        "full_audio_path": str(full_audio_path),
        "chapters": [
            {
                "index": chapter.index,
                "title": chapter.title,
                "chunk_count": chapter.chunk_count,
                "duration_seconds": chapter.duration_seconds,
                "output_path": chapter.output_path,
            }
            for chapter in chapter_results
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _emit_progress(progress_callback, "Hoan tat sinh audiobook EPUB.", total_chapters, total_chapters)
    return AudiobookSynthesisResult(
        source_epub=source_epub,
        output_dir=str(job_dir),
        full_audio_path=str(full_audio_path),
        metadata_path=str(metadata_path),
        chapter_results=chapter_results,
        output_format=output_format,
    )
