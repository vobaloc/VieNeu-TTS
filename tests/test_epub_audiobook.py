from pathlib import Path
import json

import numpy as np

import apps.epub_audiobook as epub_module


class _DummyNormalizer:
    def normalize(self, text: str) -> str:
        return text


class _PanicLikeException(BaseException):
    pass


class _FlakyNormalizer:
    def normalize(self, text: str) -> str:
        if "PANIC_SEGMENT" in text:
            raise _PanicLikeException("BacktrackLimitExceeded")
        return text


class _DummyTTS:
    def get_preset_voice(self, voice_name=None):
        return {"codes": np.array([1, 2, 3]), "text": "xin chao"}

    def infer_batch(self, texts, **kwargs):
        return [np.ones(1200, dtype=np.float32) for _ in texts]

    def infer(self, text, **kwargs):
        return np.ones(1200, dtype=np.float32)


class _CustomRefOnlyTTS:
    def infer_batch(self, texts, **kwargs):
        return [np.ones(1200, dtype=np.float32) for _ in texts]

    def infer(self, text, **kwargs):
        return np.ones(1200, dtype=np.float32)


def test_synthesize_epub_to_audiobook(monkeypatch, tmp_path: Path):
    sample_text = "CHAPTER 1\nNoi dung chuong 1.\n\nCHAPTER 2\nNoi dung chuong 2."

    monkeypatch.setattr(epub_module, "extract_epub_text", lambda *_args, **_kwargs: sample_text)
    monkeypatch.setattr(epub_module, "Normalizer", _DummyNormalizer)

    result = epub_module.synthesize_epub_to_audiobook(
        tts=_DummyTTS(),
        epub_path=str(tmp_path / "fake.epub"),
        voice_name="demo",
        output_dir=str(tmp_path),
        chunk_silence_s=0.01,
        chapter_silence_s=0.02,
    )

    assert Path(result.full_audio_path).exists()
    assert Path(result.metadata_path).exists()
    assert len(result.chapter_results) == 2
    assert all(Path(ch.output_path).exists() for ch in result.chapter_results)


def test_synthesize_epub_to_audiobook_mp3(monkeypatch, tmp_path: Path):
    sample_text = "CHAPTER 1\nNoi dung chuong 1."

    monkeypatch.setattr(epub_module, "extract_epub_text", lambda *_args, **_kwargs: sample_text)
    monkeypatch.setattr(epub_module, "Normalizer", _DummyNormalizer)

    def _fake_convert(wav_path: Path, mp3_path: Path, bitrate_kbps: int):
        assert wav_path.exists()
        assert bitrate_kbps == 128
        mp3_path.write_bytes(b"fake-mp3")

    monkeypatch.setattr(epub_module, "_convert_wav_to_mp3", _fake_convert)

    result = epub_module.synthesize_epub_to_audiobook(
        tts=_DummyTTS(),
        epub_path=str(tmp_path / "fake.epub"),
        voice_name="demo",
        output_dir=str(tmp_path),
        output_format="mp3",
        mp3_bitrate_kbps=128,
    )

    assert result.output_format == "mp3"
    assert result.full_audio_path.endswith(".mp3")
    assert Path(result.full_audio_path).exists()
    assert all(ch.output_path.endswith(".mp3") for ch in result.chapter_results)

    metadata = json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))
    assert metadata["output_format"] == "mp3"


def test_synthesize_epub_to_audiobook_handles_normalizer_panic(monkeypatch, tmp_path: Path):
    sample_text = "CHAPTER 1\nNoi dung binh thuong.\n\nPANIC_SEGMENT PANIC_SEGMENT PANIC_SEGMENT"

    monkeypatch.setattr(epub_module, "extract_epub_text", lambda *_args, **_kwargs: sample_text)
    monkeypatch.setattr(epub_module, "Normalizer", _FlakyNormalizer)

    result = epub_module.synthesize_epub_to_audiobook(
        tts=_DummyTTS(),
        epub_path=str(tmp_path / "fake.epub"),
        voice_name="demo",
        output_dir=str(tmp_path),
    )

    assert Path(result.full_audio_path).exists()
    assert len(result.chapter_results) >= 1


def test_synthesize_epub_emits_chapter_callback(monkeypatch, tmp_path: Path):
    sample_text = "CHAPTER 1\nNoi dung A.\n\nCHAPTER 2\nNoi dung B."

    monkeypatch.setattr(epub_module, "extract_epub_text", lambda *_args, **_kwargs: sample_text)
    monkeypatch.setattr(epub_module, "Normalizer", _DummyNormalizer)

    seen = []

    def _chapter_callback(chapter_result):
        seen.append((chapter_result.index, chapter_result.title, chapter_result.output_path))

    result = epub_module.synthesize_epub_to_audiobook(
        tts=_DummyTTS(),
        epub_path=str(tmp_path / "fake.epub"),
        voice_name="demo",
        output_dir=str(tmp_path),
        chapter_callback=_chapter_callback,
    )

    assert len(seen) == len(result.chapter_results) == 2
    assert all(Path(item[2]).exists() for item in seen)


def test_synthesize_epub_to_audiobook_with_custom_reference(monkeypatch, tmp_path: Path):
    sample_text = "CHAPTER 1\nNoi dung clone voice."

    monkeypatch.setattr(epub_module, "extract_epub_text", lambda *_args, **_kwargs: sample_text)
    monkeypatch.setattr(epub_module, "Normalizer", _DummyNormalizer)

    result = epub_module.synthesize_epub_to_audiobook(
        tts=_CustomRefOnlyTTS(),
        epub_path=str(tmp_path / "fake.epub"),
        voice_name=None,
        ref_codes=np.array([9, 9, 9]),
        ref_text="noi dung mau",
        output_dir=str(tmp_path),
    )

    assert Path(result.full_audio_path).exists()
    assert len(result.chapter_results) == 1

    metadata = json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))
    assert metadata["reference_mode"] == "custom"
