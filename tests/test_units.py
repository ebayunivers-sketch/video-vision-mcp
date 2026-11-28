"""Unit tests — offline, no ffmpeg / network / whisper / cloud SDKs required."""

from __future__ import annotations

import os
import time

from video_vision_mcp.backends.base import (
    AnalysisResult,
    Frame,
    TranscriptSegment,
    _fmt_ts,
)
from video_vision_mcp.backends.tier1_local import _is_silence
from video_vision_mcp.cache import Cache, file_hash
from video_vision_mcp.config import Config
from video_vision_mcp.sources.url_loader import _needs_yt_dlp
from video_vision_mcp import privacy


def test_fmt_ts():
    assert _fmt_ts(5) == "00:05"
    assert _fmt_ts(65) == "01:05"
    assert _fmt_ts(3665) == "01:01:05"


def test_is_silence():
    assert _is_silence("[BLANK_AUDIO]")
    assert _is_silence("  [ Silence ] ")
    assert _is_silence("")
    assert not _is_silence("hello world")


def test_file_hash_is_deterministic(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello world")
    assert file_hash(f) == file_hash(f)
    g = tmp_path / "b.bin"
    g.write_bytes(b"hello world!")
    assert file_hash(f) != file_hash(g)


def test_cache_round_trip_and_backend_isolation(tmp_path):
    cache = Cache(tmp_path)
    result = AnalysisResult(
        source="file:x.mp4", backend="tier1-local", duration=10.0,
        width=100, height=50, has_audio=True,
    )
    result.frames = [Frame(0.0, b"\xff\xd8jpeg-a"), Frame(1.0, b"\xff\xd8jpeg-b")]
    result.segments = [TranscriptSegment(0.0, 1.0, "hi there")]
    result.transcript_text = "hi there"

    cache.save("deadbeef", result)
    loaded = cache.load("deadbeef", "tier1-local")

    assert loaded is not None
    assert (loaded.duration, loaded.width, loaded.height) == (10.0, 100, 50)
    assert len(loaded.frames) == 2
    assert loaded.frames[0].image_bytes == b"\xff\xd8jpeg-a"
    assert loaded.segments[0].text == "hi there"

    index = cache.read_index()
    assert index and index[0]["backend"] == "tier1-local" and index[0]["has_speech"]

    # Same hash, different backend → cached separately (must miss).
    assert cache.load("deadbeef", "tier3-gemini") is None


def test_cache_ttl_prunes_and_skips(tmp_path):
    cache = Cache(tmp_path, ttl_seconds=3600)
    result = AnalysisResult(source="s", backend="tier1-local")
    result.frames = [Frame(0.0, b"x")]
    cache.save("h", result)
    assert cache.load("h", "tier1-local") is not None      # fresh → hit

    # Backdate the entry 2h → older than 1h TTL.
    rj = tmp_path / "tier1-local" / "h" / "result.json"
    old = time.time() - 7200
    os.utime(rj, (old, old))

    # Lazy expiry on read: miss + entry deleted.
    assert cache.load("h", "tier1-local") is None
    assert not (tmp_path / "tier1-local" / "h").exists()

    # Startup prune also clears backdated entries.
    result2 = AnalysisResult(source="s", backend="tier1-local")
    result2.frames = [Frame(0.0, b"y")]
    cache.save("h2", result2)
    rj2 = tmp_path / "tier1-local" / "h2" / "result.json"
    os.utime(rj2, (old, old))
    Cache(tmp_path, ttl_seconds=3600)  # prunes on init
    assert not (tmp_path / "tier1-local" / "h2").exists()


def test_cache_ttl_disabled_keeps(tmp_path):
    cache = Cache(tmp_path, ttl_seconds=0)  # disabled
    result = AnalysisResult(source="s", backend="tier1-local")
    cache.save("h", result)
    rj = tmp_path / "tier1-local" / "h" / "result.json"
    os.utime(rj, (time.time() - 999999, time.time() - 999999))
    assert cache.load("h", "tier1-local") is not None  # never expires


def test_to_mcp_content_layout():
    result = AnalysisResult(source="s", backend="tier1-local", duration=2, width=10, height=10, has_audio=True)
    result.frames = [Frame(0.0, b"x")]
    result.segments = [TranscriptSegment(0.0, 1.0, "hello")]
    result.transcript_text = "hello"

    content = result.to_mcp_content()
    types = [c.type for c in content]
    assert types[0] == "text"          # metadata block first
    assert "image" in types            # frame image present
    assert types[-1] == "text"         # transcript last


def test_frame_tools_return_images_once():
    """Frame-returning tools must not also emit structuredContent.

    An inferred output schema makes FastMCP serialize the content list a second
    time as JSON, duplicating every frame's base64 data.
    """
    import asyncio

    from mcp.types import ImageContent, TextContent

    from video_vision_mcp import server

    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    for name in ("analyze_video", "extract_frames_at"):
        assert tools[name].outputSchema is None, name

    result = AnalysisResult(source="s", backend="tier1-local", duration=2, width=10, height=10, has_audio=True)
    result.frames = [Frame(0.0, b"x"), Frame(1.0, b"y")]
    tool = server.mcp._tool_manager.get_tool("analyze_video")
    converted = tool.fn_metadata.convert_result(result.to_mcp_content())
    assert not isinstance(converted, tuple)  # tuple = (content, structuredContent)
    assert sum(isinstance(c, ImageContent) for c in converted) == 2
    assert not any(isinstance(c, TextContent) and "eA==" in c.text for c in converted)  # b64 of b"x"


def test_to_mcp_content_gemini_has_no_frames_block():
    result = AnalysisResult(source="s", backend="tier3-gemini")
    result.gemini_summary = "## Summary\nstuff at 00:12"
    content = result.to_mcp_content()
    assert all(c.type == "text" for c in content)
    assert any("Gemini analysis" in c.text for c in content if c.type == "text")


def test_privacy_warn_once():
    privacy.reset()
    assert privacy.warn_once("tier1-local") is None
    first = privacy.warn_once("tier3-gemini")
    assert first and "Gemini" in first
    assert privacy.warn_once("tier3-gemini") is None  # only once per process
    privacy.reset()
    assert privacy.warn_once("tier3-gemini") is not None


def test_gemini_alias_and_disable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY",
                "VIDEO_MCP_DISABLE_GEMINI", "VIDEO_MCP_ENV"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")  # alias for GEMINI_API_KEY
    cfg = Config.load()
    assert cfg.gemini_api_key == "x"
    assert cfg.select_backend() == "tier3-gemini"
    assert "tier3-gemini" in cfg.available_backends()


def test_needs_yt_dlp():
    assert _needs_yt_dlp("https://youtube.com/watch?v=x")
    assert _needs_yt_dlp("https://www.youtu.be/x")
    assert _needs_yt_dlp("https://loom.com/share/abc")
    assert not _needs_yt_dlp("https://example.com/a.mp4")


def _transcript_pipeline_env(monkeypatch, tmp_path):
    """Pipeline wired to a fake tier-1 video with no audio; frame extraction is counted."""
    from video_vision_mcp import pipeline
    from video_vision_mcp.backends import tier1_local
    from video_vision_mcp.sources.resolver import ResolvedSource

    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "VIDEO_MCP_ENV"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    cfg = Config.load()
    calls = []
    monkeypatch.setattr(pipeline.resolver, "resolve", lambda c, f, u: ResolvedSource(video, "file:v.mp4"))
    monkeypatch.setattr(pipeline.privacy, "warn_once", lambda b: None)
    monkeypatch.setattr(
        tier1_local.ffmpeg_tools, "probe",
        lambda p: {"duration": 4.0, "width": 10, "height": 10, "has_audio": False},
    )

    def fake_build_frames(path, meta, c, interval):
        calls.append(interval)
        return [Frame(0.0, b"x")]

    monkeypatch.setattr(tier1_local, "build_frames", fake_build_frames)
    return pipeline, cfg, Cache(tmp_path / "cache"), calls


def test_transcript_only_skips_frame_extraction(monkeypatch, tmp_path):
    pipeline, cfg, cache, calls = _transcript_pipeline_env(monkeypatch, tmp_path)

    result = pipeline.analyze(cfg, cache, file_path="v.mp4", transcript_only=True)
    assert calls == []
    assert result.frames == []
    header = result.metadata_block(include_frames=False)
    assert "Frames extracted" not in header and "frame sampling" not in header

    # A transcript-only cache entry must never satisfy a request that needs frames.
    full = pipeline.analyze(cfg, cache, file_path="v.mp4")
    assert calls == [cfg.frame_interval_sec]
    assert len(full.frames) == 1


def test_transcript_only_reuses_default_full_analysis(monkeypatch, tmp_path):
    pipeline, cfg, cache, calls = _transcript_pipeline_env(monkeypatch, tmp_path)

    pipeline.analyze(cfg, cache, file_path="v.mp4")  # default interval, with frames
    assert len(calls) == 1
    result = pipeline.analyze(cfg, cache, file_path="v.mp4", transcript_only=True)
    assert len(calls) == 1  # served from the full entry, no new extraction
    header = result.metadata_block(include_frames=False)
    assert "Frames extracted" not in header and "frame sampling" not in header
    assert "served from cache" in header


def test_transcript_tool_has_no_structured_content():
    import asyncio

    from mcp.types import TextContent

    from video_vision_mcp import server

    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert tools["get_video_transcript_only"].outputSchema is None
    tool = server.mcp._tool_manager.get_tool("get_video_transcript_only")
    converted = tool.fn_metadata.convert_result("## Transcript\nhello")
    assert not isinstance(converted, tuple)  # tuple = (content, structuredContent)
    assert [c.text for c in converted if isinstance(c, TextContent)] == ["## Transcript\nhello"]
