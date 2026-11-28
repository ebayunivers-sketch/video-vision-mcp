
"""video-vision-mcp — FastMCP server exposing video analysis tools to Claude.

Backend selection is automatic (see config.select_backend): Gemini > OpenAI >
Groq > local whisper.cpp, based on which keys are present in the .env.
"""

from __future__ import annotations
import os
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent

from .backends.base import _fmt_ts
from .cache import Cache
from .config import Config
from . import pipeline

INSTRUCTIONS = """\
Analyze a video (local file or URL) as frames + transcript. Standalone: it takes
a ready video, it does not fetch from Jira/Slack/etc.

PROACTIVE USE: whenever the user references a video file or video URL, offer
`analyze_video` without waiting to be explicitly asked to "analyze the video".
If the video lives behind an integration (e.g. a Jira attachment), first obtain
it via that integration — download it to a local file or get a direct URL — then
pass the resulting file_path or url here.

Inputs are mutually exclusive: pass exactly one of file_path / url. Use
`frame_interval` (seconds between frames, default 1.0) to control frame density
when the user wants finer or coarser sampling.
"""

cfg = Config.load()
cache = Cache(cfg.cache_dir, ttl_seconds=cfg.cache_ttl_hours * 3600)
mcp = FastMCP(
    "video-vision-mcp",
    instructions=INSTRUCTIONS,
    host="0.0.0.0",
    port=int(os.getenv("PORT", "8000")),
)


# structured_output=False: with a `list[TextContent | ImageContent]` annotation,
# FastMCP would otherwise infer an output schema and ALSO emit the whole list as
# structuredContent ({"result": [...]}), duplicating every frame's base64 data
# as JSON text and roughly doubling the response size.
@mcp.tool(structured_output=False)
def analyze_video(
    file_path: str | None = None,
    url: str | None = None,
    frame_interval: float | None = None,
    force_refresh: bool = False,
) -> list[TextContent | ImageContent]:
    """Analyze a video into frames + transcript + metadata.

    Provide exactly ONE source:
      - file_path: local path to a video file (already on disk).
      - url: direct/streaming URL (yt-dlp for known sites, HTTP otherwise).

    frame_interval: seconds between sampled frames (default 1.0 = one per second).
    Denser sampling: 0.5 / 0.25 / 0.1; sparser: 2 / 5; or any custom value. The
    total is capped by the frame budget so long/dense videos can't flood context.
    Ignored by the native Gemini backend (it ingests the whole video).

    The backend (local whisper.cpp / OpenAI / Groq / native Gemini) is chosen
    automatically from configured keys and named in the result metadata. Results
    are cached per (file-hash, backend, frame_interval); pass force_refresh=true
    to recompute.
    """
    result = pipeline.analyze(
        cfg, cache, file_path=file_path, url=url,
        frame_interval=frame_interval, force_refresh=force_refresh,
    )
    return result.to_mcp_content(include_frames=True)


# structured_output=False: a `str` return would otherwise be echoed a second time
# as structuredContent ({"result": "..."}).
@mcp.tool(structured_output=False)
def get_video_transcript_only(
    file_path: str | None = None,
    url: str | None = None,
    force_refresh: bool = False,
) -> str:
    """Fast path: return only the transcript text (no frame images).

    Same inputs and backend selection as analyze_video. With the Gemini backend,
    returns Gemini's analysis text instead of a plain transcript.
    """
    result = pipeline.analyze(
        cfg, cache, file_path=file_path, url=url, force_refresh=force_refresh,
        transcript_only=True,
    )
    header = result.metadata_block(include_frames=False)
    if result.gemini_summary is not None:
        return f"{header}\n\n## Gemini analysis\n{result.gemini_summary}"
    return f"{header}\n\n{result.transcript_block()}"


@mcp.tool(structured_output=False)  # see analyze_video: avoids duplicate base64 frames
def extract_frames_at(
    timestamps: list[str],
    file_path: str | None = None,
    url: str | None = None,
) -> list[TextContent | ImageContent]:
    """Extract frames at specific timestamps.

    timestamps accepts seconds ("12", "12.5") or "MM:SS" / "HH:MM:SS".
    Tier 1/2 return real frame images; with the Gemini backend you get a textual
    description of those moments instead (no local frame cutting).
    """
    seconds = [pipeline.parse_timestamp(t) for t in timestamps]
    resolved, frames, gemini_text = pipeline.frames_at(
        cfg, timestamps=seconds, file_path=file_path, url=url,
    )
    if gemini_text is not None:
        return [TextContent(type="text", text=f"## Frames @ {', '.join(timestamps)} (Gemini)\n{gemini_text}")]
    out: list[TextContent | ImageContent] = [
        TextContent(type="text", text=f"## Frames from {resolved.label}")
    ]
    for fr in frames:
        out.append(TextContent(type="text", text=f"### Frame @ {_fmt_ts(fr.timestamp)}"))
        out.append(fr.to_image_content())
    return out


@mcp.tool()
def list_recent_analyses() -> str:
    """List previously analyzed videos from the cache, with the backend used for each."""
    index = sorted(cache.read_index(), key=lambda e: e.get("analyzed_at", 0), reverse=True)
    if not index:
        return "No analyses cached yet."
    lines = ["## Recent analyses", "", "| When (UTC) | Backend | Interval | Source | Duration | Speech | Frames |", "|---|---|---|---|---|---|---|"]
    for e in index:
        when = datetime.fromtimestamp(e.get("analyzed_at", 0), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        dur = _fmt_ts(e["duration"]) if e.get("duration") else "—"
        variant = e.get("variant", "")
        interval = f"{variant[1:]}s" if variant.startswith("i") else "—"
        lines.append(
            f"| {when} | {e['backend']} | {interval} | {e['source']} | {dur} | "
            f"{'yes' if e.get('has_speech') else 'no'} | {e.get('frames', 0)} |"
        )
    return "\n".join(lines)




def main() -> None:
    """Run locally with stdio or remotely with Streamable HTTP."""
    transport = os.getenv("MCP_TRANSPORT", "stdio")

    if transport == "http":
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()



