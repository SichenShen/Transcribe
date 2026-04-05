#!/usr/bin/env python3
"""
Transcribe media with speaker diarization using mlx-whisper + pyannote.audio.

Example:
    python3 transcribe.py input.mp4 -o transcript.txt -m medium --min-speakers 2 --max-speakers 4
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

try:
    import mlx_whisper
except ImportError:
    print("Error: mlx-whisper is not installed. Run: pip install mlx-whisper")
    sys.exit(1)

try:
    from pyannote.audio import Pipeline
except ImportError:
    print("Error: pyannote.audio is not installed. Run: pip install pyannote.audio")
    sys.exit(1)


CHUNK_SECONDS = 300  # 5-minute chunks to reduce memory spikes


def resolve_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Missing required binary: {name}")
    return path


def run_command(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def extract_audio(ffmpeg: str, input_path: str, output_path: str) -> None:
    run_command(
        [
            ffmpeg,
            "-y",
            "-i",
            input_path,
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            output_path,
        ]
    )


def get_duration(ffprobe: str, audio_path: str) -> float:
    result = run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
    )
    return float(result.stdout.strip())


def extract_chunk(ffmpeg: str, audio_path: str, chunk_path: str, start: float, duration: float) -> None:
    # Re-encode chunk to avoid timestamp issues from stream-copy splitting.
    run_command(
        [
            ffmpeg,
            "-y",
            "-ss",
            str(start),
            "-i",
            audio_path,
            "-t",
            str(duration),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            chunk_path,
        ]
    )


def diarize(
    audio_path: str,
    hf_token: str,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
):
    print("Running speaker diarization...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers
    diarization = pipeline(audio_path, **kwargs)
    return [(turn.start, turn.end, speaker) for turn, _, speaker in diarization.itertracks(yield_label=True)]


def transcribe_chunk(chunk_path: str, model_repo: str, language: Optional[str]):
    kwargs = {"path_or_hf_repo": model_repo, "word_timestamps": False}
    if language:
        kwargs["language"] = language
    result = mlx_whisper.transcribe(chunk_path, **kwargs)
    return [(seg["start"], seg["end"], seg["text"].strip()) for seg in result.get("segments", [])]


def assign_speakers(transcript_segments, diarization_segments):
    labeled = []
    for t_start, t_end, text in transcript_segments:
        overlap_by_speaker = {}
        for d_start, d_end, speaker in diarization_segments:
            overlap = max(0.0, min(t_end, d_end) - max(t_start, d_start))
            if overlap > 0:
                overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap
        best_speaker = max(overlap_by_speaker, key=overlap_by_speaker.get) if overlap_by_speaker else "UNKNOWN"
        labeled.append((t_start, t_end, best_speaker, text))
    return labeled


def format_transcript(labeled_segments, speaker_names: dict[str, str]) -> str:
    lines = []
    current_speaker = None
    current_text: list[str] = []

    for _, _, speaker, text in labeled_segments:
        display = speaker_names.get(speaker, speaker)
        if speaker != current_speaker:
            if current_text:
                lines.append(f"{speaker_names.get(current_speaker, current_speaker)}: {' '.join(current_text)}")
            current_speaker = speaker
            current_text = [text]
        else:
            current_text.append(text)

    if current_text:
        lines.append(f"{speaker_names.get(current_speaker, current_speaker)}: {' '.join(current_text)}")

    return "\n\n".join(lines)


def transcribe(
    input_path: str,
    output_path: Optional[str],
    language: Optional[str],
    model: str,
    speaker_names: dict[str, str],
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> str:
    ffmpeg = resolve_binary("ffmpeg")
    ffprobe = resolve_binary("ffprobe")
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set. Please export HF_TOKEN before running.")

    model_repo = f"mlx-community/whisper-{model}-mlx"

    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path = str(Path(tmp_dir) / "audio.wav")
        extract_audio(ffmpeg, input_path, audio_path)
        duration = get_duration(ffprobe, audio_path)
        total_chunks = int(duration // CHUNK_SECONDS) + (1 if duration % CHUNK_SECONDS > 0 else 0)
        print(f"Duration {duration/60:.1f} min; chunking into {total_chunks} part(s).")

        diarization_segments = diarize(audio_path, hf_token, num_speakers, min_speakers, max_speakers)
        print(f"Diarization segments: {len(diarization_segments)}")

        all_transcript_segments = []
        for i in range(total_chunks):
            start = i * CHUNK_SECONDS
            chunk_duration = min(CHUNK_SECONDS, duration - start)
            chunk_path = str(Path(tmp_dir) / f"chunk_{i:03d}.wav")
            print(f"[{i + 1}/{total_chunks}] Transcribing {start:.1f}s–{start + chunk_duration:.1f}s")
            extract_chunk(ffmpeg, audio_path, chunk_path, start, chunk_duration)
            segs = transcribe_chunk(chunk_path, model_repo, language)
            all_transcript_segments.extend((s + start, e + start, t) for s, e, t in segs)

    labeled = assign_speakers(all_transcript_segments, diarization_segments)
    transcript = format_transcript(labeled, speaker_names)

    if output_path:
        Path(output_path).write_text(transcript, encoding="utf-8")
        print(f"Transcript saved to: {output_path}")
    else:
        print(transcript)
    return transcript


def main():
    parser = argparse.ArgumentParser(description="Transcribe with speaker diarization (Apple Silicon-friendly).")
    parser.add_argument("input", help="Path to audio/video file")
    parser.add_argument("-o", "--output", help="Output text file")
    parser.add_argument("-l", "--language", help="Language code (auto-detect if omitted)")
    parser.add_argument(
        "-m",
        "--model",
        default="medium",
        choices=["tiny", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size",
    )
    parser.add_argument("--num-speakers", type=int, default=None, help="Fixed number of speakers")
    parser.add_argument("--min-speakers", type=int, default=None, help="Minimum speakers for diarization")
    parser.add_argument("--max-speakers", type=int, default=None, help="Maximum speakers for diarization")
    parser.add_argument(
        "-s",
        "--speakers",
        default="Speaker 1,Speaker 2",
        help="Comma-separated display names for SPEAKER_00,SPEAKER_01,...",
    )
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: file not found: {args.input}")
        sys.exit(1)

    if args.num_speakers is not None and (args.min_speakers is not None or args.max_speakers is not None):
        print("Error: use either --num-speakers OR --min-speakers/--max-speakers, not both.")
        sys.exit(1)

    names = [n.strip() for n in args.speakers.split(",")]
    speaker_names = {f"SPEAKER_{i:02d}": name for i, name in enumerate(names)}

    transcribe(
        input_path=args.input,
        output_path=args.output,
        language=args.language,
        model=args.model,
        speaker_names=speaker_names,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )


if __name__ == "__main__":
    main()
