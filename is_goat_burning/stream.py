"""Provides the core video streaming and processing pipeline.

This module replaces the previous `vidgear`-based implementation with a more
direct pipeline using `yt-dlp` to resolve stream URLs and `OpenCV` for
frame grabbing and processing.
"""

import asyncio
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import re
import shutil
import time
from typing import Literal

import cv2
import numpy as np
import yt_dlp
from yt_dlp.utils import DownloadError

from is_goat_burning.config import settings
from is_goat_burning.logger import get_logger
from is_goat_burning.stream_recording.save_stream_to_file import AsyncVideoChunkSaver
from is_goat_burning.stream_recording.strategies import SegmentsBufferStrategy

logger = get_logger("Stream")

_URL_PATTERN = re.compile(r"[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)


class _YtDlpLogger:
    """Adapter handing yt-dlp's own messages to the app logger.

    yt-dlp calls ``debug/info/warning/error`` on the ``logger`` option instead of writing to stderr. Everything is
    forwarded at DEBUG (a failed resolve is reported once by the caller) with URLs masked, since messages may carry
    googlevideo URLs with tokens.
    """

    def _forward(self, msg: object) -> None:
        logger.debug("yt-dlp: %s", _URL_PATTERN.sub("<url>", str(msg)))

    debug = info = warning = error = _forward


# --- Constants ---
Backend = Literal["cpu", "cuda", "opencl"]
#: How long `VideoStreamer.stop()` waits for the capture release queued behind an in-flight read (#201).
_RELEASE_TIMEOUT_SECONDS = 5.0
#: Interval between polling the segment ring for newly finished `.ts` segments in `keyframes` mode (#157).
_SEGMENT_POLL_INTERVAL_SECONDS = 0.25


def _is_segments_keyframes_enabled() -> bool:
    """Returns True when detection should decode frame 0 of completed segments instead of opening the stream."""
    return (
        bool(settings.video.save_video_chunks)
        and settings.video.buffer_mode == "segments"
        and settings.video.segments_decode_mode == "keyframes"
    )


def _decode_segment_frame0(path: Path) -> tuple[np.ndarray | None, float]:
    """Decodes frame 0 and reads the FPS of a completed ``.ts`` ring segment (#157)."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            return None, 0.0
        grabbed, frame = cap.read()
        if not grabbed or frame is None:
            return None, 0.0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return frame, fps
    finally:
        cap.release()


def _snapshot_ring_mtimes(ring_dir: Path) -> dict[str, int]:
    """Records ``{filename: st_mtime_ns}`` for segments already in ``ring_dir`` before this session starts."""
    if not ring_dir.is_dir():
        return {}
    snapshot: dict[str, int] = {}
    for path in ring_dir.glob(SegmentsBufferStrategy.SEGMENT_GLOB):
        try:
            snapshot[path.name] = path.stat().st_mtime_ns
        except OSError:
            continue
    return snapshot


class YouTubeStream:
    """Resolves a YouTube URL to a direct, playable video stream URL."""

    def __init__(self, url: str) -> None:
        """Initializes the YouTubeStream resolver.

        Args:
            url: The public URL of the YouTube video or live stream.
        """
        self.url = url
        self.ytdlp_options = {
            "format": settings.ytdlp_format,
            "quiet": True,
            "logger": _YtDlpLogger(),
        }

    async def resolve_url(self) -> str:
        """Resolves the YouTube URL to a direct, playable video stream URL.

        This method uses a two-tier approach. It first tries the user-defined
        format. If that fails, it falls back to the "best" format to maximize
        the chance of success.

        Returns:
            The direct URL to the video stream.

        Raises:
            ValueError: If the stream URL cannot be resolved even with fallbacks.
        """
        try:
            # First attempt with the configured format
            info = await self._get_stream_info(self.ytdlp_options)
            logger.info(f"Successfully resolved stream URL for {self.url} with preferred format.")
            return info["url"]
        except DownloadError as e:
            # Check if the error is a format availability issue
            if "Requested format is not available" in str(e):
                logger.warning(
                    f"Preferred format '{settings.ytdlp_format}' not available. Attempting to fall back to 'best' format."
                )
                try:
                    # Second attempt with the fallback format
                    fallback_options = self.ytdlp_options.copy()
                    fallback_options["format"] = "best"
                    info = await self._get_stream_info(fallback_options)
                    logger.info(f"Successfully resolved stream URL for {self.url} with fallback format.")
                    return info["url"]
                except DownloadError as fallback_e:
                    logger.debug(f"Fallback format also failed for {self.url}: {fallback_e}")  # reported once by the caller
                    raise ValueError("Failed to resolve stream URL.") from fallback_e
            else:
                # The error was not about format, so re-raise
                logger.debug(f"Failed to resolve stream URL for {self.url}: {e}")  # reported once by the caller
                raise ValueError("Failed to resolve stream URL.") from e

    async def _get_stream_info(self, opts: dict) -> dict:
        """A helper to extract stream info using specified yt-dlp options."""
        loop = asyncio.get_running_loop()
        extractor = partial(yt_dlp.YoutubeDL, opts)
        with await loop.run_in_executor(None, extractor) as ydl:
            info = await loop.run_in_executor(None, ydl.extract_info, self.url, False)
            if not info or "url" not in info:
                raise ValueError("Could not extract stream URL from metadata.")
            return info


class VideoStreamer:
    """Opens a video stream and yields frames asynchronously.

    This class should be instantiated via the `create` async factory method.

    Attributes:
        url (str): The direct video stream URL.
        cap (cv2.VideoCapture | None): The underlying OpenCV VideoCapture object, or None in segment-keyframes mode.
        video_saver (AsyncVideoChunkSaver): The instance for saving video chunks.
        backend (Backend): The determined processing backend ("cpu", "cuda", "opencl").
        framerate (float): The framerate of the stream.
        frame_shape (tuple[int, int]): The (width, height) of the video frames.
    """

    uses_segment_keyframes: bool = False

    def __init__(
        self,
        url: str,
        cap: cv2.VideoCapture | None,
        event_queue: asyncio.Queue[str] | None = None,
        *,
        start_saver: bool = True,
    ) -> None:
        """Initializes the VideoStreamer. Private, use `create`.

        Args:
            url: The direct, playable video stream URL.
            cap: An opened `cv2.VideoCapture` instance, or None in segment-keyframes mode.
            event_queue: An optional shared queue onto which the video saver
                publishes the paths of saved chunks for event-driven actions.
            start_saver: Whether to start `video_saver` immediately. `create()` delays this
                in `keyframes` mode so the ring directory is snapshotted first.
        """
        self.url = url
        self.cap = cap
        if cap is not None:
            self.framerate = self.cap.get(cv2.CAP_PROP_FPS) or settings.default_framerate
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.frame_shape = (width, height)
        else:
            self.framerate = settings.default_framerate
            self.frame_shape = (0, 0)
        self._running = False
        self._stopped = False
        self._initial_frame: np.ndarray | None = None
        self._seen_segment_mtimes: dict[str, int] = {}
        #: Single worker running every blocking call on `cap` or segment captures, so `release()` never overlaps (#201).
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-capture")
        #: True when frames need not be archived from decoded video, so only analysed frames are decoded (`grab()`).
        self.skips_decode: bool = bool(settings.video.save_video_chunks) and settings.video.buffer_mode == "segments"
        #: True when `keyframes` mode decodes frame 0 of each newly completed `.ts` segment from the archiver ring (#157).
        self.uses_segment_keyframes: bool = _is_segments_keyframes_enabled()

        # Determine backend
        self.backend: Backend = "cpu"
        if settings.cuda:
            self.backend = "cuda"
        elif settings.open_cl:
            self.backend = "opencl"

        # Initialize video saver
        self.video_saver = AsyncVideoChunkSaver(
            fps=self.framerate,
            enabled=settings.video.save_video_chunks,
            output_dir=settings.video.video_output_directory,
            chunk_length_seconds=settings.video.video_chunk_length_seconds,
            max_chunks=settings.video.max_video_chunks,
            chunks_to_keep_after_fire=settings.video.chunks_to_keep_after_fire,
            event_queue=event_queue,
            source_url=url,
        )
        if start_saver:
            self.video_saver.start()
        logger.info(f"VideoStreamer initialized for backend '{self.backend}' at {self.framerate} FPS.")

    @classmethod
    async def create(cls, url: str, event_queue: asyncio.Queue[str] | None = None) -> VideoStreamer:
        """Creates and asynchronously initializes a VideoStreamer instance.

        This factory method runs the blocking `cv2.VideoCapture` operation in
        a separate thread to avoid stalling the event loop.

        Args:
            url: The direct, playable video stream URL.
            event_queue: An optional shared queue onto which the video saver
                publishes the paths of saved chunks for event-driven actions.

        Returns:
            A fully initialized VideoStreamer instance.

        Raises:
            RuntimeError: If the video stream cannot be opened.
        """
        loop = asyncio.get_running_loop()
        if _is_segments_keyframes_enabled():
            if shutil.which("ffmpeg") is None:
                raise RuntimeError("Could not open video stream: ffmpeg is required for segments keyframes mode.")
            streamer = cls(url=url, cap=None, event_queue=event_queue, start_saver=False)
            strategy = getattr(streamer.video_saver, "strategy", None)
            if not isinstance(strategy, SegmentsBufferStrategy):
                await streamer.stop()
                raise RuntimeError("Could not open video stream: segments strategy is not active.")
            try:
                streamer._seen_segment_mtimes = await loop.run_in_executor(
                    streamer._executor, _snapshot_ring_mtimes, strategy.ring_dir
                )
                streamer.video_saver.start()
                await streamer._wait_for_first_segment_frame(loop, strategy)
            except BaseException:
                await asyncio.shield(streamer.stop())
                raise
            logger.info(
                "Segments keyframes decode mode active: analysing frame 0 of each completed segment "
                "(CHECKS_PER_SECOND is ignored)."
            )
            return streamer

        # Run the blocking VideoCapture call in an executor
        cap = await loop.run_in_executor(None, cv2.VideoCapture, url, cv2.CAP_FFMPEG)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream at {url}")

        return cls(url=url, cap=cap, event_queue=event_queue)

    def _process_frame(self, frame: np.ndarray) -> np.ndarray | cv2.UMat | cv2.cuda.GpuMat:
        """Prepares a raw frame for the selected processing backend.

        - For CUDA, uploads the frame to the GPU.
        - For OpenCL, converts the frame to a UMat.
        - For CPU, returns the frame as is.

        Args:
            frame: The raw NumPy ndarray frame from the video capture.

        Returns:
            The frame in the format expected by the corresponding FireDetector.
        """
        if self.backend == "cuda":
            gpu_frame = cv2.cuda.GpuMat()
            gpu_frame.upload(frame)
            return gpu_frame
        if self.backend == "opencl":
            return cv2.UMat(frame)
        return frame

    async def frames(self, every: int = 1) -> AsyncGenerator[np.ndarray | cv2.UMat | cv2.cuda.GpuMat]:
        """An async generator that yields processed frames from the stream.

        This is the main loop that reads from the camera, queues the raw frame
        for saving, processes it for the target backend, and yields it.

        Args:
            every: Only when `skips_decode` is set: decode and yield one frame out of `every` (the others are only
                `grab()`bed, which costs about half as much as a full `read()`). Ignored otherwise.
        """
        loop = asyncio.get_running_loop()
        self._running = True
        if self.uses_segment_keyframes:
            async for frame in self._segment_keyframe_frames(loop):
                yield frame
            return
        if self.skips_decode and every > 1:
            async for frame in self._sampled_frames(loop, every):
                yield frame
            return
        assert self.cap is not None
        while self._running:
            # Run the blocking cap.read() in an executor
            grabbed, frame = await loop.run_in_executor(self._executor, self.cap.read)

            if not grabbed:
                logger.warning("Stream ended or frame could not be grabbed.")
                break

            # Queue the raw frame for the video saver
            self.video_saver(frame)

            # Process and yield the frame for the detector
            processed_frame = self._process_frame(frame)
            yield processed_frame

    def _poll_new_completed_segments(self, strategy: SegmentsBufferStrategy) -> list[tuple[int, Path]]:
        """Returns newly completed ring segments sorted oldest-first by nanosecond mtime."""
        fresh: list[tuple[int, Path]] = []
        for _, path in strategy.completed_segments():
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                continue
            if mtime_ns > self._seen_segment_mtimes.get(path.name, -1):
                fresh.append((mtime_ns, path))
        fresh.sort()
        return fresh

    def _record_seen_segments(self, new_segments: list[tuple[int, Path]]) -> None:
        """Marks completed segments as processed by ``(filename, mtime_ns)``."""
        for mtime_ns, path in new_segments:
            self._seen_segment_mtimes[path.name] = mtime_ns

    async def _wait_for_first_segment_frame(self, loop: asyncio.AbstractEventLoop, strategy: SegmentsBufferStrategy) -> None:
        """Waits up to ``stream_inactivity_timeout`` for the first completed segment and decodes frame 0."""
        deadline = time.monotonic() + settings.stream_inactivity_timeout
        while True:
            new_segments = await loop.run_in_executor(self._executor, self._poll_new_completed_segments, strategy)
            if new_segments:
                self._record_seen_segments(new_segments)
                latest_path = new_segments[-1][1]
                frame, fps = await loop.run_in_executor(self._executor, _decode_segment_frame0, latest_path)
                if frame is not None:
                    self.frame_shape = (frame.shape[1], frame.shape[0])
                    self.framerate = fps or settings.default_framerate
                    self._initial_frame = frame
                    return
                logger.warning(f"Failed to decode frame 0 from initial segment {latest_path.name}.")
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Could not open video stream: no completed segment within {settings.stream_inactivity_timeout}s."
                )
            remaining = deadline - time.monotonic()
            await asyncio.sleep(min(_SEGMENT_POLL_INTERVAL_SECONDS, max(0.0, remaining)))

    async def _segment_keyframe_frames(
        self, loop: asyncio.AbstractEventLoop
    ) -> AsyncGenerator[np.ndarray | cv2.UMat | cv2.cuda.GpuMat]:
        """Yields frame 0 of each newly completed ring segment (archiving is done by ffmpeg)."""
        if self._initial_frame is not None:
            initial_frame, self._initial_frame = self._initial_frame, None
            yield self._process_frame(initial_frame)

        strategy = getattr(self.video_saver, "strategy", None)
        if not isinstance(strategy, SegmentsBufferStrategy):
            return

        last_activity = time.monotonic()
        timeout = settings.stream_inactivity_timeout
        while self._running:
            new_segments = await loop.run_in_executor(self._executor, self._poll_new_completed_segments, strategy)
            if new_segments:
                self._record_seen_segments(new_segments)
                if len(new_segments) > 1:
                    logger.debug(
                        f"Skipped {len(new_segments) - 1} older completed segment(s); decoding newest segment "
                        f"{new_segments[-1][1].name}."
                    )
                latest_path = new_segments[-1][1]
                frame, _ = await loop.run_in_executor(self._executor, _decode_segment_frame0, latest_path)
                if frame is not None:
                    last_activity = time.monotonic()
                    yield self._process_frame(frame)
                    continue
                logger.warning(f"Failed to decode frame 0 from segment {latest_path.name}; skipping.")
            if time.monotonic() - last_activity >= timeout:
                logger.warning(f"No new completed segment within {timeout}s; stopping stream for reconnect.")
                break
            await asyncio.sleep(_SEGMENT_POLL_INTERVAL_SECONDS)

    def _grab_and_maybe_retrieve(self, decode: bool) -> tuple[bool, np.ndarray | None]:
        """Grabs the next frame and decodes it only when `decode` is set (runs in a worker thread)."""
        assert self.cap is not None
        if not self.cap.grab():
            return False, None
        if not decode:
            return True, None
        return self.cap.retrieve()

    async def _sampled_frames(
        self, loop: asyncio.AbstractEventLoop, every: int
    ) -> AsyncGenerator[np.ndarray | cv2.UMat | cv2.cuda.GpuMat]:
        """Yields one decoded frame out of `every`; the rest are only grabbed (archiving is done by ffmpeg)."""
        index = 0
        while self._running:
            decode = index % every == 0
            index += 1
            grabbed, frame = await loop.run_in_executor(self._executor, self._grab_and_maybe_retrieve, decode)
            if not grabbed:
                logger.warning("Stream ended or frame could not be grabbed.")
                break
            if decode and frame is not None:
                yield self._process_frame(frame)

    async def stop(self) -> None:
        """Stops the frame grabbing loop and cleans up resources. Idempotent.

        The capture is released on its own worker thread, i.e. only after a read still in flight there (its awaiting
        task may already be cancelled) returns: releasing under a running read crashes OpenCV/FFmpeg (#201). If that
        read stays blocked past `_RELEASE_TIMEOUT_SECONDS`, the release is left queued on the worker and the
        shutdown continues.
        """
        logger.info("Stopping video stream...")
        self._running = False
        if not self._stopped:
            self._stopped = True
            if self.cap is not None:
                release = asyncio.wrap_future(self._executor.submit(self.cap.release))
                try:
                    # shield: neither the timeout nor a cancellation may drop the queued release.
                    await asyncio.wait_for(asyncio.shield(release), _RELEASE_TIMEOUT_SECONDS)
                except TimeoutError:
                    logger.warning(
                        f"Video capture read still blocked after {_RELEASE_TIMEOUT_SECONDS:g} s; "
                        "capture release deferred to its worker thread."
                    )
                finally:
                    self._executor.shutdown(wait=False)
            else:
                self._executor.shutdown(wait=False)
        await self.video_saver.stop()
        logger.info("Video stream stopped.")
