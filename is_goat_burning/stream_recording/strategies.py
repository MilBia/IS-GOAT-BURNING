"""Defines the buffering strategies for the AsyncVideoChunkSaver.

This module implements the Strategy design pattern for video buffering. It provides
an abstract base class, `BufferStrategy`, and concrete implementations for
different buffering methods, such as writing to disk continuously
(`DiskBufferStrategy`) or holding frames in memory until an event
(`MemoryBufferStrategy`).
"""

from abc import ABC
from abc import abstractmethod
import asyncio
from collections import deque
import contextlib
from datetime import datetime
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import TYPE_CHECKING
from typing import ClassVar

import cv2
import numpy as np

from is_goat_burning.config import settings
from is_goat_burning.logger import get_logger

if TYPE_CHECKING:
    from is_goat_burning.stream_recording.save_stream_to_file import AsyncVideoChunkSaver


logger = get_logger("BufferStrategy")


class BufferStrategy(ABC):
    """Abstract base class defining the interface for a video buffer strategy."""

    #: True when the strategy records the post-fire video itself (the saver then skips its frame-queue based recording).
    records_post_fire: ClassVar[bool] = False

    def __init__(self, context: AsyncVideoChunkSaver) -> None:
        """Initializes the strategy with a reference to its context.

        Args:
            context: The AsyncVideoChunkSaver instance that uses this strategy.
        """
        self.context = context
        self._main_task: asyncio.Task[None] | None = None

    @abstractmethod
    def add_frame(self, frame: np.ndarray) -> None:
        """Adds a frame to the buffer or processing queue.

        Args:
            frame: The video frame to be processed.
        """
        ...

    @abstractmethod
    async def _run_main_loop(self) -> None:
        """The core logic loop for the strategy (e.g., writing frames or waiting for events)."""
        ...

    @abstractmethod
    async def handle_fire_event(self, event_dir: str) -> None:
        """Orchestrates the archiving of pre-fire and post-fire chunks.

        Args:
            event_dir: The directory where event-related videos should be saved.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Resets the strategy's internal state after a fire event is handled."""
        ...

    async def start(self) -> None:
        """Starts the strategy's main processing loop as a background task."""
        if self._main_task is None or self._main_task.done():
            self._main_task = asyncio.create_task(self._run_main_loop())

    async def stop(self) -> None:
        """Stops the strategy's main processing loop."""
        if self._main_task and not self._main_task.done():
            self._main_task.cancel()
            try:
                await self._main_task
            except asyncio.CancelledError:
                logger.debug("Strategy main task successfully cancelled.")


class DiskBufferStrategy(BufferStrategy):
    """A strategy that continuously writes incoming frames to disk chunks."""

    async def stop(self) -> None:
        """Stops the strategy's main processing loop gracefully, ensuring all frames are written."""
        if self._main_task and not self._main_task.done():
            # Use a sentinel value to ensure the queue is drained before stopping.
            await self.context.frame_queue.put(None)
            # Wait for the task to finish processing the queue.
            await self._main_task

    def add_frame(self, frame: np.ndarray) -> None:
        """Puts a raw frame onto the asynchronous queue to be written to disk.

        Args:
            frame: The video frame to be queued.
        """
        try:
            self.context.frame_queue.put_nowait(frame)
        except asyncio.QueueFull:
            logger.warning("Frame queue is full, dropping a frame.")

    def reset(self) -> None:
        """Resets the pre-fire buffer and safely drains the frame queue."""
        if self.context.pre_fire_buffer is not None:
            self.context.pre_fire_buffer.clear()
        self.context._drain_frame_queue()

    async def handle_fire_event(self, event_dir: str) -> None:
        """Handles the fire event for 'disk' buffering mode.

        This method archives the already saved chunks that were captured before
        the fire started and finalizes the chunk that was active during the fire
        detection.

        Args:
            event_dir: The destination directory for the archived videos.
        """
        # Archive all chunks currently in the buffer except the active one.
        if self.context.pre_fire_buffer is not None:
            cold_chunks = list(self.context.pre_fire_buffer)[:-1]
            logger.info(f"Queueing {len(cold_chunks)} pre-fire chunks for archiving.")
            for path in cold_chunks:
                try:
                    self.context.archive_queue.put_nowait((path, event_dir))
                except asyncio.QueueFull:
                    logger.error(f"Archive queue is full. Failed to queue chunk for archiving {path}.")

        await self.context._finalize_active_chunk_async(event_dir)

    async def _handle_fire_signal(self) -> None:
        """Checks for and handles the fire detection signal."""
        if self.context.signal_handler.is_fire_detected() and not self.context._fire_handling_lock.locked():
            async with self.context._fire_handling_lock:
                if self.context.signal_handler.is_fire_detected():
                    try:
                        await self.context._handle_fire_event_async()
                        logger.debug("Disk strategy fire event handling completed successfully.")
                    except asyncio.CancelledError:
                        raise
                    except (OSError, shutil.Error, cv2.error):  # fmt: skip
                        logger.exception("Unexpected but recoverable error during disk strategy fire event handling.")
                    finally:
                        self.context.reset_after_fire()

    async def _run_main_loop(self) -> None:
        """The main consumer task that writes frames from the queue to disk."""
        loop = asyncio.get_running_loop()
        try:
            while True:
                await self._handle_fire_signal()
                try:
                    frame = await asyncio.wait_for(
                        self.context.frame_queue.get(), timeout=self.context.FRAME_QUEUE_POLL_TIMEOUT
                    )
                    if frame is None:  # Sentinel for graceful stop
                        break

                    frames = [frame]
                    # Try to fetch more frames to process in a batch
                    while not self.context.frame_queue.empty() and len(frames) < self.context.FRAME_WRITE_BATCH_SIZE:
                        try:
                            next_frame = self.context.frame_queue.get_nowait()
                            if next_frame is None:
                                # Process collected frames before stopping
                                await loop.run_in_executor(None, self.context._write_frames_blocking, frames)
                                return
                            frames.append(next_frame)
                        except asyncio.QueueEmpty:
                            break

                    await loop.run_in_executor(None, self.context._write_frames_blocking, frames)
                except TimeoutError:
                    continue
                except asyncio.CancelledError:
                    logger.info("Disk strategy writer task cancelled during frame wait.")
                    raise
                except (OSError, cv2.error):  # fmt: skip
                    logger.exception("Error in disk strategy writer task, but will continue running.")
        except asyncio.CancelledError:
            logger.info("Disk strategy main loop was cancelled.")
            raise
        finally:
            self.context._release_writer()


class MemoryBufferStrategy(BufferStrategy):
    """A strategy that holds recent frames in memory and writes them to disk only on a fire event."""

    JPEG_ENCODING_FORMAT: ClassVar[str] = ".jpg"

    def __init__(self, context: AsyncVideoChunkSaver) -> None:
        """Initializes the memory buffer strategy.

        Args:
            context: The AsyncVideoChunkSaver instance that uses this strategy.
        """
        super().__init__(context)
        buffer_size = int(settings.video.memory_buffer_seconds * self.context.fps)
        self.memory_buffer: deque[bytes] = deque(maxlen=buffer_size)
        self._is_post_fire_recording: bool = False
        logger.info(f"Memory buffer initialized with a capacity for {buffer_size} compressed frames.")

    def reset(self) -> None:
        """Resets the memory buffer, drains the frame queue, and restores initial behavior."""
        self.memory_buffer.clear()
        self._is_post_fire_recording = False
        self.context._drain_frame_queue()

    def add_frame(self, frame: np.ndarray) -> None:
        """Adds a frame to memory or the disk queue based on the current recording state."""
        if self._is_post_fire_recording:
            self._queue_frame(frame)
        else:
            self._add_frame_to_memory_buffer(frame)

    def _add_frame_to_memory_buffer(self, frame: np.ndarray) -> None:
        """Compresses a frame to JPEG and adds it to the in-memory buffer deque."""
        success, encoded_image = cv2.imencode(self.JPEG_ENCODING_FORMAT, frame)
        if success:
            self.memory_buffer.append(encoded_image.tobytes())

    def _queue_frame(self, frame: np.ndarray) -> None:
        """Queues a compressed frame for disk writing, used during post-fire recording."""
        success, encoded_image = cv2.imencode(self.JPEG_ENCODING_FORMAT, frame)
        if not success:
            logger.warning("Failed to encode frame for queueing.")
            return

        try:
            self.context.frame_queue.put_nowait(encoded_image.tobytes())
        except asyncio.QueueFull:
            logger.warning("Frame queue is full, dropping a frame.")

    async def _flush_and_archive_memory_buffer(self, event_dir: str) -> None:
        """Flushes the in-memory buffer of compressed frames to a file in the event directory."""
        frames_to_flush = self.memory_buffer
        # Create a new deque for incoming frames, effectively clearing the buffer
        # without copying the data.
        buffer_size = self.memory_buffer.maxlen
        self.memory_buffer = deque(maxlen=buffer_size)
        logger.info(f"Captured {len(frames_to_flush)} compressed pre-fire frames from memory.")

        if not frames_to_flush:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        file_path = self.context.current_video_path = os.path.join(
            event_dir, f"{self.context.FILENAME_PREFIX}pre-fire-buffer_{timestamp}{self.context.FILENAME_SUFFIX}"
        )

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.context._flush_buffer_to_disk_blocking, frames_to_flush, file_path)
        # The pre-fire buffer has been written; publish it for event-driven actions.
        self.context._publish_chunk_path(file_path)

    async def handle_fire_event(self, event_dir: str) -> None:
        """Handles the fire event for 'memory' buffering mode.

        This method flushes the in-memory buffer to a pre-fire video file and
        then switches the behavior to start queueing frames for the post-fire
        recording phase.

        Args:
            event_dir: The destination directory for the archived videos.
        """
        await self._flush_and_archive_memory_buffer(event_dir)
        logger.info("Memory buffer flushed. Switching to queueing mode for post-fire recording.")
        self._is_post_fire_recording = True

    async def _run_main_loop(self) -> None:
        """The main event loop for 'memory' buffer mode.

        This loop waits efficiently for the fire signal and then triggers the
        context's main event handling logic when the signal is set.
        """
        try:
            while True:
                await self.context.signal_handler.fire_detected_event.wait()

                async with self.context._fire_handling_lock:
                    if not self.context.signal_handler.is_fire_detected():
                        continue
                    try:
                        await self.context._handle_fire_event_async()
                        logger.debug("Memory strategy fire event handling completed successfully.")
                    except asyncio.CancelledError:
                        raise
                    except (OSError, shutil.Error, cv2.error):  # fmt: skip
                        logger.exception("Unexpected but recoverable error during memory strategy fire event handling.")
                    finally:
                        self.context.reset_after_fire()
        except asyncio.CancelledError:
            logger.info("Memory strategy main loop was cancelled.")
            raise
        finally:
            self.context._release_writer()


class SegmentsBufferStrategy(BufferStrategy):
    """Archives the source stream without decoding it, using a ring of segments in RAM (tmpfs).

    One supervised ``ffmpeg -c copy`` process writes the original stream into short ``.ts`` segments that wrap around
    in ``settings.video.segments_directory``. Frames never reach `add_frame` (the streamer decodes only the frames it
    analyses), so archiving costs almost no CPU and a small, bounded amount of RAM. On a fire event the newest
    segments are concatenated with ``-c copy`` into the pre-fire clip, and the segments written afterwards are
    collected into post-fire chunks until the fire is out (when ``record_during_fire``) plus the configured tail.

    The ring survives a reconnect (a new strategy after the stream URL expired) and a quick process restart: the
    directory is not wiped, only segments older than the pre-fire window (or outside the current ring's slots) are
    deleted, and each ffmpeg run continues the slot numbering after the newest segment, so it overwrites the oldest
    slots first. The pre-fire clip can therefore span a reconnect; the reconnect time is a gap in it (the joined clip
    simply jumps ahead). Segments of an earlier run are used only when they match the current run's codec and
    resolution (ffprobe); otherwise, or when joining them fails, the clip falls back to the current run's segments.
    """

    records_post_fire: ClassVar[bool] = True
    SEGMENT_GLOB: ClassVar[str] = "seg*.ts"
    RING_EXTRA_SEGMENTS: ClassVar[int] = 4
    RESTART_DELAY_MIN: ClassVar[float] = 1.0
    RESTART_DELAY_MAX: ClassVar[float] = 30.0
    COLLECT_INTERVAL_SECONDS: ClassVar[float] = 5.0
    STABLE_RUN_SECONDS: ClassVar[float] = 30.0
    MIN_FREE_BYTES: ClassVar[int] = 128 * 1024 * 1024
    SEGMENT_NAME: ClassVar[re.Pattern[str]] = re.compile(r"seg(\d{3,})\.ts")
    PROBE_TIMEOUT_SECONDS: ClassVar[float] = 10.0
    LAST_SEGMENT_POLL_SECONDS: ClassVar[float] = 1.0
    LAST_SEGMENT_MARGIN_SECONDS: ClassVar[float] = 5.0
    STDERR_LAST_LINES_TO_KEEP: ClassVar[int] = 10
    STDERR_LINE_MAX_CHARS: ClassVar[int] = 300
    STDERR_DRAIN_TIMEOUT_SECONDS: ClassVar[float] = 2.0
    URL_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)

    def __init__(self, context: AsyncVideoChunkSaver) -> None:
        """Initializes the segment ring parameters.

        Args:
            context: The AsyncVideoChunkSaver instance that uses this strategy.
        """
        super().__init__(context)
        self.ring_dir = Path(settings.video.segments_directory)
        self.segment_seconds = max(1, settings.video.segment_seconds)
        self.buffer_seconds = settings.video.memory_buffer_seconds
        self.ring_size = math.ceil(self.buffer_seconds / self.segment_seconds) + self.RING_EXTRA_SEGMENTS
        self._ffmpeg: asyncio.subprocess.Process | None = None
        self._supervisor: asyncio.Task[None] | None = None
        self._stderr_reader: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=self.STDERR_LAST_LINES_TO_KEEP)
        #: Wall-clock start of the current ffmpeg run; older segments come from an earlier run (or connection).
        self._run_started: float | None = None
        logger.info(f"Segments ring: {self.ring_size} slots of >= {self.segment_seconds}s in {self.ring_dir}.")

    def add_frame(self, frame: np.ndarray) -> None:
        """Does nothing: archiving is done by ffmpeg from the source, not from decoded frames."""

    def reset(self) -> None:
        """Nothing to reset: the ring keeps rolling across fire events."""

    def ffmpeg_command(self, start_number: int = 0) -> list[str]:
        """Builds the ffmpeg command that stream-copies the source into the segment ring.

        Args:
            start_number: The first ring slot to write (see `_next_segment_number`).
        """
        assert self.context.source_url is not None
        url = self.context.source_url.lower()
        # The ffmpeg CLI fails with "Option ... not found" for input options the input does not use, so the HTTP-only
        # reconnect options are passed only for http(s):// (a local file failed, #232) and -tls_verify (off by default
        # in the system FFmpeg, #228) only for https://. The RTSP demuxer does not use -rw_timeout either.
        is_http = url.startswith(("http://", "https://"))
        reconnect = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"] if is_http else []
        rw_timeout = [] if url.startswith(("rtsp://", "rtsps://")) else ["-rw_timeout", "15000000"]
        tls_verify = ["-tls_verify", "1"] if url.startswith("https://") else []
        return [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            *reconnect,
            *rw_timeout,
            *tls_verify,
            "-i",
            self.context.source_url,
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-f",
            "segment",
            "-segment_time",
            str(self.segment_seconds),
            "-segment_wrap",
            str(self.ring_size),
            "-segment_start_number",
            str(start_number),
            "-reset_timestamps",
            "1",
            "-segment_format",
            "mpegts",
            str(self.ring_dir / "seg%03d.ts"),
        ]

    def _slot(self, path: Path) -> int | None:
        """Returns the ring slot of a segment file, or None when it is not a slot of the current ring."""
        match = self.SEGMENT_NAME.fullmatch(path.name)
        if match is None or int(match.group(1)) >= self.ring_size:
            return None
        return int(match.group(1))

    def _prepare_ring(self) -> None:
        """Creates the ring directory and deletes the segments that can no longer be used.

        Segments younger than the pre-fire window are kept, so a reconnect or a quick restart keeps the pre-fire
        history. Older ones (and files outside the current ring's slots, e.g. after the ring size changed) are deleted;
        the young ones live in ring slots that the next ffmpeg run overwrites oldest first, so the ring never holds more
        than `ring_size` segments.
        """
        self.ring_dir.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - self.buffer_seconds - self.segment_seconds
        for path in self.ring_dir.glob(self.SEGMENT_GLOB):
            try:
                stale = self._slot(path) is None or path.stat().st_mtime < cutoff
            except OSError:
                continue
            if stale:
                path.unlink(missing_ok=True)
        free = shutil.disk_usage(self.ring_dir).free
        if free < self.MIN_FREE_BYTES:
            logger.warning(
                f"Only {free // 2**20} MB free in the segment ring directory (need >= {self.MIN_FREE_BYTES // 2**20} MB). "
                "The ring may fill up and archiving fail; in Docker raise --shm-size."
            )

    def _sanitize_stderr_line(self, raw: bytes) -> str:
        """Masks URLs (they may carry tokens) and truncates a stderr line for logging."""
        line = self.URL_PATTERN.sub("<url>", raw.decode(errors="replace").strip())
        return line[: self.STDERR_LINE_MAX_CHARS]

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        """Continuously reads ffmpeg's stderr so the pipe never fills, keeping the last sanitized lines."""
        while True:
            try:
                raw = await stream.readline()
            except ValueError:  # line longer than the stream limit: it was discarded, keep draining
                self._stderr_tail.append("<overlong line dropped>")
                continue
            if not raw:
                return
            line = self._sanitize_stderr_line(raw)
            if line:
                self._stderr_tail.append(line)

    async def _finish_stderr_reader(self) -> None:
        """Waits briefly for the stderr reader to hit EOF, then cancels it."""
        reader = self._stderr_reader
        if reader is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(reader), timeout=self.STDERR_DRAIN_TIMEOUT_SECONDS)
        except TimeoutError:
            pass
        finally:
            if not reader.done():
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader

    async def _supervise_ffmpeg(self) -> None:
        """Keeps the ffmpeg archiver running, restarting it with a back-off when it exits."""
        delay = self.RESTART_DELAY_MIN
        loop = asyncio.get_running_loop()
        while True:
            started = time.monotonic()
            try:
                start_number = await loop.run_in_executor(None, self._next_segment_number)
                self._run_started = time.time()
                self._ffmpeg = await asyncio.create_subprocess_exec(
                    *self.ffmpeg_command(start_number),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                self._stderr_tail.clear()
                if self._ffmpeg.stderr is not None:
                    self._stderr_reader = asyncio.create_task(self._drain_stderr(self._ffmpeg.stderr))
                logger.info("Segment archiver (ffmpeg -c copy) started.")
                code = await self._ffmpeg.wait()
                await self._finish_stderr_reader()
                tail = "\n".join(self._stderr_tail)
                logger.warning(f"Segment archiver exited with code {code}." + (f" Last stderr lines:\n{tail}" if tail else ""))
                self._drop_truncated_segment()
            except OSError:
                logger.exception("Could not start the segment archiver (is ffmpeg installed?).")
            if time.monotonic() - started >= self.STABLE_RUN_SECONDS:
                delay = self.RESTART_DELAY_MIN
            logger.info(f"Restarting segment archiver in {delay:.0f}s.")
            await asyncio.sleep(delay)
            delay = min(delay * 2, self.RESTART_DELAY_MAX)

    def _next_segment_number(self) -> int:
        """Returns the slot after the newest segment, so a new ffmpeg run overwrites the oldest slots first."""
        newest: tuple[float, int] | None = None
        for path in self.ring_dir.glob(self.SEGMENT_GLOB):
            slot = self._slot(path)
            if slot is None:
                continue
            try:
                candidate = (path.stat().st_mtime, slot)
            except OSError:
                continue
            if newest is None or candidate > newest:
                newest = candidate
        return 0 if newest is None else (newest[1] + 1) % self.ring_size

    def _drop_truncated_segment(self) -> None:
        """Deletes the newest segment after an ffmpeg exit: it was being written and may be cut off mid-frame.

        A segment older than the run that exited is complete and is kept: a run that fails at input open (e.g. the
        expired URL, retried until the app reconnects) writes nothing, and must not eat the kept pre-fire history.
        """
        newest: tuple[float, Path] | None = None
        for path in self.ring_dir.glob(self.SEGMENT_GLOB):
            try:
                candidate = (path.stat().st_mtime, path)
            except OSError:
                continue
            if newest is None or candidate > newest:
                newest = candidate
        if newest is not None and (self._run_started is None or newest[0] >= self._run_started):
            newest[1].unlink(missing_ok=True)

    async def _stop_ffmpeg(self) -> None:
        if self._supervisor and not self._supervisor.done():
            self._supervisor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._supervisor
        proc = self._ffmpeg
        try:
            if proc is not None and proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
                    # Killed mid-write: its last segment may be cut off, and it now outlives the run (the ring is kept).
                    await asyncio.get_running_loop().run_in_executor(None, self._drop_truncated_segment)
        finally:
            # Cancelled last, so the pipe keeps draining while ffmpeg shuts down.
            reader = self._stderr_reader
            if reader is not None and not reader.done():
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader

    def _complete_segments(self) -> list[tuple[float, Path]]:
        """Returns (mtime, path) of finished segments, oldest first.

        The newest segment is left out while it may still be written, i.e. unless it predates the current ffmpeg run
        (the last segment of the previous connection is complete).
        """
        found = []
        for path in self.ring_dir.glob(self.SEGMENT_GLOB):
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue  # overwritten by the ring between glob and stat
        found.sort()
        if found and (self._run_started is None or found[-1][0] >= self._run_started):
            return found[:-1]
        return found

    def completed_segments(self) -> list[tuple[float, Path]]:
        """Returns ``(mtime, path)`` of finished segments in the ring, oldest first (read-only view)."""
        return self._complete_segments()

    def _open_segment_exists(self, after_mtime: float) -> bool:
        """Returns True while ffmpeg runs and its newest segment is still being written (and not yet collected)."""
        proc = self._ffmpeg
        if proc is None or proc.returncode is not None or self._run_started is None:
            return False
        newest = 0.0
        for path in self.ring_dir.glob(self.SEGMENT_GLOB):
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                continue
        return newest >= self._run_started and newest > after_mtime

    async def _await_open_segment_closed(self, after_mtime: float) -> list[tuple[float, Path]]:
        """Waits (bounded) until the segment open at the end of recording closes, then returns the new segments.

        ffmpeg keeps running for the ring; the open segment is complete once the next one has started.
        """
        loop = asyncio.get_running_loop()
        if not await loop.run_in_executor(None, self._open_segment_exists, after_mtime):
            return []
        deadline = time.monotonic() + self.segment_seconds + self.LAST_SEGMENT_MARGIN_SECONDS
        while time.monotonic() < deadline:
            await asyncio.sleep(self.LAST_SEGMENT_POLL_SECONDS)
            fresh = await loop.run_in_executor(None, self._select_since, after_mtime)
            if fresh:
                return fresh
        logger.debug("The last segment did not close in time; the final post-fire clip ends without it.")
        return []

    async def _collect_last_segments(self, last_mtime: float, staging: Path) -> tuple[float, list[Path]]:
        """Copies the segment that was open at the end of recording once it closes; returns (last_mtime, copies)."""
        segments = await self._await_open_segment_closed(last_mtime)
        if not segments:
            return last_mtime, []
        parts = await asyncio.get_running_loop().run_in_executor(None, self._copy_blocking, [p for _, p in segments], staging)
        return segments[-1][0], parts

    def _select_since(self, after_mtime: float | None) -> list[tuple[float, Path]]:
        """Selects complete segments newer than `after_mtime` (or, without it, within the pre-fire window)."""
        segments = self._complete_segments()
        if after_mtime is not None:
            return [seg for seg in segments if seg[0] > after_mtime]
        cutoff = time.time() - self.buffer_seconds - self.segment_seconds
        return [seg for seg in segments if seg[0] >= cutoff]

    @staticmethod
    def _concat_blocking(paths: list[Path], out_path: str) -> bool:
        """Joins segments into one mp4 with ``-c copy``; returns True on success."""
        listing = Path(out_path).with_suffix(".txt")
        listing.write_text("".join(f"file '{p}'\n" for p in paths))
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
                + ["-c", "copy", out_path],
                capture_output=True,
                check=False,
            )
        finally:
            listing.unlink(missing_ok=True)
        if result.returncode != 0:
            Path(out_path).unlink(missing_ok=True)  # do not leave a corrupt mp4 in the event directory
            logger.error(f"Segment concat failed: {result.stderr.decode(errors='ignore')[-300:]}")
            return False
        return True

    @classmethod
    def _probe_blocking(cls, path: Path) -> str | None:
        """Returns the video stream parameters that must match for a ``-c copy`` join, or None when unknown."""
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0"]
                + ["-show_entries", "stream=codec_name,profile,width,height,pix_fmt", str(path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=cls.PROBE_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):  # fmt: skip
            return None
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return lines[0] if result.returncode == 0 and lines else None

    def _join_across_runs_blocking(self, earlier: list[Path], current: list[Path]) -> list[Path]:
        """Returns the parts of the pre-fire clip: all of them when the earlier run's segments can be joined.

        Args:
            earlier: Copies of the segments written before the current ffmpeg run (previous connection), oldest first.
            current: Copies of the segments of the current ffmpeg run, oldest first.
        """
        if not earlier or not current:
            return earlier + current
        reference = self._probe_blocking(current[0])
        if reference is not None and all(self._probe_blocking(p) == reference for p in (earlier[0], earlier[-1])):
            return earlier + current
        logger.warning(
            f"Segments from before the reconnect do not match the current stream ({reference or 'probe failed'}); "
            "the pre-fire clip starts at the reconnect."
        )
        return current

    @staticmethod
    def _copy_blocking(paths: list[Path], dest_dir: Path) -> list[Path]:
        """Copies segments out of the ring (which keeps overwriting) into `dest_dir`."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for src in paths:
            try:
                dest = dest_dir / f"{int(src.stat().st_mtime * 1000)}_{src.name}"
                shutil.copy2(src, dest)
                copied.append(dest)
            except OSError:
                logger.warning("A segment was overwritten before it could be copied.")
        return copied

    async def _write_clip(self, parts: list[Path], event_dir: str, label: str) -> bool:
        """Joins `parts` into one clip. Returns True when the clip was written (or there was nothing to write)."""
        if not parts:
            return True
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out = os.path.join(event_dir, f"{self.context.FILENAME_PREFIX}{label}_{timestamp}{self.context.FILENAME_SUFFIX}")
        loop = asyncio.get_running_loop()
        if await loop.run_in_executor(None, self._concat_blocking, parts, out):
            self.context.current_video_path = out
            self.context._publish_chunk_path(out)
            logger.info(f"Saved {label} clip {os.path.basename(out)} ({len(parts)} segments).")
            return True
        return False

    async def _write_pre_fire_clip(self, event_dir: str, staging: Path) -> float:
        """Joins the segments of the pre-fire window into the pre-fire clip, across a reconnect when possible.

        Args:
            event_dir: The destination directory for the clip.
            staging: The directory for the copies of the segments.

        Returns:
            The mtime of the newest segment used (post-fire collection resumes after it), or now when there was none.
        """
        loop = asyncio.get_running_loop()
        selected = await loop.run_in_executor(None, self._select_since, None)
        last_mtime = selected[-1][0] if selected else time.time()
        run_started = self._run_started
        earlier = [p for m, p in selected if run_started is not None and m < run_started]
        current = [p for m, p in selected if run_started is None or m >= run_started]
        # Copy first (the ring keeps overwriting the oldest slots), then join from the stable copies.
        earlier_parts = await loop.run_in_executor(None, self._copy_blocking, earlier, staging)
        current_parts = await loop.run_in_executor(None, self._copy_blocking, current, staging)
        parts = await loop.run_in_executor(None, self._join_across_runs_blocking, earlier_parts, current_parts)
        written = await self._write_clip(parts, event_dir, "pre-fire-buffer")
        if not written and current_parts and len(parts) > len(current_parts):
            logger.warning("Joining segments across the reconnect failed; retrying with the current run only.")
            await self._write_clip(current_parts, event_dir, "pre-fire-buffer")
        for part in earlier_parts + current_parts:
            part.unlink(missing_ok=True)
        return last_mtime

    async def handle_fire_event(self, event_dir: str) -> None:
        """Writes the pre-fire clip and then the post-fire chunks, entirely from ring segments.

        Args:
            event_dir: The destination directory for the archived videos.
        """
        loop = asyncio.get_running_loop()
        staging = Path(event_dir) / ".parts"
        try:
            last_mtime = await self._write_pre_fire_clip(event_dir, staging)
            logger.info("Pre-fire clip written. Collecting post-fire segments.")

            chunk_seconds = self.context.chunk_length_seconds
            tail = self.context.chunks_to_keep_after_fire * chunk_seconds
            pending: list[Path] = []
            pending_since = time.monotonic()
            tail_deadline: float | None = None if settings.video.record_during_fire else time.monotonic() + tail
            while True:
                await asyncio.sleep(self.COLLECT_INTERVAL_SECONDS)
                fresh = await loop.run_in_executor(None, self._select_since, last_mtime)
                if fresh:
                    last_mtime = fresh[-1][0]
                    pending += await loop.run_in_executor(None, self._copy_blocking, [p for _, p in fresh], staging)
                if tail_deadline is None and self.context.signal_handler.is_fire_extinguished():
                    logger.info("Fire extinguished signal received.")
                    tail_deadline = time.monotonic() + tail
                done = tail_deadline is not None and time.monotonic() >= tail_deadline
                if done:
                    last_mtime, last_parts = await self._collect_last_segments(last_mtime, staging)
                    pending += last_parts
                if pending and (done or time.monotonic() - pending_since >= chunk_seconds):
                    if await self._write_clip(pending, event_dir, "post-fire"):
                        for part in pending:
                            part.unlink(missing_ok=True)
                        pending = []
                    elif done:
                        logger.error("Could not write the last post-fire clip; %d segments were discarded.", len(pending))
                    else:
                        logger.warning("Writing a post-fire clip failed; will retry with the next segments.")
                    pending_since = time.monotonic()
                if done:
                    break
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        logger.info("Post-fire recording from segments is complete.")

    async def _run_main_loop(self) -> None:
        """Runs the archiver and waits for fire events, like the memory strategy."""
        if not self.context.source_url:
            logger.error("Segments mode needs the stream URL; archiving is inactive.")
        elif shutil.which("ffmpeg") is None:
            logger.error("ffmpeg not found; segments archiving is inactive.")
        else:
            if shutil.which("ffprobe") is None:
                logger.warning(
                    "ffprobe not found; joining pre-fire segments across a reconnect is disabled "
                    "(the pre-fire clip will start at the reconnect)."
                )
            await asyncio.get_running_loop().run_in_executor(None, self._prepare_ring)
            self._supervisor = asyncio.create_task(self._supervise_ffmpeg())
        try:
            while True:
                await self.context.signal_handler.fire_detected_event.wait()
                async with self.context._fire_handling_lock:
                    if not self.context.signal_handler.is_fire_detected():
                        continue
                    try:
                        await self.context._handle_fire_event_async()
                    except asyncio.CancelledError:
                        raise
                    except (OSError, shutil.Error, subprocess.SubprocessError):  # fmt: skip
                        logger.exception("Unexpected but recoverable error during segments fire event handling.")
                    finally:
                        self.context.reset_after_fire()
        except asyncio.CancelledError:
            logger.info("Segments strategy main loop was cancelled.")
            raise
        finally:
            await asyncio.shield(self._stop_ffmpeg())
