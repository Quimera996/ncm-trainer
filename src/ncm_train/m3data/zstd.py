"""Streaming zstd through the `zstd` command line tool (no Python dependency): a feeder thread copies the compressed
bytes from any readable stream into `zstd -dc` and hashes them; the reader hashes the decompressed bytes. Nothing is
held in memory beyond the pipe buffers and the caller's reads."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import threading
from pathlib import Path

BLOCK = 4 << 20  # = source.MUX_BLOCK: one request per block on a shared SSH session


class ZstdError(RuntimeError):
    pass


def zstd_binary() -> str:
    found = shutil.which("zstd")
    if found is None:
        raise ZstdError("the zstd command line tool is not installed (brew install zstd / apt install zstd)")
    return found


class ZstdStream:
    """Decompressed bytes of a compressed stream. `compressed_sha256` / `raw_sha256` / `compressed_bytes` /
    `raw_bytes` are final after `read` returned b"" (end of stream) and `close` ran."""

    def __init__(self, compressed) -> None:
        self.source = compressed
        self.process = subprocess.Popen([zstd_binary(), "-dcq"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE)
        self._compressed = hashlib.sha256()
        self._raw = hashlib.sha256()
        self.compressed_bytes = 0
        self.raw_bytes = 0
        self.feed_error: BaseException | None = None
        self.eof = False
        self.thread = threading.Thread(target=self._feed, name="zstd-feed", daemon=True)
        self.thread.start()

    def _feed(self) -> None:
        stdin = self.process.stdin
        try:
            while True:
                block = self.source.read(BLOCK)
                if not block:
                    break
                self._compressed.update(block)
                self.compressed_bytes += len(block)
                stdin.write(block)  # type: ignore[union-attr]
        except BrokenPipeError:
            pass  # the reader closed early
        except BaseException as error:  # noqa: BLE001 - re-raised by the reader
            self.feed_error = error
        finally:
            try:
                stdin.close()  # type: ignore[union-attr]
            except BrokenPipeError:
                pass

    def read(self, n: int) -> bytes:
        """Up to n bytes (fewer only at the end of the stream)."""
        out = self.process.stdout
        parts: list[bytes] = []
        want = n
        while want > 0:
            block = out.read(want)  # type: ignore[union-attr]
            if not block:
                self.eof = True
                break
            parts.append(block)
            want -= len(block)
        data = b"".join(parts)
        self._raw.update(data)
        self.raw_bytes += len(data)
        return data

    def readinto(self, buffer: memoryview) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self, check: bool = True) -> None:
        if self.process.stdout is not None and not self.process.stdout.closed:
            self.process.stdout.close()
        self.thread.join()
        code = self.process.wait()
        err = self.process.stderr.read().decode(errors="replace").strip() if self.process.stderr else ""
        closer = getattr(self.source, "close", None)
        if closer is not None:
            closer()
        if check:
            if self.feed_error is not None:
                raise ZstdError(f"reading the compressed stream failed: {self.feed_error}") from self.feed_error
            if code != 0:
                raise ZstdError(f"zstd -d failed (exit {code}): {err}")

    @property
    def compressed_sha256(self) -> str:
        return self._compressed.hexdigest()

    @property
    def raw_sha256(self) -> str:
        return self._raw.hexdigest()

    def __enter__(self) -> ZstdStream:
        return self

    def __exit__(self, exc_type, *_) -> None:
        self.close(check=exc_type is None)


def decompress_bytes(data: bytes) -> bytes:
    result = subprocess.run([zstd_binary(), "-dcq"], input=data, capture_output=True)
    if result.returncode != 0:
        raise ZstdError(f"zstd -d failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def compress_file(raw: Path, packed: Path, level: int = 3, threads: int = 0) -> None:
    subprocess.run([zstd_binary(), f"-{level}", f"-T{threads}", "-q", "-f", "-o", str(packed), str(raw)], check=True)


def compress_bytes(data: bytes, level: int = 3) -> bytes:
    result = subprocess.run([zstd_binary(), f"-{level}", "-cq"], input=data, capture_output=True, check=True)
    return result.stdout
