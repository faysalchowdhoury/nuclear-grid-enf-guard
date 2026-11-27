"""Seekable read-only file object over HTTP range requests.

Lets :mod:`zipfile` extract selected members of a large remote archive
without downloading the whole archive to disk.
"""
from __future__ import annotations

import io

import requests


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session | None = None, block: int = 1 << 20):
        self.s = session or requests.Session()
        # Probe with a 1-byte ranged GET: some hosts (figshare) redirect to
        # short-lived presigned URLs that reject HEAD, so we always re-resolve
        # the original URL on each request.
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.url = url
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.block = block
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get_block(self, b: int) -> bytes:
        if b not in self._cache:
            lo = b * self.block
            hi = min(self.size, lo + self.block) - 1
            for _ in range(5):
                try:
                    r = self.s.get(self.url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=120)
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    continue
            else:
                raise IOError(f"range request failed for bytes {lo}-{hi}")
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[b] = r.content
        return self._cache[b]

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            b, o = divmod(self.pos, self.block)
            chunk = self._get_block(b)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)
