#!/usr/bin/env python3
"""Advise the kernel to drop cached pages for specific checkpoint files only."""
import argparse
import ctypes
import os
from pathlib import Path

libc = ctypes.CDLL(None, use_errno=True)
libc.posix_fadvise.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
libc.posix_fadvise.restype = ctypes.c_int
POSIX_FADV_DONTNEED = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        resolved = path.resolve(strict=True)
        fd = os.open(resolved, os.O_RDONLY)
        try:
            result = libc.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
            if result:
                raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()), str(resolved))
        finally:
            os.close(fd)
        print(f"DONTNEED {resolved}", flush=True)


if __name__ == "__main__":
    main()
