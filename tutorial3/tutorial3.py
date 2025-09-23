"""
Tutorial 3 - Figuring out how to fetch data from Sierra Chart with DTC.

Goals:
    - Connect to DTC server
    - Send ENCODING_REQUEST and LOGON_REQUEST
    - Use HISTORICAL_PRICE_DATA_REQUEST to get some tick data
    - Transform and aggregate data into 1-minute OHLCV bars
    - Save to CSV
"""
import socket
import struct
import time
import threading
import os
from typing import Optional, Dict, Callable
import numpy as np

# -- Setting constatnts --

# Little-endian marker
_le = "<"

# DTC message type placeholders
MSG_TYPES: Dict[str, int] = {
        "LOGON_REQUEST": 1,
        "HEARTBEAT": 3,
        "ENCODING_REQUEST": 6,
        # "HISTORICAL_PRICE_DATA_REQUEST": <- Set later
}

# Encoding/protocol defaults
BINARY_ENCODING = 0
PROTOCOL_VERSION = 8

# Interval constants
HIST_INTERVAL_TICK = 0

# Network defaults
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11099

# -- Packing helpers --
def _pack_header(size: int, mtype: int) -> bytes:
    """
    Pack the DTC messages header.
    DTC framing: 2-byte Size, 2-byte Type (unint16 little-endian).
    'size' includes the 4 header bytes + body length per DTC docs.
    """
    return struct.pack(_le + "HH", size, mtype)

def _pack_fixed_string(text: str, length: int) -> bytes:
    """
    Produce a fixed-length, null-terminated, zero-padded ASCII string.
    If 'text' is too long it is truncated to length-1 (leaving room for final null).
    """
    b = text.encode("ascii", errors="ignore")
    if len(b) >= length:
        b = b[: length - 1]
    return b + b"\x00" + (b"\x00" * (length - 1 - len(b)))

h = _pack_header(12, 6)   # size=12 bytes total, type=6 (encoding request)
print("header bytes:", h, "len:", len(h))
# Expected: 4 bytes and len == 4, bytes in little-endian order for (12,6)

s = _pack_fixed_string("ESZ5", 8)
print("fixed string:", s, "len:", len(s))
print("raw hex:", s.hex())
# Expected: starts with ASCII bytes for 'ESZ5', then 0x00, then zero padding up to length
