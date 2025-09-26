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
import datetime
from typing import Optional, Dict, Callable
import numpy as np

# -- Setting constatnts --

# Little-endian marker
_le = "<"

# DTC message type placeholders
MSG_TYPES: Dict[str, int] = {
        "LOGON_REQUEST": 1,
        "LOGON_RESPONSE": 2,
        "HEARTBEAT": 3,
        "LOGOFF": 5,
        "ENCODING_REQUEST": 6,
        "ENCODING_RESPONSE": 7,

        # historical data
        "HISTORICAL_PRICE_DATA_REQUEST": 800,
        "HIST_RESP_HEADER": 801,
        "HIST_RESP_REJECT": 802,
        "HIST_RECORD_BAR": 803,     # s_HistoricalPriceDataRecordRespons
        "HIST_RECORD_TICK": 804,    # s_HistoricalPriceDataTickRecordResponse
        "HIST_RESP_TRAILER": 807,
}

# Encoding/protocol defaults
BINARY_ENCODING = 0
PROTOCOL_VERSION = 8

# Interval constants
HIST_INTERVAL_TICK = 0

# Network defaults
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11099

# Fixed-length field sizes (from DTC header)
USERNAME_PASSWORD_LENGTH = 32
SYMBOL_LENGTH = 64
EXCHANGE_LENGTH = 16
GENERAL_IDENTIFIER_LENGTH = 64
CLIENT_NAME_LENGTH = 32   # s_LogonRequest uses 32 for ClientName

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

#h = _pack_header(12, 6)   # size=12 bytes total, type=6 (encoding request)
#print("header bytes:", h, "len:", len(h))

#s = _pack_fixed_string("ESZ5", 8)
#print("fixed string:", s, "len:", len(s))
#print("raw hex:", s.hex())

# -- Message builders --

def build_encoding_request(
    encoding: int = BINARY_ENCODING, 
    protocol_version: int = PROTOCOL_VERSION
) -> bytes:
    # Body: int32 ProtocolVersion, int32 Encoding, char[4] ProtocolType="DTC"
    body = struct.pack(_le +"ii", int(protocol_version), int(encoding)) + _pack_fixed_string("DTC", 4)
    size = 4 + len(body)
    return _pack_header(size, MSG_TYPES["ENCODING_REQUEST"]) + body

def build_logon_request(
    username: str | None = None,
    password: str | None = None,
    heartbeat_seconds: int = 10,
    client_name: str = "quantKit",
    trade_account: str = "",
) -> bytes:
    # normalize Nones for convenience
    username = username or ""
    password = password or ""

    proto = struct.pack(_le + "i", PROTOCOL_VERSION)
    s_user = _pack_fixed_string(username, USERNAME_PASSWORD_LENGTH)   # 32
    s_pass = _pack_fixed_string(password, USERNAME_PASSWORD_LENGTH)   # 32
    s_gtd  = _pack_fixed_string("", GENERAL_IDENTIFIER_LENGTH)        # 64
    i1_i2  = struct.pack(_le + "ii", 0, 0)
    hb     = struct.pack(_le + "i", int(heartbeat_seconds))
    unused1 = struct.pack(_le + "i", 0)
    s_ta   = _pack_fixed_string(trade_account, 32)
    s_hw   = _pack_fixed_string("", GENERAL_IDENTIFIER_LENGTH)        # 64
    s_client = _pack_fixed_string(client_name, CLIENT_NAME_LENGTH)    # 32
    mkt_interval = struct.pack(_le + "i", 0)

    body = (
        proto + s_user + s_pass + s_gtd +
        i1_i2 + hb + unused1 +
        s_ta + s_hw + s_client +
        mkt_interval
    )
    size = 4 + len(body)
    return _pack_header(size, MSG_TYPES["LOGON_REQUEST"]) + body

def build_hist_req(
    request_id: int,
    symbol: str,
    exchange: str = "",
    start_unix_s: int = 0,
    end_unix_s: int = 0,
    record_interval: int = HIST_INTERVAL_TICK,
    max_days: int = 0,
    use_zlib: int = 0,
    request_div_adj: int = 0,
    integer_1: int = 0,
) -> bytes:
    """
    Build a Historical Price Data Request (s_HistoricalPriceDataRequest).
    """
    s_sym = _pack_fixed_string(symbol, SYMBOL_LENGTH)
    s_ex  = _pack_fixed_string(exchange, EXCHANGE_LENGTH)

    body  = (
        struct.pack(_le + "i", int(request_id)) +
        s_sym + s_ex +
        struct.pack(_le + "iqqI", int(record_interval), int(start_unix_s), int(end_unix_s), int(max_days)) +
        struct.pack(_le + "BBH", int(use_zlib), int(request_div_adj), int(integer_1))
    )
    size = 4 + len(body)
    return _pack_header(size, MSG_TYPES["HISTORICAL_PRICE_DATA_REQUEST"]) + body

# -- Connect and handshake --

def connect_and_handshake(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    username: str | None = None,
    password: str | None = None,
    client_name: str = "quantKit",
):

    print(f"[*] Connecting to {host}:{port} ...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, port))
    print("[+] Connected")

    # --- Send ENCODING_REQUEST ---
    enc_msg = build_encoding_request()
    s.sendall(enc_msg)
    print(f"[>] Sent ENCODING_REQUEST ({len(enc_msg)} bytes)")

    # --- Send LOGON_REQUEST ---
    logon_msg = build_logon_request(username, password, client_name=client_name)
    s.sendall(logon_msg)
    print(f"[>] Sent LOGON_REQUEST ({len(logon_msg)} bytes)")

    # --- Read responses ---
    # Keep reading a few messages so we can see headers
    for i in range(5):
        header = s.recv(4)
        if not header:
            print("[!] Connection closed by server")
            break
        size, mtype = struct.unpack(_le + "HH", header)
        body = s.recv(size - 4) if size > 4 else b""
        print(f"[<] Got message type={mtype} size={size} bodylen={len(body)}")

    s.close()
    print("[*] Connection closed")


# -- Historical ticks to 1-minute bars --

import datetime

def date_to_unix_seconds(datestr: str) -> int:
    """
    Convert 'YYYY-MM-DD' string (assumed UTC) to Unix seconds (int).
    """
    dt = datetime.datetime.strptime(datestr, "%Y-%m-%d")
    return int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())

def request_historical_ticks(
    symbol: str,
    start_date: str,
    end_date: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
):
    print(f"[*] Connecting to {host}:{port} for {symbol} {start_date} → {end_date}")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, port))

    # Handshake
    s.sendall(build_encoding_request())
    s.sendall(build_logon_request())

    # Convert input dates to Unix seconds (UTC)
    start_unix = date_to_unix_seconds(start_date)
    end_unix   = date_to_unix_seconds(end_date)

    # Send historical tick request
    reqid = 1
    hist_msg = build_hist_req(
        request_id=reqid,
        symbol=symbol,
        start_unix_s=start_unix,
        end_unix_s=end_unix,
        record_interval=HIST_INTERVAL_TICK,
    )
    s.sendall(hist_msg)
    print(f"[>] Sent HISTORICAL_PRICE_DATA_REQUEST for {symbol}")

    # Collect ticks
    ticks = []
    while True:
        header = s.recv(4)
        if not header:
            break
        size, mtype = struct.unpack(_le + "HH", header)
        body = s.recv(size - 4) if size > 4 else b""

        if mtype == MSG_TYPES["HIST_RECORD_TICK"]:
            rec = parse_hist_tick_record(body)
            ticks.append((rec["DateTimeMs"], rec["Price"], rec["Price"], rec["Price"], rec["Price"], rec["Volume"]))
            if rec["IsFinalRecord"] == 1:
                print("[*] Final tick record received")
        elif mtype == MSG_TYPES["HIST_RESP_TRAILER"]:
            print("[*] Trailer received — done")
            break
        else:
            continue

    s.close()
    print(f"[+] Collected {len(ticks)} ticks")

    arr = np.array(ticks, dtype=[("t", "f8"), ("open", "f8"), ("high", "f8"),
                                 ("low", "f8"), ("close", "f8"), ("vol", "f8")])

    # Preview ticks
    if len(arr) > 0:
        print("First 5 ticks:")
        for row in arr[:5]:
            ts = datetime.datetime.utcfromtimestamp(row["t"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"{ts}, {row['open']:.6f}, {row['high']:.6f}, {row['low']:.6f}, {row['close']:.6f}, {row['vol']:.2f}")
        print("...")
        for row in arr[-5:]:
            ts = datetime.datetime.utcfromtimestamp(row["t"]).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"{ts}, {row['open']:.6f}, {row['high']:.6f}, {row['low']:.6f}, {row['close']:.6f}, {row['vol']:.2f}")

    return arr

def aggregate_to_bars(tick_array: np.ndarray):
    """
    Aggregate tick data into 1-minute OHLCV bars.
    """
    if len(tick_array) == 0:
        return np.empty(0, dtype=[("t", "i8"), ("open", "f8"), ("high", "f8"),
                                  ("low", "f8"), ("close", "f8"), ("vol", "f8")])

    ts_min = (tick_array["t"] // 60).astype(np.int64)

    bars = []
    for minute in np.unique(ts_min):
        mask = ts_min == minute
        ticks = tick_array[mask]
        o = ticks["open"][0]
        h = np.max(ticks["high"])
        l = np.min(ticks["low"])
        c = ticks["close"][-1]
        v = np.sum(ticks["vol"])
        bars.append((minute * 60, o, h, l, c, v))

    arr = np.array(bars, dtype=[("t", "i8"), ("open", "f8"), ("high", "f8"),
                                ("low", "f8"), ("close", "f8"), ("vol", "f8")])

    # Preview bars
    print(f"[+] Aggregated into {len(arr)} 1-minute bars")
    if len(arr) > 0:
        print("First 5 bars:")
        for row in arr[:5]:
            ts = datetime.datetime.utcfromtimestamp(row["t"]).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{ts}, {row['open']:.6f}, {row['high']:.6f}, {row['low']:.6f}, {row['close']:.6f}, {row['vol']:.2f}")
        print("...")
        for row in arr[-5:]:
            ts = datetime.datetime.utcfromtimestamp(row["t"]).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{ts}, {row['open']:.6f}, {row['high']:.6f}, {row['low']:.6f}, {row['close']:.6f}, {row['vol']:.2f}")

    return arr

def save_is_os(bars: np.ndarray, split_date: str, prefix: str = "data"):
    """
    Split bars into in-sample and out-of-sample CSVs with ISO UTC timestamps.
    """
    split_unix = date_to_unix_seconds(split_date)
    is_bars = bars[bars["t"] < split_unix]
    os_bars = bars[bars["t"] >= split_unix]

    def to_csv_line(row):
        ts = datetime.datetime.utcfromtimestamp(row["t"]).strftime("%Y-%m-%d %H:%M:%S")
        return f"{ts},{row['open']:.6f},{row['high']:.6f},{row['low']:.6f},{row['close']:.6f},{row['vol']:.2f}"

    with open(f"{prefix}_IS.csv", "w") as f:
        f.write("time,open,high,low,close,vol\n")
        for row in is_bars:
            f.write(to_csv_line(row) + "\n")

    with open(f"{prefix}_OS.csv", "w") as f:
        f.write("time,open,high,low,close,vol\n")
        for row in os_bars:
            f.write(to_csv_line(row) + "\n")

    print(f"[+] Saved {len(is_bars)} IS bars to {prefix}_IS.csv")
    print(f"[+] Saved {len(os_bars)} OS bars to {prefix}_OS.csv")

if __name__ == "__main__":
#    connect_and_handshake()
    ticks = request_historical_ticks("ES", "2024-06-01", "2025-09-24")
    bars = aggregate_to_bars(ticks)
