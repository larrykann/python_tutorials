import os
import numpy as np

# --- SCID binary formats ---
HEADER_DTYPE = np.dtype(
    [
        ("FileTypeUniqueHeaderID", "S4"),
        ("HeaderSize", "<u4"),
        ("RecordSize", "<u4"),
        ("Version", "<u2"),
        ("Unused1", "<u2"),
        ("UTCStartIndex", "<u4"),
        ("Reserve", "S36"),
    ]
)

RECORD_DTYPE = np.dtype(
    [
        ("DateTime", "<i8"),
        ("Open", "<f4"),
        ("High", "<f4"),
        ("Low", "<f4"),
        ("Close", "<f4"),
        ("NumTrades", "<u4"),
        ("TotalVolume", "<u4"),
        ("BidVolume", "<u4"),
        ("AskVolume", "<u4"),
    ]
)

SC_EPOCH = np.datetime64("1899-12-30T00:00:00")
SC_MICROS = np.timedelta64(1, "us")


def micros_to_dt64(us):
    return SC_EPOCH.astype("datetime64[us]") + (us.astype("<i8") * SC_MICROS)


TICK_DTYPE = np.dtype(
    [
        ("DateTime", "datetime64[us]"),  # UTC, normalized
        ("Price", "f8"),  # trade price
        ("Volume", "f8"),  # trade volume
        ("Bid", "f8"),  # bid at time of trade
        ("Ask", "f8"),  # ask at time of trade
    ]
)

# CME month codes (both directions)
MONTH_CODES = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}

START_DATE = "2024-06-01"
END_DATE = "2025-09-01"


def load_scid_ticks(path, start=None, end=None):
    """
    Load Sierra Chart .scid file into a normalized tick array.

    Args:
        path (str): path to .scid file
        start (np.datetime64, optional): filter start time (UTC)
        end (np.datetime64, optional): filter end time (UTC)

    Returns:
        np.ndarray with dtype=TICK_DTYPE
    """
    offset = HEADER_DTYPE.itemsize
    filesize = os.path.getsize(path)
    n_records = (filesize - offset) // RECORD_DTYPE.itemsize
    if n_records <= 0:
        return np.empty(0, dtype=TICK_DTYPE)

    # Memory-map the SCID records
    mm = np.memmap(
        path, dtype=RECORD_DTYPE, mode="r", offset=offset, shape=(n_records,)
    )

    # Convert to normalized tick array
    out = np.empty(n_records, dtype=TICK_DTYPE)
    out["DateTime"] = micros_to_dt64(mm["DateTime"])
    out["Price"] = mm["Close"].astype(np.float64)
    out["Volume"] = mm["TotalVolume"].astype(np.int64)
    out["Bid"] = mm["Low"].astype(np.float64)
    out["Ask"] = mm["High"].astype(np.float64)

    # Apply filters if requested
    if start is not None:
        out = out[out["DateTime"] >= np.datetime64(start, "us")]
    if end is not None:
        out = out[out["DateTime"] < np.datetime64(end, "us")]

    return out


def discover_contracts(data_dir: str, root: str):
    """Return sorted [(year, month, symbol), ...] for files starting with root."""
    root = root.upper()
    out = []
    for fn in os.listdir(data_dir):
        if not fn.upper().startswith(root):
            continue
        code = fn[len(root) : len(root) + 3]  # e.g. 'M24'
        if len(code) != 3:
            continue
        mon, yy = code[0], code[1:]
        if mon not in MONTH_CODES or not yy.isdigit():
            continue
        year = 2000 + int(yy) if int(yy) < 70 else 1900 + int(yy)
        month = MONTH_CODES[mon]
        sym = f"{root}{mon}{yy}"
        out.append((year, month, sym))
    return sorted(out, key=lambda x: (x[0], x[1]))


def contracts_in_range(data_dir: str, root: str, start: str, end: str):
    """Return contract symbols for root covering [start, end], incl. prior contract."""
    syms = discover_contracts(data_dir, root)
    if not syms:
        return []

    # Convert start/end to (year, month)
    s_y, s_m = (
        np.datetime64(start, "M").astype(object).year,
        np.datetime64(start, "M").astype(object).month,
    )
    e_y, e_m = (
        np.datetime64(end, "M").astype(object).year,
        np.datetime64(end, "M").astype(object).month,
    )

    # Find first contract >= start
    start_idx = next(
        (i for i, (y, m, _) in enumerate(syms) if (y, m) >= (s_y, s_m)), len(syms) - 1
    )
    if start_idx > 0:
        start_idx -= 1  # include prior

    # Find last contract <= end
    end_idx = max(i for i, (y, m, _) in enumerate(syms) if (y, m) <= (e_y, e_m))

    seen = set()
    out = []
    for _,_,sym in syms[start_idx:end_idx+1]:
        if sym not in seen:
            out.append(sym)
            seen.add(sym)
    return out



contracts = contracts_in_range(
    r"C:\SierraChart\Data", "MES", "2024-06-01", "2025-09-01"
)
print(contracts)
