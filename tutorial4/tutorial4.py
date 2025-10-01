import os
import numpy as np

# ----------------------
# Find contracts in data range
# ----------------------
"""
Constants for this tutorial/test.
"""

# SCID binary formats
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

# Our tick struct/format
TICK_DTYPE = np.dtype(
    [
        # raw microseconds since 1899-12-30 (Sierra Chart epoch)
        ("TimeStamp", "<i8"),
        ("Price", "f8"),  # trade price
        ("Volume", "f8"),  # trade volume
        ("Bid", "f8"),  # bid at time of trade
        ("Ask", "f8"),  # ask at time of trade
    ]
)

OHLCV_DTYPE = np.dtype(
    [
        ("TimeStamp", "<i8"),  # start of bar, raw micros since 1899-12-30 (SC_EPOCH)
        ("Open", "f8"),
        ("High", "f8"),
        ("Low", "f8"),
        ("Close", "f8"),
        ("Volume", "f8"),
    ]
)

DAILY_DTYPE = np.dtype([
    ("Date", "<i4"),    # YYYYMMDD
    ("Open", "f8"),
    ("High", "f8"),
    ("Low", "f8"),
    ("Close", "f8"),
    ("Volume", "f8"),
    ("OpenInterest", "f8"),
])

# === Time Constants ===

# Sierra Chart epoch (NOT Unix epoch).
# All SCID .scid files store timestamps as 64-bit integers
# representing microseconds since 1899-12-30 00:00:00.
# This matches legacy Excel/Windows serial-date conventions
# and allows handling of historical equities that predate 1970.
SC_EPOCH = np.datetime64("1899-12-30T00:00:00")

# Microsecond unit for consistency in conversions
SC_MICROS = np.timedelta64(1, "us")

# CME month codes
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

PATH_DIR = r"C:\SierraChart\Data"

# ----------------------
# Find contracts in data range
# ----------------------
"""
In this section, we look for futures contracts within a given date range.
These functions don't care what interval the contracts release in.
They search for contracts given a symbols name and return them from the file path.
Naming convention sticks with the standard CME convention:
    Symbol-MonthCode-Year(YY)
"""


def discover_contracts(data_dir: str, root: str):
    """
    Find unique contracts for a given root symbol in a directory.

    Scans all filenames starting with the root (e.g. "MES") and extracts
    contract codes (month+year). Returns sorted unique records.

    Args:
        data_dir (str): Directory containing contract data files.
        root (str): Futures root symbol (e.g. "MES", "ES", "CL").

    Returns:
        list[tuple[int, int, str]]: Sorted unique contracts as (year, month, symbol).

    Example:
        >>> discover_contracts("/data", "MES")
        [(2024, 6, "MESM24"), (2024, 9, "MESU24")]
    """
    root = root.upper()
    seen = set()
    out = []

    for fn in os.listdir(data_dir):
        name = fn.upper()
        if not name.startswith(root):
            continue

        # Extract 3-char contract code (e.g. 'M24')
        code = name[len(root) : len(root) + 3]
        if len(code) != 3:
            continue

        mon = code[0]
        yy = code[1:]

        # Validate month code and year digits
        if mon not in MONTH_CODES:
            continue
        if not yy.isdigit():
            continue

        sym = f"{root}{mon}{yy}"
        if sym in seen:
            continue
        seen.add(sym)

        # Expand YY into YYYY (assume <70 => 2000s, else 1900s)
        year = 2000 + int(yy) if int(yy) < 70 else 1900 + int(yy)
        month = MONTH_CODES[mon]

        out.append((year, month, sym))

    # Explicit insertion sort by (year, month)
    for i in range(1, len(out)):
        key_item = out[i]
        j = i - 1
        while j >= 0 and (
            out[j][0] > key_item[0]
            or (out[j][0] == key_item[0] and out[j][1] > key_item[1])
        ):
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = key_item

    return out


def contracts_in_range(data_dir: str, root: str, start: str, end: str):
    """
    Slice contracts for a given root symbol within a date range.

    Uses discover_contracts() to build the full contract list, then
    returns only those covering [start, end], including the immediately
    prior contract for rollover/back-adjust purposes.

    Args:
        data_dir (str): Directory containing contract data files.
        root (str): Futures root symbol (e.g. "MES", "ES", "CL").
        start (str): Start date as 'YYYY-MM-DD'.
        end (str): End date as 'YYYY-MM-DD'.

    Returns:
        list[str]: Contract symbols covering the date range.

    Example:
        >>> contracts_in_range("/data", "MES", "2024-06-01", "2024-12-01")
        ['MESM24', 'MESU24', 'MESZ24']
    """
    syms = discover_contracts(data_dir, root)
    if not syms:
        return []

    # Convert start to (year, month)
    dt_month = np.datetime64(start, "M")
    dt_obj = dt_month.astype(object)
    s_y = dt_obj.year
    s_m = dt_obj.month

    # Convert end to (year, month)
    dt_month = np.datetime64(end, "M")
    dt_obj = dt_month.astype(object)
    e_y = dt_obj.year
    e_m = dt_obj.month

    # Find first contract >= start
    start_idx = len(syms) - 1
    for i, (y, m, _) in enumerate(syms):
        if (y, m) >= (s_y, s_m):
            start_idx = i
            break
    if start_idx > 0:
        start_idx -= 1  # include prior

    # Find last contract <= end
    end_idx = start_idx
    for i, (y, m, _) in enumerate(syms):
        if (y, m) <= (e_y, e_m):
            end_idx = i

    if end_idx < len(syms) - 1:
        end_idx += 1

    # Collect results
    out = []
    for i in range(start_idx, end_idx + 1):
        _, _, sym = syms[i]
        out.append(sym)

    return out


# Testing contract lookup
contracts = contracts_in_range(PATH_DIR, "MES", START_DATE, END_DATE)
print(contracts)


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

    # Memory-map the SCID records into a NumPy array.
    #
    # This uses np.memmap to efficiently treat the binary file as an array
    # without reading the entire file into RAM. It's the Python equivalent of
    # using mmap() or fread() with a struct in C/Zig.
    mm = np.memmap(
        path, dtype=RECORD_DTYPE, mode="r", offset=offset, shape=(n_records,)
    )

    # Convert to normalized tick array
    out = np.empty(n_records, dtype=TICK_DTYPE)
    out["TimeStamp"] = mm["DateTime"].astype("<i8")
    out["Price"] = mm["Close"].astype(np.float64)
    out["Volume"] = mm["TotalVolume"].astype(np.int64)
    out["Bid"] = mm["Low"].astype(np.float64)
    out["Ask"] = mm["High"].astype(np.float64)

    # Apply filters if requested
    if start is not None:
        start_us = (np.datetime64(start, "us") - SC_EPOCH).astype("<i8")
        out = out[out["TimeStamp"] >= start_us]
    if end is not None:
        end_us = (np.datetime64(end, "us") - SC_EPOCH).astype("<i8")
        out = out[out["TimeStamp"] < end_us]

    return out


def load_scid_contracts(data_dir: str, contracts: list[str], start=None, end=None):
    """
    Load multiple .scid contracts into tick arrays.

    Args:
        data_dir (str): Directory containing SCID files.
        contracts (list[str]): Contract symbols (e.g. ['MESM24', 'MESU24']).
        start (str, optional): Filter start date 'YYYY-MM-DD'.
        end (str, optional): Filter end date 'YYYY-MM-DD'.

    Returns:
        dict[str, np.ndarray]: Mapping contract -> tick array.
    """
    results = {}

    for idx, sym in enumerate(contracts):
        # Build file path (Sierra uses suffix like '_FUT_CME.scid')
        path = os.path.join(data_dir, f"{sym}_FUT_CME.scid")

        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue

        if idx == 0 and start is not None:
            ticks = load_scid_ticks(path, start=None, end=end)
        else:
            ticks = load_scid_ticks(path, start=start, end=end)

        results[sym] = ticks

        # Simple test output
        # if ticks.size > 0:
        # print(f"{sym}: {ticks.size} ticks")
        # print("  First:", ticks[0])
        # print("  Last :", ticks[-1])
        # else:
        # print(f"{sym}: no ticks loaded")

    return results


contracts = contracts_in_range(PATH_DIR, "MES", "2024-06-01", "2025-09-01")
data = load_scid_contracts(PATH_DIR, contracts, start="2024-06-01", end="2025-09-01")

# ----------------------
# Create continuous contract and "chart"
# ----------------------
"""
Now, we are going to take our contracts from the previous section and turn
them into a continuous back-adjusted 1-minute chart.
"""


def micros_to_dt64(us):
    return SC_EPOCH.astype("datetime64[us]") + (us.astype("<i8") * SC_MICROS)


def resample_to_bars(ticks: np.ndarray, minutes: int = 1) -> np.ndarray:
    """
    Convert raw tick data into N-minute OHLCV bars.

    Args:
        ticks (np.ndarray): Tick array with fields (TimeStamp, Price, Volume, ...)
        minutes (int): bar length in minutes (default = 1).
            Examples:
                1 -> 1-minute bars
                5 -> 5-minute bars
                240 -> 4-hour bars

    Returns:
        np.ndarray: OHLCV bars with dtype=OHCLV_DTYPE
    """
    if ticks.size == 0:
        return np.empty(0, dtype=OHLCV_DTYPE)

    # Floor tick timestampes to start of their minute
    micros_per_bar = minutes * 60 * 1_000_000
    bar_bins = (ticks["TimeStamp"] // micros_per_bar) * micros_per_bar

    bars = []
    current_bar = bar_bins[0]

    # Init OHLCV from first tick
    o = h = l = c = ticks["Price"][0]
    v = ticks["Volume"][0]

    for i in range(1, ticks.size):
        ts = ticks["TimeStamp"][i]
        price = ticks["Price"][i]
        vol = ticks["Volume"][i]
        bar = bar_bins[i]

        if bar == current_bar:
            # Still inside this bar
            if price > h:
                h = price
            if price < l:
                l = price
            c = price
            v += vol
        else:
            # close previous bar
            bars.append((current_bar, o, h, l, c, v))
            # start new bar
            current_bar = bar
            o = h = l = c = price
            v = vol

    # Store last bar
    bars.append((current_bar, o, h, l, c, v))

    return np.array(bars, dtype=OHLCV_DTYPE)


for sym, ticks in data.items():
    bars = resample_to_bars(ticks, minutes=1)
    print(f"{sym}: {bars.size} bars")
    if bars.size > 0:
        print("  First:", micros_to_dt64(bars[0]["TimeStamp"]), bars[0])
        print("  Last :", micros_to_dt64(bars[-1]["TimeStamp"]), bars[-1])
    break  # just test first contract

def load_daily_file(path: str, start=None, end=None) -> np.ndarray:
    """
    Load daily data file (QuantKit or Sierra .dly) into structured array.

    Args:
        path (str): Path to daily file.
        start (str, optional): Start date 'YYYY-MM-DD'.
        end (str, optional): End date 'YYYY-MM-DD'.

    Returns:
        np.ndarray: Daily records with dtype=DAILY_DTYPE
    """
    filesize = os.path.getsize(path)
    record_size = DAILY_DTYPE.itemsize
    n_records = filesize // record_size

    if n_records == 0:
        return np.empty(0, dtype=DAILY_DTYPE)

    data = np.fromfile(path, dtype=DAILY_DTYPE, count=n_records)

    # Apply optional filters
    if start is not None:
        start_int = int(start.replace("-", ""))  # YYYYMMDD
        data = data[data["Date"] >= start_int]
    if end is not None:
        end_int = int(end.replace("-", ""))
        data = data[data["Date"] <= end_int]

    return data

def get_daily_info(data_dir: str, contract: str, start=None, end=None) -> np.ndarray:
    """
    Get daily OHLCV+OI info for a specific contract.

    Args:
        data_dir (str): Directory containing daily files.
        contract (str): Contract symbol (e.g. 'MESU24').
        start (str, optional): Start date 'YYYY-MM-DD'.
        end (str, optional): End date 'YYYY-MM-DD'.

    Returns:
        np.ndarray: Daily data with dtype=DAILY_DTYPE

    Raises:
        FileNotFoundError: If the daily file is missing.
        ValueError: If file exists but doesn’t cover requested range.
    """
    path = os.path.join(data_dir, f"{contract}_FUT_CME.daily")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No daily data found for {contract} at {path}")

    data = load_daily_file(path, start=start, end=end)

    if data.size == 0:
        raise ValueError(
            f"Daily data for {contract} does not cover requested range {start} to {end}"
        )

    return data

def detect_rollovers(bars_by_contract: dict) -> list:
    """
    Detect rollover dates using daily volume comparison.

    Args:
        bars_by_contract (dict): Mapping contract -> 1m bars.

    Returns:
        list[tuple[str, str, np.datetime64]]: List of rollovers as
        (old_contract, new_contract, rollover_date).
    """
    pass


def compute_back_adjustments(rollovers: list, bars_by_contract: dict) -> dict:
    """
    Compute back-adjustment values at rollover points.

    Args:
        rollovers (list): List of rollover events.
        bars_by_contract (dict): Mapping contract -> 1m bars.

    Returns:
        dict[str, float]: Mapping contract -> cumulative adjustment factor.
    """
    pass


def build_continuous_chart(
    bars_by_contract: dict, rollovers: list, adjustments: dict
) -> np.ndarray:
    """
    Build a continuous back-adjusted 1-minute chart.

    Args:
        bars_by_contract (dict): Mapping contract -> 1m bars.
        rollovers (list): List of rollovers.
        adjustments (dict): Adjustment factors by contract.

    Returns:
        np.ndarray: Continuous 1m chart (back-adjusted).
    """
    pass


# ----------------------
# Save to CSV
# ----------------------
