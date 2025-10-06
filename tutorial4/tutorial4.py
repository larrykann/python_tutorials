import os
import numpy as np
import datetime
from zoneinfo import ZoneInfo
import plotly.graph_objects as go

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
        ("Price", "<f8"),  # trade price
        ("Volume", "<f8"),  # trade volume
        ("Bid", "<f8"),  # bid at time of trade
        ("Ask", "<f8"),  # ask at time of trade
    ]
)

OHLCV_DTYPE = np.dtype(
    [
        ("TimeStamp", "<i8"),  # start of bar, raw micros since 1899-12-30 (SC_EPOCH)
        ("Open", "<f8"),
        ("High", "<f8"),
        ("Low", "<f8"),
        ("Close", "<f8"),
        ("Volume", "<f8"),
    ]
)

DAILY_DTYPE = np.dtype(
    [
        ("Date", "<i8"),  # YYYYMMDD
        ("Open", "<f8"),
        ("High", "<f8"),
        ("Low", "<f8"),
        ("Close", "<f8"),
        ("Volume", "<i8"),
        ("OpenInterest", "<i8"),
        ("BidVolume", "<i8"),
        ("AskVolume", "<i8"),
    ]
)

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
# Helpers
# ----------------------


def micros_to_dt64(us):
    return SC_EPOCH.astype("datetime64[us]") + (us.astype("<i8") * SC_MICROS)


def utc_to_local(us: int) -> datetime.datetime:
    """
    Convert UTC microseconds since Epoch
    into the local time (system timezone) as Python datetime.
    """
    # UTC base time
    dt_utc = datetime.datetime(1899, 12, 30, tzinfo=ZoneInfo("UTC")) \
             + datetime.timedelta(microseconds=int(us))
    
    return dt_utc.astimezone()


def yyyymmdd_to_dt64(val: int) -> np.datetime64:
    s = str(val)
    return np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}")


def parse_contract_code(sym: str) -> int:
    """
    Parse a futures contract code into YYYYMM integer.
    Handles any root length, just looks at the last 3 chars.

    Example:
        >>> parse_contract_code("MESH24")
        202403
        >>> parse_contract_code("ESU24")
        202409
    """
    code = sym[-3:]  # last three characters: month + 2-digit year
    mon = code[0]
    yy = int(code[1:])

    if mon not in MONTH_CODES:
        raise ValueError(f"Unknown month code: {mon} in {sym}")

    year = 2000 + yy  # always assume 2000s for now
    month = MONTH_CODES[mon]

    return year * 100 + month

def get_settlement(contract: np.ndarray, roll_date: np.datetime64) -> float:
    """Return the settlement (close) on the last bar before roll_date."""
    # Convert entire column of YYYYMMDD ints into datetime64[D]
    dates = np.array([yyyymmdd_to_dt64(int(d)) for d in contract["Date"]], dtype="datetime64[D]")
    mask = dates < roll_date
    if not np.any(mask):
        raise ValueError("No settlement found before roll date")
    return contract["Close"][mask][-1]

def shift_contract(arr: np.ndarray, adj: float):
    """Shift OHLC values of a contract by adj (in-place)."""
    arr["Open"]  += adj
    arr["High"]  += adj
    arr["Low"]   += adj
    arr["Close"] += adj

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
        code = name[len(root): len(root) + 3]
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


def load_scid_ticks(path):
    """
    Load Sierra Chart .scid file into a normalized tick array.

    Args:
        path (str): path to .scid file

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

    price_mult = 100.0  #ES/MES uses 100 multiplier TODO: autodetect this in the future

    # Convert to normalized tick array
    out = np.empty(n_records, dtype=TICK_DTYPE)
    out["TimeStamp"] = mm["DateTime"].astype("<i8")
    out["Price"] = mm["Close"].astype(np.float64) / price_mult
    out["Volume"] = mm["TotalVolume"].astype(np.int64) / price_mult
    out["Bid"] = mm["Low"].astype(np.float64) / price_mult
    out["Ask"] = mm["High"].astype(np.float64) / price_mult

    return out


def load_scid_contracts(data_dir: str, contracts: list[str]):
    """
    Load multiple .scid contracts into tick arrays.

    Args:
        data_dir (str): Directory containing SCID files.
        contracts (list[str]): Contract symbols (e.g. ['MESM24', 'MESU24']).

    Returns:
        dict[str, np.ndarray]: Mapping contract -> tick array.
    """
    results = {}

    for sym in contracts:
        # Build file path (Sierra uses suffix like '_FUT_CME.scid')
        path = os.path.join(data_dir, f"{sym}_FUT_CME.scid")

        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue
        ticks = load_scid_ticks(path)
        if len(ticks) > 0:
            results[sym] = ticks

    return results

# ----------------------
# Create continuous contract and "chart"
# ----------------------
"""
Now, we are going to take our contracts from the previous section and turn
them into a continuous back-adjusted 1-minute chart.
"""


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


def load_daily_data(path: str) -> np.ndarray:
    """
    Load entire daily data file into structured array.

    Args:
        path (str): Path to .dly file (CSV-like SierraChart daily file).

    Returns:
        np.ndarray: Daily records with dtype=DAILY_DTYPE
    """
    # Read raw text
    with open(path, "r") as f:
        lines = f.readlines()

    # Drop header (first line)
    lines = lines[1:]

    out = np.empty(len(lines), dtype=DAILY_DTYPE)

    price_mult = 100.0  # for ES/MES; TODO: detect per-symbol later

    for i, line in enumerate(lines):
        parts = line.strip().split(",")

        # Parse YYYY/MM/DD → YYYYMMDD integer
        date_str = parts[0].strip()
        year, month, day = date_str.split("/")
        date_int = int(year + month + day)

        out[i]["Date"] = date_int
        out[i]["Open"] = float(parts[1]) / price_mult
        out[i]["High"] = float(parts[2]) / price_mult
        out[i]["Low"] = float(parts[3]) / price_mult
        out[i]["Close"] = float(parts[4]) / price_mult
        out[i]["Volume"] = int(float(parts[5]))
        out[i]["OpenInterest"] = int(float(parts[6]))

        # Some Sierra files may not have bid/ask columns → guard it
        if len(parts) > 7:
            out[i]["BidVolume"] = int(float(parts[7]))
            out[i]["AskVolume"] = int(float(parts[8]))
        else:
            out[i]["BidVolume"] = 0
            out[i]["AskVolume"] = 0

    return out


def load_daily_contracts(data_dir: str, contracts: list[str]) -> dict[str, np.ndarray]:
    """
    Load full daily data for multiple contracts.

    Args:
        data_dir (str): Directory with daily files.
        contracts (list[str]): List of contract codes (e.g. ['MESU24', 'MESZ24']).

    Returns:
        dict[str, np.ndarray]: Mapping {contract -> daily data array}
    """
    results = {}

    for sym in contracts:
        path = os.path.join(data_dir, f"{sym}_FUT_CME.dly")

        if not os.path.exists(path):
            print(f"Warning: no daily file for {sym}")
            continue

        data = load_daily_data(path)

        results[sym] = data

    return results


def volume_based_rollover(
    contracts: list[str], daily_data: dict[str, np.ndarray]
) -> list[dict]:
    """
    Determine rollover dates using Sierra-style volume-based rollover.

    Args:
        contracts (list[str]): Ordered list of contract codes (e.g. ['MESH24', 'MESM24', ...]).
        daily_data (dict): Mapping {contract -> daily bars}, dtype must have
                           fields: ("Date", "Open", "High",
                                    "Low", "Close", "Volume")

    Returns:
        list[dict]: rollover schedule, e.g.
            [{"date": np.datetime64, "from": "MESH24", "to": "MESM24"}, ...]
    """
    roll = []

    for i in range(len(contracts) - 1):
        front = contracts[i]
        back = contracts[i + 1]

        df = daily_data.get(front)
        dn = daily_data.get(back)
        if df is None or dn is None:
            continue

        # Get expiry year, month from the contract code
        ym = parse_contract_code(front)
        y = ym // 100
        m = ym % 100

        # Restrict to that month/year only
        win_dates = []
        for d in np.intersect1d(df["Date"], dn["Date"]):
            s = str(int(d))
            dy, dm = int(s[:4]), int(s[4:6])
            if dy == y and dm == m:
                win_dates.append(int(d))

        rollover_date = None
        for d in sorted(win_dates):
            vol_front = df[df["Date"] == d]["Volume"][0]
            vol_back = dn[dn["Date"] == d]["Volume"][0]
            if vol_back > vol_front:
                rollover_date = d
                break

        if rollover_date:
            roll.append(
                {
                    "from": front,
                    "to": back,
                    "date": yyyymmdd_to_dt64(rollover_date),
                }
            )

    return roll


def stitch_contracts(
    contracts: list[str], data: dict[str, np.ndarray], rolls: list[dict]
) -> np.ndarray:
    """
    Stitch together multiple contracts into a continuous series using rollover dates.

    Args:
        contracts (list[str]): Ordered list of contract codes.
        data (dict): {contract -> bar array}, bar dtype must include "TimeStamp".
        rolls (list[dict]): Rollover events [{"from":, "to":, "date":}, ...]

    Returns:
        np.ndarray: Stitched bars, no back adjustment.
    """
    stitched = []

    # Build quick lookup for roll dates
    roll_dates = {(r["from"], r["to"]): r["date"] for r in rolls}

    # Detect date/timestamp field
    use_date = "Date" in data[contracts[0]].dtype.names

    for i in range(len(contracts)):
        sym = contracts[i]
        bars = data.get(sym)
        if bars is None or bars.size == 0:
            continue

        # Determine slice window for this contract
        start_date = None
        end_date = None

        # If this contract has an incoming rollover
        if i > 0:
            prev = contracts[i - 1]
            if (prev, sym) in roll_dates:
                start_date = roll_dates[(prev, sym)]

        # If this contract has an outgoing rollover
        if i < len(contracts) - 1:
            nxt = contracts[i + 1]
            if (sym, nxt) in roll_dates:
                end_date = roll_dates[(sym, nxt)]

        # Apply filters
        out = []
        for j in range(bars.shape[0]):
            if use_date:
                # daily: already YYYYMMDD int
                dval = int(bars["Date"][j])
                dts = yyyymmdd_to_dt64(dval)
            else:
                # intraday: convert TimeStamp micros -> date
                ts = bars["TimeStamp"][j]
                dts = micros_to_dt64(ts).astype("datetime64[D]")

            if start_date is not None and dts < start_date:
                continue
            if end_date is not None and dts > end_date:
                continue

            out.append(bars[j])

        if out:
            stitched.extend(out)

    if len(stitched) == 0:
        return np.empty(0, dtype=data[contracts[0]].dtype)

    return np.array(stitched, dtype=data[contracts[0]].dtype)

 
def back_adjust_contracts(daily_contracts: dict[str, np.ndarray],
                          intraday_contracts: dict[str, np.ndarray] | None,
                          rolls: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """
    Perform back-adjustment using daily settlements.

    Args:
        daily_contracts (dict): {symbol -> OHLCV array with "Date"}
        intraday_contracts (dict or None): {symbol -> OHLCV array with "TimeStamp"} (optional)
        rolls (list): [{"from": "H24", "to": "M24", "date": np.datetime64}, ...]

    Returns:
        (dict, dict|None): adjusted daily contracts, adjusted intraday contracts
    """
    if intraday_contracts is not None:
        adjusted = {sym: arr.copy() for sym, arr in intraday_contracts.items()}
    else:
        adjusted = {sym: arr.copy() for sym, arr in daily_contracts.items()}

    expired = []

    for roll in rolls:  # rolls must be sorted by date
        from_sym = roll["from"]
        to_sym   = roll["to"]
        roll_date = roll["date"]

        # settlement always comes from daily
        old_contract = daily_contracts[from_sym]
        new_contract = daily_contracts[to_sym]

        old_settle = get_settlement(old_contract, roll_date)
        new_settle = get_settlement(new_contract, roll_date)

        diff = new_settle - old_settle

        print(f"Roll {from_sym}->{to_sym} @ {roll_date}: old={old_settle} new={new_settle} diff={diff}")

        # All expired contracts get shifted by this new diff
        for sym in expired + [from_sym]:
            if sym in adjusted:
                shift_contract(adjusted[sym], diff)

        expired.append(from_sym)

    return adjusted
    
def build_continuous_chart(
    root: str,
    data_dir: str,
    start: str,
    end: str,
    chart_type: str = "intraday",   # "daily" or "intraday"
    interval: int = 1,              # minutes for intraday; ignored if daily
    rollover: str = "volume",       # only "volume" supported right now
    back_adjust: bool = True
) -> np.ndarray:

    contracts = contracts_in_range(data_dir, root, start, end)

    daily_data = load_daily_contracts(data_dir, contracts)

    if rollover == "volume":
        rolls = volume_based_rollover(contracts, daily_data)
    else:
        rolls = []

    if chart_type == "daily":
        bars_by_contract = daily_data
    elif chart_type == "intraday":
        scid_ticks = load_scid_contracts(data_dir, contracts)
        bars_by_contract = {}
        for sym, ticks in scid_ticks.items():
            bars_by_contract[sym] = resample_to_bars(ticks, minutes=interval)
    else:
        raise ValueError(f"Unknown chart_type: {chart_type}")
    
    if back_adjust:
        bars_by_contract = back_adjust_contracts(daily_data, bars_by_contract if chart_type=="intraday" else None, rolls)

    stitched = stitch_contracts(contracts, bars_by_contract, rolls)

    final = []
    for i in range(stitched.shape[0]):
        if "Date" in stitched.dtype.names:
            dts = yyyymmdd_to_dt64(int(stitched["Date"][i]))
        else:
            dts = micros_to_dt64(stitched["TimeStamp"][i]).astype("datetime64[D]")
        if dts < np.datetime64(start) or dts > np.datetime64(end):
            continue
        final.append(stitched[i])


    if len(final) == 0:
        return np.empty(0, dtype=stitched.dtype)

    return np.array(final, dtype=stitched.dtype)


def debug_build_intraday_chart(
    root: str,
    data_dir: str,
    start: str,
    end: str,
    interval: int = 1,
    rollover: str = "volume",
    back_adjust: bool = True,
):
    print("=== DEBUG: build intraday continuous chart ===")

    # 1️⃣ Find contracts
    contracts = contracts_in_range(data_dir, root, start, end)
    print(f"Contracts in range: {contracts}\n")

    # 2️⃣ Load daily data for roll calculations
    daily_data = load_daily_contracts(data_dir, contracts)
    print(f"Loaded {len(daily_data)} daily files.")
    for sym, arr in daily_data.items():
        print(f"  {sym}: daily rows={arr.size}, closes {arr['Close'][:5]} ...")

    # 3️⃣ Volume-based rollovers
    rolls = volume_based_rollover(contracts, daily_data)
    print("\nRoll schedule:")
    for r in rolls:
        print(f"  {r['from']} -> {r['to']} @ {r['date']}")

    # 4️⃣ Load SCID tick data
    scid_ticks = load_scid_contracts(data_dir, contracts)
    for sym, ticks in scid_ticks.items():
        print(f"\n{sym}: tick records={ticks.size}")
        print("Sample tick prices:", ticks['Price'][:5])

    # 5️⃣ Resample to bars
    bars_by_contract = {}
    for sym, ticks in scid_ticks.items():
        bars = resample_to_bars(ticks, minutes=interval)
        bars_by_contract[sym] = bars
        print(f"\n{sym}: {len(bars)} bars after resampling")
        print(f"  Bar sample: Open={bars['Open'][0]:.4f}, Close={bars['Close'][0]:.4f}")
        print(f"  Range pre-adjust: min={bars['Close'].min():.4f}, max={bars['Close'].max():.4f}")

    # 6️⃣ Apply back-adjustments (this is where the mismatch likely occurs)
    if back_adjust:
        adjusted_intraday = back_adjust_contracts(daily_data, bars_by_contract, rolls)
        print("\nApplied back adjustments:")
        for sym, bars in adjusted_intraday.items():
            print(f"  {sym}: post-adjust min={bars['Close'].min():.4f}, max={bars['Close'].max():.4f}")
    else:
        adjusted_intraday = bars_by_contract

    # 7️⃣ Stitch together
    stitched = stitch_contracts(contracts, adjusted_intraday, rolls)
    print(f"\nStitched continuous chart length: {stitched.size}")
    print(f"  Overall min={stitched['Close'].min():.4f}, max={stitched['Close'].max():.4f}")

    # 8️⃣ Filter to start/end
    final = []
    for i in range(stitched.shape[0]):
        dts = micros_to_dt64(stitched["TimeStamp"][i]).astype("datetime64[D]")
        if np.datetime64(start) <= dts <= np.datetime64(end):
            final.append(stitched[i])

    final = np.array(final, dtype=stitched.dtype)
    print(f"\nFinal chart size: {len(final)} bars")
    print(f"  Final min={final['Close'].min():.4f}, max={final['Close'].max():.4f}")

    print("=== DEBUG COMPLETE ===")
    return final


def plot_candles(chart: np.ndarray, title: str = "Continuous Contract"):
    if chart.size == 0:
        print("No data to plot.")
        return

    # Handle daily vs intraday date
    if "Date" in chart.dtype.names:
        x_vals = [yyyymmdd_to_dt64(int(d)).item() for d in chart["Date"]]
    else:
        x_vals = [utc_to_local(ts) for ts in chart["TimeStamp"]]

    fig = go.Figure(data=[go.Candlestick(
        x=x_vals,
        open=chart["Open"],
        high=chart["High"],
        low=chart["Low"],
        close=chart["Close"],
        increasing_line_color="green",
        decreasing_line_color="red"
    )])

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",   # or "plotly_white"
        width=1000,
        height=600
    )

    fig.show()

# --- Test daily continuous chart ---
#chart = build_continuous_chart(
#    root="MES",
#    data_dir=PATH_DIR,
#    start="2025-06-01",
#    end=END_DATE,
#    chart_type="intraday",
#    interval=1,
#    rollover="volume",
#    back_adjust=True
#)


chart = debug_build_intraday_chart(
    root="MES",
    data_dir=PATH_DIR,
    start="2025-06-01",
    end="2025-07-01",
    interval=1,
    rollover="volume",
    back_adjust=True,
)

plot_candles(chart, title="MES Daily Continuous (Back-Adjusted)")

# ----------------------
# Save to CSV
# ----------------------
