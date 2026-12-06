"""
One-time download of the traded asset and its volatility index → local CSV cache
(F9 reproducibility).

    python download_data.py                         # SPY + ^VIX daily, from 1993
    python download_data.py --ticker BTC-USD --start 2014-09-01 \\
        --out data/btc_vix.csv --dvol BTC            # BTC + ^VIX + SPY + DVOL

Each ticker is fetched on its own (adjusted closes, auto_adjust=True, so SPY's
dividends are in its returns) and keeps its own dates: Date + one column per
ticker.  common.data.load_prices reads the asset's column and common.data.load_vix
aligns the volatility index to the asset's calendar (forward-filling the index
only).  Every other script reads this file instead of hitting yfinance, so all
folds / seeds / reruns use byte-identical data.

Assets that trade every day (crypto) are put on the NYSE calendar
(--calendar auto → SPY when the asset has weekend bars): only the asset's closes
on days SPY traded are kept.  The agents then rebalance on US trading days, a
Monday bar's return covers the weekend before it, every annualization in the code
(√252) stays right, and ^VIX has a print on every bar.  The SPY column is saved
too.  Yahoo's BTC-USD close is the end of the UTC day, about 4 hours after the
SPY and VIX closes of the same date.

--dvol BTC adds Deribit's DVOL index (30-day implied volatility of BTC options,
built like the VIX; published since March 2021) as a "DVOL" column, from
Deribit's public API (no key needed).  It has no values before its start: a run
that needs DVOL earlier stops with an error (load_vix) instead of filling it.

The script stops without writing anything if any series comes back empty: a
missing volatility index must never be replaced silently.
"""
import argparse
import os
import sys
import warnings

import pandas as pd
import yfinance as yf

import config

# yfinance calls pandas with arguments pandas 3.1 deprecates; harmless noise
warnings.filterwarnings("ignore", message="The inplace keyword")

DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def fetch_close(ticker, start, end=None, interval="1d"):
    """Adjusted closes of one ticker, indexed by the exchange's local date."""
    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        return pd.Series(dtype="float64", name=ticker)
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"] if "Close" in df.columns.get_level_values(0) else df
        s = close[ticker] if ticker in close.columns else close.iloc[:, 0]
    else:
        s = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:              # crypto comes in UTC, SPY in New York time:
        idx = idx.tz_localize(None)     # keep each exchange's own calendar date
    s = pd.Series(s.to_numpy(dtype="float64"), index=idx.normalize(), name=ticker)
    return s[~s.index.duplicated(keep="last")].dropna()


def fetch_dvol(currency="BTC", start="2021-01-01", end=None, get=None):
    """
    Daily close of Deribit's DVOL index for `currency`, indexed by UTC date.
    Pages backwards: the API's `continuation` is the next request's end_timestamp.
    `get(params) -> json` can be replaced in tests.
    """
    if get is None:
        import requests

        def get(params):
            r = requests.get(DERIBIT_DVOL_URL, params=params, timeout=30)
            r.raise_for_status()
            return r.json()

    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    t1 = int((pd.Timestamp(end, tz="UTC") if end else
              pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
    rows = []
    for _ in range(500):
        js = get({"currency": currency, "start_timestamp": t0,
                  "end_timestamp": t1, "resolution": "1D"})
        if "error" in js or "result" not in js:
            raise RuntimeError(f"Deribit API error: {js.get('error', js)}")
        data = js["result"].get("data") or []
        rows += data
        cont = js["result"].get("continuation")
        if not data or not cont or cont >= t1 or cont <= t0:
            break
        t1 = int(cont)
    if not rows:
        return pd.Series(dtype="float64", name="DVOL")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
    idx = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None)
    s = pd.Series(df["close"].to_numpy(dtype="float64"),
                  index=pd.DatetimeIndex(idx).normalize(), name="DVOL")
    return s[~s.index.duplicated(keep="last")].sort_index().dropna()


def trades_on_weekends(s):
    return len(s) > 0 and float((s.index.dayofweek >= 5).mean()) > 0.05


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker",   default=config.TICKER)
    p.add_argument("--vix",      default="^VIX",
                   help="Volatility index from Yahoo (always ^VIX unless you change it)")
    p.add_argument("--start",    default=config.DOWNLOAD_START)
    p.add_argument("--end",      default=None)
    p.add_argument("--interval", default=config.INTERVAL)
    p.add_argument("--out",      default=config.DATA_CSV)
    p.add_argument("--calendar", default="auto",
                   help="Keep the asset only on this ticker's trading days. auto = "
                        "SPY for assets with weekend bars (crypto), else none")
    p.add_argument("--dvol",     default=None, choices=["BTC", "ETH"],
                   help="Also save Deribit's DVOL implied-vol index for this coin")
    args = p.parse_args()

    tickers = [args.ticker, args.vix]
    print(f"Downloading {', '.join(tickers)} from {args.start} ...")
    cols = {t: fetch_close(t, args.start, args.end, args.interval) for t in tickers}

    calendar = args.calendar
    if calendar == "auto":
        calendar = "SPY" if trades_on_weekends(cols[args.ticker]) else "none"
    if calendar != "none":
        if calendar not in cols:
            print(f"Downloading {calendar} (trading calendar) ...")
            cols[calendar] = fetch_close(calendar, args.start, args.end,
                                         args.interval)
        if calendar not in tickers:
            tickers.append(calendar)
    if args.dvol:
        print(f"Downloading Deribit DVOL ({args.dvol}) ...")
        try:
            cols["DVOL"] = fetch_dvol(args.dvol, args.start, args.end)
        except Exception as e:
            sys.exit(f"ERROR: DVOL download failed ({e}). Nothing written.")
        tickers.append("DVOL")

    empty = [t for t in tickers if cols[t].empty]
    if empty:
        sys.exit(f"ERROR: no data for {empty}. Nothing written. Yahoo sometimes "
                 "returns empty data; run the script again in a few minutes.")
    if any((cols[t] <= 0).any() for t in tickers):
        sys.exit("ERROR: non-positive values in the download. Nothing written.")

    if calendar != "none":
        asset, cal = cols[args.ticker], cols[calendar].index
        kept = asset[asset.index.isin(cal)]
        print(f"  {args.ticker} put on the {calendar} calendar: {len(kept)} of "
              f"{len(asset)} closes kept ({len(asset) - len(kept)} weekend/holiday "
              f"closes dropped; {int((~cal[cal >= asset.index[0]].isin(asset.index)).sum())} "
              f"{calendar} days without a {args.ticker} close)")
        cols[args.ticker] = kept

    for t in tickers:
        s = cols[t]
        print(f"  {t:<8} {len(s):>6} bars  {s.index[0].date()} → {s.index[-1].date()}"
              f"  (min {s.min():.2f}, max {s.max():.2f})")
    asset = cols[args.ticker]
    for v in [args.vix] + (["DVOL"] if args.dvol else []):
        after = asset.index[asset.index >= cols[v].index[0]]
        miss = after.difference(cols[v].index)
        print(f"  {args.ticker} days without a {v} close (from {v}'s first day): "
              f"{len(miss)} (the index is forward-filled on those days, prices never are)")

    out = pd.concat([cols[t] for t in tickers], axis=1, sort=True)
    out.index.name = "Date"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.dropna(how="all").reset_index().to_csv(args.out, index=False)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
