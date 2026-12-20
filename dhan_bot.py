import csv
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DHAN_BASE = "https://api.dhan.co/v2"
CONFIG_PATH = Path("bot_config.txt")
STATE_PATH = Path("active_trade_state.json")
TRADE_LOG_PATH = Path("trade_log.csv")
SCRIP_PATH = Path("data/dhan_scrip_master.csv")
IST = ZoneInfo("Asia/Kolkata")

TRADE_LOG_COLUMNS = [
    "trade_id",
    "symbol",
    "security_id",
    "qty",
    "entry_date",
    "entry_price",
    "exit_date",
    "exit_price",
    "status",
    "pnl",
    "pnl_pct",
    "exit_reason",
]

SYMBOL_FILE_CANDIDATES = [
    Path("ind_niftylargemidcap250list.csv"),
    Path("data/ind_niftylargemidcap250list.csv"),
    Path("data/nifty250_symbols.txt"),
    Path("nifty250_symbols.txt"),
]

DEFAULT_CONFIG = {
    "DRY_RUN": "false",
    "RUN_TIME_IST": "09:15",
    "RUN_WINDOW_MINUTES": "60",
    "ONLY_WEEKDAYS": "true",
    "DROP_INCOMPLETE_TODAY_BAR": "true",
    "CAPITAL": "25000",
    "MAX_HOLD_DAYS": "5",
    "TEST_QTY": "0",
    "EMA_PERIOD": "200",
    "SMA_EXIT_PERIOD": "5",
    "RSI_PERIOD": "2",
    "RSI_BUY_THRESHOLD": "10",
    "YF_PERIOD": "1y",
    "YF_INTERVAL": "1d",
}


def parse_bool(value: str | None, default: bool = False) -> bool:
    s = (value or "").strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return default


def resolve_dry_run(cfg: dict[str, str]) -> bool:
    env_val = os.getenv("DRY_RUN", "").strip().lower()
    if env_val in {"true", "false"}:
        return env_val == "true"
    return parse_bool(cfg.get("DRY_RUN"), default=False)


def passes_schedule_gate(cfg: dict[str, str]) -> bool:
    event_name = os.getenv("GITHUB_EVENT_NAME", "manual").strip().lower()
    if event_name != "schedule":
        return True

    now_ist = datetime.now(IST)
    if parse_bool(cfg.get("ONLY_WEEKDAYS"), default=True) and now_ist.weekday() >= 5:
        print(f"[GATE] Weekend ({now_ist.strftime('%A')}); skipping scheduled run.")
        return False

    holidays = {
        item.strip()
        for item in cfg.get("NSE_HOLIDAYS", "").split(",")
        if item.strip()
    }
    today_str = now_ist.strftime("%Y-%m-%d")
    if today_str in holidays:
        print(f"[GATE] NSE holiday ({today_str}); skipping scheduled run.")
        return False

    run_time_str = cfg.get("RUN_TIME_IST", "09:15").strip()
    window_mins = float(cfg.get("RUN_WINDOW_MINUTES", "60"))
    try:
        hh, mm = map(int, run_time_str.split(":", 1))
        target = now_ist.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except ValueError:
        print(f"[GATE] Invalid RUN_TIME_IST='{run_time_str}'; allowing run.")
        return True

    diff_mins = abs((now_ist - target).total_seconds()) / 60.0
    if diff_mins > window_mins:
        print(
            f"[GATE] Current IST={now_ist.strftime('%H:%M')} outside "
            f"{run_time_str} +/-{window_mins:.0f}m window; skipping."
        )
        return False

    print(
        f"[GATE] Passed schedule check: IST={now_ist.strftime('%H:%M')} "
        f"within {run_time_str} +/-{window_mins:.0f}m."
    )
    return True


def load_config(path: Path = CONFIG_PATH) -> dict[str, str]:
    cfg = dict(DEFAULT_CONFIG)
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().upper()
            value = value.strip().strip('"').strip("'")
            if key:
                cfg[key] = value
    for key in list(cfg.keys()):
        if key == "DRY_RUN":
            continue
        env_val = os.getenv(key, "").strip()
        if env_val != "":
            cfg[key] = env_val
    return cfg


def dhan_proxies() -> dict | None:
    proxy_url = os.getenv("PROXY_URL", "").strip()
    return {"http": proxy_url, "https": proxy_url} if proxy_url else None


def dhan_headers() -> dict:
    token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    return {
        "access-token": token,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def verify_egress_ip() -> str | None:
    proxies = dhan_proxies()
    if not proxies:
        print("[IP] No PROXY_URL set; using runner direct IP.")
        return None
    resp = requests.get("https://api.ipify.org", proxies=proxies, timeout=15)
    resp.raise_for_status()
    ip = resp.text.strip()
    print(f"[IP] Dhan proxy egress IPv4: {ip}")
    return ip


def verify_dhan_auth() -> None:
    token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    if not token:
        print("[AUTH] DHAN_ACCESS_TOKEN not set; skipping read-only check.")
        return
    try:
        resp = requests.get(
            f"{DHAN_BASE}/fundlimit",
            headers=dhan_headers(),
            proxies=dhan_proxies(),
            timeout=20,
        )
        print(f"[AUTH] Dhan /fundlimit status: {resp.status_code}")
        if resp.status_code >= 400:
            print(f"[AUTH] Response body: {resp.text[:300]}")
    except Exception as exc:
        print(f"[AUTH] Read-only check error: {exc}")


def load_symbols() -> list[str]:
    for path in SYMBOL_FILE_CANDIDATES:
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            col = next(
                (
                    c
                    for c in ("Symbol", "SYMBOL", "Ticker", "TICKER", "SYMBOL_NAME")
                    if c in df.columns
                ),
                None,
            )
            if col:
                symbols = [
                    str(s).strip().upper()
                    for s in df[col].dropna().tolist()
                    if str(s).strip()
                ]
                print(f"[SYMBOLS] Loaded {len(symbols)} symbols from {path} (column: {col}).")
                return symbols
        else:
            symbols = [
                line.strip().upper()
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            print(f"[SYMBOLS] Loaded {len(symbols)} symbols from {path}.")
            return symbols
    print("[SYMBOLS] No symbol list file found.")
    return []


def load_security_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not SCRIP_PATH.exists():
        print(f"[SCRIP] Missing {SCRIP_PATH}.")
        return mapping
    with SCRIP_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            exch = (row.get("EXCH_ID") or row.get("SEM_EXM_EXCH_ID") or "").strip()
            seg = (row.get("SEGMENT") or row.get("SEM_SEGMENT") or "").strip()
            if exch in {"NSE", "NSE_EQ"} and seg in {"E", "EQ"}:
                sym = (
                    row.get("SYMBOL_NAME")
                    or row.get("TRADING_SYMBOL")
                    or row.get("SEM_TRADING_SYMBOL")
                    or ""
                ).strip().upper()
                sec_id = (
                    row.get("SECURITY_ID")
                    or row.get("SEM_SMST_SECURITY_ID")
                    or ""
                ).strip()
                if sym and sec_id:
                    mapping[sym] = sec_id
    return mapping


def compute_rsi(series: pd.Series, period: int = 2) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def fetch_indicators(
    symbols: list[str],
    ema_period: int,
    sma_exit_period: int,
    rsi_period: int,
    yf_period: str,
    yf_interval: str,
    drop_incomplete_today_bar: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    if not symbols:
        return pd.DataFrame(), {}
    tickers = [f"{s}.NS" for s in symbols]
    data = yf.download(
        tickers,
        period=yf_period,
        interval=yf_interval,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    today_ist = datetime.now(IST).date()
    min_bars = max(ema_period + 5, sma_exit_period + 2, rsi_period + 3)
    rows = []
    close_series_map: dict[str, pd.Series] = {}

    for sym in symbols:
        tk = f"{sym}.NS"
        try:
            df = data[tk] if isinstance(data.columns, pd.MultiIndex) else data
        except Exception:
            continue
        if df is None or df.empty or "Close" not in df:
            continue
        close = df["Close"].dropna()
        if close.empty:
            continue
        if drop_incomplete_today_bar:
            last_dt = pd.to_datetime(close.index[-1])
            last_date = (
                last_dt.tz_convert(IST).date()
                if getattr(last_dt, "tzinfo", None)
                else last_dt.date()
            )
            if last_date == today_ist:
                close = close.iloc[:-1]
        if close.empty:
            continue
        close_series_map[sym] = close
        if len(close) < min_bars:
            continue
        ema_val = close.ewm(span=ema_period, adjust=False).mean().iloc[-1]
        sma_val = close.rolling(sma_exit_period).mean().iloc[-1]
        rsi_val = compute_rsi(close, rsi_period).iloc[-1]
        rows.append(
            {
                "symbol": sym,
                "close": float(close.iloc[-1]),
                "ema": float(ema_val),
                "sma": float(sma_val),
                "rsi": float(rsi_val),
            }
        )
    return pd.DataFrame(rows), close_series_map


def elapsed_trading_days(
    entry_date_str: str | None,
    close_series: pd.Series | None,
    fallback_days_held: int = 0,
) -> int:
    if not entry_date_str:
        return fallback_days_held + 1

    try:
        entry_dt = date.fromisoformat(entry_date_str)
    except ValueError:
        return fallback_days_held + 1

    if close_series is not None and not close_series.empty:
        bar_dates = pd.to_datetime(close_series.index).date
        return int(sum(1 for d in bar_dates if d > entry_dt))

    today_ist = datetime.now(IST).date()
    if today_ist <= entry_dt:
        return 0
    return int(np.busday_count(entry_dt.isoformat(), today_ist.isoformat()))


def place_cnc_order(
    client_id: str,
    security_id: str,
    side: str,
    qty: int,
    dry_run: bool,
) -> dict:
    corr_id = f"swing-{security_id}-{int(datetime.now(timezone.utc).timestamp())}"[:30]
    payload = {
        "dhanClientId": client_id,
        "correlationId": corr_id,
        "transactionType": side,
        "exchangeSegment": "NSE_EQ",
        "productType": "CNC",
        "orderType": "MARKET",
        "validity": "DAY",
        "securityId": str(security_id),
        "quantity": int(qty),
        "price": 0,
    }
    if dry_run:
        print(f"[DRY_RUN] {side} {qty} sec_id={security_id} (corr_id={corr_id})")
        return {"dry_run": True}

    resp = requests.post(
        f"{DHAN_BASE}/orders",
        headers=dhan_headers(),
        json=payload,
        proxies=dhan_proxies(),
        timeout=20,
    )
    if not resp.ok:
        print(f"[DHAN_ERROR] status={resp.status_code} body={resp.text}")
        resp.raise_for_status()
    result = resp.json()
    print(f"[LIVE_ORDER] {side} {qty} sec_id={security_id} -> {result}")
    return result


def load_trade_log() -> list[dict[str, str]]:
    if not TRADE_LOG_PATH.exists():
        return []
    with TRADE_LOG_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_trade_log(rows: list[dict[str, str]]) -> None:
    with TRADE_LOG_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_LOG_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in TRADE_LOG_COLUMNS})


def append_open_trade_log(
    trade_id: str,
    symbol: str,
    security_id: str,
    qty: int,
    entry_date: str,
    entry_price: float,
) -> None:
    rows = load_trade_log()
    rows.append(
        {
            "trade_id": trade_id,
            "symbol": symbol,
            "security_id": str(security_id),
            "qty": str(qty),
            "entry_date": entry_date,
            "entry_price": f"{entry_price:.2f}",
            "exit_date": "",
            "exit_price": "",
            "status": "OPEN",
            "pnl": "",
            "pnl_pct": "",
            "exit_reason": "",
        }
    )
    write_trade_log(rows)


def close_trade_log(
    trade_id: str | None,
    symbol: str,
    qty: int,
    entry_date: str,
    entry_price: float,
    exit_date: str,
    exit_price: float,
    exit_reason: str,
) -> None:
    pnl = (exit_price - entry_price) * qty
    pnl_pct = ((exit_price - entry_price) / entry_price * 100.0) if entry_price else 0.0

    rows = load_trade_log()
    updated = False
    for r in reversed(rows):
        matches_id = bool(trade_id) and r.get("trade_id") == trade_id
        matches_open_sym = (not trade_id) and r.get("symbol") == symbol and r.get("status") == "OPEN"
        if matches_id or matches_open_sym:
            r["exit_date"] = exit_date
            r["exit_price"] = f"{exit_price:.2f}"
            r["status"] = "CLOSED"
            r["pnl"] = f"{pnl:.2f}"
            r["pnl_pct"] = f"{pnl_pct:.2f}"
            r["exit_reason"] = exit_reason
            updated = True
            break

    if not updated:
        rows.append(
            {
                "trade_id": trade_id or f"trd-{symbol}-{exit_date}",
                "symbol": symbol,
                "security_id": "",
                "qty": str(qty),
                "entry_date": entry_date,
                "entry_price": f"{entry_price:.2f}" if entry_price else "",
                "exit_date": exit_date,
                "exit_price": f"{exit_price:.2f}",
                "status": "CLOSED",
                "pnl": f"{pnl:.2f}" if entry_price else "",
                "pnl_pct": f"{pnl_pct:.2f}" if entry_price else "",
                "exit_reason": exit_reason,
            }
        )

    write_trade_log(rows)


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"active_trade": None}
    return json.loads(STATE_PATH.read_text(encoding="utf-8-sig"))


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    if not passes_schedule_gate(cfg):
        return

    dry_run = resolve_dry_run(cfg)
    client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
    if not dry_run and not os.getenv("PROXY_URL", "").strip():
        raise RuntimeError("PROXY_URL is required for live Dhan orders (DRY_RUN=false).")

    capital = float(cfg["CAPITAL"])
    max_hold_days = int(cfg["MAX_HOLD_DAYS"])
    test_qty = int(cfg["TEST_QTY"])
    ema_period = int(cfg["EMA_PERIOD"])
    sma_exit_period = int(cfg["SMA_EXIT_PERIOD"])
    rsi_period = int(cfg["RSI_PERIOD"])
    rsi_buy_threshold = float(cfg["RSI_BUY_THRESHOLD"])
    yf_period = cfg["YF_PERIOD"]
    yf_interval = cfg["YF_INTERVAL"]
    drop_today_bar = parse_bool(cfg.get("DROP_INCOMPLETE_TODAY_BAR"), default=True)

    print(
        f"[CONFIG] source={CONFIG_PATH} (exists={CONFIG_PATH.exists()}) "
        f"DRY_RUN={dry_run}, RUN_TIME_IST={cfg['RUN_TIME_IST']}±{cfg['RUN_WINDOW_MINUTES']}m, "
        f"DROP_TODAY_BAR={drop_today_bar}, CAPITAL={capital}, MAX_HOLD_DAYS={max_hold_days}, "
        f"TEST_QTY={test_qty}, EMA={ema_period}, SMA_EXIT={sma_exit_period}, "
        f"RSI({rsi_period})<{rsi_buy_threshold}"
    )

    verify_egress_ip()
    verify_dhan_auth()

    symbols = load_symbols()
    sec_map = load_security_map()
    print(f"[SCAN] Loaded {len(symbols)} symbols, mapped {len(sec_map)} NSE equity IDs.")

    df, close_series_map = fetch_indicators(
        symbols=symbols,
        ema_period=ema_period,
        sma_exit_period=sma_exit_period,
        rsi_period=rsi_period,
        yf_period=yf_period,
        yf_interval=yf_interval,
        drop_incomplete_today_bar=drop_today_bar,
    )
    state = load_state()
    trade = state.get("active_trade")

    if trade:
        sym = trade["symbol"]
        entry_date_str = trade.get("entry_date", "")
        entry_price = float(trade.get("entry_price", 0.0) or 0.0)
        qty = int(trade.get("qty", 0))
        prev_days_held = int(trade.get("days_held", 0))
        close_series = close_series_map.get(sym)

        days_held = elapsed_trading_days(
            entry_date_str=entry_date_str,
            close_series=close_series,
            fallback_days_held=prev_days_held,
        )
        trade["days_held"] = days_held

        row = df[df["symbol"] == sym] if not df.empty else pd.DataFrame()
        sma_exit = False
        exit_price = entry_price
        if not row.empty:
            exit_price = float(row.iloc[0]["close"])
            sma_exit = exit_price > float(row.iloc[0]["sma"])
        elif close_series is not None and not close_series.empty:
            exit_price = float(close_series.iloc[-1])

        hold_exit = days_held >= max_hold_days
        exit_hit = hold_exit or sma_exit

        if hold_exit and sma_exit:
            exit_reason = "BOTH"
        elif sma_exit:
            exit_reason = "SMA_EXIT"
        elif hold_exit:
            exit_reason = "MAX_HOLD_DAYS"
        else:
            exit_reason = ""

        print(
            f"[EXIT_CHECK] {sym} entry_date={entry_date_str} "
            f"days_held={days_held} max_hold_days={max_hold_days} exit_hit={exit_hit}"
        )
        if exit_hit:
            place_cnc_order(client_id, trade["security_id"], "SELL", qty, dry_run)
            if not dry_run:
                exit_date_ist = datetime.now(IST).strftime("%Y-%m-%d")
                close_trade_log(
                    trade_id=trade.get("trade_id"),
                    symbol=sym,
                    qty=qty,
                    entry_date=entry_date_str,
                    entry_price=entry_price,
                    exit_date=exit_date_ist,
                    exit_price=exit_price,
                    exit_reason=exit_reason,
                )
                state["active_trade"] = None
        save_state(state)
        return

    if df.empty:
        print("[SCAN] No indicator rows available.")
        return

    candidates = df[
        (df["close"] > df["ema"]) & (df["rsi"] < rsi_buy_threshold)
    ].sort_values("rsi")
    print(f"[SCAN] Candidates found: {len(candidates)}")
    for _, row in candidates.iterrows():
        sym = row["symbol"]
        sec_id = sec_map.get(sym)
        if not sec_id:
            continue
        qty = test_qty if test_qty > 0 else max(1, int(capital // row["close"]))
        entry_price = float(row["close"])
        entry_date_ist = datetime.now(IST).strftime("%Y-%m-%d")
        trade_id = f"trd-{sym}-{int(datetime.now(timezone.utc).timestamp())}"

        print(
            f"[SIGNAL] BUY {sym} (sec_id={sec_id}) close={entry_price:.2f} "
            f"ema{ema_period}={row['ema']:.2f} rsi{rsi_period}={row['rsi']:.2f} qty={qty}"
        )
        place_cnc_order(client_id, sec_id, "BUY", qty, dry_run)
        if not dry_run:
            state["active_trade"] = {
                "trade_id": trade_id,
                "symbol": sym,
                "security_id": sec_id,
                "qty": qty,
                "entry_price": entry_price,
                "entry_date": entry_date_ist,
                "days_held": 0,
            }
            save_state(state)
            append_open_trade_log(
                trade_id=trade_id,
                symbol=sym,
                security_id=sec_id,
                qty=qty,
                entry_date=entry_date_ist,
                entry_price=entry_price,
            )
        break


if __name__ == "__main__":
    main()
