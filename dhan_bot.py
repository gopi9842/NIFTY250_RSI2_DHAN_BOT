from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyotp
import requests
import yfinance as yf

DHAN_BASE = "https://api.dhan.co/v2"
IST = ZoneInfo("Asia/Kolkata")

CONFIG_PATH = Path("bot_config.txt")
STATE_PATH = Path("active_trade_state.json")
TRADE_LOG_PATH = Path("trade_log.csv")
SCRIP_PATH = Path("dhan_scrip_master.csv")

SCRIP_FILE_CANDIDATES = (
    Path("dhan_scrip_master.csv"),
    Path("data/dhan_scrip_master.csv"),
)

SYMBOL_FILE_CANDIDATES = (
    Path("ind_niftylargemidcap250list.csv"),
    Path("data/ind_niftylargemidcap250list.csv"),
    Path("data/nifty250_symbols.txt"),
    Path("nifty250_symbols.txt"),
)

TRADE_LOG_COLUMNS = (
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
)

TERMINAL_FAILED_STATUSES = {"REJECTED", "CANCELLED", "EXPIRED", "DELETED"}
OPEN_ORDER_STATUSES = {
    "PENDING",
    "TRANSIT",
    "OPEN",
    "PART_TRADED",
}
AMO_OPEN_STATUSES = OPEN_ORDER_STATUSES | {"AFTER_MARKET_ORDER_REQ_RECEIVED"}


@dataclass(frozen=True)
class StrategyConfig:
    dry_run: bool
    run_time_ist: str
    run_window_minutes: float
    amo_window_start_ist: str
    amo_window_end_ist: str
    amo_time: str
    only_weekdays: bool
    drop_incomplete_today_bar: bool
    nse_holidays: frozenset[str]
    capital: float
    max_hold_days: int
    test_qty: int
    ema_period: int
    ema_slope_lookback: int
    sma_exit_period: int
    rsi_period: int
    rsi_buy_threshold: float
    yf_period: str
    yf_interval: str
    index_filter_enabled: bool
    index_symbol: str
    index_ema_period: int
    order_fill_timeout_s: float
    order_fill_poll_s: float
    block_on_inventory_api_error: bool
    first_run_limit_cutoff_ist: str


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nifty 250 RSI2 Dhan Bot")
    parser.add_argument(
        "--close-trade",
        action="store_true",
        help="Manually close active_trade immediately (bypasses SMA/MAX_HOLD_DAYS checks).",
    )
    parser.add_argument(
        "--sell-type",
        choices=("MARKET", "LIMIT"),
        default="MARKET",
        help="Order type for manual close (default: MARKET).",
    )
    parser.add_argument(
        "--limit-price",
        type=float,
        default=0.0,
        help="Limit price when --sell-type LIMIT (rounded to ₹0.05 tick).",
    )
    parser.add_argument(
        "--amo",
        action="store_true",
        help="Place manual close as an After Market Order (AMO).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive y/N confirmation (useful for CI/workflow_dispatch).",
    )
    args, _ = parser.parse_known_args()
    return args


def parse_bool(value: str | None, default: bool = False) -> bool:
    s = (value or "").strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return default


def parse_hhmm_to_mins(value: str, fallback_mins: int) -> int:
    try:
        hh, mm = map(int, value.strip().split(":", 1))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh * 60 + mm
    except ValueError:
        pass
    return fallback_mins


def resolve_dry_run(raw_cfg: dict[str, str]) -> bool:
    env_val = os.getenv("DRY_RUN", "").strip().lower()
    if env_val in {"true", "false"}:
        return env_val == "true"
    return parse_bool(raw_cfg.get("DRY_RUN"), default=False)


def round_to_tick(price: float, tick: float = 0.05) -> float:
    return round(round(float(price) / tick) * tick, 2)


def load_config(path: Path = CONFIG_PATH) -> StrategyConfig:
    raw: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key, val = s.split("=", 1)
            key = key.strip().upper()
            val = val.strip().strip('"').strip("'")
            if key:
                raw[key] = val

    for key in (
        "RUN_TIME_IST",
        "RUN_WINDOW_MINUTES",
        "AMO_WINDOW_START_IST",
        "AMO_WINDOW_END_IST",
        "AMO_TIME",
        "ONLY_WEEKDAYS",
        "DROP_INCOMPLETE_TODAY_BAR",
        "NSE_HOLIDAYS",
        "CAPITAL",
        "MAX_HOLD_DAYS",
        "TEST_QTY",
        "EMA_PERIOD",
        "EMA_SLOPE_LOOKBACK",
        "SMA_EXIT_PERIOD",
        "RSI_PERIOD",
        "RSI_BUY_THRESHOLD",
        "YF_PERIOD",
        "YF_INTERVAL",
        "INDEX_FILTER_ENABLED",
        "INDEX_SYMBOL",
        "INDEX_EMA_PERIOD",
        "ORDER_FILL_TIMEOUT_S",
        "ORDER_FILL_POLL_S",
        "BLOCK_ON_INVENTORY_API_ERROR",
        "FIRST_RUN_LIMIT_CUTOFF_IST",
    ):
        env_val = os.getenv(key, "").strip()
        if env_val:
            raw[key] = env_val

    holidays = frozenset(
        item.strip() for item in raw.get("NSE_HOLIDAYS", "").split(",") if item.strip()
    )
    return StrategyConfig(
        dry_run=resolve_dry_run(raw),
        run_time_ist=raw.get("RUN_TIME_IST", "09:15").strip(),
        run_window_minutes=float(raw.get("RUN_WINDOW_MINUTES", "450")),
        amo_window_start_ist=raw.get("AMO_WINDOW_START_IST", "08:00").strip(),
        amo_window_end_ist=raw.get("AMO_WINDOW_END_IST", "09:00").strip(),
        amo_time=(raw.get("AMO_TIME", "OPEN").strip().upper() or "OPEN"),
        only_weekdays=parse_bool(raw.get("ONLY_WEEKDAYS"), default=True),
        drop_incomplete_today_bar=parse_bool(raw.get("DROP_INCOMPLETE_TODAY_BAR"), default=True),
        nse_holidays=holidays,
        capital=float(raw.get("CAPITAL", "50000")),
        max_hold_days=int(raw.get("MAX_HOLD_DAYS", "5")),
        test_qty=int(raw.get("TEST_QTY", "1")),
        ema_period=int(raw.get("EMA_PERIOD", "200")),
        ema_slope_lookback=int(raw.get("EMA_SLOPE_LOOKBACK", "20")),
        sma_exit_period=int(raw.get("SMA_EXIT_PERIOD", "5")),
        rsi_period=int(raw.get("RSI_PERIOD", "2")),
        rsi_buy_threshold=float(raw.get("RSI_BUY_THRESHOLD", "10")),
        yf_period=raw.get("YF_PERIOD", "1y").strip(),
        yf_interval=raw.get("YF_INTERVAL", "1d").strip(),
        index_filter_enabled=parse_bool(raw.get("INDEX_FILTER_ENABLED"), default=True),
        index_symbol=raw.get("INDEX_SYMBOL", "^NSEI").strip() or "^NSEI",
        index_ema_period=int(raw.get("INDEX_EMA_PERIOD", "100")),
        order_fill_timeout_s=float(raw.get("ORDER_FILL_TIMEOUT_S", "120")),
        order_fill_poll_s=float(raw.get("ORDER_FILL_POLL_S", "2.0")),
        block_on_inventory_api_error=parse_bool(
            raw.get("BLOCK_ON_INVENTORY_API_ERROR"), default=False
        ),
        first_run_limit_cutoff_ist=raw.get("FIRST_RUN_LIMIT_CUTOFF_IST", "09:45").strip(),
    )


def is_premarket_amo_window(cfg: StrategyConfig) -> bool:
    now_ist = datetime.now(IST)
    now_mins = now_ist.hour * 60 + now_ist.minute
    start_mins = parse_hhmm_to_mins(cfg.amo_window_start_ist, 8 * 60)
    end_mins = parse_hhmm_to_mins(cfg.amo_window_end_ist, 9 * 60)
    return start_mins <= now_mins <= end_mins


def is_first_morning_run(cfg: StrategyConfig, state: dict[str, Any]) -> bool:
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    if state.get("limit_sell_attempt_date") == today_str:
        return False

    cutoff_mins = parse_hhmm_to_mins(cfg.first_run_limit_cutoff_ist, 9 * 60 + 45)
    now_mins = now_ist.hour * 60 + now_ist.minute
    return now_mins <= cutoff_mins


def passes_schedule_gate(cfg: StrategyConfig) -> bool:
    if os.getenv("GITHUB_EVENT_NAME", "manual").strip().lower() != "schedule":
        return True

    now_ist = datetime.now(IST)
    if cfg.only_weekdays and now_ist.weekday() >= 5:
        print(f"[GATE] Weekend ({now_ist.strftime('%A')}); skipping scheduled run.")
        return False

    today_str = now_ist.strftime("%Y-%m-%d")
    if today_str in cfg.nse_holidays:
        print(f"[GATE] NSE holiday ({today_str}); skipping scheduled run.")
        return False

    now_mins = now_ist.hour * 60 + now_ist.minute
    amo_start = parse_hhmm_to_mins(cfg.amo_window_start_ist, 8 * 60)
    amo_end = parse_hhmm_to_mins(cfg.amo_window_end_ist, 9 * 60)
    in_amo = amo_start <= now_mins <= amo_end
    in_market = (9 * 60 + 15) <= now_mins <= (15 * 60 + 25)

    if not (in_amo or in_market):
        print(f"[GATE] Outside AMO & NSE market windows ({now_ist.strftime('%H:%M')} IST); skipping.")
        return False

    if in_amo:
        print(f"[GATE] Passed pre-market AMO window: IST={now_ist.strftime('%H:%M')}.")
        return True

    try:
        hh, mm = map(int, cfg.run_time_ist.split(":", 1))
        target = now_ist.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except ValueError:
        print(f"[GATE] Invalid RUN_TIME_IST='{cfg.run_time_ist}'; allowing run.")
        return True

    diff_mins = abs((now_ist - target).total_seconds()) / 60.0
    if diff_mins > cfg.run_window_minutes:
        print(
            f"[GATE] IST={now_ist.strftime('%H:%M')} outside "
            f"{cfg.run_time_ist} +/-{cfg.run_window_minutes:.0f}m; skipping."
        )
        return False

    print(
        f"[GATE] Passed market window: IST={now_ist.strftime('%H:%M')} "
        f"within {cfg.run_time_ist} +/-{cfg.run_window_minutes:.0f}m."
    )
    return True


def resolve_dhan_access_token(client_id: str, proxy_url: str) -> str:
    """Mint a fresh Dhan access token strictly via PIN + TOTP (no static token fallback)."""
    pin = os.getenv("DHAN_PIN", "").strip()
    totp_secret = os.getenv("DHAN_TOTP_SECRET", "").strip().replace(" ", "")

    if not (client_id and pin and totp_secret):
        raise RuntimeError(
            "TOTP-only auth requires DHAN_CLIENT_ID, DHAN_PIN, and DHAN_TOTP_SECRET."
        )

    proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
    totp = pyotp.TOTP(totp_secret)
    last_error = ""

    for attempt in range(1, 4):
        try:
            totp_code = totp.now()
            resp = requests.post(
                "https://auth.dhan.co/app/generateAccessToken",
                params={
                    "dhanClientId": client_id,
                    "pin": pin,
                    "totp": totp_code,
                },
                proxies=proxies,
                timeout=20,
            )
            if resp.ok:
                data = resp.json()
                token = (
                    data.get("accessToken") if isinstance(data, dict) else ""
                ) or (
                    data.get("data", {}).get("accessToken")
                    if isinstance(data, dict) and isinstance(data.get("data"), dict)
                    else ""
                )
                if token:
                    print(
                        f"[AUTH] Generated fresh Dhan access token via PIN + TOTP "
                        f"(attempt {attempt})."
                    )
                    return str(token).strip()
                last_error = f"status={resp.status_code} body={resp.text[:200]}"
            else:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            print(f"[AUTH] TOTP attempt {attempt} failed: {last_error}")
        except Exception as exc:
            last_error = str(exc)
            print(f"[AUTH] TOTP attempt {attempt} error: {exc}")

        if attempt < 3:
            sleep_s = max(2.0, 31.0 - (time.time() % 30.0))
            print(f"[AUTH] Retrying TOTP login in {sleep_s:.1f}s...")
            time.sleep(sleep_s)

    raise RuntimeError(
        f"Failed to generate Dhan access token via TOTP after 3 attempts: {last_error}"
    )


def _extract_order_id(order_resp: dict[str, Any]) -> str:
    if not isinstance(order_resp, dict):
        return ""
    for key in ("orderId", "order_id", "id"):
        val = order_resp.get(key)
        if val:
            return str(val).strip()
    data = order_resp.get("data")
    if isinstance(data, dict):
        for key in ("orderId", "order_id", "id"):
            val = data.get(key)
            if val:
                return str(val).strip()
    return ""


def _extract_fill_price(order_status: dict[str, Any], fallback: float) -> float:
    if not isinstance(order_status, dict):
        return fallback
    payload = (
        order_status.get("data")
        if isinstance(order_status.get("data"), dict)
        else order_status
    )
    for key in ("averageTradedPrice", "avgPrice", "tradedPrice", "price"):
        val = payload.get(key)
        if val is not None:
            try:
                parsed = float(val)
                if parsed > 0:
                    return parsed
            except (TypeError, ValueError):
                continue
    return fallback


class DhanClient:
    def __init__(self, client_id: str, access_token: str, proxy_url: str) -> None:
        self.client_id = client_id.strip()
        self.access_token = access_token.strip()
        self.proxy_url = proxy_url.strip()
        self.proxies = (
            {"http": self.proxy_url, "https": self.proxy_url} if self.proxy_url else None
        )

    def headers(self) -> dict[str, str]:
        return {
            "access-token": self.access_token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def verify_egress_ip(self) -> str | None:
        if not self.proxies:
            print("[IP] No PROXY_URL set; using runner direct IP.")
            return None
        resp = requests.get("https://api.ipify.org", proxies=self.proxies, timeout=15)
        resp.raise_for_status()
        ip = resp.text.strip()
        print(f"[IP] Dhan proxy egress IPv4: {ip}")
        return ip

    def verify_auth(self) -> None:
        resp = requests.get(
            f"{DHAN_BASE}/fundlimit",
            headers=self.headers(),
            proxies=self.proxies,
            timeout=20,
        )
        print(f"[AUTH] Dhan /fundlimit status: {resp.status_code}")
        if resp.status_code >= 400:
            print(f"[AUTH] Response body: {resp.text[:300]}")
            resp.raise_for_status()

    @staticmethod
    def _extract_security_id(row: dict[str, Any]) -> str:
        for key in ("securityId", "security_id", "SEM_SMST_SECURITY_ID"):
            val = row.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    @staticmethod
    def _extract_symbol(row: dict[str, Any]) -> str:
        for key in ("tradingSymbol", "symbolName", "SYMBOL_NAME", "TRADING_SYMBOL"):
            val = row.get(key)
            if val is not None and str(val).strip():
                return str(val).strip().upper()
        return ""

    def _fetch_rows(self, endpoint: str) -> list[dict[str, Any]] | None:
        if not self.access_token:
            return None
        try:
            resp = requests.get(
                f"{DHAN_BASE}/{endpoint}",
                headers=self.headers(),
                proxies=self.proxies,
                timeout=20,
            )
            if not resp.ok:
                print(f"[DHAN_WARN] /{endpoint} status={resp.status_code} body={resp.text[:200]}")
                return None
            payload = resp.json()
            rows = payload.get("data", payload) if isinstance(payload, dict) else payload
            return rows if isinstance(rows, list) else None
        except Exception as exc:
            print(f"[DHAN_WARN] /{endpoint} error: {exc}")
            return None

    def find_open_order(self, security_id: str, side: str) -> dict[str, Any] | None:
        rows = self._fetch_rows("orders")
        if not rows:
            return None
        target_sec = str(security_id or "").strip()
        target_side = str(side or "").strip().upper()
        for row in rows:
            if not isinstance(row, dict):
                continue
            sec_id = self._extract_security_id(row)
            txn_type = str(row.get("transactionType") or "").strip().upper()
            status = str(row.get("orderStatus") or "").strip().upper()
            if sec_id == target_sec and txn_type == target_side and status in AMO_OPEN_STATUSES:
                return row
        return None

    def cancel_order(self, order_id: str) -> bool:
        if not order_id:
            return False
        try:
            resp = requests.delete(
                f"{DHAN_BASE}/orders/{order_id}",
                headers=self.headers(),
                proxies=self.proxies,
                timeout=20,
            )
            print(f"[ORDER_CANCEL] order_id={order_id} status={resp.status_code}")
            return resp.ok
        except Exception as exc:
            print(f"[ORDER_CANCEL_WARN] order_id={order_id} error={exc}")
            return False

    def get_open_inventory_sets(self) -> tuple[set[str], set[str], bool]:
        pos_rows = self._fetch_rows("positions")
        hold_rows = self._fetch_rows("holdings")
        had_api_error = pos_rows is None and hold_rows is None

        sec_ids: set[str] = set()
        symbols: set[str] = set()

        for row in pos_rows or []:
            if not isinstance(row, dict):
                continue
            net_qty = float(row.get("netQty") or row.get("buyQty") or 0)
            if net_qty > 0:
                sec_id = self._extract_security_id(row)
                sym = self._extract_symbol(row)
                if sec_id:
                    sec_ids.add(sec_id)
                if sym:
                    symbols.add(sym)

        for row in hold_rows or []:
            if not isinstance(row, dict):
                continue
            qty = float(
                row.get("totalQty")
                or row.get("availableQty")
                or row.get("holdingQty")
                or 0
            )
            if qty > 0:
                sec_id = self._extract_security_id(row)
                sym = self._extract_symbol(row)
                if sec_id:
                    sec_ids.add(sec_id)
                if sym:
                    symbols.add(sym)

        return sec_ids, symbols, had_api_error

    def has_open_position_or_holding(
        self,
        security_id: str,
        symbol: str = "",
        block_on_api_error: bool = False,
    ) -> bool | None:
        target_sec = str(security_id or "").strip()
        target_sym = str(symbol or "").strip().upper()
        if not target_sec and not target_sym:
            return None

        sec_ids, symbols, had_api_error = self.get_open_inventory_sets()
        if had_api_error:
            return True if block_on_api_error else None

        if target_sec and target_sec in sec_ids:
            return True
        if target_sym and target_sym in symbols:
            return True
        return False

    def get_order_status(self, order_id: str) -> dict[str, Any]:
        resp = requests.get(
            f"{DHAN_BASE}/orders/{order_id}",
            headers=self.headers(),
            proxies=self.proxies,
            timeout=20,
        )
        if not resp.ok:
            print(
                f"[ORDER_POLL_ERROR] order_id={order_id} "
                f"status={resp.status_code} body={resp.text[:300]}"
            )
            resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return data[0] if data and isinstance(data[0], dict) else {}
        if isinstance(data, dict):
            inner = data.get("data")
            if isinstance(inner, list):
                return inner[0] if inner and isinstance(inner[0], dict) else {}
            if isinstance(inner, dict):
                return inner
            return data
        return {}

    def wait_for_fill(
        self,
        order_id: str,
        expected_qty: int,
        timeout_s: float = 120.0,
        poll_s: float = 2.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max(1.0, timeout_s)
        last_status: dict[str, Any] = {}
        last_log_status = ""

        while True:
            last_status = self.get_order_status(order_id)
            status = str(last_status.get("orderStatus", "")).strip().upper()
            filled_qty = int(
                last_status.get("filledQty") or last_status.get("tradedQty") or 0
            )

            if status != last_log_status:
                print(
                    f"[ORDER_STATUS] order_id={order_id} status={status} "
                    f"filled_qty={filled_qty}/{expected_qty}"
                )
                last_log_status = status

            if status == "TRADED" or (expected_qty > 0 and filled_qty >= expected_qty):
                return last_status

            if status in TERMINAL_FAILED_STATUSES:
                reason = (
                    last_status.get("omsErrorDescription")
                    or last_status.get("reason")
                    or last_status
                )
                raise RuntimeError(f"Order {order_id} failed with status={status}: {reason}")

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Order {order_id} not filled within {timeout_s:.0f}s "
                    f"(last_status={status}, filled_qty={filled_qty}/{expected_qty})."
                )

            time.sleep(max(0.5, poll_s))

    def place_cnc_order(
        self,
        security_id: str,
        side: str,
        qty: int,
        dry_run: bool,
        order_type: str = "MARKET",
        limit_price: float = 0.0,
        after_market_order: bool = False,
        amo_time: str = "OPEN",
        wait_until_filled: bool = True,
        timeout_s: float = 120.0,
        poll_s: float = 2.0,
    ) -> dict[str, Any]:
        sec_id = str(security_id or "").strip()
        if not sec_id:
            raise ValueError(f"Missing security_id for {side} order (qty={qty}).")

        order_type = order_type.strip().upper()
        price = round_to_tick(limit_price) if order_type == "LIMIT" else 0.0
        if order_type == "LIMIT" and price <= 0:
            raise ValueError(f"Invalid limit_price={limit_price} for LIMIT {side} order.")

        corr_id = f"swing-{sec_id}-{int(datetime.now(timezone.utc).timestamp())}"[:30]
        if dry_run:
            print(
                f"[DRY_RUN] {side} {qty} sec_id={sec_id} type={order_type} "
                f"price={price:.2f} amo={after_market_order} (corr_id={corr_id})"
            )
            return {"dry_run": True, "orderId": f"DRY-{corr_id}", "orderStatus": "TRADED"}

        payload: dict[str, Any] = {
            "dhanClientId": self.client_id,
            "correlationId": corr_id,
            "transactionType": side,
            "exchangeSegment": "NSE_EQ",
            "productType": "CNC",
            "orderType": order_type,
            "validity": "DAY",
            "securityId": sec_id,
            "quantity": int(qty),
            "price": price,
            "afterMarketOrder": bool(after_market_order),
        }
        if after_market_order:
            payload["amoTime"] = amo_time

        resp = requests.post(
            f"{DHAN_BASE}/orders",
            headers=self.headers(),
            json=payload,
            proxies=self.proxies,
            timeout=20,
        )
        if not resp.ok:
            print(f"[DHAN_ERROR] status={resp.status_code} body={resp.text}")
            resp.raise_for_status()
        result = resp.json()
        print(
            f"[LIVE_ORDER] {side} {qty} sec_id={sec_id} type={order_type} "
            f"price={price:.2f} amo={after_market_order} -> {result}"
        )

        order_id = _extract_order_id(result)
        if not order_id:
            raise RuntimeError(f"Dhan order response missing orderId: {result}")
        result["orderId"] = order_id

        if wait_until_filled and not after_market_order:
            fill_info = self.wait_for_fill(
                order_id=order_id,
                expected_qty=int(qty),
                timeout_s=timeout_s,
                poll_s=poll_s,
            )
            result["fill_info"] = fill_info
        return result


def find_latest_amo_sell_order(
    client: DhanClient,
    security_id: str,
    symbol: str,
    tracked_order_id: str = "",
) -> dict[str, Any] | None:
    rows = client._fetch_rows("orders")
    if not rows:
        return None

    target_sec = str(security_id or "").strip()
    target_sym = str(symbol or "").strip().upper()
    tracked_id = str(tracked_order_id or "").strip()

    matches: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        side = str(row.get("transactionType") or "").strip().upper()
        if side != "SELL":
            continue
        oid = _extract_order_id(row)
        r_sec = DhanClient._extract_security_id(row)
        r_sym = DhanClient._extract_symbol(row)
        is_amo = bool(row.get("afterMarketOrder")) or (
            str(row.get("orderStatus") or "").strip().upper()
            == "AFTER_MARKET_ORDER_REQ_RECEIVED"
        )
        same_instrument = (target_sec and r_sec == target_sec) or (
            target_sym and r_sym == target_sym
        )
        if (tracked_id and oid == tracked_id) or (same_instrument and is_amo):
            matches.append(row)

    return matches[-1] if matches else None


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
    scrip_path = next((p for p in SCRIP_FILE_CANDIDATES if p.exists()), None)
    if scrip_path is None:
        print(f"[SCRIP] Missing {SCRIP_PATH} (also checked data/dhan_scrip_master.csv).")
        return mapping
    with scrip_path.open("r", encoding="utf-8-sig", newline="") as f:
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
                    row.get("SECURITY_ID") or row.get("SEM_SMST_SECURITY_ID") or ""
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


def fetch_index_regime(cfg: StrategyConfig) -> tuple[bool, str]:
    if not cfg.index_filter_enabled:
        print("[REGIME] Index filter disabled; allowing entries.")
        return True, "disabled"

    period = cfg.yf_period if cfg.yf_period not in {"3mo", "6mo", "1y"} else "2y"
    try:
        raw = yf.download(
            cfg.index_symbol,
            period=period,
            interval=cfg.yf_interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        msg = f"fetch_error ({exc})"
        print(f"[REGIME] BLOCK {cfg.index_symbol}: {msg}")
        return False, msg

    if raw is None or raw.empty or "Close" not in raw:
        msg = "empty_data"
        print(f"[REGIME] BLOCK {cfg.index_symbol}: {msg}")
        return False, msg

    close = raw["Close"].squeeze().dropna()
    if close.empty:
        msg = "empty_close"
        print(f"[REGIME] BLOCK {cfg.index_symbol}: {msg}")
        return False, msg

    if cfg.drop_incomplete_today_bar:
        today_ist = datetime.now(IST).date()
        idx = pd.DatetimeIndex(close.index)
        last_date = idx[-1].tz_convert(IST).date() if idx.tz is not None else idx[-1].date()
        if last_date == today_ist:
            close = close.iloc[:-1]

    min_bars = cfg.index_ema_period + 5
    if len(close) < min_bars:
        msg = f"insufficient_bars ({len(close)} < {min_bars})"
        print(f"[REGIME] BLOCK {cfg.index_symbol}: {msg}")
        return False, msg

    last_close = float(close.iloc[-1])
    ema_val = float(close.ewm(span=cfg.index_ema_period, adjust=False).mean().iloc[-1])
    allowed = last_close > ema_val
    info = f"{cfg.index_symbol} close={last_close:.2f} vs ema{cfg.index_ema_period}={ema_val:.2f}"
    print(f"[REGIME] {'PASS' if allowed else 'BLOCK'}: {info}")
    return allowed, info


def fetch_indicators(
    symbols: list[str], cfg: StrategyConfig
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    if not symbols:
        return pd.DataFrame(), {}

    data = yf.download(
        [f"{s}.NS" for s in symbols],
        period=cfg.yf_period,
        interval=cfg.yf_interval,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    today_ist = datetime.now(IST).date()
    slope_lb = max(1, cfg.ema_slope_lookback)
    min_bars = max(
        cfg.ema_period + slope_lb + 2,
        cfg.sma_exit_period + 2,
        cfg.rsi_period + 3,
    )

    rows: list[dict[str, Any]] = []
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

        if cfg.drop_incomplete_today_bar:
            idx = pd.DatetimeIndex(close.index)
            last_date = idx[-1].tz_convert(IST).date() if idx.tz is not None else idx[-1].date()
            if last_date == today_ist:
                close = close.iloc[:-1]
        if close.empty:
            continue

        close_series_map[sym] = close
        if len(close) < min_bars:
            continue

        ema_series = close.ewm(span=cfg.ema_period, adjust=False).mean()
        ema_now = float(ema_series.iloc[-1])
        ema_prev = float(ema_series.iloc[-1 - slope_lb])
        ema_slope_ok = bool(pd.notna(ema_now) and pd.notna(ema_prev) and (ema_now > ema_prev))

        rows.append(
            {
                "symbol": sym,
                "close": float(close.iloc[-1]),
                "ema": ema_now,
                "ema_prev": ema_prev,
                "ema_slope_ok": ema_slope_ok,
                "sma": float(close.rolling(cfg.sma_exit_period).mean().iloc[-1]),
                "rsi": float(compute_rsi(close, cfg.rsi_period).iloc[-1]),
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
        return int(sum(1 for d in pd.to_datetime(close_series.index).date if d > entry_dt))

    today_ist = datetime.now(IST).date()
    return (
        0
        if today_ist <= entry_dt
        else int(np.busday_count(entry_dt.isoformat(), today_ist.isoformat()))
    )


def compute_day1_sma5_target(
    close_series: pd.Series | None,
    entry_date_str: str,
    sma_period: int,
    fallback_sma: float,
) -> float:
    """Return the SMA(5) from the first trading day after entry_date (Day 1)."""
    if close_series is not None and not close_series.empty:
        sma_series = close_series.rolling(sma_period).mean().dropna()
        if not sma_series.empty:
            try:
                entry_dt = date.fromisoformat(entry_date_str)
                idx = pd.DatetimeIndex(sma_series.index)
                idx_dates = [
                    d.tz_convert(IST).date() if d.tz is not None else d.date()
                    for d in idx
                ]
                after_entry = [
                    val for d, val in zip(idx_dates, sma_series.tolist()) if d > entry_dt
                ]
                if after_entry:
                    return round_to_tick(float(after_entry[0]))

                on_or_before = [
                    val for d, val in zip(idx_dates, sma_series.tolist()) if d <= entry_dt
                ]
                if on_or_before:
                    return round_to_tick(float(on_or_before[-1]))
            except ValueError:
                pass

    return round_to_tick(fallback_sma) if fallback_sma > 0 else 0.0


def load_trade_log() -> list[dict[str, str]]:
    if not TRADE_LOG_PATH.exists():
        return []
    with TRADE_LOG_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_trade_log(rows: list[dict[str, str]]) -> None:
    with TRADE_LOG_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TRADE_LOG_COLUMNS))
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
    for r in reversed(rows):
        matches_id = bool(trade_id) and r.get("trade_id") == trade_id
        matches_open_sym = (not trade_id) and r.get("symbol") == symbol and r.get("status") == "OPEN"
        if matches_id or matches_open_sym:
            r.update(
                {
                    "exit_date": exit_date,
                    "exit_price": f"{exit_price:.2f}",
                    "status": "CLOSED",
                    "pnl": f"{pnl:.2f}",
                    "pnl_pct": f"{pnl_pct:.2f}",
                    "exit_reason": exit_reason,
                }
            )
            write_trade_log(rows)
            return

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


def load_state() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "active_trade": None,
        "last_sold_symbol": None,
        "last_sold_date": None,
        "limit_sell_attempt_date": None,
        "amo_order_id": None,
        "amo_order_date": None,
        "amo_failed_date": None,
        "fallback_limit_order_id": None,
        "fallback_limit_date": None,
    }
    if not STATE_PATH.exists():
        return dict(defaults)
    data = json.loads(STATE_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        return dict(defaults)
    for k, v in defaults.items():
        data.setdefault(k, v)
    return data


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _finalize_exit_state(
    state: dict[str, Any],
    trade: dict[str, Any],
    sym: str,
    qty: int,
    entry_date_str: str,
    entry_price: float,
    exit_price: float,
    exit_reason: str,
    today_ist: str,
) -> None:
    close_trade_log(
        trade_id=trade.get("trade_id"),
        symbol=sym,
        qty=qty,
        entry_date=entry_date_str,
        entry_price=entry_price,
        exit_date=today_ist,
        exit_price=exit_price,
        exit_reason=exit_reason,
    )
    state["active_trade"] = None
    state["amo_order_id"] = None
    state["amo_order_date"] = None
    state["amo_failed_date"] = None
    state["fallback_limit_order_id"] = None
    state["fallback_limit_date"] = None
    state["last_sold_symbol"] = sym
    state["last_sold_date"] = today_ist
    save_state(state)


def reconcile_active_trade_with_broker(
    client: DhanClient,
    cfg: StrategyConfig,
    state: dict[str, Any],
    trade: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Reconcile active_trade against Dhan positions/holdings before exit/entry logic."""
    if not trade or cfg.dry_run:
        return trade

    sym = str(trade.get("symbol") or "").strip().upper()
    sec_id = str(trade.get("security_id") or "").strip()
    sec_ids, symbols, had_api_error = client.get_open_inventory_sets()

    if had_api_error:
        print("[RECONCILE_WARN] Could not fetch Dhan positions/holdings; keeping local state.")
        return trade

    still_open = (sec_id and sec_id in sec_ids) or (sym and sym in symbols)
    if still_open:
        return trade

    today_ist = datetime.now(IST).strftime("%Y-%m-%d")
    qty = int(trade.get("qty", 0))
    entry_price = float(trade.get("entry_price", 0.0) or 0.0)
    entry_date_str = str(trade.get("entry_date", ""))

    exit_price = entry_price
    order_rows = client._fetch_rows("orders") or []
    for row in reversed(order_rows):
        if not isinstance(row, dict):
            continue
        r_sec = DhanClient._extract_security_id(row)
        r_sym = DhanClient._extract_symbol(row)
        side = str(row.get("transactionType") or "").strip().upper()
        status = str(row.get("orderStatus") or "").strip().upper()
        if side == "SELL" and status == "TRADED" and (
            (sec_id and r_sec == sec_id) or (sym and r_sym == sym)
        ):
            exit_price = _extract_fill_price(row, entry_price)
            break

    print(
        f"[RECONCILE] {sym} (sec_id={sec_id}) not found in Dhan positions/holdings; "
        f"marking CLOSED (EXTERNAL_MANUAL_EXIT) at {exit_price:.2f} and proceeding."
    )
    _finalize_exit_state(
        state=state,
        trade=trade,
        sym=sym,
        qty=qty,
        entry_date_str=entry_date_str,
        entry_price=entry_price,
        exit_price=exit_price,
        exit_reason="EXTERNAL_MANUAL_EXIT",
        today_ist=today_ist,
    )
    return None


def manual_close_active_trade(
    client: DhanClient,
    cfg: StrategyConfig,
    state: dict[str, Any],
    trade: dict[str, Any],
    sec_map: dict[str, str],
    order_type: str = "MARKET",
    limit_price: float = 0.0,
    after_market_order: bool = False,
    skip_confirm: bool = False,
) -> bool:
    sym = str(trade["symbol"]).strip().upper()
    sec_id = str(trade.get("security_id") or sec_map.get(sym, "")).strip()
    qty = int(trade.get("qty", 0))
    entry_date_str = str(trade.get("entry_date", ""))
    entry_price = float(trade.get("entry_price", 0.0) or 0.0)
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")

    order_type = order_type.strip().upper()
    rounded_limit = round_to_tick(limit_price) if order_type == "LIMIT" else 0.0
    if order_type == "LIMIT" and rounded_limit <= 0:
        raise ValueError("Provide a positive --limit-price for --sell-type LIMIT.")

    if not skip_confirm and os.isatty(0):
        price_note = f" @ {rounded_limit:.2f}" if order_type == "LIMIT" else ""
        amo_note = " (AMO)" if after_market_order else ""
        ans = input(
            f"Close {sym} (qty={qty}, entry={entry_price:.2f}) via {order_type}{price_note}{amo_note}? [y/N]: "
        ).strip().lower()
        if ans not in {"y", "yes"}:
            print("[MANUAL_EXIT] Cancelled by user.")
            return False

    if not cfg.dry_run:
        amo_id = str(state.get("amo_order_id") or "").strip()
        if amo_id:
            client.cancel_order(amo_id)
        open_sell = client.find_open_order(sec_id, "SELL")
        if open_sell is not None:
            open_id = _extract_order_id(open_sell)
            if open_id and open_id != amo_id:
                client.cancel_order(open_id)

    order_resp = client.place_cnc_order(
        sec_id,
        "SELL",
        qty,
        cfg.dry_run,
        order_type=order_type,
        limit_price=rounded_limit,
        after_market_order=after_market_order,
        amo_time=cfg.amo_time,
        wait_until_filled=not cfg.dry_run and not after_market_order and order_type == "MARKET",
        timeout_s=cfg.order_fill_timeout_s,
        poll_s=cfg.order_fill_poll_s,
    )

    if after_market_order:
        if not cfg.dry_run:
            state["amo_order_id"] = _extract_order_id(order_resp)
            state["amo_order_date"] = today_ist
            state["amo_failed_date"] = None
            save_state(state)
        return True

    if order_type == "LIMIT":
        if not cfg.dry_run:
            state["fallback_limit_order_id"] = _extract_order_id(order_resp)
            state["fallback_limit_date"] = today_ist
            save_state(state)
        return False

    actual_exit_price = _extract_fill_price(order_resp.get("fill_info", {}), entry_price)
    if not cfg.dry_run:
        _finalize_exit_state(
            state=state,
            trade=trade,
            sym=sym,
            qty=qty,
            entry_date_str=entry_date_str,
            entry_price=entry_price,
            exit_price=actual_exit_price,
            exit_reason="MANUAL_EXIT",
            today_ist=today_ist,
        )
    return True


def handle_active_trade(
    client: DhanClient,
    cfg: StrategyConfig,
    state: dict[str, Any],
    trade: dict[str, Any],
    df: pd.DataFrame,
    close_series_map: dict[str, pd.Series],
    sec_map: dict[str, str],
    amo_mode: bool = False,
) -> bool:
    sym = trade["symbol"]
    sec_id = str(trade.get("security_id") or sec_map.get(sym, "")).strip()
    entry_date_str = trade.get("entry_date", "")
    entry_price = float(trade.get("entry_price", 0.0) or 0.0)
    qty = int(trade.get("qty", 0))
    prev_days_held = int(trade.get("days_held", 0))
    close_series = close_series_map.get(sym)

    days_held = elapsed_trading_days(entry_date_str, close_series, prev_days_held)
    trade["days_held"] = days_held

    row = df[df["symbol"] == sym] if not df.empty else pd.DataFrame()
    sma_price = 0.0
    sma_exit = False
    exit_price = entry_price
    if not row.empty:
        exit_price = float(row.iloc[0]["close"])
        sma_price = float(row.iloc[0]["sma"])
        sma_exit = exit_price > sma_price
    elif close_series is not None and not close_series.empty:
        exit_price = float(close_series.iloc[-1])
        sma_price = float(close_series.rolling(cfg.sma_exit_period).mean().iloc[-1])
        sma_exit = exit_price > sma_price

    stored_target = trade.get("fixed_sma5_target")
    if stored_target is not None and float(stored_target) > 0:
        locked_target = round_to_tick(float(stored_target))
    else:
        locked_target = compute_day1_sma5_target(
            close_series=close_series,
            entry_date_str=entry_date_str,
            sma_period=cfg.sma_exit_period,
            fallback_sma=sma_price,
        )
        if locked_target > 0:
            trade["fixed_sma5_target"] = locked_target

    hold_exit = days_held >= cfg.max_hold_days
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")

    print(
        f"[EXIT_CHECK] {sym} entry_date={entry_date_str} days_held={days_held} "
        f"max_hold_days={cfg.max_hold_days} close={exit_price:.2f} sma_now={sma_price:.2f} "
        f"sma_exit={sma_exit} fixed_day1_target={locked_target:.2f} amo_mode={amo_mode}"
    )

    # 1) Every morning AMO window: queue LIMIT AMO at fixed_sma5_target even if close < SMA5.
    if amo_mode:
        if state.get("amo_order_date") == today_ist and state.get("amo_order_id"):
            print(f"[AMO_SKIP] AMO already placed today ({state['amo_order_id']}).")
            save_state(state)
            return False
        if locked_target <= 0:
            print(f"[AMO_SKIP] Invalid fixed Day-1 SMA target={locked_target:.2f}; skipping AMO.")
            save_state(state)
            return False

        order_resp = client.place_cnc_order(
            sec_id,
            "SELL",
            qty,
            cfg.dry_run,
            order_type="LIMIT",
            limit_price=locked_target,
            after_market_order=True,
            amo_time=cfg.amo_time,
            wait_until_filled=False,
        )
        if not cfg.dry_run:
            state["amo_order_id"] = _extract_order_id(order_resp)
            state["amo_order_date"] = today_ist
            state["limit_sell_attempt_date"] = today_ist
            state["amo_failed_date"] = None
        save_state(state)
        return False

    # 2) Market runs: check order book for AMO status (TRADED / OPEN / FAILED).
    amo_id = str(state.get("amo_order_id") or "").strip()
    amo_failed = state.get("amo_failed_date") == today_ist
    if not cfg.dry_run:
        amo_row = find_latest_amo_sell_order(client, sec_id, sym, amo_id)
        if amo_row is not None:
            amo_id = _extract_order_id(amo_row) or amo_id
            st = str(amo_row.get("orderStatus") or "").strip().upper()
            filled_qty = int(amo_row.get("filledQty") or amo_row.get("tradedQty") or 0)
            print(f"[AMO_BOOK] order_id={amo_id} status={st} filled={filled_qty}/{qty}")

            if st == "TRADED" or (qty > 0 and filled_qty >= qty):
                actual_exit = _extract_fill_price(amo_row, locked_target or exit_price)
                _finalize_exit_state(
                    state, trade, sym, qty, entry_date_str, entry_price,
                    actual_exit, "AMO_FIXED_SMA5_TARGET", today_ist,
                )
                return True
            if st in TERMINAL_FAILED_STATUSES:
                state["amo_failed_date"] = today_ist
                state["amo_order_id"] = None
                amo_failed = True
                print(f"[AMO_FAILED] Order book shows AMO {amo_id} is {st}; fallback enabled.")
            elif st in AMO_OPEN_STATUSES:
                state["amo_order_id"] = amo_id
                if hold_exit:
                    print(f"[AMO_FALLBACK] MAX_HOLD_DAYS reached; cancelling AMO {amo_id}.")
                    client.cancel_order(amo_id)
                    state["amo_order_id"] = None
                else:
                    save_state(state)
                    return False

        # Check if a prior fallback CNC LIMIT order already filled.
        fb_id = str(state.get("fallback_limit_order_id") or "").strip()
        if fb_id:
            try:
                fb_status = client.get_order_status(fb_id)
                fb_st = str(fb_status.get("orderStatus") or "").strip().upper()
                fb_qty = int(fb_status.get("filledQty") or fb_status.get("tradedQty") or 0)
                if fb_st == "TRADED" or (qty > 0 and fb_qty >= qty):
                    actual_exit = _extract_fill_price(fb_status, locked_target or exit_price)
                    _finalize_exit_state(
                        state, trade, sym, qty, entry_date_str, entry_price,
                        actual_exit, "FALLBACK_LIMIT_SMA5_TARGET", today_ist,
                    )
                    return True
            except Exception as exc:
                print(f"[FALLBACK_CHECK_WARN] order_id={fb_id} error={exc}")

    # 3) Do not place duplicate SELL if one is already open on Dhan.
    if not cfg.dry_run:
        open_sell = client.find_open_order(sec_id, "SELL")
        if open_sell is not None:
            open_id = _extract_order_id(open_sell)
            print(f"[SKIP_SELL] Open SELL order already exists for {sym} (order_id={open_id}).")
            save_state(state)
            return False

    # 4) Consecutive market-run fallback: AMO failed and close > SMA5 -> place CNC LIMIT.
    if amo_failed and sma_exit and locked_target > 0:
        if state.get("fallback_limit_date") == today_ist and state.get("fallback_limit_order_id"):
            print(f"[FALLBACK_SKIP] CNC LIMIT already placed today ({state['fallback_limit_order_id']}).")
            save_state(state)
            return False
        print(f"[FALLBACK_LIMIT] AMO failed + close>SMA5; placing CNC LIMIT SELL @ {locked_target:.2f}.")
        order_resp = client.place_cnc_order(
            sec_id,
            "SELL",
            qty,
            cfg.dry_run,
            order_type="LIMIT",
            limit_price=locked_target,
            after_market_order=False,
            wait_until_filled=False,
        )
        if not cfg.dry_run:
            state["fallback_limit_order_id"] = _extract_order_id(order_resp)
            state["fallback_limit_date"] = today_ist
        save_state(state)
        return False

    # 5) Standard MAX_HOLD_DAYS / first-run exit handling.
    exit_hit = hold_exit or sma_exit
    if not exit_hit:
        save_state(state)
        return False

    exit_reason = (
        "BOTH"
        if (hold_exit and sma_exit)
        else "FIXED_SMA5_TARGET"
        if sma_exit
        else "MAX_HOLD_DAYS"
    )
    first_run_ok = is_first_morning_run(cfg, state)
    if locked_target > 0 and first_run_ok:
        order_type, limit_price = "LIMIT", locked_target
    elif hold_exit:
        order_type, limit_price = "MARKET", 0.0
    else:
        save_state(state)
        return False

    if order_type == "LIMIT" and not cfg.dry_run:
        state["limit_sell_attempt_date"] = today_ist

    order_resp = client.place_cnc_order(
        sec_id,
        "SELL",
        qty,
        cfg.dry_run,
        order_type=order_type,
        limit_price=limit_price,
        after_market_order=False,
        wait_until_filled=not cfg.dry_run and order_type == "MARKET",
        timeout_s=cfg.order_fill_timeout_s,
        poll_s=cfg.order_fill_poll_s,
    )
    if order_type == "MARKET" and not cfg.dry_run:
        actual_exit_price = _extract_fill_price(order_resp.get("fill_info", {}), exit_price)
        _finalize_exit_state(
            state, trade, sym, qty, entry_date_str, entry_price,
            actual_exit_price, exit_reason, today_ist,
        )
        return True

    if order_type == "LIMIT" and not cfg.dry_run:
        state["fallback_limit_order_id"] = _extract_order_id(order_resp)
        state["fallback_limit_date"] = today_ist

    save_state(state)
    return False


def handle_entries(
    client: DhanClient,
    cfg: StrategyConfig,
    state: dict[str, Any],
    df: pd.DataFrame,
    sec_map: dict[str, str],
    index_filter_ok: bool = True,
    excluded_symbols: set[str] | None = None,
) -> None:
    if not index_filter_ok:
        print(
            f"[SCAN] Blocked by index regime filter "
            f"({cfg.index_symbol} > EMA{cfg.index_ema_period}); skipping entries."
        )
        return

    if df.empty:
        print("[SCAN] No indicator rows available.")
        return

    excluded = {s.strip().upper() for s in (excluded_symbols or set()) if s}
    slope_mask = (
        df["ema_slope_ok"].fillna(False).astype(bool)
        if "ema_slope_ok" in df.columns
        else pd.Series(True, index=df.index)
    )
    candidates = df[
        (df["close"] > df["ema"])
        & slope_mask
        & (df["rsi"] < cfg.rsi_buy_threshold)
    ].copy()
    if excluded:
        candidates = candidates[~candidates["symbol"].str.upper().isin(excluded)]
    candidates = candidates.sort_values("rsi")
    print(
        f"[SCAN] Candidates found: {len(candidates)} "
        f"(ema_slope_lookback={cfg.ema_slope_lookback}, excluded={sorted(excluded)})"
    )

    for _, row in candidates.iterrows():
        sym = str(row["symbol"]).strip().upper()
        sec_id = sec_map.get(sym)
        if not sec_id:
            continue

        if not cfg.dry_run:
            if client.find_open_order(sec_id, "BUY") is not None:
                print(f"[SKIP_BUY] Open BUY order already exists for {sym} (sec_id={sec_id}).")
                continue

            held = client.has_open_position_or_holding(
                security_id=sec_id,
                symbol=sym,
                block_on_api_error=cfg.block_on_inventory_api_error,
            )
            if held is True:
                print(
                    f"[SKIP] {sym} (sec_id={sec_id}) already exists in Dhan positions or holdings."
                )
                continue

        qty = cfg.test_qty if cfg.test_qty > 0 else max(1, int(cfg.capital // row["close"]))
        signal_price = float(row["close"])
        entry_date_ist = datetime.now(IST).strftime("%Y-%m-%d")
        trade_id = f"trd-{sym}-{int(datetime.now(timezone.utc).timestamp())}"

        print(
            f"[SIGNAL] BUY {sym} (sec_id={sec_id}) close={signal_price:.2f} "
            f"ema{cfg.ema_period}={row['ema']:.2f} (prev{cfg.ema_slope_lookback}={row['ema_prev']:.2f}) "
            f"rsi{cfg.rsi_period}={row['rsi']:.2f} qty={qty}"
        )
        order_resp = client.place_cnc_order(
            sec_id,
            "BUY",
            qty,
            cfg.dry_run,
            order_type="MARKET",
            limit_price=0.0,
            after_market_order=False,
            wait_until_filled=not cfg.dry_run,
            timeout_s=cfg.order_fill_timeout_s,
            poll_s=cfg.order_fill_poll_s,
        )
        actual_entry_price = _extract_fill_price(order_resp.get("fill_info", {}), signal_price)
        if not cfg.dry_run:
            state["active_trade"] = {
                "trade_id": trade_id,
                "symbol": sym,
                "security_id": sec_id,
                "qty": qty,
                "entry_price": actual_entry_price,
                "entry_date": entry_date_ist,
                "days_held": 0,
                "fixed_sma5_target": None,
            }
            save_state(state)
            append_open_trade_log(
                trade_id, sym, sec_id, qty, entry_date_ist, actual_entry_price
            )
        break


def main() -> None:
    args = parse_cli_args()
    force_close = args.close_trade or parse_bool(os.getenv("FORCE_CLOSE_TRADE"), default=False)

    cfg = load_config()
    if not force_close and not passes_schedule_gate(cfg):
        return

    proxy_url = os.getenv("PROXY_URL", "").strip()
    if not cfg.dry_run and not proxy_url:
        raise RuntimeError("PROXY_URL is required for live Dhan orders (DRY_RUN=false).")

    client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
    access_token = resolve_dhan_access_token(client_id, proxy_url)

    client = DhanClient(
        client_id=client_id,
        access_token=access_token,
        proxy_url=proxy_url,
    )

    state = load_state()
    trade = state.get("active_trade")
    sec_map = load_security_map()

    if force_close:
        if not trade:
            print("[MANUAL_EXIT] No active_trade in active_trade_state.json.")
            return
        client.verify_egress_ip()
        client.verify_auth()
        manual_close_active_trade(
            client=client,
            cfg=cfg,
            state=state,
            trade=trade,
            sec_map=sec_map,
            order_type=args.sell_type,
            limit_price=args.limit_price,
            after_market_order=args.amo,
            skip_confirm=args.yes,
        )
        return

    amo_mode = is_premarket_amo_window(cfg)
    print(
        f"[CONFIG] source={CONFIG_PATH} (exists={CONFIG_PATH.exists()}) "
        f"DRY_RUN={cfg.dry_run}, AMO_MODE={amo_mode}, "
        f"EMA_SLOPE_LOOKBACK={cfg.ema_slope_lookback}, "
        f"AMO_WINDOW={cfg.amo_window_start_ist}-{cfg.amo_window_end_ist}({cfg.amo_time}), "
        f"FIRST_RUN_LIMIT_CUTOFF_IST={cfg.first_run_limit_cutoff_ist}, "
        f"MAX_HOLD_DAYS={cfg.max_hold_days}, TEST_QTY={cfg.test_qty}, "
        f"BLOCK_INV_ERR={cfg.block_on_inventory_api_error}"
    )

    client.verify_egress_ip()
    client.verify_auth()

    trade = reconcile_active_trade_with_broker(client, cfg, state, trade)

    symbols = load_symbols()
    print(f"[SCAN] Loaded {len(symbols)} symbols, mapped {len(sec_map)} NSE equity IDs.")

    df, close_series_map = fetch_indicators(symbols, cfg)

    if trade:
        sold = handle_active_trade(
            client, cfg, state, trade, df, close_series_map, sec_map, amo_mode=amo_mode
        )
        if sold:
            print("[EXIT] Sell confirmed; deferring buy scan to the next scheduled run.")
        return

    if amo_mode:
        print("[AMO_MODE] No active trade; skipping buy scan during pre-market window.")
        return

    excluded_symbols: set[str] = set()
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")
    if state.get("last_sold_date") == today_ist and state.get("last_sold_symbol"):
        excluded_symbols.add(str(state["last_sold_symbol"]).strip().upper())

    index_filter_ok, _ = fetch_index_regime(cfg)
    handle_entries(
        client,
        cfg,
        state,
        df,
        sec_map,
        index_filter_ok=index_filter_ok,
        excluded_symbols=excluded_symbols,
    )


if __name__ == "__main__":
    main()
