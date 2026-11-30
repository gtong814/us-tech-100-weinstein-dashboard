import json
import math
import time
from datetime import datetime, timezone, timedelta
from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# 1. Discipline & 4-Stage Classification Parameters
# ==============================================================================
DISCIPLINE_CONFIG = {
    "sma200_slope_min": -1.0,    # Minimum 200D slope (%) allowed for Stage 2A
    "bias50_gold_min": 2.0,      # 50D bias golden breakout lower bound (%)
    "bias50_gold_max": 8.0,      # 50D bias golden breakout upper bound (%)
    "bias50_ban_max": 12.0,      # 50D bias do-not-chase ceiling (%)
    "vol_weak_max": 1.2,         # Weak / low-volume breakout ceiling (x)
    "vol_ideal_min": 1.5,        # Healthy breakout volume lower bound (x)
    "vol_ideal_max": 3.5,        # Healthy breakout volume upper bound (x)
    "vol_blowoff_min": 5.0,      # Blow-off / climax volume warning (x)
    "cmf_inflow_min": 0.10,      # 20D CMF institutional accumulation threshold
    "cmf_outflow_max": -0.10,    # 20D CMF institutional distribution threshold
}

# Fallback Nasdaq-100 (US Tech 100) core universe if Wikipedia fetch fails
FALLBACK_NDX_STOCKS: List[Tuple[str, str, str]] = [
    ("AAPL", "Apple Inc.", "資訊科技"),
    ("MSFT", "Microsoft Corp.", "資訊科技"),
    ("NVDA", "NVIDIA Corp.", "半導體"),
    ("AMZN", "Amazon.com Inc.", "非必需消費"),
    ("META", "Meta Platforms Inc.", "通訊服務"),
    ("AVGO", "Broadcom Inc.", "半導體"),
    ("GOOGL", "Alphabet Inc. (Class A)", "通訊服務"),
    ("GOOG", "Alphabet Inc. (Class C)", "通訊服務"),
    ("TSLA", "Tesla Inc.", "非必需消費"),
    ("COST", "Costco Wholesale Corp.", "必需消費"),
    ("NFLX", "Netflix Inc.", "通訊服務"),
    ("AMD", "Advanced Micro Devices", "半導體"),
    ("ADBE", "Adobe Inc.", "軟件雲端"),
    ("PEP", "PepsiCo Inc.", "必需消費"),
    ("LIN", "Linde plc", "原材料"),
    ("CSCO", "Cisco Systems Inc.", "網絡設備"),
    ("TMUS", "T-Mobile US Inc.", "通訊服務"),
    ("QCOM", "Qualcomm Inc.", "半導體"),
    ("INTU", "Intuit Inc.", "軟件雲端"),
    ("TXN", "Texas Instruments Inc.", "半導體"),
    ("AMGN", "Amgen Inc.", "生物科技"),
    ("ISRG", "Intuitive Surgical Inc.", "醫療器械"),
    ("CMCSA", "Comcast Corp.", "通訊服務"),
    ("AMAT", "Applied Materials Inc.", "半導體設備"),
    ("HON", "Honeywell International", "工業科技"),
    ("BKNG", "Booking Holdings Inc.", "非必需消費"),
    ("VRTX", "Vertex Pharmaceuticals", "生物科技"),
    ("PANW", "Palo Alto Networks Inc.", "網絡安全"),
    ("ADP", "Automatic Data Processing", "企業服務"),
    ("MU", "Micron Technology Inc.", "半導體"),
    ("ADI", "Analog Devices Inc.", "半導體"),
    ("GILD", "Gilead Sciences Inc.", "生物科技"),
    ("SBUX", "Starbucks Corp.", "非必需消費"),
    ("MELI", "MercadoLibre Inc.", "電子商務"),
    ("LRCX", "Lam Research Corp.", "半導體設備"),
    ("INTC", "Intel Corp.", "半導體"),
    ("KLAC", "KLA Corp.", "半導體設備"),
    ("REGN", "Regeneron Pharmaceuticals", "生物科技"),
    ("MDLZ", "Mondelez International", "必需消費"),
    ("CRWD", "CrowdStrike Holdings", "網絡安全"),
    ("SNPS", "Synopsys Inc.", "EDA軟件"),
    ("CDNS", "Cadence Design Systems", "EDA軟件"),
    ("CTAS", "Cintas Corp.", "企業服務"),
    ("PYPL", "PayPal Holdings Inc.", "金融科技"),
    ("MAR", "Marriott International", "非必需消費"),
    ("ORLY", "O'Reilly Automotive Inc.", "非必需消費"),
    ("CSX", "CSX Corp.", "工業運輸"),
    ("ASML", "ASML Holding N.V.", "半導體設備"),
    ("MRVL", "Marvell Technology Inc.", "半導體"),
    ("CEG", "Constellation Energy", "AI電力能源"),
    ("ADSK", "Autodesk Inc.", "軟件雲端"),
    ("FTNT", "Fortinet Inc.", "網絡安全"),
    ("DASH", "DoorDash Inc.", "平台經濟"),
    ("ROP", "Roper Technologies Inc.", "工業軟件"),
    ("NXPI", "NXP Semiconductors N.V.", "半導體"),
    ("WDAY", "Workday Inc.", "軟件雲端"),
    ("PCAR", "PACCAR Inc.", "工業製造"),
    ("FANG", "Diamondback Energy Inc.", "能源"),
    ("CPRT", "Copart Inc.", "企業服務"),
    ("MNST", "Monster Beverage Corp.", "必需消費"),
    ("PAYX", "Paychex Inc.", "企業服務"),
    ("AEP", "American Electric Power", "公用事業"),
    ("CHTR", "Charter Communications", "通訊服務"),
    ("ROST", "Ross Stores Inc.", "非必需消費"),
    ("KDP", "Keurig Dr Pepper Inc.", "必需消費"),
    ("FAST", "Fastenal Co.", "工業分銷"),
    ("ODFL", "Old Dominion Freight Line", "工業運輸"),
    ("DDOG", "Datadog Inc.", "軟件雲端"),
    ("EA", "Electronic Arts Inc.", "互動娛樂"),
    ("VRSK", "Verisk Analytics Inc.", "數據分析"),
    ("GEHC", "GE HealthCare Technologies", "醫療器械"),
    ("EXC", "Exelon Corp.", "公用事業"),
    ("XEL", "Xcel Energy Inc.", "公用事業"),
    ("CCEP", "Coca-Cola Europacific", "必需消費"),
    ("IDXX", "IDEXX Laboratories Inc.", "醫療器械"),
    ("KHC", "Kraft Heinz Co.", "必需消費"),
    ("CTSH", "Cognizant Technology", "IT服務"),
    ("CSGP", "CoStar Group Inc.", "數據平台"),
    ("ON", "ON Semiconductor Corp.", "半導體"),
    ("TTWO", "Take-Two Interactive", "互動娛樂"),
    ("CDW", "CDW Corp.", "IT分銷"),
    ("BIIB", "Biogen Inc.", "生物科技"),
    ("GFS", "GlobalFoundries Inc.", "半導體"),
    ("ZS", "Zscaler Inc.", "網絡安全"),
    ("MDB", "MongoDB Inc.", "數據庫雲端"),
    ("TEAM", "Atlassian Corp.", "軟件雲端"),
    ("TTD", "The Trade Desk Inc.", "廣告科技"),
    ("PLTR", "Palantir Technologies", "AI軟件"),
    ("MSTR", "MicroStrategy Inc.", "比特幣/軟件"),
    ("AXON", "Axon Enterprise Inc.", "安防科技"),
    ("APP", "AppLovin Corp.", "AI廣告科技"),
    ("ARM", "Arm Holdings plc", "半導體IP"),
    ("SMCI", "Super Micro Computer", "AI伺服器"),
    ("MRNA", "Moderna Inc.", "生物科技"),
    ("ILMN", "Illumina Inc.", "基因測序"),
    ("ALGN", "Align Technology Inc.", "醫療器械"),
    ("ENPH", "Enphase Energy Inc.", "清潔能源"),
    ("PDD", "PDD Holdings Inc.", "電子商務"),
    ("JD", "JD.com Inc.", "電子商務"),
    ("BIDU", "Baidu Inc.", "AI互聯網"),
]


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def normalize_us_ticker(raw_code: str) -> str:
    return str(raw_code).strip().upper().replace(".", "-")


# ==============================================================================
# 2. Fetch Nasdaq-100 Constituents
# ==============================================================================
def fetch_us_tech_100_universe() -> List[Tuple[str, str, str]]:
    sector_lookup = {t[0]: t[2] for t in FALLBACK_NDX_STOCKS}
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            if "Ticker" in cols and "Company" in cols:
                sector_col = next(
                    (c for c in cols if "Sector" in c or "Sub-Industry" in c), None
                )
                items: List[Tuple[str, str, str]] = []
                seen = set()
                for _, r in tbl.iterrows():
                    tk = normalize_us_ticker(r["Ticker"])
                    nm = str(r["Company"]).strip()
                    raw_sec = str(r[sector_col]).strip() if sector_col else ""
                    sec = sector_lookup.get(
                        tk, raw_sec if raw_sec and raw_sec != "nan" else "Nasdaq-100"
                    )
                    if tk and tk not in seen and tk != "NAN":
                        seen.add(tk)
                        items.append((tk, nm, sec))
                if len(items) >= 90:
                    print(f"[INFO] Loaded {len(items)} Nasdaq-100 tickers from Wikipedia")
                    return items
    except Exception as e:
        print(f"[WARN] Wikipedia fetch failed ({e}); using fallback universe")

    print(f"[INFO] Using fallback US Tech 100 universe ({len(FALLBACK_NDX_STOCKS)} tickers)")
    return FALLBACK_NDX_STOCKS


# ==============================================================================
# 3. Indicators, CMF, Gaps, and 4-Stage Risk Engine
# ==============================================================================
def calc_chaikin_money_flow(df: pd.DataFrame, period: int = 20) -> float:
    if len(df) < period:
        return 0.0
    sub = df.tail(period)
    high = sub["High"].astype(float)
    low = sub["Low"].astype(float)
    close = sub["Close"].astype(float)
    vol = sub["Volume"].astype(float)

    hl_range = (high - low).replace(0, np.nan)
    mf_multiplier = (((close - low) - (high - close)) / hl_range).fillna(0.0)
    mf_volume = mf_multiplier * vol

    total_vol = float(vol.sum())
    if total_vol <= 0:
        return 0.0
    return float(mf_volume.sum() / total_vol)


def detect_unfilled_gap(df: pd.DataFrame, lookback: int = 10) -> str:
    if len(df) < lookback + 2:
        return "無"
    sub = df.tail(lookback + 1)
    highs = sub["High"].values
    lows = sub["Low"].values

    for i in range(len(sub) - 1, 0, -1):
        prev_high = highs[i - 1]
        curr_low = lows[i]
        if prev_high > 0 and curr_low > prev_high * 1.005:
            min_after = np.min(lows[i:])
            if min_after > prev_high:
                gap_pct = (curr_low - prev_high) / prev_high * 100
                return f"{prev_high:.2f}-{curr_low:.2f} (+{gap_pct:.1f}%)"
    return "無"


def classify_stage_and_advice(
    is_breakout_trigger: bool,
    is_uptrend_hold: bool,
    bias_50: float,
    bias_200: float,
    slope_200: float,
    vol_ratio: float,
    cmf_20: float = 0.0,
    rs_status: str = "",
    cfg: Dict[str, float] = DISCIPLINE_CONFIG,
) -> Tuple[str, str]:
    b50 = _safe_float(bias_50, 0.0)
    b200 = _safe_float(bias_200, 0.0)
    s200 = _safe_float(slope_200, 0.0)
    vr = _safe_float(vol_ratio, 0.0)
    cmf = _safe_float(cmf_20, 0.0)

    # A. Stage Classification
    if is_breakout_trigger:
        if b200 <= 0 or s200 < cfg["sma200_slope_min"]:
            stage = "Stage 1B 築底試探"
        elif s200 < 0:
            stage = "Stage 2A 突破(年線走平)"
        else:
            stage = "Stage 2A 突破"
    elif is_uptrend_hold and b200 > 0 and s200 >= 0:
        stage = "Stage 2B 趨勢延續"
    elif b200 > 0 and b50 < 0:
        stage = "Stage 3 頂部震盪"
    else:
        stage = "Stage 4 弱勢整理"

    # B. Discipline Attribution
    positives: List[str] = []
    warnings: List[str] = []

    if b200 <= 0:
        warnings.append(f"現價仍低於200D線({b200:+.2f}%)")
    elif s200 < 0:
        warnings.append(f"200D斜率待轉正({s200:+.1f}%)")

    if b50 > cfg["bias50_ban_max"]:
        warnings.append(f"50D乖離超禁追紅線(+{b50:.2f}%>+{cfg['bias50_ban_max']:.0f}%)")
    elif b50 > cfg["bias50_gold_max"]:
        warnings.append(f"50D乖離偏高(+{b50:.2f}%>+{cfg['bias50_gold_max']:.0f}%)")
    elif b50 < cfg["bias50_gold_min"]:
        warnings.append(f"50D乖離動能不足({b50:+.2f}%<+{cfg['bias50_gold_min']:.0f}%)")
    else:
        positives.append(f"50D乖離(+{b50:.2f}%)處黃金區")

    if vr >= cfg["vol_blowoff_min"]:
        warnings.append(f"天量脈衝({vr:.2f}x≥{cfg['vol_blowoff_min']:.1f}x)慎防派發")
    elif vr > cfg["vol_ideal_max"]:
        warnings.append(f"量比偏亢奮({vr:.2f}x>{cfg['vol_ideal_max']:.1f}x)")
    elif vr < cfg["vol_weak_max"]:
        warnings.append(f"量能不足({vr:.2f}x<{cfg['vol_weak_max']:.1f}x)")
    elif vr < cfg["vol_ideal_min"]:
        warnings.append(f"量比略低({vr:.2f}x，未達{cfg['vol_ideal_min']:.1f}x)")
    else:
        positives.append(f"量比健康({vr:.2f}x)")

    if cmf >= cfg["cmf_inflow_min"]:
        positives.append(f"CMF機構吸籌(+{cmf:.2f})")
    elif cmf <= cfg["cmf_outflow_max"]:
        warnings.append(f"CMF資金派發({cmf:.2f})")

    # C. Actionable Risk Advice
    if stage == "Stage 1B 築底試探":
        tag = "【未站穩年線／觀察】"
        action = "屬低位反彈非標準Stage 2A，須待放量站穩200D線再考慮。"
    elif stage in ("Stage 3 頂部震盪", "Stage 4 弱勢整理"):
        tag = "【非多頭結構／觀望】"
        action = "均線未呈多頭排列，按兄先弟後原則暫不開倉。"
    elif not warnings:
        tag = "【符合紀律／可試倉】"
        rs_note = f"且{rs_status}" if "領先" in rs_status else ""
        action = f"{'、'.join(positives)}{rs_note}，各項指標吻合，可按紀律分注切入。"
    elif vr >= cfg["vol_blowoff_min"] or b50 > cfg["bias50_ban_max"]:
        tag = "【高危派發／禁高追】"
        action = f"{'、'.join(warnings)}，嚴禁高追，防衝高回落。"
    elif vr < cfg["vol_weak_max"]:
        tag = "【謹慎防虛突破】"
        pos_str = f"雖{'、'.join(positives)}，惟" if positives else ""
        action = f"{pos_str}{'、'.join(warnings)}，須待盤中補量至{cfg['vol_ideal_min']:.1f}x以上再作確認。"
    else:
        tag = "【趨勢達標／等回踩】"
        pos_str = f"雖{'、'.join(positives)}，惟" if positives else ""
        action = f"{pos_str}{'、'.join(warnings)}，建議等縮量回踩令乖離收斂至+{cfg['bias50_gold_max']:.0f}%內。"

    return stage, f"{tag}{action}"


# ==============================================================================
# 4. Batch Market Scan
# ==============================================================================
def run_market_scan() -> Tuple[List[Dict[str, Any]], str]:
    universe = fetch_us_tech_100_universe()

    print("[INFO] Downloading Nasdaq-100 benchmark (^NDX)...")
    ndx_df = yf.download("^NDX", period="1y", interval="1d", progress=False, auto_adjust=True)
    if ndx_df is None or ndx_df.empty:
        print("[WARN] ^NDX unavailable, falling back to QQQ")
        ndx_df = yf.download("QQQ", period="1y", interval="1d", progress=False, auto_adjust=True)

    if isinstance(ndx_df.columns, pd.MultiIndex):
        ndx_df.columns = ndx_df.columns.get_level_values(0)

    ndx_close = ndx_df["Close"].dropna() if not ndx_df.empty else pd.Series(dtype=float)
    latest_trade_date = ndx_close.index[-1].strftime("%Y-%m-%d") if not ndx_close.empty else "N/A"

    results: List[Dict[str, Any]] = []
    batch_size = 55
    total = len(universe)

    for start_idx in range(0, total, batch_size):
        batch = universe[start_idx : start_idx + batch_size]
        tickers = [t[0] for t in batch]
        info_map = {t[0]: (t[1], t[2]) for t in batch}
        print(f"[INFO] Scanning {start_idx + 1} - {min(start_idx + batch_size, total)} / {total}")

        try:
            raw = yf.download(
                tickers=tickers,
                period="1y",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
        except Exception as e:
            print(f"[WARN] Batch download failed: {e}")
            continue

        if raw is None or raw.empty:
            continue

        is_multi = isinstance(raw.columns, pd.MultiIndex)

        for tk in tickers:
            try:
                if is_multi:
                    if tk not in raw.columns.get_level_values(0):
                        continue
                    df = raw[tk].copy()
                else:
                    df = raw.copy()

                df = df.dropna(subset=["Close", "Volume"])
                if len(df) < 210:
                    continue

                close = df["Close"]
                vol = df["Volume"]

                curr_close = float(close.iloc[-1])
                prev_close = float(close.iloc[-2])
                if curr_close <= 0 or prev_close <= 0:
                    continue

                pct_chg = (curr_close - prev_close) / prev_close * 100.0

                sma50_series = close.rolling(50).mean()
                sma150_series = close.rolling(150).mean()
                sma200_series = close.rolling(200).mean()

                sma50 = float(sma50_series.iloc[-1])
                prev_sma50 = float(sma50_series.iloc[-2])
                sma150 = float(sma150_series.iloc[-1])
                sma200 = float(sma200_series.iloc[-1])
                sma200_20d_ago = float(sma200_series.iloc[-21])

                if any(math.isnan(x) or x <= 0 for x in [sma50, sma150, sma200, sma200_20d_ago]):
                    continue

                bias_50 = (curr_close - sma50) / sma50 * 100.0
                bias_200 = (curr_close - sma200) / sma200 * 100.0
                slope_200 = (sma200 - sma200_20d_ago) / sma200_20d_ago * 100.0

                avg_vol_20 = float(vol.iloc[-21:-1].mean())
                curr_vol = float(vol.iloc[-1])
                vol_ratio = (curr_vol / avg_vol_20) if avg_vol_20 > 0 else 0.0

                cmf_20 = calc_chaikin_money_flow(df, period=20)

                rs_status = "RS同步"
                if not ndx_close.empty:
                    aligned = pd.concat([close, ndx_close], axis=1, join="inner").dropna()
                    if len(aligned) >= 60:
                        rs_ratio = aligned.iloc[:, 0] / aligned.iloc[:, 1]
                        curr_rs = float(rs_ratio.iloc[-1])
                        max_rs_60 = float(rs_ratio.iloc[-60:].max())
                        ma_rs_20 = float(rs_ratio.iloc[-20:].mean())
                        if curr_rs >= max_rs_60 * 0.998:
                            rs_status = "RS領先創高"
                        elif curr_rs > ma_rs_20:
                            rs_status = "RS強勢領先"
                        else:
                            rs_status = "RS走弱"

                high_20_prev = float(close.iloc[-21:-1].max())
                crossed_50 = (prev_close <= prev_sma50) and (curr_close > sma50)
                breakout_20d = (curr_close > sma50) and (curr_close >= high_20_prev) and (pct_chg > 0)
                is_breakout_trigger = crossed_50 or breakout_20d
                is_uptrend_hold = (curr_close > sma50) and (sma50 > sma150)

                stage, advice = classify_stage_and_advice(
                    is_breakout_trigger=is_breakout_trigger,
                    is_uptrend_hold=is_uptrend_hold,
                    bias_50=bias_50,
                    bias_200=bias_200,
                    slope_200=slope_200,
                    vol_ratio=vol_ratio,
                    cmf_20=cmf_20,
                    rs_status=rs_status,
                )

                if vol_ratio >= DISCIPLINE_CONFIG["vol_blowoff_min"]:
                    vol_tag = "天量脈衝"
                elif DISCIPLINE_CONFIG["vol_ideal_min"] <= vol_ratio <= DISCIPLINE_CONFIG["vol_ideal_max"]:
                    vol_tag = "健康放量"
                elif vol_ratio < DISCIPLINE_CONFIG["vol_weak_max"]:
                    vol_tag = "量能偏弱"
                else:
                    vol_tag = "放量活躍"

                if cmf_20 >= 0.08 and "領先" in rs_status:
                    momentum_tag = "資金共振"
                elif slope_200 < 0 and curr_close > sma50:
                    momentum_tag = "早期反轉"
                elif bias_200 <= 0:
                    momentum_tag = "平穩築底"
                else:
                    momentum_tag = "趨勢跟進"

                gap_str = detect_unfilled_gap(df, lookback=10)
                company_name, sector_name = info_map.get(tk, (tk, "Nasdaq-100"))

                results.append({
                    "ticker": tk,
                    "name": company_name,
                    "sector": sector_name,
                    "cmf_20": round(cmf_20, 2),
                    "close": round(curr_close, 2),
                    "pct_chg": round(pct_chg, 2),
                    "ma50": round(sma50, 2),
                    "ma200": round(sma200, 2),
                    "stage": stage,
                    "momentum_tag": momentum_tag,
                    "slope_200": round(slope_200, 1),
                    "rs_status": rs_status,
                    "bias_50": round(bias_50, 2),
                    "bias_200": round(bias_200, 2),
                    "vol_ratio": round(vol_ratio, 2),
                    "vol_tag": vol_tag,
                    "gap": gap_str,
                    "advice": advice,
                })
            except Exception:
                continue

        time.sleep(0.5)

    stage_priority = {
        "Stage 2A 突破": 1,
        "Stage 2A 突破(年線走平)": 2,
        "Stage 1B 築底試探": 3,
        "Stage 2B 趨勢延續": 4,
        "Stage 3 頂部震盪": 5,
        "Stage 4 弱勢整理": 6,
    }
    results.sort(key=lambda x: (stage_priority.get(x["stage"], 9), -x["vol_ratio"]))
    print(f"[INFO] Completed scan: {len(results)} valid tickers (Last US close: {latest_trade_date})")
    return results, latest_trade_date


# ==============================================================================
# 5. Build Static Interactive Dashboard (index.html)
# ==============================================================================
def build_html_dashboard(
    records: List[Dict[str, Any]],
    latest_trade_date: str,
    output_path: str = "index.html",
) -> None:
    hkt = timezone(timedelta(hours=8))
    now_str = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")
    data_json = json.dumps(records, ensure_ascii=False)

    stage_2a_count = sum(1 for r in records if r["stage"].startswith("Stage 2A"))
    stage_1b_count = sum(1 for r in records if r["stage"].startswith("Stage 1B"))
    stage_2b_count = sum(1 for r in records if r["stage"].startswith("Stage 2B"))
    stage_34_count = sum(
        1 for r in records if r["stage"].startswith("Stage 3") or r["stage"].startswith("Stage 4")
    )

    html_content = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>US Tech 100 (Nasdaq-100) Stan Weinstein 四階段量化監察儀表板</title>
  <script src="https://cdn.sheetjs.com/xlsx-0.20.2/package/dist/xlsx.full.min.js"></script>
  <style>
    :root {{
      --bg-main: #0b1120;
      --bg-card: #111827;
      --bg-row-hover: #1e293b;
      --border: #1f2937;
      --text-main: #f1f5f9;
      --text-sub: #94a3b8;
      --up-green: #10b981;
      --down-red: #ef4444;
      --accent-blue: #3b82f6;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang HK", "Microsoft JhengHei", sans-serif;
      background: var(--bg-main);
      color: var(--text-main);
      padding: 18px;
      line-height: 1.5;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding: 16px 20px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    .title-area h1 {{ font-size: 1.25rem; font-weight: 700; color: #f8fafc; }}
    .title-area .meta {{ font-size: 0.82rem; color: var(--text-sub); margin-top: 4px; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
    .search-box {{
      background: #0f172a;
      border: 1px solid #334155;
      color: #f8fafc;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.88rem;
      width: 260px;
    }}
    .search-box:focus {{ outline: none; border-color: var(--accent-blue); }}
    .btn {{
      border: none;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      transition: opacity 0.15s;
    }}
    .btn:hover {{ opacity: 0.88; }}
    .btn-green {{ background: #059669; }}
    .btn-blue {{ background: #2563eb; }}
    .filter-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .tab {{
      background: var(--bg-card);
      border: 1px solid #334155;
      color: var(--text-sub);
      padding: 6px 14px;
      border-radius: 20px;
      font-size: 0.84rem;
      cursor: pointer;
    }}
    .tab.active {{
      background: #1d4ed8;
      border-color: #3b82f6;
      color: #fff;
      font-weight: 600;
    }}
    .table-wrap {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
      margin-bottom: 20px;
    }}
    table {{ width: 100%; border-collapse: collapse; min-width: 1220px; font-size: 0.86rem; }}
    th {{
      background: #0f172a;
      color: #94a3b8;
      font-weight: 600;
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
      user-select: none;
    }}
    th.sortable {{ cursor: pointer; }}
    th.sortable:hover {{ color: #f8fafc; }}
    td {{ padding: 12px 14px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
    tr:hover {{ background: var(--bg-row-hover); }}
    .tk-code {{ font-weight: 700; font-size: 0.95rem; color: #f8fafc; }}
    .tk-name {{ font-size: 0.76rem; color: var(--text-sub); max-width: 210px; }}
    .ma-sub {{ font-size: 0.74rem; color: var(--text-sub); margin-top: 2px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .b-sector {{ background: rgba(59, 130, 246, 0.16); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }}
    .b-cmf-in {{ background: rgba(16, 185, 129, 0.18); color: #34d399; margin-top: 4px; }}
    .b-cmf-out {{ background: rgba(239, 68, 68, 0.18); color: #f87171; margin-top: 4px; }}
    .b-cmf-flat {{ background: rgba(148, 163, 184, 0.15); color: #94a3b8; margin-top: 4px; }}
    .b-stage-2a {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }}
    .b-stage-1b {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
    .b-stage-2b {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }}
    .b-stage-other {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; }}
    .b-mom {{ background: rgba(16, 185, 129, 0.16); color: #34d399; margin-bottom: 3px; }}
    .b-vol-ok {{ background: rgba(16, 185, 129, 0.18); color: #34d399; margin-top: 3px; }}
    .b-vol-warn {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; margin-top: 3px; }}
    .b-vol-weak {{ background: rgba(148, 163, 184, 0.18); color: #94a3b8; margin-top: 3px; }}
    .up {{ color: var(--up-green); font-weight: 700; }}
    .down {{ color: var(--down-red); font-weight: 700; }}
    .neutral {{ color: var(--text-sub); }}
    .advice-cell {{ max-width: 310px; font-size: 0.82rem; color: #e2e8f0; line-height: 1.45; }}
    .checklist-panel {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }}
    .checklist-title {{ font-size: 1rem; font-weight: 700; margin-bottom: 12px; color: #f8fafc; }}
    .checklist-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }}
    .check-card {{
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 12px 15px;
      font-size: 0.84rem;
      color: #cbd5e1;
    }}
    .check-card strong {{ color: #60a5fa; }}
  </style>
</head>
<body>

  <div class="header">
    <div class="title-area">
      <h1>📊 US Tech 100 (Nasdaq-100) 四階段量化監察儀表板（Weinstein 現代版）</h1>
      <div class="meta">最後更新：{now_str}（美股收盤日：{latest_trade_date}）｜ 有效掃描：{len(records)} 隻 ｜ Stage 2A 突破：{stage_2a_count} 隻 ｜ Stage 1B 試探：{stage_1b_count} 隻 ｜ 綠升紅跌</div>
    </div>
    <div class="controls">
      <input type="text" id="searchInput" class="search-box" placeholder="搜尋代號 (如 NVDA、PLTR) / 名稱 / 板塊..." oninput="renderTable()" />
      <button class="btn btn-green" onclick="exportExcel(true)">📥 匯出篩選 Excel</button>
      <button class="btn btn-blue" onclick="exportExcel(false)">📦 匯出全部 Excel</button>
    </div>
  </div>

  <div class="filter-tabs" id="filterTabs">
    <button class="tab" data-filter="ALL" onclick="setFilter('ALL')">全部 ({len(records)})</button>
    <button class="tab" data-filter="Stage 2A" onclick="setFilter('Stage 2A')">🚀 Stage 2A 突破 ({stage_2a_count})</button>
    <button class="tab" data-filter="Stage 1B" onclick="setFilter('Stage 1B')">🔍 Stage 1B 築底試探 ({stage_1b_count})</button>
    <button class="tab" data-filter="Stage 2B" onclick="setFilter('Stage 2B')">📈 Stage 2B 趨勢延續 ({stage_2b_count})</button>
    <button class="tab" data-filter="Stage 34" onclick="setFilter('Stage 34')">⚠️ Stage 3/4 觀察 ({stage_34_count})</button>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th class="sortable" onclick="sortBy('ticker')">代號 / 名稱 ↕</th>
          <th class="sortable" onclick="sortBy('cmf_20')">板塊與 CMF(20D) ↕</th>
          <th class="sortable" onclick="sortBy('pct_chg')">收盤價 (US$) ↕</th>
          <th>四階段判定</th>
          <th class="sortable" onclick="sortBy('slope_200')">200D斜率 &amp; RS ↕</th>
          <th class="sortable" onclick="sortBy('bias_50')">50日線乖離 / MA50 ↕</th>
          <th class="sortable" onclick="sortBy('bias_200')">200日線乖離 / MA200 ↕</th>
          <th class="sortable" onclick="sortBy('vol_ratio')">量比 (20D) ↕</th>
          <th>未補缺口</th>
          <th>買賣條件與風控建議</th>
        </tr>
      </thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>

  <div class="checklist-panel">
    <div class="checklist-title">📋 US Tech 100 盤前與持倉紀律清單（量化核對）</div>
    <div class="checklist-grid">
      <div class="check-card">
        <strong>1. 兄先弟後：</strong>必須站穩 200 日線上方（200D乖離 &gt; 0%）且年線斜率 ≥ -1.0% 才列為 Stage 2A；未過 200D 線一律歸入 Stage 1B 觀察，不作主升突破追買。
      </div>
      <div class="check-card">
        <strong>2. 追漲及格比：</strong>新開倉 Stage 2A 標的之 50 日線乖離率須介乎 <strong>+2% 至 +8%</strong> 黃金起漲區，嚴禁追買乖離率逾 <strong>+12%</strong> 之標的。
      </div>
      <div class="check-card">
        <strong>3. 量能真偽驗證：</strong>突破日成交量須達 20 日均量 <strong>1.5x 至 3.5x</strong> 健康放量，排除低於 <strong>1.2x</strong> 無量虛破與高於 <strong>5.0x</strong> 衝高派發。
      </div>
    </div>
  </div>

  <script>
    const RAW_DATA = {data_json};
    let currentFilter = 'Stage 2A';
    let sortKey = null;
    let sortAsc = false;

    if (RAW_DATA.filter(r => r.stage.startsWith('Stage 2A')).length === 0) {{
      currentFilter = 'ALL';
    }}

    function syncActiveTab() {{
      document.querySelectorAll('.tab').forEach(btn => {{
        btn.classList.toggle('active', btn.dataset.filter === currentFilter);
      }});
    }}

    function setFilter(filterVal) {{
      currentFilter = filterVal;
      syncActiveTab();
      renderTable();
    }}

    function sortBy(key) {{
      if (sortKey === key) {{
        sortAsc = !sortAsc;
      }} else {{
        sortKey = key;
        sortAsc = (key === 'ticker');
      }}
      renderTable();
    }}

    function getFilteredData() {{
      const kw = document.getElementById('searchInput').value.trim().toLowerCase();
      let list = RAW_DATA.filter(row => {{
        let matchStage = false;
        if (currentFilter === 'ALL') matchStage = true;
        else if (currentFilter === 'Stage 34') {{
          matchStage = row.stage.startsWith('Stage 3') || row.stage.startsWith('Stage 4');
        }} else {{
          matchStage = row.stage.startsWith(currentFilter);
        }}
        const matchKw = !kw ||
          row.ticker.toLowerCase().includes(kw) ||
          row.name.toLowerCase().includes(kw) ||
          row.sector.toLowerCase().includes(kw);
        return matchStage && matchKw;
      }});

      if (sortKey) {{
        list = [...list].sort((a, b) => {{
          const va = a[sortKey];
          const vb = b[sortKey];
          if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
          return sortAsc ? va - vb : vb - va;
        }});
      }}
      return list;
    }}

    function formatPct(val) {{
      if (val > 0) return `<span class="up">+${{val.toFixed(2)}}%</span>`;
      if (val < 0) return `<span class="down">${{val.toFixed(2)}}%</span>`;
      return `<span class="neutral">0.00%</span>`;
    }}

    function renderTable() {{
      const rows = getFilteredData();
      const tbody = document.getElementById('tableBody');
      if (rows.length === 0) {{
        tbody.innerHTML = `<tr><td colspan="10" style="text-align:center; padding:28px; color:#94a3b8;">目前篩選條件下暫無符合標的</td></tr>`;
        return;
      }}

      tbody.innerHTML = rows.map(r => {{
        let cmfHtml = `<span class="badge b-cmf-flat">CMF 中性 (${{r.cmf_20.toFixed(2)}})</span>`;
        if (r.cmf_20 >= 0.05) {{
          cmfHtml = `<span class="badge b-cmf-in">CMF 吸籌 +${{r.cmf_20.toFixed(2)}}</span>`;
        }} else if (r.cmf_20 <= -0.05) {{
          cmfHtml = `<span class="badge b-cmf-out">CMF 派發 ${{r.cmf_20.toFixed(2)}}</span>`;
        }}

        let stageBadge = `<span class="badge b-stage-other">${{r.stage}}</span>`;
        if (r.stage.startsWith('Stage 2A')) stageBadge = `<span class="badge b-stage-2a">🚀 ${{r.stage}}</span>`;
        else if (r.stage.startsWith('Stage 1B')) stageBadge = `<span class="badge b-stage-1b">🔍 ${{r.stage}}</span>`;
        else if (r.stage.startsWith('Stage 2B')) stageBadge = `<span class="badge b-stage-2b">📈 ${{r.stage}}</span>`;

        let volBadgeClass = 'b-vol-weak';
        if (r.vol_tag === '健康放量') volBadgeClass = 'b-vol-ok';
        else if (r.vol_tag === '天量脈衝' || r.vol_tag === '放量活躍') volBadgeClass = 'b-vol-warn';

        const chgClass = r.pct_chg > 0 ? 'up' : (r.pct_chg < 0 ? 'down' : 'neutral');
        const chgSign = r.pct_chg > 0 ? '+' : '';
        const slopeSign = r.slope_200 > 0 ? '+' : '';

        return `
          <tr>
            <td>
              <div class="tk-code">${{r.ticker}}</div>
              <div class="tk-name">${{r.name}}</div>
            </td>
            <td>
              <div><span class="badge b-sector">${{r.sector}}</span></div>
              <div>${{cmfHtml}}</div>
            </td>
            <td>
              <div style="font-weight:700; font-size:0.95rem;">${{r.close.toFixed(2)}}</div>
              <div class="${{chgClass}}" style="font-size:0.8rem;">${{chgSign}}${{r.pct_chg.toFixed(2)}}%</div>
            </td>
            <td>${{stageBadge}}</td>
            <td>
              <div><span class="badge b-mom">${{r.momentum_tag}}</span></div>
              <div style="font-size:0.8rem; color:#cbd5e1;">200D(${{slopeSign}}${{r.slope_200.toFixed(1)}}%) · ${{r.rs_status}}</div>
            </td>
            <td>
              <div>${{formatPct(r.bias_50)}}</div>
              <div class="ma-sub">MA50: $${{r.ma50.toFixed(2)}}</div>
            </td>
            <td>
              <div>${{formatPct(r.bias_200)}}</div>
              <div class="ma-sub">MA200: $${{r.ma200.toFixed(2)}}</div>
            </td>
            <td>
              <div style="font-weight:700;">${{r.vol_ratio.toFixed(2)}}x</div>
              <div><span class="badge ${{volBadgeClass}}">${{r.vol_tag}}</span></div>
            </td>
            <td style="color:#94a3b8; font-size:0.82rem;">${{r.gap}}</td>
            <td class="advice-cell">${{r.advice}}</td>
          </tr>
        `;
      }}).join('');
    }}

    function exportExcel(filteredOnly) {{
      const target = filteredOnly ? getFilteredData() : RAW_DATA;
      const formatted = target.map(r => ({{
        "代號": r.ticker,
        "名稱": r.name,
        "板塊": r.sector,
        "CMF(20D)": r.cmf_20,
        "收盤價(US$)": r.close,
        "漲跌幅(%)": r.pct_chg,
        "MA50(US$)": r.ma50,
        "MA200(US$)": r.ma200,
        "四階段判定": r.stage,
        "200D斜率(%)": r.slope_200,
        "RS強度": r.rs_status,
        "50日線乖離(%)": r.bias_50,
        "200日線乖離(%)": r.bias_200,
        "量比(20D)": r.vol_ratio,
        "量能狀態": r.vol_tag,
        "未補缺口": r.gap,
        "買賣條件與風控建議": r.advice
      }}));

      if (typeof XLSX !== 'undefined') {{
        const ws = XLSX.utils.json_to_sheet(formatted);
        const wb = XLSX.utils.book_new();
        XLSX.utils.book_append_sheet(wb, ws, "US_Tech_100四階段掃描");
        const suffix = filteredOnly ? "篩選" : "全部";
        XLSX.writeFile(wb, `US_Tech_100_四階段監察_${{suffix}}_${{new Date().toISOString().slice(0, 10)}}.xlsx`);
      }} else {{
        alert("Excel 匯出元件載入中，請稍後再試。");
      }}
    }}

    syncActiveTab();
    renderTable();
  </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[INFO] Dashboard successfully exported to {output_path}")


if __name__ == "__main__":
    scanned_records, trade_date = run_market_scan()
    build_html_dashboard(scanned_records, latest_trade_date=trade_date, output_path="index.html")
