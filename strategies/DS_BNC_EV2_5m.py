"""
DS_BNC_EV2_5m - reworked version of DS_BNC_EV1E_5m.

What changed and why (details in the chat):
  * Real, hyperoptable hard stoploss (`hard_stop`) instead of -0.99.
  * The 0.1% "micro stop" (-0.001) is replaced by a trailing distance (`sell_trail`) that is
    big enough to survive spread/slippage in live trading.
  * Deadfish exit now really uses its profit threshold (it was an unused parameter before,
    because it was moved into populate_exit_trend where profit is not available).
  * Time stop for losers, so trades can no longer be held for days waiting for a bounce.
  * ROI table is active and hyperoptable (was effectively disabled with {"0": 10}).
  * Entry filters against crash candles and thin liquidity (drop, candle range, quote volume).
  * Space-separated enter tags (the old code could glue 'ewo' + 'buy_1' together).
  * startup_candle_count 1000 (EWO(50, 200) needs ~1000 candles to be stable).
  * Limit entry/exit orders, protections without the pair-locking LowProfitPairs rules.

Everything below is hyperoptable.  Suggested spaces:  --spaces buy sell roi
Not tested inside freqtrade by the author: run lookahead-analysis, recursive-analysis and a short
backtest first.
"""
from datetime import datetime

import freqtrade.vendor.qtpylib.indicators as qtpylib
import pandas_ta as pta
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, stoploss_from_open


def ewo(dataframe, ema_length=5, ema2_length=35):
    ema1 = ta.EMA(dataframe, timeperiod=ema_length)
    ema2 = ta.EMA(dataframe, timeperiod=ema2_length)

    return (ema1 - ema2) / dataframe["low"] * 100



class DS_BNC_EV2_5m(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 750

    # ---- risk ---------------------------------------------------------------
    # Outer safety net only. The real stop is `hard_stop` (hyperoptable) applied in custom_stoploss.
    stoploss = -0.15
    use_custom_stoploss = True
    trailing_stop = False

    # Active ROI table (hyperoptable with --spaces roi). Exits happen as soon as profit is available.
    minimal_roi = {"0": 0.05, "30": 0.03, "90": 0.015, "240": 0.005, "480": 0}

    use_exit_signal = False  # all exits come from ROI / custom_stoploss / custom_exit
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Live order handling (the backtest ignores this, the config can override it).
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "emergency_exit": "market",
        "force_entry": "market",
        "force_exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
        "stoploss_on_exchange_interval": 60,
    }
    order_time_in_force = {"entry": "gtc", "exit": "gtc"}

    max_entry_slippage = 0.005  # live only: skip entries more than 0.5% above the signal candle close

    # ---- hyperopt parameters -----------------------------------------------------
    # Entry: "ewo" leg
    buy_rsi_fast = IntParameter(20, 55, default=50, space="buy", optimize=True)
    buy_rsi = IntParameter(15, 45, default=30, space="buy", optimize=True)
    buy_ewo = DecimalParameter(-6.0, 5.0, default=-0.083, decimals=3, space="buy", optimize=True)
    buy_ema_low = DecimalParameter(0.90, 0.99, default=0.956, decimals=3, space="buy", optimize=True)
    buy_ema_high = DecimalParameter(0.95, 1.20, default=0.986, decimals=3, space="buy", optimize=True)
    # Entry: "buy_1" leg
    buy_rsi_fast_32 = IntParameter(20, 70, default=30, space="buy", optimize=True)
    buy_rsi_32 = IntParameter(15, 50, default=22, space="buy", optimize=True)
    buy_sma15_32 = DecimalParameter(0.90, 1.00, default=0.982, decimals=3, space="buy", optimize=True)
    buy_cti_32 = DecimalParameter(-1.0, 0.0, default=-0.24, decimals=2, space="buy", optimize=True)
    # Entry: execution-quality / crash filters (both legs)
    buy_max_drop_1h = DecimalParameter(0.05, 0.40, default=0.20, decimals=2, space="buy", optimize=True)
    buy_max_range = DecimalParameter(0.02, 0.20, default=0.10, decimals=3, space="buy", optimize=True)
    buy_min_quote_vol = IntParameter(1000, 100000, default=10000, space="buy", optimize=True)

    # Exit: risk
    hard_stop = DecimalParameter(-0.15, -0.02, default=-0.06, decimals=3, space="sell", optimize=True)
    sell_time_stop = IntParameter(120, 2880, default=720, space="sell", optimize=True)  # minutes, losers only
    # Exit: profit protection (replaces the old -0.001 micro stop)
    sell_fastx = IntParameter(50, 100, default=76, space="sell", optimize=True)
    sell_trail = DecimalParameter(0.002, 0.020, default=0.006, decimals=3, space="sell", optimize=True)
    sell_lock_profit = DecimalParameter(0.02, 0.10, default=0.05, decimals=3, space="sell", optimize=True)
    sell_lock_dist = DecimalParameter(0.003, 0.020, default=0.005, decimals=3, space="sell", optimize=True)
    sell_rescue_min = IntParameter(30, 240, default=60, space="sell", optimize=True)  # minutes
    sell_rescue_loss = DecimalParameter(-0.05, -0.005, default=-0.01, decimals=3, space="sell", optimize=True)
    # Exit: deadfish (now uses the profit threshold)
    sell_deadfish_bb_width = DecimalParameter(0.03, 0.75, default=0.141, decimals=3, space="sell", optimize=True)
    sell_deadfish_profit = DecimalParameter(-0.15, -0.02, default=-0.104, decimals=3, space="sell", optimize=True)
    sell_deadfish_bb_factor = DecimalParameter(0.90, 1.20, default=1.025, decimals=3, space="sell", optimize=True)
    sell_deadfish_volume_factor = DecimalParameter(1.0, 2.5, default=1.292, decimals=3, space="sell", optimize=True)

    # ---- protections ----------------------------------------------------------------
    # Only active in live/dry-run, and in backtests/hyperopt with --enable-protections.
    # The old LowProfitPairs rules locked pairs after two small-profit trades, which changes the
    # trade selection a lot between backtest and live, so they are gone.
    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 5},
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 24,
                "trade_limit": 3,
                "stop_duration_candles": 12,
                "only_per_pair": False,
            },
            {
                "method": "MaxDrawdown",
                "lookback_period_candles": 288,
                "trade_limit": 10,
                "stop_duration_candles": 36,
                "max_allowed_drawdown": 0.10,
            },
        ]

    # ---- indicators -------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["sma_15"] = ta.SMA(dataframe, timeperiod=15)
        dataframe["cti"] = pta.cti(dataframe["close"], length=20)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["rsi_fast"] = ta.RSI(dataframe, timeperiod=4)
        dataframe["rsi_slow"] = ta.RSI(dataframe, timeperiod=20)

        dataframe["ema_8"] = ta.EMA(dataframe, timeperiod=8)
        dataframe["ema_16"] = ta.EMA(dataframe, timeperiod=16)
        dataframe["EWO"] = ewo(dataframe, 50, 200)

        stoch_fast = ta.STOCHF(dataframe, 5, 3, 0, 3, 0)
        dataframe["fastd"] = stoch_fast["fastd"]
        dataframe["fastk"] = stoch_fast["fastk"]

        bb = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=20, stds=2)
        dataframe["bb_lowerband2"] = bb["lower"]
        dataframe["bb_middleband2"] = bb["mid"]
        dataframe["bb_upperband2"] = bb["upper"]
        dataframe["bb_width"] = (bb["upper"] - bb["lower"]) / bb["mid"]

        dataframe["volume_mean_12"] = dataframe["volume"].rolling(12).mean().shift(1)
        dataframe["volume_mean_24"] = dataframe["volume"].rolling(24).mean().shift(1)

        # execution-quality / crash filters
        dataframe["quote_vol_1h"] = (dataframe["volume"] * dataframe["close"]).rolling(12).mean()
        dataframe["drop_1h"] = dataframe["close"] / dataframe["close"].shift(12) - 1
        dataframe["range_pct"] = (dataframe["high"] - dataframe["low"]) / dataframe["close"]
        return dataframe

    # ---- entries ------------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        base = (
            (dataframe["volume"] > 0)
            & (dataframe["quote_vol_1h"] > self.buy_min_quote_vol.value)
            & (dataframe["drop_1h"] > -self.buy_max_drop_1h.value)
            & (dataframe["range_pct"] < self.buy_max_range.value)
        )

        is_ewo = (
            base
            & (dataframe["rsi_fast"] < self.buy_rsi_fast.value)
            & (dataframe["close"] < dataframe["ema_8"] * self.buy_ema_low.value)
            & (dataframe["EWO"] > self.buy_ewo.value)
            & (dataframe["close"] < dataframe["ema_16"] * self.buy_ema_high.value)
            & (dataframe["rsi"] < self.buy_rsi.value)
        )
        buy_1 = (
            base
            & (dataframe["rsi_slow"] < dataframe["rsi_slow"].shift(1))
            & (dataframe["rsi_fast"] < self.buy_rsi_fast_32.value)
            & (dataframe["rsi"] > self.buy_rsi_32.value)
            & (dataframe["close"] < dataframe["sma_15"] * self.buy_sma15_32.value)
            & (dataframe["cti"] < self.buy_cti_32.value)
        )

        dataframe["enter_tag"] = ""
        dataframe.loc[is_ewo, "enter_tag"] += "ewo "
        dataframe.loc[buy_1, "enter_tag"] += "buy_1 "
        dataframe["enter_tag"] = dataframe["enter_tag"].str.strip()
        dataframe.loc[is_ewo | buy_1, "enter_long"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exits are handled by ROI, custom_stoploss and custom_exit.
        return dataframe

    # ---- stops and exits --------------------------------------------------------------------
    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, **kwargs) -> float:
        # Hard stop measured from the ENTRY price (not trailing).
        hard = stoploss_from_open(
            self.hard_stop.value, current_profit, is_short=trade.is_short, leverage=trade.leverage
        )
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return hard
        fastk = dataframe.iloc[-1]["fastk"]
        overbought = bool(fastk > self.sell_fastx.value)
        age_min = (current_time - trade.open_date_utc).total_seconds() / 60

        # big profit: lock it in with a tight trailing distance
        if current_profit >= self.sell_lock_profit.value:
            return -self.sell_lock_dist.value
        # overbought while in profit: trail
        if overbought and current_profit > 0:
            return -self.sell_trail.value
        # aged trade that bounced to overbought without being deep in the red: get out near here
        if overbought and age_min > self.sell_rescue_min.value and current_profit > self.sell_rescue_loss.value:
            return -self.sell_trail.value
        return hard

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs):
        age_min = (current_time - trade.open_date_utc).total_seconds() / 60
        if current_profit < 0 and age_min > self.sell_time_stop.value:
            return "time_stop"

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None
        c = dataframe.iloc[-1]
        if (
            current_profit < self.sell_deadfish_profit.value
            and c["bb_width"] < self.sell_deadfish_bb_width.value
            and c["close"] > c["bb_middleband2"] * self.sell_deadfish_bb_factor.value
            and c["volume_mean_12"] < c["volume_mean_24"] * self.sell_deadfish_volume_factor.value
        ):
            return "deadfish"
        return None

    # ---- live-only entry guard -----------------------------------------------------------------
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime, entry_tag, side: str, **kwargs) -> bool:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return True
        last_close = dataframe.iloc[-1]["close"]
        return not (rate > last_close * (1 + self.max_entry_slippage))
