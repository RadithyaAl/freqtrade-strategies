from datetime import datetime

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy

# A raw slope depends on the coin's price (BTC vs DOGE), so "degrees" only mean
# something once the scale is fixed. Here: 45 degrees = 0.1% price move per candle.
PCT_PER_CANDLE_AT_45 = 0.1

FAST_CANDLES = 3
LOOKBACK = 576  # 2 days of 5m candles


def slope_angle(close: pd.Series, period: int) -> pd.Series:
    """Rolling linear-regression slope of close, expressed as an angle in degrees."""
    slope = ta.LINEARREG_SLOPE(close.to_frame("close"), timeperiod=period)
    pct_per_candle = slope / close * 100
    return np.degrees(np.arctan(pct_per_candle / PCT_PER_CANDLE_AT_45))


class SlopeRate(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = LOOKBACK
    use_exit_signal = True

    # Not in the pseudocode: placeholders, tune them (hyperopt spaces: roi, stoploss)
    minimal_roi = {"0": 0.05, "60": 0.025, "180": 0.01}
    stoploss = -0.05

    # ---- entry parameters (angles in degrees) ----
    med_num_candles = IntParameter(5, 30, default=20, space="buy")
    buy_fast_slope_cond1 = IntParameter(-87, -70, default=-86, space="buy")
    buy_fast_slope_cond2 = IntParameter(-87, -60, default=-75, space="buy")
    buy_med_slope_cond2 = IntParameter(-30, -20, default=-25, space="buy")
    buy_fast_slope_cond3 = IntParameter(5, 30, default=15, space="buy")
    buy_max_avg_ratio = DecimalParameter(1.01, 1.50, default=1.50, decimals=2, space="buy")

    # ---- exit parameters ----
    sell_fast_slope_cond1 = IntParameter(-40, -10, default=-30, space="sell")
    sell_fast_slope_cond2 = IntParameter(-40, -10, default=-15, space="sell")

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        close = dataframe["close"]

        # All rolling: each candle only sees the past (no lookahead bias)
        dataframe["fast_slope"] = slope_angle(close, FAST_CANDLES)
        dataframe["overall_slope"] = slope_angle(close, LOOKBACK)
        dataframe["avg_price"] = close.rolling(LOOKBACK).mean()

        bands = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=20, stds=2
        )
        dataframe["bb_lower"] = bands["lower"]

        # Hyperopt runs this once, so precompute every possible med window
        med = {
            f"med_slope_{n}": slope_angle(close, n)
            for n in self.med_num_candles.range
        }
        return pd.concat([dataframe, DataFrame(med, index=dataframe.index)], axis=1)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        fast = dataframe["fast_slope"]
        med = dataframe[f"med_slope_{self.med_num_candles.value}"]
        has_volume = dataframe["volume"] > 0

        crash = fast <= self.buy_fast_slope_cond1.value

        dip = (
            (fast <= self.buy_fast_slope_cond2.value)
            & (dataframe["close"] < dataframe["bb_lower"])
            & (med > self.buy_med_slope_cond2.value)
        )

        trend = (
            (fast >= self.buy_fast_slope_cond3.value)
            & (dataframe["overall_slope"] > 0)
            & (dataframe["close"] <= dataframe["avg_price"] * self.buy_max_avg_ratio.value)
        )

        # Later lines overwrite the tag, so the filtered "dip" wins over "crash"
        for condition, tag in ((trend, "trend"), (crash, "crash"), (dip, "dip")):
            dataframe.loc[condition & has_volume, ["enter_long", "enter_tag"]] = (1, tag)

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exit cond2: above average and turning down (applies to every trade)
        dataframe.loc[
            (dataframe["close"] > dataframe["avg_price"])
            & (dataframe["fast_slope"] < self.sell_fast_slope_cond2.value)
            & (dataframe["volume"] > 0),
            ["exit_long", "exit_tag"],
        ] = (1, "above_avg_turning")

        return dataframe

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        # Exit cond1: only for "trend" trades. Dip/crash trades are bought while
        # the price is falling, so this rule would sell them straight away.
        if trade.enter_tag != "trend":
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None

        if dataframe["fast_slope"].iat[-1] < self.sell_fast_slope_cond1.value:
            return "trend_broke"
        return None