# NotAnotherSMAOffsetStrategyHOv3 - hyperopt-ready version
# Original idea by @Rallipanos. Parameter spaces opened up, hardcoded values exposed.

from functools import reduce
from datetime import datetime

import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter

# Starting values (taken from HOv3). Hyperopt overrides these through the JSON file.
buy_params = {
    "base_nb_candles_buy": 7,
    "ewo_high": 4.879,
    "ewo_low": -10.257,
    "ewo_high_2": -2.609,
    "low_offset": 0.986,
    "low_offset_2": 0.944,
    "rsi_buy": 67,
    "rsi_fast_buy": 35,
    "rsi_buy_2": 25,
}
sell_params = {
    "base_nb_candles_sell": 12,
    "high_offset": 0.97,
    "high_offset_2": 1.018,
}


def EWO(dataframe, ema_length=5, ema2_length=35):
    df = dataframe.copy()
    ema1 = ta.EMA(df, timeperiod=ema_length)
    ema2 = ta.EMA(df, timeperiod=ema2_length)
    return (ema1 - ema2) / df["low"] * 100


class NotAnotherSMAOffsetStrategyHOv3Opt(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    process_only_new_candles = True
    startup_candle_count = 1000
    can_short = False

    # ---- ROI / stoploss / trailing: defaults, hyperoptable via --spaces roi stoploss trailing
    minimal_roi = {"0": 0.284, "25": 0.093, "65": 0.028, "86": 0}
    stoploss = -0.028

    trailing_stop = True
    trailing_stop_positive = 0.1
    trailing_stop_positive_offset = 0.17
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.01
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = False

    # 'gtc' instead of 'ioc': an IOC exit can fail to fill and leave you holding the trade
    order_time_in_force = {"entry": "gtc", "exit": "gtc"}

    # ---- Hyperopt parameters (all enabled) ----------------------------------
    # Buy space
    base_nb_candles_buy = IntParameter(5, 20, default=buy_params["base_nb_candles_buy"], space="buy", optimize=True)
    low_offset = DecimalParameter(0.90, 0.99, default=buy_params["low_offset"], decimals=3, space="buy", optimize=True)
    low_offset_2 = DecimalParameter(0.90, 0.99, default=buy_params["low_offset_2"], decimals=3, space="buy", optimize=True)
    ewo_high = DecimalParameter(2.0, 12.0, default=buy_params["ewo_high"], decimals=3, space="buy", optimize=True)
    ewo_high_2 = DecimalParameter(-6.0, 12.0, default=buy_params["ewo_high_2"], decimals=3, space="buy", optimize=True)
    ewo_low = DecimalParameter(-20.0, -8.0, default=buy_params["ewo_low"], decimals=3, space="buy", optimize=True)
    rsi_buy = IntParameter(30, 70, default=buy_params["rsi_buy"], space="buy", optimize=True)
    rsi_fast_buy = IntParameter(20, 50, default=buy_params["rsi_fast_buy"], space="buy", optimize=True)
    rsi_buy_2 = IntParameter(15, 35, default=buy_params["rsi_buy_2"], space="buy", optimize=True)

    # Sell space
    base_nb_candles_sell = IntParameter(5, 30, default=sell_params["base_nb_candles_sell"], space="sell", optimize=True)
    high_offset = DecimalParameter(0.95, 1.10, default=sell_params["high_offset"], decimals=3, space="sell", optimize=True)
    high_offset_2 = DecimalParameter(0.99, 1.10, default=sell_params["high_offset_2"], decimals=3, space="sell", optimize=True)

    # Fixed (not optimized)
    fast_ewo = 50
    slow_ewo = 200

    plot_config = {
        "main_plot": {
            "ma_buy": {"color": "orange"},
            "ma_sell": {"color": "orange"},
        },
    }

    # -------------------------------------------------------------------------
    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float,
                           rate: float, time_in_force: str, exit_reason: str,
                           current_time: datetime, **kwargs) -> bool:
        # Don't take an exit signal in a deep downtrend (kept from original strategy).
        if exit_reason == "exit_signal":
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if len(dataframe) > 0:
                last = dataframe.iloc[-1]
                if last["hma_50"] * 1.149 > last["ema_100"] and last["close"] < last["ema_100"] * 0.951:
                    return False
        return True

    # -------------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Compute every MA length in the search range once, so hyperopt can pick any of them
        for val in self.base_nb_candles_buy.range:
            dataframe[f"ma_buy_{val}"] = ta.EMA(dataframe, timeperiod=val)
        for val in self.base_nb_candles_sell.range:
            dataframe[f"ma_sell_{val}"] = ta.EMA(dataframe, timeperiod=val)

        dataframe["hma_50"] = qtpylib.hull_moving_average(dataframe["close"], window=50)
        dataframe["ema_100"] = ta.EMA(dataframe, timeperiod=100)
        dataframe["sma_9"] = ta.SMA(dataframe, timeperiod=9)

        dataframe["EWO"] = EWO(dataframe, self.fast_ewo, self.slow_ewo)

        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["rsi_fast"] = ta.RSI(dataframe, timeperiod=4)
        dataframe["rsi_slow"] = ta.RSI(dataframe, timeperiod=20)
        return dataframe

    # -------------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ma_buy = dataframe[f"ma_buy_{self.base_nb_candles_buy.value}"]
        ma_sell = dataframe[f"ma_sell_{self.base_nb_candles_sell.value}"]

        base = (
            (dataframe["rsi_fast"] < self.rsi_fast_buy.value)
            & (dataframe["volume"] > 0)
            & (dataframe["close"] < ma_sell * self.high_offset.value)
        )

        ewo1 = (
            base
            & (dataframe["close"] < ma_buy * self.low_offset.value)
            & (dataframe["EWO"] > self.ewo_high.value)
            & (dataframe["rsi"] < self.rsi_buy.value)
        )
        ewo2 = (
            base
            & (dataframe["close"] < ma_buy * self.low_offset_2.value)
            & (dataframe["EWO"] > self.ewo_high_2.value)
            & (dataframe["rsi"] < self.rsi_buy.value)
            & (dataframe["rsi"] < self.rsi_buy_2.value)
        )
        ewolow = (
            base
            & (dataframe["close"] < ma_buy * self.low_offset.value)
            & (dataframe["EWO"] < self.ewo_low.value)
        )

        dataframe.loc[ewo1, ["enter_long", "enter_tag"]] = (1, "ewo1")
        dataframe.loc[ewo2, ["enter_long", "enter_tag"]] = (1, "ewo2")
        dataframe.loc[ewolow, ["enter_long", "enter_tag"]] = (1, "ewolow")
        return dataframe

    # -------------------------------------------------------------------------
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ma_sell = dataframe[f"ma_sell_{self.base_nb_candles_sell.value}"]

        exit_a = (
            (dataframe["close"] > dataframe["sma_9"])
            & (dataframe["close"] > ma_sell * self.high_offset_2.value)
            & (dataframe["rsi"] > 50)
            & (dataframe["volume"] > 0)
            & (dataframe["rsi_fast"] > dataframe["rsi_slow"])
        )
        exit_b = (
            (dataframe["close"] < dataframe["hma_50"])
            & (dataframe["close"] > ma_sell * self.high_offset.value)
            & (dataframe["volume"] > 0)
            & (dataframe["rsi_fast"] > dataframe["rsi_slow"])
        )

        dataframe.loc[exit_a | exit_b, "exit_long"] = 1
        return dataframe
