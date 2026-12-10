import numpy as np  # noqa
import pandas as pd  # noqa
from pandas import DataFrame

from freqtrade.strategy import IStrategy, IntParameter
import talib.abstract as ta

class heisenberg(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '5m'
    startup_candle_count: int = 25
    
    minimal_roi = {
        "0": 0.03
    }

    stoploss = -0.15
    can_short = False
    trailing_stop = True
    use_exit_signal = True
    exit_profit_only = False
    exit_profit_offset = 0.0
    ignore_roi_if_entry_signal = False
    
    trailing_stop_positive = 0.27
    trailing_stop_positive_offset = 0.29000000000000004
    trailing_only_offset_is_reached = False

    # --- Defined Hyperopt Parameter Ranges ---
    rsi_buy = IntParameter(60, 95, default=80, space='buy')
    mfi_buy = IntParameter(30, 80, default=50, space='buy')
    
    rsi_sell = IntParameter(5, 40, default=20, space='sell')
    mfi_sell = IntParameter(20, 70, default=50, space='sell')
    
    @property
    def protections(self):
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe['mfi'] = ta.MFI(dataframe)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=2)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['rsi'] > self.rsi_buy.value) &
                (dataframe['mfi'] > self.mfi_buy.value)
            ),
            'enter_long'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['rsi'] < self.rsi_sell.value) &
                (dataframe['mfi'] < self.mfi_sell.value)
            ),
            'exit_long'] = 1

        return dataframe