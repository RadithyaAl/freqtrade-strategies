from freqtrade.strategy import IStrategy, IntParameter
import pandas as pd


class HurstCycle3(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '15m'
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 50

    # With leverage, ROI/stoploss/trailing are measured on leveraged profit:
    # -4% at 3x is only about a 1.33% price move.
    minimal_roi = {"0": 0.05, "60": 0.03, "120": 0.01}
    stoploss = -0.04
    trailing_stop = True
    trailing_stop_positive = 0.015
    trailing_stop_positive_offset = 0.02

    # Fixed cycle length, hyperoptable (replaces the full-dataset FFT)
    cycle_period = IntParameter(10, 30, default=20, space='buy')

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        # Causal smoothing: current candle and the 4 before it
        weights = [1, 2, 3, 2, 1]
        dataframe['filtered_close'] = sum(
            w * dataframe['close'].shift(i) for i, w in enumerate(weights)
        ) / sum(weights)
        return dataframe

    def _fld(self, dataframe: pd.DataFrame) -> pd.Series:
        # Hurst FLD: PAST median price displaced forward by half a cycle + 1
        median = (dataframe['high'] + dataframe['low']) / 2
        return median.shift(self.cycle_period.value // 2 + 1)

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        # Computed here so hyperopt picks up each cycle_period value
        fld = self._fld(dataframe)
        price = dataframe['filtered_close']
        dataframe.loc[
            (price > fld)
            & (price.shift() <= fld.shift())
            & (dataframe['volume'] > 0),
            'enter_long'] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        fld = self._fld(dataframe)
        price = dataframe['filtered_close']
        dataframe.loc[
            (price < fld)
            & (price.shift() >= fld.shift())
            & (dataframe['volume'] > 0),
            'exit_long'] = 1
        return dataframe

    def leverage(self, pair: str, current_time, current_rate: float, proposed_leverage: float,
                 max_leverage: float, entry_tag, side: str, **kwargs) -> float:
        return min(3.0, max_leverage)
