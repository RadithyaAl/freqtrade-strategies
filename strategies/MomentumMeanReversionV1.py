from datetime import datetime
import warnings

import talib.abstract as ta
import pandas_ta as pta
from pandas import DataFrame

from freqtrade.strategy.interface import IStrategy
from freqtrade.persistence import Trade
from freqtrade.strategy import IntParameter, DecimalParameter

# Suppress runtime warnings from indicator calculations
warnings.simplefilter(action="ignore", category=RuntimeWarning)


class MomentumMeanReversionV1(IStrategy):
    """
    A momentum + mean-reversion trading strategy for futures with
    custom entry & exit rules, dynamic ROI targets, and trailing stops.
    """

    # -- Return targets: minute: ROI
    minimal_roi = {
        "0":    0.12,   # immediate 12%
        "30":   0.05,   #  5% after 30 minutes
        "60":   0.02,   #  2% after 1 hour
        "120":  0.01,   #  1% after 2 hours
        "240":  0.005,  # 0.5% after 4 hours
        "480":  0.0     # break-even at 8 hours
    }

    # Strategy settings
    timeframe = '15m'
    process_only_new_candles = True
    startup_candle_count = 240
    leverage_level = 5

    # Hard stoploss and trailing-stop parameters
    stoploss = -0.28
    trailing_stop = True
    trailing_stop_positive = 0.009
    trailing_stop_positive_offset = 0.026
    trailing_only_offset_is_reached = True

    # -- Buy space: primary entry
    buy_rsi_fast = IntParameter(20, 70, default=40, space='buy', optimize=True)
    buy_rsi_main = IntParameter(15, 50, default=42, space='buy', optimize=True)
    buy_sma_ratio = DecimalParameter(0.900, 1.0, default=0.973, decimals=3, space='buy', optimize=True)
    buy_cti_thresh = DecimalParameter(-1.0, 1.0, default=0.69, decimals=2, space='buy', optimize=True)

    # -- Buy space: fallback entry
    buy_rsi_fast_alt = IntParameter(20, 70, default=34, space='buy', optimize=True)
    buy_rsi_main_alt = IntParameter(15, 50, default=28, space='buy', optimize=True)
    buy_sma_ratio_alt = DecimalParameter(0.900, 1.0, default=0.960, decimals=3, space='buy', optimize=True)
    buy_cti_thresh_alt = DecimalParameter(-1.0, 1.0, default=0.69, decimals=2, space='buy', optimize=True)

    # -- Sell space
    sell_fastk_thresh = IntParameter(50, 100, default=84, space='sell', optimize=True)
    sell_cci_high = IntParameter(50, 250, default=80, space='sell', optimize=True)
    sell_cci_loss_level = IntParameter(0, 600, default=200, space='sell', optimize=True)
    sell_cci_loss_profit = DecimalParameter(-0.25, 0.0, default=-0.15, decimals=2, space='sell', optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Calculate and store all necessary indicators in the DataFrame.
        """
        dataframe['sma_15'] = ta.SMA(dataframe, timeperiod=15)

        # Relative Strength Index: fast, main, slow
        dataframe['rsi_fast'] = ta.RSI(dataframe, timeperiod=4)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['rsi_slow'] = ta.RSI(dataframe, timeperiod=20)

        # Composite Trend Index for extra momentum detection
        dataframe['cti'] = pta.cti(dataframe['close'], length=20)

        # Stochastic Fast K line
        stoch = ta.STOCHF(dataframe, 5, 3, 0, 3, 0)
        dataframe['fastk'] = stoch['fastk']

        # Commodity Channel Index
        dataframe['cci'] = ta.CCI(dataframe, timeperiod=20)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Mark entry signals when momentum dips and price sits below the short-term SMA.
        """
        dataframe['enter_tag'] = ''
        rsi_falling = dataframe['rsi_slow'] < dataframe['rsi_slow'].shift()

        # Primary entry condition
        cond1 = (
            rsi_falling &
            (dataframe['rsi_fast'] < self.buy_rsi_fast.value) &
            (dataframe['rsi'] > self.buy_rsi_main.value) &
            (dataframe['close'] < dataframe['sma_15'] * self.buy_sma_ratio.value) &
            (dataframe['cti'] < self.buy_cti_thresh.value)
        )
        dataframe.loc[cond1, 'enter_tag'] += 'primary'

        # Fallback entry condition
        cond2 = (
            rsi_falling &
            (dataframe['rsi_fast'] < self.buy_rsi_fast_alt.value) &
            (dataframe['rsi'] > self.buy_rsi_main_alt.value) &
            (dataframe['close'] < dataframe['sma_15'] * self.buy_sma_ratio_alt.value) &
            (dataframe['cti'] < self.buy_cti_thresh_alt.value)
        )
        dataframe.loc[cond2, 'enter_tag'] += 'fallback'

        dataframe.loc[cond1 | cond2, 'enter_long'] = 1

        return dataframe

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> str | None:
        """
        Profit-taking and loss-cutting exits based on indicators.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        row = df.iloc[-1]

        # Fast-K profit-taking
        if current_profit > 0 and row['fastk'] > self.sell_fastk_thresh.value:
            return 'fastk_profit_sell'

        # CCI breakout exit
        if row['cci'] > self.sell_cci_high.value and row['high'] >= trade.open_rate:
            return 'cci_high_sell'

        # Loss exit when deeply negative but CCI spiking
        if (current_profit <= self.sell_cci_loss_profit.value
                and row['cci'] > self.sell_cci_loss_level.value):
            return 'cci_loss_sell'

        return None

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Placeholder for exit trend; custom_exit handles all logic.
        """
        dataframe[['exit_long', 'exit_tag']] = (0, 'long_out')
        return dataframe

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, side: str, **kwargs) -> float:
        """
        Always use a fixed leverage level.
        """
        return self.leverage_level