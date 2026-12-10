# HYPEROPT-READY VERSION
# Same stoploss logic everywhere (live, backtest, hyperopt): use_custom_stoploss = True, trailing_stop = False.
# (Previously backtest used trailing_stop, so pHSL/pPF/pSL params were never exercised in backtests.)
from freqtrade.strategy.interface import IStrategy
from functools import reduce
from pandas import DataFrame
# --------------------------------
import talib.abstract as ta
import numpy as np
import freqtrade.vendor.qtpylib.indicators as qtpylib
import datetime
from datetime import datetime
from freqtrade.persistence import Trade
from freqtrade.strategy import stoploss_from_open, merge_informative_pair, DecimalParameter, IntParameter
############################################################################
# Custom indicators and helper functions
############################################################################

def EWO(dataframe, ema_length=5, ema2_length=35):
    df = dataframe.copy()
    ema1 = ta.SMA(df, timeperiod=ema_length)
    ema2 = ta.SMA(df, timeperiod=ema2_length)
    emadif = (ema1 - ema2) / df['low'] * 100
    return emadif
########################################################################################################################################################

class DS_SOS_5m(IStrategy):
    INTERFACE_VERSION = 3
    ########################################################################################################################################################
    # Hyperopt
    ########################################################################################################################################################
    buy_params = {'base_nb_candles_buy': 8, 'ewo_high': 2.403, 'ewo_high_2': -5.585, 'ewo_low': -14.378, 'lookback_candles': 3, 'low_offset': 0.984, 'low_offset_2': 0.942, 'profit_threshold': 1.008, 'rsi_buy': 72, 'rsi_fast_buy': 35, 'rsi_ewo2_max': 25}
    sell_params = {'base_nb_candles_sell': 16, 'high_offset': 1.084, 'high_offset_2': 1.401, 'pHSL': -0.15, 'pPF_1': 0.016, 'pPF_2': 0.024, 'pSL_1': 0.014, 'pSL_2': 0.022, 'rsi_sell_min': 50, 'deadfish_hma_mult': 1.149, 'deadfish_ema_mult': 0.951}
    # "0": 0.283,
    # "40": 0.086,
    # "99": 0.036,
    minimal_roi = {'0': 10}
    stoploss = -0.20  # loosest allowed stop; must be <= lowest pHSL (-0.20) or custom_stoploss can't go wider than this
    trailing_stop = False  # Whether to use a trailing stop.
    trailing_stop_positive = 0.001  # Positive offset for trailing stop.
    trailing_stop_positive_offset = 0.016  # Offset for triggering the trailing stop.
    trailing_only_offset_is_reached = True  # Only trigger trailing stop if the offset is reached.
    use_custom_stoploss = True
    ########################################################################################################################################################
    # Main
    ########################################################################################################################################################
    timeframe = '5m'  # The primary timeframe for analysis.
    inf_1h = '1h'  # Informative timeframe to gather additional data.
    process_only_new_candles = True
    startup_candle_count = 200
    # Sell signal configuration.
    use_exit_signal = True  # Whether to use the strategy's exit signal.
    exit_profit_only = False  # If True, only sell when in profit.
    exit_profit_offset = 0.01  # Offset added to exit signal (profitable threshold).
    ignore_roi_if_entry_signal = False  # If True, ignore ROI when the buy signal is still present.
    slippage_protection = {'retries': 3, 'max_slippage': -0.02}
    # Configuration of order types.
    order_types = {'entry': 'market', 'exit': 'market', 'emergency_exit': 'market', 'force_entry': 'market', 'force_exit': 'market', 'stoploss': 'market', 'stoploss_on_exchange': False, 'stoploss_on_exchange_interval': 60, 'stoploss_on_exchange_limit_ratio': 0.99}
    # Order Time-In-Force defines how long an order will remain active before it is executed or expired.
    order_time_in_force = {'entry': 'gtc', 'exit': 'ioc'}
    # Plotting configuration for visualizing indicators in backtesting.
    # Color for the buy moving average.
    # Color for the sell moving average.
    plot_config = {'main_plot': {'ma_buy': {'color': 'orange'}, 'ma_sell': {'color': 'orange'}}}
    ########################################################################################################################################################
    # Parameters
    ########################################################################################################################################################
    # SMAOffset
    base_nb_candles_buy = IntParameter(2, 20, default=buy_params['base_nb_candles_buy'], space='buy', optimize=True)
    base_nb_candles_sell = IntParameter(2, 25, default=sell_params['base_nb_candles_sell'], space='sell', optimize=True)
    low_offset = DecimalParameter(0.9, 0.99, default=buy_params['low_offset'], space='buy', optimize=True)
    low_offset_2 = DecimalParameter(0.9, 0.99, default=buy_params['low_offset_2'], space='buy', optimize=True)
    high_offset = DecimalParameter(0.95, 1.1, default=sell_params['high_offset'], space='sell', optimize=True)
    high_offset_2 = DecimalParameter(0.99, 1.5, default=sell_params['high_offset_2'], space='sell', optimize=True)
    # Protection
    fast_ewo = 50
    slow_ewo = 200
    lookback_candles = IntParameter(1, 24, default=buy_params['lookback_candles'], space='buy', optimize=True)
    profit_threshold = DecimalParameter(1.0, 1.03, default=buy_params['profit_threshold'], space='buy', optimize=True)
    ewo_low = DecimalParameter(-20.0, -8.0, default=buy_params['ewo_low'], space='buy', optimize=True)
    ewo_high = DecimalParameter(2.0, 12.0, default=buy_params['ewo_high'], space='buy', optimize=True)
    ewo_high_2 = DecimalParameter(-6.0, 12.0, default=buy_params['ewo_high_2'], space='buy', optimize=True)
    rsi_buy = IntParameter(50, 100, default=buy_params['rsi_buy'], space='buy', optimize=True)
    # previously hard-coded thresholds, now optimizable
    rsi_fast_buy = IntParameter(20, 45, default=buy_params['rsi_fast_buy'], space='buy', optimize=True)
    rsi_ewo2_max = IntParameter(15, 35, default=buy_params['rsi_ewo2_max'], space='buy', optimize=True)
    rsi_sell_min = IntParameter(40, 65, default=sell_params['rsi_sell_min'], space='sell', optimize=True)
    deadfish_hma_mult = DecimalParameter(1.05, 1.25, default=sell_params['deadfish_hma_mult'], decimals=3, space='sell', optimize=True)
    deadfish_ema_mult = DecimalParameter(0.90, 0.99, default=sell_params['deadfish_ema_mult'], decimals=3, space='sell', optimize=True)
    # trailing stoploss hyperopt parameters
    # hard stoploss profit
    pHSL = DecimalParameter(-0.2, -0.04, default=-0.15, decimals=3, space='sell', optimize=True, load=True)
    # profit threshold 1, trigger point, SL_1 is used
    pPF_1 = DecimalParameter(0.008, 0.02, default=0.016, decimals=3, space='sell', optimize=True, load=True)
    pSL_1 = DecimalParameter(0.008, 0.02, default=0.014, decimals=3, space='sell', optimize=True, load=True)
    # profit threshold 2, SL_2 is used
    pPF_2 = DecimalParameter(0.02, 0.1, default=0.024, decimals=3, space='sell', optimize=True, load=True)
    pSL_2 = DecimalParameter(0.02, 0.07, default=0.022, decimals=3, space='sell', optimize=True, load=True)
    ########################################################################################################################################################
    # Custom Trailing Stoploss by Perkmeister
    ########################################################################################################################################################

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime, current_rate: float, current_profit: float, **kwargs) -> float:
        # # hard stoploss profit
        HSL = self.pHSL.value
        PF_1 = self.pPF_1.value
        SL_1 = self.pSL_1.value
        PF_2 = self.pPF_2.value
        SL_2 = self.pSL_2.value
        # For profits between PF_1 and PF_2 the stoploss (sl_profit) used is linearly interpolated
        # between the values of SL_1 and SL_2. For all profits above PL_2 the sl_profit value
        # rises linearly with current profit, for profits below PF_1 the hard stoploss profit is used.
        if current_profit > PF_2:
            sl_profit = SL_2 + (current_profit - PF_2)
        elif current_profit > PF_1:
            sl_profit = SL_1 + (current_profit - PF_1) * (SL_2 - SL_1) / (PF_2 - PF_1)
        else:
            sl_profit = HSL
        # if current_profit < 0.001 and current_time - timedelta(minutes=600) > trade.open_date_utc:
        #     return -0.005
        return stoploss_from_open(sl_profit, current_profit)
    ########################################################################################################################################################
    # Informative
    ########################################################################################################################################################

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        informative_pairs = [(pair, '1h') for pair in pairs]
        return informative_pairs
    ########################################################################################################################################################

    def informative_1h_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        assert self.dp, 'DataProvider is required for multiple timeframes.'
        # Get the informative pair
        informative_1h = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=self.inf_1h)
        # Only close_1h is used by the signals; keeping the rest just wastes RAM.
        informative_1h = informative_1h[['date', 'close']]
        return informative_1h
    ########################################################################################################################################################

    def normal_tf_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Calculate all ma_buy values
        for val in self.base_nb_candles_buy.range:
            dataframe[f'ma_buy_{val}'] = ta.EMA(dataframe, timeperiod=val)
        # Calculate all ma_sell values
        for val in self.base_nb_candles_sell.range:
            dataframe[f'ma_sell_{val}'] = ta.EMA(dataframe, timeperiod=val)
        dataframe['hma_50'] = qtpylib.hull_moving_average(dataframe['close'], window=50)
        dataframe['ema_100'] = ta.EMA(dataframe, timeperiod=100)
        dataframe['sma_9'] = ta.SMA(dataframe, timeperiod=9)
        # Elliot
        dataframe['EWO'] = EWO(dataframe, self.fast_ewo, self.slow_ewo)
        # RSI
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['rsi_fast'] = ta.RSI(dataframe, timeperiod=4)
        dataframe['rsi_slow'] = ta.RSI(dataframe, timeperiod=20)
        return dataframe
    ########################################################################################################################################################
    # Indicators
    ######################################################################################################################################################## 

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        informative_1h = self.informative_1h_indicators(dataframe, metadata)
        dataframe = merge_informative_pair(dataframe, informative_1h, self.timeframe, self.inf_1h, ffill=True)
        # The indicators for the normal (5m) timeframe
        dataframe = self.normal_tf_indicators(dataframe, metadata)
        # RAM saver for backtest/hyperopt: the ~43 EMA columns are float32 (offsets are ~1e-3 so precision is irrelevant)
        if self.dp.runmode.value in ('backtest', 'hyperopt'):
            ma_cols = [c for c in dataframe.columns if c.startswith('ma_buy_') or c.startswith('ma_sell_')]
            dataframe[ma_cols] = dataframe[ma_cols].astype('float32')
        return dataframe
    ########################################################################################################################################################
    # Buy Signals
    ######################################################################################################################################################## 

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Initialize 'buy_tag' as an object type column if it does not exist
        if 'enter_tag' not in dataframe.columns:
            dataframe['enter_tag'] = None  # (old code referenced a non-existent 'buy_tag' column -> KeyError)
        if 'enter_long' not in dataframe.columns:
            dataframe['enter_long'] = 0
        dont_buy_conditions = []
        # don't buy if there isn't 3% profit to be made
        dont_buy_conditions.append(dataframe['close_1h'].rolling(self.lookback_candles.value).max() < dataframe['close'] * self.profit_threshold.value)
        dataframe.loc[(dataframe['rsi_fast'] < self.rsi_fast_buy.value) & (dataframe['close'] < dataframe[f'ma_buy_{self.base_nb_candles_buy.value}'] * self.low_offset.value) & (dataframe['EWO'] > self.ewo_high.value) & (dataframe['rsi'] < self.rsi_buy.value) & (dataframe['volume'] > 0) & (dataframe['close'] < dataframe[f'ma_sell_{self.base_nb_candles_sell.value}'] * self.high_offset.value), ['enter_long', 'enter_tag']] = (1, 'ewo1')
        dataframe.loc[(dataframe['rsi_fast'] < self.rsi_fast_buy.value) & (dataframe['close'] < dataframe[f'ma_buy_{self.base_nb_candles_buy.value}'] * self.low_offset_2.value) & (dataframe['EWO'] > self.ewo_high_2.value) & (dataframe['rsi'] < self.rsi_buy.value) & (dataframe['volume'] > 0) & (dataframe['close'] < dataframe[f'ma_sell_{self.base_nb_candles_sell.value}'] * self.high_offset.value) & (dataframe['rsi'] < self.rsi_ewo2_max.value), ['enter_long', 'enter_tag']] = (1, 'ewo2')
        dataframe.loc[(dataframe['rsi_fast'] < self.rsi_fast_buy.value) & (dataframe['close'] < dataframe[f'ma_buy_{self.base_nb_candles_buy.value}'] * self.low_offset.value) & (dataframe['EWO'] < self.ewo_low.value) & (dataframe['volume'] > 0) & (dataframe['close'] < dataframe[f'ma_sell_{self.base_nb_candles_sell.value}'] * self.high_offset.value), ['enter_long', 'enter_tag']] = (1, 'ewolow')
        if dont_buy_conditions:
            for condition in dont_buy_conditions:
                dataframe.loc[condition, 'enter_long'] = 0
        return dataframe
    ########################################################################################################################################################
    # Sell Signals
    ######################################################################################################################################################## 

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        conditions = []
        conditions.append((dataframe['close'] > dataframe['sma_9']) & (dataframe['close'] > dataframe[f'ma_sell_{self.base_nb_candles_sell.value}'] * self.high_offset_2.value) & (dataframe['rsi'] > self.rsi_sell_min.value) & (dataframe['volume'] > 0) & (dataframe['rsi_fast'] > dataframe['rsi_slow']) | (dataframe['close'] < dataframe['hma_50']) & (dataframe['close'] > dataframe[f'ma_sell_{self.base_nb_candles_sell.value}'] * self.high_offset.value) & (dataframe['volume'] > 0) & (dataframe['rsi_fast'] > dataframe['rsi_slow']))
        if conditions:
            condition_combined = reduce(lambda x, y: x | y, conditions)
            dataframe.loc[condition_combined, 'exit_long'] = 1
            dataframe.loc[condition_combined, 'exit_tag'] = 'sell_stoploss_deadfish'
        return dataframe
    ########################################################################################################################################################
    # Confirm Exit
    ########################################################################################################################################################

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float, rate: float, time_in_force: str, exit_reason: str, current_time: datetime, **kwargs) -> bool:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1]
        if last_candle is not None:
            if exit_reason in ['exit_signal']:
                if last_candle['hma_50'] * self.deadfish_hma_mult.value > last_candle['ema_100'] and last_candle['close'] < last_candle['ema_100'] * self.deadfish_ema_mult.value:  # *1.2
                    return False
        # slippage
        try:
            state = self.slippage_protection['__pair_retries']
        except KeyError:
            state = self.slippage_protection['__pair_retries'] = {}
        candle = dataframe.iloc[-1].squeeze()
        slippage = rate / candle['close'] - 1
        if slippage < self.slippage_protection['max_slippage']:
            pair_retries = state.get(pair, 0)
            if pair_retries < self.slippage_protection['retries']:
                state[pair] = pair_retries + 1
                return False
        state[pair] = 0
        return True