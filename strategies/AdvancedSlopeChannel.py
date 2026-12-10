from freqtrade.strategy import IStrategy
from pandas import DataFrame
import numpy as np
import talib.abstract as ta

class AdvancedSlopeChannel(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = '15m'
    
    # Increased to 960 (10 days) to allow the 7-day slope AND the 5% swings to form
    startup_candle_count: int = 960 

    stoploss = -0.1
    minimal_roi = {
        "0": 0.07,        # Cash out at +10%
        "1440": 0.05,     # Cash out at +5% after 24 hours
        "2880": 0.02      # Cash out at +2% after 48 hours
    }

    trailing_stop = True
    trailing_stop_positive = 0.03
    trailing_stop_positive_offset = 0.06
    trailing_only_offset_is_reached = True

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        candles_7d = 320  # 7 days on 15m (for macro trend)
        threshold = 0.06  # 7% swing requirement for Peak/Valley confirmation

        # 1. 7-Day Linear Regression Slope (price drift per 15m candle)
        dataframe['slope'] = ta.LINEARREG_SLOPE(dataframe, timeperiod=candles_7d, price='close')

        # -------------------------------------------------------------
        # STEP 2 & 3: THE 5% ZIGZAG SWING TRACKER
        # -------------------------------------------------------------
        # We extract numpy arrays for hyper-fast processing that won't crash the VPS
        highs = dataframe['high'].values
        lows = dataframe['low'].values
        closes = dataframe['close'].values

        p1_price = np.full(len(dataframe), np.nan)
        p1_idx = np.full(len(dataframe), np.nan)
        p2_price = np.full(len(dataframe), np.nan)
        p2_idx = np.full(len(dataframe), np.nan)

        v1_price = np.full(len(dataframe), np.nan)
        v1_idx = np.full(len(dataframe), np.nan)
        v2_price = np.full(len(dataframe), np.nan)
        v2_idx = np.full(len(dataframe), np.nan)

        current_trend = 1 # 1 for UP, -1 for DOWN
        candidate_high = highs[0]
        candidate_high_idx = 0
        candidate_low = lows[0]
        candidate_low_idx = 0

        confirmed_peaks = []
        confirmed_valleys = []

        for i in range(len(dataframe)):
            # If market is pushing UP, track the highest point
            if current_trend == 1:
                if highs[i] > candidate_high:
                    candidate_high = highs[i]
                    candidate_high_idx = i
                
                # Check for a 5% reversal DOWN. If yes, the peak is confirmed!
                if closes[i] < candidate_high * (1 - threshold):
                    confirmed_peaks.append((candidate_high_idx, candidate_high))
                    current_trend = -1
                    candidate_low = lows[i]
                    candidate_low_idx = i

            # If market is pushing DOWN, track the lowest point
            elif current_trend == -1:
                if lows[i] < candidate_low:
                    candidate_low = lows[i]
                    candidate_low_idx = i
                
                # Check for a 5% reversal UP. If yes, the valley is confirmed!
                if closes[i] > candidate_low * (1 + threshold):
                    confirmed_valleys.append((candidate_low_idx, candidate_low))
                    current_trend = 1
                    candidate_high = highs[i]
                    candidate_high_idx = i

            # Assign the last 2 confirmed extrema to the current candle for band building
            if len(confirmed_peaks) >= 2:
                p1_idx[i] = confirmed_peaks[-1][0]
                p1_price[i] = confirmed_peaks[-1][1]
                p2_idx[i] = confirmed_peaks[-2][0]
                p2_price[i] = confirmed_peaks[-2][1]
                
            if len(confirmed_valleys) >= 2:
                v1_idx[i] = confirmed_valleys[-1][0]
                v1_price[i] = confirmed_valleys[-1][1]
                v2_idx[i] = confirmed_valleys[-2][0]
                v2_price[i] = confirmed_valleys[-2][1]

        # -------------------------------------------------------------
        # STEP 4: GEOMETRIC PROJECTION
        # -------------------------------------------------------------
        current_idx = dataframe.index

        # Equation: Projected_Price = Extrema_Price + (Slope * Candles_Elapsed)
        line_p1 = p1_price + (dataframe['slope'] * (current_idx - p1_idx))
        line_p2 = p2_price + (dataframe['slope'] * (current_idx - p2_idx))
        
        line_v1 = v1_price + (dataframe['slope'] * (current_idx - v1_idx))
        line_v2 = v2_price + (dataframe['slope'] * (current_idx - v2_idx))

        # Build Upper and Lower Bands
        dataframe['upper_band_top'] = np.maximum(line_p1, line_p2)
        dataframe['upper_band_bottom'] = np.minimum(line_p1, line_p2)

        dataframe['lower_band_top'] = np.maximum(line_v1, line_v2)
        dataframe['lower_band_bottom'] = np.minimum(line_v1, line_v2)

        # Force the bands to be at least 0.5% wide so the price zone exists
        upper_width = dataframe['upper_band_top'] - dataframe['upper_band_bottom']
        dataframe.loc[upper_width < (dataframe['close'] * 0.005), 'upper_band_top'] = dataframe['upper_band_bottom'] * 1.005

        lower_width = dataframe['lower_band_top'] - dataframe['lower_band_bottom']
        dataframe.loc[lower_width < (dataframe['close'] * 0.005), 'lower_band_bottom'] = dataframe['lower_band_top'] * 0.995
        
        # Add a macro trend safety filter (don't buy if 7-day slope is violently crashing)
        dataframe['trend_is_safe'] = dataframe['slope'] > -0.002

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                dataframe['lower_band_top'].notnull() & # Ensure math warmed up
                
                # Price is inside or below the dynamic lower support band
                (dataframe['low'] <= dataframe['lower_band_top']) &
                (dataframe['close'] >= dataframe['lower_band_bottom'] * 0.95) &

                # Bounce Confirmation (Closes green, higher than previous close)
                (dataframe['close'] > dataframe['open']) &
                (dataframe['close'] > dataframe['close'].shift(1)) &

                (dataframe['trend_is_safe'] == True) &
                (dataframe['volume'] > 0)
            ),
            'enter_long'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                dataframe['upper_band_bottom'].notnull() &
                
                # Price reaches the dynamic upper resistance band
                (dataframe['high'] >= dataframe['upper_band_bottom']) &

                # Rejection Confirmation (Closes red, lower than previous close)
                (dataframe['close'] < dataframe['open']) &
                (dataframe['close'] < dataframe['close'].shift(1))
            ),
            'exit_long'] = 1

        return dataframe

