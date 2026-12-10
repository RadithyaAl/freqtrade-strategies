"""Safe ScalpConsensus base strategy (entries still disabled).

Entries stay fail-closed until candidate strategies pass the M3-M6 research
and holdout gates. This file already carries the paper risk controls so no
future entry can run with unlimited sizing or without protections:

* custom_stake_amount sizes each paper trade so that hitting the stoploss
  loses about 1% of virtual equity, including round-trip fees, capped by
  config stake_amount (330 USDT) and Freqtrade's max_stake.
* protections: cooldown after every exit, stoploss guard, 24h max-drawdown
  stop (3% daily loss limit) and low-profit pair lock.
"""
from datetime import datetime
from typing import Optional

from pandas import DataFrame
from freqtrade.strategy import IStrategy

RISK_PER_TRADE = 0.01  # 1% of virtual equity at risk per paper trade
ASSUMED_FEE_RATE = 0.001  # Binance spot taker fee per side, used if no fee is given
CANDLES_PER_DAY_5M = 288


def risk_based_stake(equity: float, stoploss: float, fee_rate: float) -> float:
    """Stake whose stoploss loss (price move plus both fees) equals RISK_PER_TRADE of equity."""
    loss_fraction = abs(stoploss) + 2 * fee_rate
    if equity <= 0 or loss_fraction <= 0:
        return 0.0
    return equity * RISK_PER_TRADE / loss_fraction


class ScalpConsensus(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 210

    minimal_roi = {"0": 0.02}
    stoploss = -0.03

    @property
    def protections(self):
        return [
            # Wait 2 candles (10 min) after any exit before re-entering the same pair.
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            # 3 stoplosses on any pair within 6h -> pause all entries for 2h.
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 72,
                "trade_limit": 3,
                "stop_duration_candles": 24,
                "only_per_pair": False,
            },
            # Daily loss stop: 3% drawdown over the last 24h -> pause 24h.
            {
                "method": "MaxDrawdown",
                "lookback_period_candles": CANDLES_PER_DAY_5M,
                "trade_limit": 1,
                "stop_duration_candles": CANDLES_PER_DAY_5M,
                "max_allowed_drawdown": 0.03,
            },
            # Lock a pair for 6h if its last 4 trades in 12h are net losing.
            {
                "method": "LowProfitPairs",
                "lookback_period_candles": 144,
                "trade_limit": 4,
                "stop_duration_candles": 72,
                "required_profit": 0.0,
            },
        ]

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        equity = self.wallets.get_total_stake_amount() if self.wallets else 0.0
        fee = ASSUMED_FEE_RATE
        try:
            fee = float(self.dp._exchange.get_fee(pair)) or ASSUMED_FEE_RATE  # type: ignore[union-attr]
        except Exception:
            pass
        stake = min(risk_based_stake(equity, self.stoploss, fee), proposed_stake, max_stake)
        if min_stake is not None and stake < min_stake:
            return 0.0  # too small to respect 1% risk -> skip the trade
        return stake

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Fail closed: no entries until M3-M6 validation is complete.
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = None
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_tag"] = None
        return dataframe
