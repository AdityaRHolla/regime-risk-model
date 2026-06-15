import pandas as pd
import backtrader as bt


class RegimeRiskStrategy(bt.Strategy):
    """
    Cross-Asset Regime-Switching Risk Parity Strategy.
    Continuously executes fractional rebalancing trades to optimize portfolio weights.
    """

    def __init__(self):
        self.spy = self.datas[0]  # SPY (Equities)
        self.gld = self.datas[1]  # GLD (Gold)
        self.ief = self.datas[2]  # IEF (Bonds)
        self.regime = self.datas[0].regime_state

    def next(self):
        # Read yesterday's clean regime state
        current_regime = self.regime[-1]

        if current_regime == 0:
            # 📈 State 0: Low Volatility Bull Market. Allocate heavily into growth equities.
            self.order_target_percent(data=self.spy, target=0.70)
            self.order_target_percent(data=self.gld, target=0.15)
            self.order_target_percent(data=self.ief, target=0.15)
        else:
            # 📉 State 1: High Volatility Crash. Defensively shift capital into safe havens.
            self.order_target_percent(data=self.spy, target=0.00)
            self.order_target_percent(data=self.gld, target=0.50)
            self.order_target_percent(data=self.ief, target=0.50)


class MacroDataFeed(bt.feeds.PandasData):
    """Extends Pandas data mapping to track prices alongside custom ML regime indicators."""

    lines = ("regime_state",)
    params = (
        ("datetime", "date"),
        ("open", "spy"),
        ("high", "spy"),
        ("low", "spy"),
        ("close", "spy"),
        ("volume", -1),
        ("regime_state", "regime_state"),
        ("openinterest", -1),
    )


def run_portfolio_backtest(final_matrix: pd.DataFrame, initial_cash=100000.0):
    """Initializes the multi-asset backtesting engine and calculates portfolio health metrics."""
    cerebro = bt.Cerebro()
    cerebro.addstrategy(RegimeRiskStrategy)

    final_matrix["date"] = pd.to_datetime(final_matrix["date"])
    final_matrix = final_matrix.set_index("date", drop=False)

    # Construct individual data lines formatted for backtrader ingestion
    spy_feed = MacroDataFeed(dataname=final_matrix)
    gld_feed = bt.feeds.PandasData(
        dataname=final_matrix, open="gld", high="gld", low="gld", close="gld", volume=-1
    )
    ief_feed = bt.feeds.PandasData(
        dataname=final_matrix, open="ief", high="ief", low="ief", close="ief", volume=-1
    )

    cerebro.adddata(spy_feed, name="SPY")
    cerebro.adddata(gld_feed, name="GLD")
    cerebro.adddata(ief_feed, name="IEF")

    cerebro.broker.setcash(initial_cash)
    cerebro.broker.setcommission(commission=0.001)  # 0.1% transaction friction

    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio,
        _name="sharpe",
        timeframe=bt.TimeFrame.Days,
        annualize=True,
    )
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Transactions, _name="tx")

    print(f"Starting Asset Portfolio Value: {initial_cash:.2f}")
    results = cerebro.run()
    strat = results[0]

    print(f"Final Asset Portfolio Value: {cerebro.broker.getvalue():.2f}")

    sharpe = strat.analyzers.sharpe.get_analysis().get("sharperatio", 0.0)
    max_dd = strat.analyzers.drawdown.get_analysis().get("max", {}).get("drawdown", 0.0)
    tx_log = strat.analyzers.tx.get_analysis()

    print("\n--- Unsupervised ML Risk Performance ---")
    print(f"Sharpe Ratio: {sharpe if sharpe is not None else 0.0:.4f}")
    print(f"Maximum System Drawdown: {max_dd:.2f}%")
    print(f"Total Structural Allocation Changes: {len(tx_log)}")

    return cerebro
