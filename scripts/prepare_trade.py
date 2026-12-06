"""Prepare bilateral merchandise trade flows (UN Comtrade).

Input:  data/raw/TradeData_9_2_2026_16_44_59.csv
Output: data/processed/bilateral_trade.csv (reporterISO, partnerISO, Exports, Imports; US$)
"""

import pandas as pd

from scripts.common import PROCESSED_DIR, RAW_TRADE, TRADE, name_to_iso2


def prepare_trade():
    trades = pd.read_csv(RAW_TRADE, index_col=False)
    trades["reporterISO"] = trades["reporterISO"].apply(name_to_iso2)
    trades["partnerISO"] = trades["partnerISO"].apply(name_to_iso2)
    trades = trades[trades["reporterISO"] != trades["partnerISO"]]
    trade = (
        trades.pivot_table(index=["reporterISO", "partnerISO"], columns="flowCode",
                           values="primaryValue", aggfunc="sum", fill_value=0)
        .reset_index()
        .rename(columns={"X": "Exports", "M": "Imports"})
    )
    trade.columns.name = None
    return trade


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    trade = prepare_trade()
    trade.to_csv(TRADE, index=False)
    print(f"Saved {TRADE.name}: {len(trade):,} country pairs")
