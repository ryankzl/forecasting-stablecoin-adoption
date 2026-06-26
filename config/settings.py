DATASET_CONFIG = {
    # DeFiLlama — total stablecoin market cap (unix timestamp, raw totalCirculatingUSD)
    "total_stablecoin_mcap": {
        "type": "crypto",
        "source": "defillama",
        "file": "total_stablecoin_mcap.csv",
        "rename_cols": {
            "date": "date",
            "total_mcap": "total_mcap",
        },
        "date_format": "unix",
        "ffill": False,
    },

    # yfinance — Bitcoin price
    "btc_price": {
        "type": "crypto",
        "source": "yfinance",
        "file": "btc_price.csv",
        "rename_cols": {
            "Date": "date",
            "Last Price": "btc_price",
        },
        "date_format": "string",
        "ffill": True,
    },

    # yfinance — DXY (US Dollar Index)
    "dxy_index": {
        "type": "macro",
        "source": "yfinance",
        "file": "dxy_index.csv",
        "rename_cols": {
            "Date": "date",
            "Last Price": "dxy",
        },
        "date_format": "string",
        "ffill": True,
    },

    # yfinance — S&P 500
    "spx_index": {
        "type": "macro",
        "source": "yfinance",
        "file": "spx_index.csv",
        "rename_cols": {
            "Date": "date",
            "Last Price": "spx",
        },
        "date_format": "string",
        "ffill": True,
    },

    # yfinance — VIX (CBOE Volatility Index)
    "vix_index": {
        "type": "macro",
        "source": "yfinance",
        "file": "vix_index.csv",
        "rename_cols": {
            "Date": "date",
            "Last Price": "vix",
        },
        "date_format": "string",
        "ffill": True,
    },

    # FRED — Federal Funds Effective Rate (DFF)
    "fed_funds_rate": {
        "type": "macro",
        "source": "fred",
        "file": "fed_funds_rate.csv",
        "rename_cols": {
            "date": "date",
            "fed_funds_rate": "fed_rate",
        },
        "date_format": "string",
        "ffill": True,
    },

    # FRED — 3-Month Treasury Bill Secondary Market Rate (DTB3)
    "tbill_3m": {
        "type": "macro",
        "source": "fred",
        "file": "tbill_3m.csv",
        "rename_cols": {
            "date": "date",
            "tbill_3m": "tbill_yield",
        },
        "date_format": "string",
        "ffill": True,
    },

    # DeFiLlama — TVL-weighted average APY for stablecoin pools
    "tvl_apy": {
        "type": "defi",
        "source": "defillama",
        "file": "TVL_APY.csv",
        "rename_cols": {
            "data__date": "date",
            "data__tvl_weighted_average_apy": "apy",
        },
        "date_format": "iso",
        "ffill": False,
    },
}

# Date range for the full sample
SAMPLE_START = "2019-01-01"
SAMPLE_END = "2026-02-01"

# Stationarity transformation rules used by engineer.py
STATIONARY_CONFIG = {
    "total_mcap":    "logret",
    "btc_price":     "logret",
    "dxy":           "logret",
    "spx":           "logret",
    "vix":           "level",
    "fed_rate":      "diff",
    "apy":           "diff",
    "yield_spread":  "level",
}
