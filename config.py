"""Central settings. Change here, not inside the other files."""
TICKERS = [t + ".NS" for t in [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJFINANCE", "BAJAJFINSV", "BPCL", "BHARTIARTL", "BRITANNIA", "CIPLA", "COALINDIA",
    "DIVISLAB", "DRREDDY", "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC",
    "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SUNPHARMA", "TATASTEEL",
    "TCS", "TECHM", "TITAN", "ULTRACEMCO", "WIPRO"]]
BENCH = "^NSEI"
START = "2015-01-01"
END = "2025-12-31"
SPLIT = "2022-01-01"      # train: before this date, test: on/after
COST_BPS = 10             # one-way transaction cost, in basis points
EXEC_LAG = 2              # signal at close t -> trade at close t+1 -> earns day t+2 return
TOP_Q = 0.2               # long-only version holds the top 20% of stocks
MAX_MISSING = 0.10        # drop stocks with more than 10% missing prices
DATA_DIR = "data"
RESULTS_DIR = "results"
