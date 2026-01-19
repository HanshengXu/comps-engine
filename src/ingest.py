import pandas as pd
import nasdaqdatalink as ndl
import requests
from io import StringIO
import os
from pathlib import Path

def get_sp500_tickers_and_sectors():
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies', headers=headers, timeout=30)
    response.raise_for_status()
    sp500 = pd.read_html(StringIO(response.text))[0]

    tickers = sp500["Symbol"].str.replace(".", "-", regex=False).tolist()
    sectors = sp500["GICS Sector"].tolist()
    sector_mapping = dict(zip(tickers, sectors))
    return tickers, sector_mapping

def fetch_sf1(tickers, dimension="MRY"):
    api_key = os.getenv("NASDAQ_DATA_LINK_API_KEY")
    if api_key:
        ndl.ApiConfig.api_key = api_key

    df = ndl.get_table(
        "SHARADAR/SF1",
        ticker=tickers,
        dimension=dimension,
        paginate=True
    )
    return df

def get_data(cache_path="data/raw_financials.csv", refresh=False, dimension="MRY"):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    tickers, sector_mapping = get_sp500_tickers_and_sectors()

    if cache_path.exists() and not refresh:
        df = pd.read_csv(cache_path)
        return df, sector_mapping

    df = fetch_sf1(tickers, dimension=dimension)
    df.to_csv(cache_path, index=False)
    return df, sector_mapping