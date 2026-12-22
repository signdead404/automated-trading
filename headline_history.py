"""Read historical headlines for display without changing the research archive."""

from email.utils import parsedate_to_datetime
import re
from urllib.parse import urlencode
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd


COMPANY_NAMES = {
    "ADANIENT": ("Adani Enterprises",),
    "ADANIPORTS": ("Adani Ports",),
    "APOLLOHOSP": ("Apollo Hospitals", "Apollo Hospital"),
    "ASIANPAINT": ("Asian Paints",),
    "AXISBANK": ("Axis Bank",),
    "BAJAJ-AUTO": ("Bajaj Auto",),
    "BAJAJFINSV": ("Bajaj Finserv",),
    "BAJFINANCE": ("Bajaj Finance",),
    "BEL": ("Bharat Electronics",),
    "BHARTIARTL": ("Bharti Airtel", "Airtel"),
    "BSE": ("BSE Ltd", "BSE shares", "BSE stock"),
    "CIPLA": ("Cipla",),
    "COALINDIA": ("Coal India",),
    "DRREDDY": ("Dr Reddy", "Dr. Reddy"),
    "EICHERMOT": ("Eicher Motors",),
    "ETERNAL": ("Eternal Ltd", "Eternal shares", "Eternal stock", "Zomato"),
    "GRASIM": ("Grasim Industries", "Grasim"),
    "HCLTECH": ("HCL Technologies", "HCL Tech", "HCLTech"),
    "HDFCBANK": ("HDFC Bank",),
    "HDFCLIFE": ("HDFC Life",),
    "HINDALCO": ("Hindalco",),
    "HINDUNILVR": ("Hindustan Unilever", "HUL"),
    "ICICIBANK": ("ICICI Bank",),
    "INDIGO": ("InterGlobe Aviation", "IndiGo"),
    "INFY": ("Infosys",),
    "ITC": ("ITC Ltd", "ITC shares", "ITC stock"),
    "JIOFIN": ("Jio Financial",),
    "JSWSTEEL": ("JSW Steel",),
    "KOTAKBANK": ("Kotak Mahindra Bank", "Kotak Bank"),
    "LT": ("Larsen & Toubro", "Larsen and Toubro", "L&T"),
    "M&M": ("Mahindra & Mahindra", "Mahindra and Mahindra"),
    "MARUTI": ("Maruti Suzuki", "Maruti"),
    "MAXHEALTH": ("Max Healthcare",),
    "NESTLEIND": ("Nestle India", "Nestlé India"),
    "NTPC": ("NTPC Ltd", "NTPC shares", "NTPC stock"),
    "ONGC": ("Oil and Natural Gas Corporation",),
    "POWERGRID": ("Power Grid Corporation", "Power Grid shares", "Power Grid stock"),
    "RELIANCE": ("Reliance Industries", "Reliance shares", "Reliance stock", "RIL"),
    "SBILIFE": ("SBI Life",),
    "SBIN": ("State Bank of India", "SBI bank", "SBI shares", "SBI stock"),
    "SHRIRAMFIN": ("Shriram Finance", "Shriram Transport Finance"),
    "SUNPHARMA": ("Sun Pharma", "Sun Pharmaceutical"),
    "TATACONSUM": ("Tata Consumer",),
    "TATASTEEL": ("Tata Steel",),
    "TCS": ("Tata Consultancy Services",),
    "TECHM": ("Tech Mahindra",),
    "TITAN": ("Titan Company", "Titan shares", "Titan stock"),
    "TMPV": ("Tata Motors Passenger Vehicles",),
    "TRENT": ("Trent Ltd", "Trent shares", "Trent stock"),
    "ULTRACEMCO": ("UltraTech Cement", "UltraTech"),
}

# These symbols have common meanings outside their listed companies.
AMBIGUOUS_SYMBOLS = {"BSE", "ETERNAL", "LT", "RELIANCE", "TITAN", "TRENT"}


def headline_pattern(ticker):
    names = "|".join(re.escape(name) for name in COMPANY_NAMES.get(ticker, ()))
    alternatives = [f"(?i:{names})"] if names else []
    if ticker not in AMBIGUOUS_SYMBOLS:
        alternatives.append(re.escape(ticker))
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)")


def headline_search_url(ticker, year):
    name = COMPANY_NAMES.get(ticker, (ticker,))[0]
    query = f'"{name}" after:{year - 1}-12-31 before:{year + 1}-01-01'
    return "https://news.google.com/rss/search?" + urlencode(
        {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    )


def read_headline_search(raw, year):
    results = {}
    for entry in ElementTree.fromstring(raw).findall("./channel/item"):
        try:
            day = parsedate_to_datetime(entry.findtext("pubDate", "")).date()
        except (TypeError, ValueError):
            continue
        title = entry.findtext("title", "").strip()
        url = entry.findtext("link", "").strip()
        key = " ".join(title.casefold().split())
        if day.year == year and title:
            results.setdefault(key, (day, title, url))
    return sorted(results.values(), key=lambda article: article[0], reverse=True)


def read_headline_year(path, year, pattern):
    with ZipFile(path) as archive:
        member = f"economic_times_headlines_{year}.csv"
        if member not in archive.namelist():
            return None, None, []
        with archive.open(member) as source:
            rows = pd.read_csv(source, usecols=["Date", "Headline", "Headline link"])
    rows["Date"] = pd.to_datetime(rows["Date"], format="%d-%m-%Y", errors="coerce")
    rows = rows.dropna(subset=["Date", "Headline"])
    if rows.empty:
        return None, None, []
    matches = rows.loc[rows["Headline"].str.contains(pattern), ["Date", "Headline", "Headline link"]]
    matches = matches.sort_values("Date", ascending=False, kind="stable")
    keys = matches["Headline"].str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    matches = matches.loc[~keys.duplicated()].fillna("")
    return rows["Date"].min(), rows["Date"].max(), list(matches.itertuples(index=False, name=None))
