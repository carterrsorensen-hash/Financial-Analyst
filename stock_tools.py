import yfinance as yf
from langchain.tools import tool
import numpy as np


@tool
def get_stock(symbol: str) -> dict:
    """
    Gets the stock data for a given symbol and gives it to the AI to analyze
    """
    stock = yf.Ticker(symbol.upper())
    hist=stock.history(period="1y")

    latest=hist.iloc[-1]
    
    recent_prices=[]
    for date, row in hist.tail(5).iterrows():
        recent_prices.append({
            "Close": row["Close"],
            "Date": date.strftime("%Y-%m-%d")
        })

    return {
        "symbol": symbol.upper(),
        "latest_price": latest["Close"],
        "latest_volume": latest["Volume"],
        "recent_prices": recent_prices
    }

@tool
def moving_average(symbol: str, period: int) -> dict:
    """
    Calculates the moving average for a ticker given the period in days and the ticker itself
    """
    temp=yf.Ticker(symbol.upper())
    stock=temp.history(period=f"{period}d")
    moving_avg=stock["Close"].mean()
    return {
        "symbol": symbol.upper(),
        "period": period,
        "Moving Average": round(moving_avg, 3)
    }

@tool
def risk_assessment(symbol: str) -> dict:
    """
    Assesses the risk of a stock based on volatility and beta.
    """
    ticker=yf.Ticker(symbol.upper())

    #volatility calculation
    hist=ticker.history(period="1y")
    log_returns=np.log(hist["Close"]/hist["Close"].shift(1))
    standard_deviation=log_returns.std()
    volatility=standard_deviation*np.sqrt(252)

    beta=ticker.info.get("beta")
    if beta:
        risk=volatility+beta
    else:
        beta=0
    volatility=str(round(volatility, 3)*100)+"%"
    if beta:
        if risk>1.5:
            risk="High"
        elif risk<1.2:
            risk="Low"
        else:
            risk="Medium"
    else:
        risk="Low"

    return {
        "ticker":ticker,
        "beta": beta,
        "volatility": volatility,
        "risk score":risk
    }
