"""Days the US stock market is closed, or closes at 13:00 New York. The bot doesn't trade on either: on a half day
the close at 15:55 would find a shut market and leave the trade open over the holiday."""
from datetime import date, timedelta

from dateutil.easter import easter


def _nth(y: int, month: int, weekday: int, n: int) -> date:
    d = date(y, month, 1)
    return d + timedelta((weekday - d.weekday()) % 7 + 7 * (n - 1))


def holidays(y: int) -> set[date]:
    out = {_nth(y, 1, 0, 3), _nth(y, 2, 0, 3), easter(y) - timedelta(2), _nth(y, 9, 0, 1), _nth(y, 11, 3, 4)}
    last_may = date(y, 5, 31)
    out.add(last_may - timedelta(last_may.weekday()))  # Memorial Day
    fixed = [date(y, 1, 1), date(y, 7, 4), date(y, 12, 25)] + ([date(y, 6, 19)] if y >= 2022 else [])
    for d in fixed:
        if d.weekday() == 6:
            d += timedelta(1)
        elif d.weekday() == 5:
            if d.month == 1:
                continue  # New Year's Day on a Saturday isn't moved to December 31
            d -= timedelta(1)
        out.add(d)
    return out


def no_trading(d: date) -> str | None:
    """Why the bot stays out on this weekday, or None on a normal day."""
    hol = holidays(d.year)
    if d in hol:
        return "US market holiday"
    half = {_nth(d.year, 11, 3, 4) + timedelta(1), date(d.year, 7, 3), date(d.year, 12, 24)}
    if d in half and d.weekday() < 5:
        return "US market closes early (13:00 New York)"
    return None
