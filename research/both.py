"""How the two strategies of --strategy both do together (the tables in RESULTS.md, 2026-12-22).

    pip install numba && python -m research.both       # needs data/NAS100.parquet, about a minute

Pattern trades: walk-forward filter (2 years, retrained every 3 months), 1-minute bars, add-on at +0.5R with
pessimistic fills. Noise trades: sweepbot/noise.py on 5-minute bars. Money is a fixed $100,000 with the broker's
real lot steps ($100 a point per lot, 0.01 lot) at today's index level.
"""
import warnings

import numba as nb
import numpy as np
import pandas as pd
import yaml

from sweepbot import brain, data, ml, noise, patterns
from sweepbot.patterns import PATTERN_FEATURES as PF
NY=data.NY
def load(s):
    d=data.load(f'data/{s}.parquet'); d=d[d.index>=d.index[0]]
    return d
def ts(ix): return ix.as_unit('ns').asi8//10**9
@nb.njit
def trade(O,H,L,C,a,z,side,stop,tpR,beR,pyr,sp):
    """a: fill bar, z: first bar not held. returns exit idx, R. stop checked before target; R net of spread sp (share of price)"""
    e=O[a]; risk=side*(e-stop)
    if risk<=0: return a,0.0,0,0.0
    tp=e+side*tpR*risk if tpR>0 else side*1e18
    be=e+side*beR*risk; ad=e+side*pyr*risk
    cost=e*sp/risk; added=False; ade=0.0; sl=stop; moved=False
    for k in range(a,z):
        lo=L[k] if side==1 else H[k]; hi=H[k] if side==1 else L[k]; o=O[k]
        # gap
        if side*(lo-sl)<=0:
            px=sl if side*(o-sl)>0 or k==a else o
            r=side*(px-e)/risk-cost
            if added: r+=side*(px-ade)/risk-cost
            return k,r,1,risk
        if k>a and side*(hi-tp)>=0:
            r=side*(tp-e)/risk-cost
            if added: r+=side*(tp-ade)/risk-cost
            return k,r,2,risk
        if pyr>0 and not added and side*(hi-ad)>=0:
            added=True; ade=ad if side*(o-ad)<0 else o; sl=e
            if side*(lo-e)<=0 and k>a or side*(C[k]-e)<=0:   # pessimistic: same-minute reversal
                r=-cost+side*(e-ade)/risk-cost
                return k,r,1,risk
        elif not moved and beR>0 and side*(hi-be)>=0 and not added:
            moved=True; sl=e
    k=z-1; r=side*(C[k]-e)/risk-cost
    if added: r+=side*(C[k]-ade)/risk-cost
    return k,r,3,risk
def arr(df): return [df[x].to_numpy() for x in ('open','high','low','close')]
def run(df,sig,take,tpR=2,beR=1.5,pyr=.5,hold=955,sp=7e-5,maxn=3,dl=1.5,dp=1.0,stopx=1.0,A=None):
    O,H,L,C=A or arr(df); idx=ts(df.index)
    out=[]; day=None
    s=sig[take]; days=s.t.dt.normalize()
    fl=ts(pd.DatetimeIndex(days+pd.Timedelta(minutes=hold))) if hold else None
    t=ts(pd.DatetimeIndex(s.t)); a=np.searchsorted(idx,t); z=np.searchsorted(idx,fl)
    dd=days.to_numpy(); sd=s.side.to_numpy(); st=s.stop.to_numpy()
    for i in range(len(s)):
        if dd[i]!=day: day=dd[i]; n=0; pnl=0.; busy=-1; pend=[]
        if a[i]>=z[i] or idx[a[i]]-t[i]>120: continue
        pnl=sum(r for k,r in pend if k<a[i])
        if a[i]<=busy or n>=maxn or pnl<=-dl or pnl>=dp: continue
        stop=st[i]
        k,r,w,risk=trade(O,H,L,C,a[i],z[i],sd[i],stop,tpR,beR,pyr,sp)
        if risk<=0: continue
        n+=1; busy=k; pend.append((k,r)); out.append((dd[i],s.t.iat[i],sd[i],r,w,risk,O[a[i]],k))
    return pd.DataFrame(out,columns=['day','t','side','R','why','risk','px','k'])
def labels(df,sig,A=None):
    """old live labels: out 11:00, 2R, BE 1R, each signal alone"""
    O,H,L,C=A or arr(df); idx=ts(df.index); d=sig.t.dt.normalize()
    a=np.searchsorted(idx,ts(pd.DatetimeIndex(sig.t))); z=np.searchsorted(idx,ts(pd.DatetimeIndex(d+pd.Timedelta(minutes=660))))
    return np.array([trade(O,H,L,C,a[i],z[i],sig.side.iat[i],sig.stop.iat[i],2,1,0,7e-5)[1] if a[i]<z[i] else np.nan for i in range(len(sig))])
def wf(sig,R,months=3,years=2,thr=0.0,feats=PF,clf=None):
    p=np.full(len(sig),np.nan); q=p.copy(); X=sig[feats].fillna(0).astype(float).to_numpy(); t=sig.t
    for lo in pd.date_range('2012-01-01','2026-12-01',freq=f'{months}MS',tz=NY):
        hi=lo+pd.DateOffset(months=months); tr=((t<lo)&(t>=lo-pd.DateOffset(years=years))&~np.isnan(R)).to_numpy(); te=((t>=lo)&(t<hi)).to_numpy()
        if tr.sum()<80 or not te.any(): continue
        y=(R[tr]>0).astype(int); m=(clf or ml.model)().fit(X[tr],y); p[te]=m.predict_proba(X[te])[:,1]; q[te]=y.mean()
    return p,q


def daily(tr, col):
    s = tr.groupby("day")[col].sum()
    s.index = pd.DatetimeIndex([pd.Timestamp(x).tz_localize(None) for x in s.index])
    return s.reindex(pd.bdate_range("2012-01-02", s.index[-1])).fillna(0)


def show(name, d):
    """d: dollars a day on a fixed $100,000."""
    print(name)
    for a, b in (("2012", "2015"), ("2016", "2019"), ("2020", "2023"), ("2024", "2026")):
        x = d[a:b]
        m, c = x.resample("ME").sum(), x.cumsum()
        print(f"  {a}-{b}: ${m.mean():,.0f} a month, max drawdown ${(c.cummax().clip(lower=0) - c).max():,.0f}, "
              f"Sharpe {x.mean() / x.std() * 252 ** .5:.2f}")
    m = d["2016":].resample("ME").sum()
    print(f"  since 2016: {(m >= 1500).mean():.0%} of months over $1,500, {(m < 0).mean():.0%} lose, worst ${m.min():,.0f}")
    print("  by year:", d["2016":].groupby(d["2016":].index.year).sum().round(-2).to_dict())


def main():
    warnings.filterwarnings("ignore")
    cfg = yaml.safe_load(open("config.yaml"))
    df = load("NAS100")
    A = arr(df)
    sig = pd.DataFrame([{**s.features, "t": s.confirm_time, "stop": s.stop} for s in patterns.find_setups(df, cfg, 5)])
    p, q = wf(sig, labels(df, sig, A))
    x = run(df, sig, p >= q, dl=99, dp=99, A=A)
    ctx = brain.Context(data.resample(df, 5), cfg)
    past_line = np.array([brain.outside(ctx.levels(t - pd.Timedelta(minutes=5)), s) for t, s in zip(sig.t, sig.side)])
    c = run(df, sig, (p >= q) & past_line, dl=99, dp=99, A=A)
    n = noise.backtest(data.resample(df, 5), cfg)
    level, bal, r, z = df.close.iloc[-1], 1e5, cfg["both"]["pattern_risk"], cfg["both"]["noise_size"]
    pts = x.risk * level / x.px
    pc = c.risk * level / c.px
    c["usd"] = c.R * pc * 100 * np.floor(bal * r / (pc * 100) / .01) * .01
    x["usd"] = x.R * pts * 100 * np.floor(bal * r / (pts * 100) / .01) * .01
    n["usd"] = n.ret / n["mult"] * level * 100 * np.round(n["mult"] * z * bal / (level * 100) / .01) * .01
    x["old"] = x.R * pts * 100 * np.floor(bal * .02 / (pts * 100) / .01) * .01
    a, b = daily(x, "usd"), daily(n, "usd")
    show("pattern trades alone at 2% (the bot until now)", daily(x, "old"))
    show(f"pattern trades at {r:.2%}", a)
    show(f"noise trades at {z:g}x", b)
    show("both", a.add(b, fill_value=0))
    show("both, pattern trades with the entry confirmation (now)", daily(c, "usd").add(b, fill_value=0))
    print("daily correlation of the two:", round(a.corr(b), 2))


if __name__ == "__main__":
    main()
