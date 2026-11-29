//+------------------------------------------------------------------+
//| ORB_Nasdaq.mq5                                                   |
//| 5-minute opening range breakout on NAS100 with the ML filter     |
//| from sweepbot (see RESULTS.md). One trade a day, New York time:  |
//|  09:30-09:35 candle sets direction -> enter at 09:35,            |
//|  stop at the other end of that candle, target TargetR x risk,    |
//|  close anything still open at 15:55.                             |
//+------------------------------------------------------------------+
#property copyright "sweepbot"
#property version   "1.00"

#include <Trade/Trade.mqh>
#include "ORB_Model.mqh"

input double RiskPercent        = 1.0;    // % of balance lost if the stop is hit
input double TargetR            = 10.0;   // take profit = this many times the risk
input bool   UseMLFilter        = true;   // skip days the model scores below its threshold
input double DailyLossLimitPct  = 3.0;    // no new trade once the day is down this much
input double MaxSpreadPoints    = 5.0;    // skip the day if the spread is wider (index points)
input int    MaxEntryDelayMin   = 2;      // enter only until 09:35 + this many minutes
input int    TesterServerMinusNY = 7;     // Strategy Tester only: server clock minus New York clock, hours
input double FirstWithdrawAt    = 1000;   // alert to withdraw at this balance...
input double WithdrawFraction   = 0.5;    // ...this share of it...
input double NextMultiple       = 3.0;    // ...then again when the rest has grown this many times
input int    HistoryDays        = 70;     // M1 history used for the filter's averages (set Max bars in chart to Unlimited)
input long   Magic              = 20261129;

CTrade trade;
int    g_srvMinusNy = 0;     // seconds
int    g_lastTradeDay = 0;   // yyyymmdd (NY) of the last entry attempt
string g_gvWithdraw;

//--- New York time ----------------------------------------------------------
datetime NthSunday(int year, int mon, int n)
{
   MqlDateTime d; ZeroMemory(d);
   d.year = year; d.mon = mon; d.day = 1;
   datetime t = StructToTime(d);
   TimeToStruct(t, d);
   int toSunday = (7 - d.day_of_week) % 7;
   return t + (toSunday + 7 * (n - 1)) * 86400;
}

int NyMinusUtc(datetime utc)
{
   MqlDateTime d; TimeToStruct(utc, d);
   datetime s = NthSunday(d.year, 3, 2) + 7 * 3600;   // 2:00 EST
   datetime e = NthSunday(d.year, 11, 1) + 6 * 3600;  // 2:00 EDT
   return (utc >= s && utc < e) ? -4 * 3600 : -5 * 3600;
}

int ServerMinusNy()
{
   if(MQLInfoInteger(MQL_TESTER))
      return TesterServerMinusNY * 3600;
   datetime utc = TimeGMT();
   int diff = (int)(TimeCurrent() - (utc + NyMinusUtc(utc)));
   return (int)MathRound(diff / 1800.0) * 1800;   // brokers use whole or half hours
}

datetime ToNy(datetime srv)   { return srv - g_srvMinusNy; }
int      NyMinuteOfDay(datetime ny) { return (int)(((long)ny % 86400) / 60); }
int      NyDayKey(datetime ny) { MqlDateTime d; TimeToStruct(ny, d); return d.year * 10000 + d.mon * 100 + d.day; }

//--- Day bars and opening ranges, built from M1 on the New York calendar ----
struct DayBar { int key; double o, h, l, c; bool hasOr; double oo, oh, ol, oc; int wday; };

int BuildDays(DayBar &days[])
{
   MqlRates r[];
   ArraySetAsSeries(r, false);
   datetime to = TimeCurrent();
   int n = CopyRates(_Symbol, PERIOD_M1, to - HistoryDays * 86400, to, r);
   if(n <= 0) { Print("No M1 history: ", GetLastError()); return 0; }
   ArrayResize(days, 0);
   int cnt = 0;
   for(int i = 0; i < n; i++)
   {
      datetime ny = ToNy(r[i].time);
      int key = NyDayKey(ny);
      if(cnt == 0 || days[cnt - 1].key != key)
      {
         ArrayResize(days, cnt + 1);
         MqlDateTime d; TimeToStruct(ny, d);
         days[cnt].key = key; days[cnt].wday = (d.day_of_week + 6) % 7;  // Monday = 0
         days[cnt].o = r[i].open; days[cnt].h = r[i].high; days[cnt].l = r[i].low;
         days[cnt].hasOr = false;
         cnt++;
      }
      int j = cnt - 1;
      days[j].h = MathMax(days[j].h, r[i].high); days[j].l = MathMin(days[j].l, r[i].low); days[j].c = r[i].close;
      int m = NyMinuteOfDay(ny);
      if(m >= 570 && m < 575)   // 09:30-09:34
      {
         if(!days[j].hasOr) { days[j].hasOr = true; days[j].oo = r[i].open; days[j].oh = r[i].high; days[j].ol = r[i].low; }
         days[j].oh = MathMax(days[j].oh, r[i].high); days[j].ol = MathMin(days[j].ol, r[i].low); days[j].oc = r[i].close;
      }
   }
   return cnt;
}

//--- Filter ------------------------------------------------------------------
double PWin(const double &x[])
{
   double z = ORB_INTERCEPT;
   for(int i = 0; i < ORB_N_FEATURES; i++)
      z += ORB_COEF[i] * (x[i] - ORB_MEAN[i]) / ORB_SCALE[i];
   return 1.0 / (1.0 + MathExp(-z));
}

//--- Helpers -------------------------------------------------------------------
bool HasPosition()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
      if(PositionGetTicket(i) > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol
         && PositionGetInteger(POSITION_MAGIC) == Magic)
         return true;
   return false;
}

void CloseAll()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong t = PositionGetTicket(i);
      if(t > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == Magic)
         trade.PositionClose(t);
   }
}

double TodayPnl(datetime nyNow)
{
   datetime srvMidnight = (datetime)((long)nyNow - (long)nyNow % 86400 + g_srvMinusNy);
   HistorySelect(srvMidnight, TimeCurrent());
   double pnl = 0;
   for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
   {
      ulong d = HistoryDealGetTicket(i);
      if(HistoryDealGetInteger(d, DEAL_MAGIC) == Magic)
         pnl += HistoryDealGetDouble(d, DEAL_PROFIT) + HistoryDealGetDouble(d, DEAL_SWAP)
              + HistoryDealGetDouble(d, DEAL_COMMISSION);
   }
   return pnl;
}

double LotsFor(double riskPrice)
{
   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE_LOSS);
   if(tickVal <= 0) tickVal = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(tickSize <= 0 || tickVal <= 0 || step <= 0) return 0;
   double lossPerLot = riskPrice / tickSize * tickVal;
   double lots = MathFloor(AccountInfoDouble(ACCOUNT_BALANCE) * RiskPercent / 100.0 / lossPerLot / step) * step;
   if(lots < vmin) return 0;   // stop too wide for this balance at the minimum lot
   return MathMin(lots, vmax);
}

void CheckWithdrawal()
{
   double next = GlobalVariableCheck(g_gvWithdraw) ? GlobalVariableGet(g_gvWithdraw) : FirstWithdrawAt;
   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   if(bal < next) return;
   double w = bal * WithdrawFraction;
   string msg = StringFormat("ORB: balance %.2f reached %.2f. Withdraw %.2f now. Next alert at %.2f.",
                             bal, next, w, (bal - w) * NextMultiple);
   Alert(msg);
   SendNotification(msg);
   GlobalVariableSet(g_gvWithdraw, (bal - w) * NextMultiple);
}

//--- Main --------------------------------------------------------------------
int OnInit()
{
   trade.SetExpertMagicNumber(Magic);
   g_srvMinusNy = ServerMinusNy();
   g_gvWithdraw = StringFormat("ORB_next_withdraw_%I64d", AccountInfoInteger(ACCOUNT_LOGIN));
   PrintFormat("ORB_Nasdaq: server clock = New York + %.1f h. Check: New York now %s",
               g_srvMinusNy / 3600.0, TimeToString(ToNy(TimeCurrent()), TIME_DATE | TIME_MINUTES));
   return INIT_SUCCEEDED;
}

void OnTick()
{
   if(!MQLInfoInteger(MQL_TESTER)) g_srvMinusNy = ServerMinusNy();   // follows DST switches
   datetime ny = ToNy(TimeCurrent());
   int m = NyMinuteOfDay(ny), today = NyDayKey(ny);

   if(m >= 955 && HasPosition()) { CloseAll(); return; }              // 15:55
   if(m < 575 || m > 575 + MaxEntryDelayMin || today == g_lastTradeDay) return;
   g_lastTradeDay = today;                                            // one attempt a day
   CheckWithdrawal();
   if(HasPosition()) return;

   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   if(TodayPnl(ny) <= -DailyLossLimitPct / 100.0 * bal) { Print("ORB: daily loss limit hit"); return; }

   DayBar days[];
   int n = BuildDays(days);
   if(n < 20 || days[n - 1].key != today || !days[n - 1].hasOr) { Print("ORB: no opening range today"); return; }
   DayBar t;
   t = days[n - 1];
   if(t.oc == t.oo) { Print("ORB: doji opening candle, no trade"); return; }
   int side = t.oc > t.oo ? 1 : -1;

   // Previous days only: daily ATR(14, Wilder), previous close, average of the last 14 opening ranges.
   double atr = days[0].h - days[0].l;
   for(int i = 1; i < n - 1; i++)
   {
      double tr = MathMax(days[i].h - days[i].l,
                  MathMax(MathAbs(days[i].h - days[i - 1].c), MathAbs(days[i].l - days[i - 1].c)));
      atr += (tr - atr) / 14.0;
   }
   double prevClose = days[n - 2].c;
   double sumOr = 0; int k = 0;
   for(int i = n - 2; i >= 0 && k < 14; i--)
      if(days[i].hasOr) { sumOr += days[i].oh - days[i].ol; k++; }
   if(k < 14 || atr <= 0) { Print("ORB: not enough history for the filter"); return; }

   double rng = t.oh - t.ol;
   double x[ORB_N_FEATURES];
   x[0] = side;
   x[1] = rng / (sumOr / 14.0);
   x[2] = MathAbs(t.oc - t.oo) / rng;
   x[3] = side * (t.oo - prevClose) / atr;
   x[4] = rng / atr;
   x[5] = t.wday;
   double p = PWin(x);
   PrintFormat("ORB %d side %d or_vs_avg %.4f body %.4f gap_atr %.4f or_atr %.4f wday %d -> p_win %.4f (need %.4f)",
               today, side, x[1], x[2], x[3], x[4], t.wday, p, ORB_THRESHOLD);
   if(UseMLFilter && p < ORB_THRESHOLD) { Print("ORB: filter says skip"); return; }

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK), bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(ask - bid > MaxSpreadPoints) { PrintFormat("ORB: spread %.2f too wide", ask - bid); return; }
   double price = side == 1 ? ask : bid;
   double sl = side == 1 ? t.ol : t.oh;
   double risk = side * (price - sl);
   if(risk <= 0) { Print("ORB: price already beyond the stop"); return; }
   double tp = price + side * TargetR * risk;
   double lots = LotsFor(risk);
   if(lots <= 0) { Print("ORB: lot size below the minimum for this risk"); return; }
   int dg = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   sl = NormalizeDouble(sl, dg); tp = NormalizeDouble(tp, dg);
   bool ok = side == 1 ? trade.Buy(lots, _Symbol, 0, sl, tp, "ORB") : trade.Sell(lots, _Symbol, 0, sl, tp, "ORB");
   PrintFormat("ORB: %s %.2f lots at %.2f, stop %.2f, target %.2f -> %s",
               side == 1 ? "BUY" : "SELL", lots, price, sl, tp, ok ? "sent" : trade.ResultRetcodeDescription());
}
//+------------------------------------------------------------------+
