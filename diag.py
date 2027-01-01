import json, os, statistics, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import calibrate as c
tok=os.environ["IMS_TOKEN"]; now=datetime.now(ZoneInfo("Asia/Jerusalem")).replace(tzinfo=None)
H={"Authorization":f"ApiToken {tok}"}
S=json.load(open("calibration.json"))["stations"]
print("now",now)
series={}
for s in S:
    d=f"{now:%Y/%m/%d}"
    u=f"{c.IMS}/stations/{s['id']}/data/{s['ch']}"
    with urllib.request.urlopen(urllib.request.Request(f"{u}?from={d}&to={d}",headers=H),timeout=45) as r:
        print("OLD",s["station"],"status",r.status,"bytes",len(r.read()))
    print("NEW",s["station"],c.latest_reading(tok,s["id"],s["ch"],now))
    data=c._json(f"{u}?from=2026/12/04&to={now+timedelta(days=1):%Y/%m/%d}",H)["data"]
    m={}
    for rec in data:
        t=datetime.fromisoformat(rec["datetime"]); t=(t if t.tzinfo else t.replace(tzinfo=c.IST)).astimezone(c.LOCAL).replace(tzinfo=None)
        for ch in rec["channels"]:
            if ch.get("valid",True) and ch.get("value") is not None: m[t]=ch["value"]*c.MS_TO_KN
    series[s["station"]]=m
    print("raw last",data[-1]["datetime"],"n",len(data))
def mean(m,t,mins):
    v=[x for k,x in m.items() if t-timedelta(minutes=mins)<k<=t]; return statistics.fmean(v) if v else None
day=datetime(2026,12,4)
while day<=now:
    out=[]
    for hh,mm in((7,35),(9,20),(11,55),(15,0)):
        t=day.replace(hour=hh,minute=mm)
        for n,m in series.items():
            v=mean(m,t,30)
            if v and v>=15:
                fut=[mean(m,t+timedelta(hours=h),60) for h in(1,2)]
                out.append(f"{hh:02d}:{mm:02d} {n} {v:.0f} next {[round(f) if f else None for f in fut]}")
    if out: print("DAY",day.date(),"|"," ; ".join(out))
    day+=timedelta(days=1)
