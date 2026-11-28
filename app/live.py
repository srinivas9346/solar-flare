import io
import json
import urllib.parse
import urllib.request
import datetime as dt
import numpy as np
import pandas as pd

FEATURES = ["TOTUSJH", "TOTBSQ", "TOTPOT", "TOTUSJZ", "ABSNJZH", "SAVNCPP", "USFLUX", "TOTFZ",
            "MEANPOT", "EPSZ", "MEANSHR", "SHRGT45", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH",
            "MEANJZH", "TOTFY", "MEANJZD", "MEANALP", "TOTFX", "EPSY", "EPSX", "R_VALUE"]
MISSING7 = ["TOTBSQ", "TOTFZ", "EPSZ", "TOTFY", "TOTFX", "EPSY", "EPSX"]
JSOC = "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info"
SERIES = "hmi.sharp_cea_720s_nrt"
IMAGES = {"Magnetogram": "HMIB", "Continuum": "HMII", "AIA 94": "0094", "AIA 131": "0131", "AIA 171": "0171"}
T_STEPS = 60


def query(ds, keys):
    url = JSOC + "?ds=" + urllib.parse.quote(ds, safe="") + "&op=rs_list&key=" + ",".join(keys)
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.load(r)
    columns = {k["name"]: k["values"] for k in d.get("keywords", [])}
    return pd.DataFrame(columns)


def stamp(t):
    return t.strftime("%Y.%m.%d_%H:%M:%S_TAI")


def parse_time(t):
    return dt.datetime.strptime(t.replace("_TAI", ""), "%Y.%m.%d_%H:%M:%S")


def active_regions():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    start = now - dt.timedelta(hours=4)
    df = query(f"{SERIES}[][{stamp(start)}/4h]", ["HARPNUM", "T_REC", "NOAA_ARS", "USFLUX"])
    if df.empty:
        return df
    df["t"] = df["T_REC"].map(parse_time)
    df["USFLUX"] = pd.to_numeric(df["USFLUX"], errors="coerce")
    last = df.sort_values("t").groupby("HARPNUM").tail(1).copy()
    last["HARPNUM"] = last["HARPNUM"].astype(int)
    last["NOAA_ARS"] = last["NOAA_ARS"].replace("MISSING", "none")
    return last.sort_values("USFLUX", ascending=False).reset_index(drop=True)


def region_series(harpnum, t_end):
    start = t_end - dt.timedelta(minutes=12 * (T_STEPS - 1))
    df = query(f"{SERIES}[{int(harpnum)}][{stamp(start)}/{12 * T_STEPS}m]", ["T_REC"] + FEATURES)
    slots = pd.date_range(start, periods=T_STEPS, freq="12min")
    if df.empty:
        return np.full((T_STEPS, len(FEATURES)), np.nan, dtype=np.float32), 0, t_end
    df["t"] = df["T_REC"].map(parse_time)
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    df = df.drop_duplicates("t").set_index("t")[FEATURES].reindex(slots)
    available = [f for f in FEATURES if f not in MISSING7]
    n_real = int(df[available].notna().all(axis=1).sum())
    df = df.interpolate(limit_direction="both")
    return df.values.astype(np.float32), n_real, t_end


def latest_images():
    from PIL import Image
    out = {}
    for name, code in IMAGES.items():
        url = f"https://sdo.gsfc.nasa.gov/assets/img/latest/latest_512_{code}.jpg"
        with urllib.request.urlopen(url, timeout=30) as r:
            out[name] = (Image.open(io.BytesIO(r.read())).convert("L"), r.headers.get("Last-Modified", ""))
    return out
