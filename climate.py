"""STEP 2 - synthetic weather and FAO-56 Penman-Monteith ET0."""
import numpy as np
import config as C

def es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))

def extraterrestrial(doy):                       # FAO-56 eq. 21, MJ/m2/day
    phi = np.radians(C.LAT)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    d = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(d))
    return 24*60/np.pi*0.0820*dr*(ws*np.sin(phi)*np.sin(d) + np.cos(phi)*np.cos(d)*np.sin(ws))

def et0(tmax, tmin, rh, rs, doy):                # FAO-56 eq. 6
    t = (tmax + tmin) / 2
    delta = 4098 * es(t) / (t + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * C.ALT) / 293) ** 5.26
    e_s = (es(tmax) + es(tmin)) / 2
    e_a = e_s * rh / 100
    rso = (0.75 + 2e-5 * C.ALT) * extraterrestrial(doy)
    rns = 0.77 * rs
    rnl = 4.903e-9*((tmax+273.16)**4+(tmin+273.16)**4)/2*(0.34-0.14*np.sqrt(e_a))*(1.35*min(rs/rso,1)-0.35)
    rn = rns - rnl
    return max(0.0, (0.408*delta*rn + gamma*900/(t+273)*C.WIND*(e_s-e_a)) / (delta + gamma*(1+0.34*C.WIND)))

def make_season(seed):
    rng = np.random.default_rng(seed)
    days, noise = [], 0.0
    for i in range(C.DAYS):
        doy = C.START_DOY + i
        s = np.sin(2 * np.pi * (doy - 80) / 365)
        noise = 0.6 * noise + rng.normal(0, 1.5)
        tmax, tmin = 18 + 15*s + noise, 5 + 8*s + noise
        rh = 55 - 15*s
        summer = 152 <= doy <= 243
        rain = rng.exponential(8) if rng.random() < (0.08 if summer else 0.25) else 0.0
        sky = rng.uniform(0.4, 0.6) if rain else rng.uniform(0.85, 1.0)
        rs = sky * 0.16 * np.sqrt(tmax - tmin) * extraterrestrial(doy)
        days.append(dict(doy=doy, rain=rain, sky=sky, et0=et0(tmax, tmin, rh, rs, doy)))
    return days
