# The opening example of the proposal: one cosd read as radians in a copy of pvlib (commit 6ecdde2).
# The 07:00 row gives 255.8 unmodified and -522.9 with the planted fault. Later pvlib versions give other numbers.
import re,types,inspect,numpy as np,pandas as pd,pvlib
from pvlib import irradiance as I
src=inspect.getsource(I)
def mod(a,b):
    assert src.count(a)==1,src.count(a); m=types.ModuleType('pvlib.irr2'); m.__package__='pvlib'; exec(compile(src.replace(a,b),'x','exec'),m.__dict__); return m
m=mod("dni_gte_90_proj = dni_gte_90 * tools.cosd(solar_zenith)","dni_gte_90_proj = dni_gte_90 * np.cos(solar_zenith)")
t=pd.date_range('2024-06-21 05:00','2024-06-21 20:00',freq='1h',tz='Europe/Bucharest')
loc=pvlib.location.Location(46.8,23.6,'Europe/Bucharest',400); sp=loc.get_solarposition(t); cs=loc.get_clearsky(t)
tilt,az=60,180
aoi=I.aoi(tilt,az,sp.apparent_zenith,sp.azimuth); poa=I.get_total_irradiance(tilt,az,sp.apparent_zenith,sp.azimuth,cs.dni,cs.ghi,cs.dhi).poa_global.fillna(0)
f=lambda M:M.gti_dirint(poa,aoi,sp.apparent_zenith,sp.azimuth,t,tilt,az)
a,b=f(I),f(m); d=pd.DataFrame({'aoi':aoi,'ghi':a.ghi,'ghi_bad':b.ghi}); d['diff']=d.ghi_bad-d.ghi; print(d.round(1).to_string())
