import numpy as np
from pvlib import pvsystem
from pvlib.ivtools import sdm


def test_fit_recovers_the_band_gap_used_to_make_the_data():
    # Make curves with a known band gap (1.121 eV, the documented value for silicon), then fit them.
    known = 1.121
    made = dict(I_L_ref=5.056, I_o_ref=1.01e-10, R_sh_ref=837.51, R_s=1.004, a_ref=2.3674)
    specs = dict(alpha_sc=0.004539, beta_voc=-0.22216, cells_in_series=96)
    ee = np.tile(np.arange(400., 1001., 100.), 4)
    tc = np.repeat([15., 25., 35., 45.], 7)
    sd = pvsystem.calcparams_desoto(ee, tc, alpha_sc=specs['alpha_sc'], EgRef=known, dEgdT=-0.0002677, **made)
    iv = {k: np.asarray(x) for k, x in pvsystem.singlediode(*sd).items()}
    v = np.linspace(0., iv['v_oc'], 300)
    i = pvsystem.i_from_v(v, *sd)
    iv.update(v=v.T, i=i.T, ee=ee, tc=tc)
    assert abs(sdm.fit_desoto_sandia(iv, specs)['EgRef'] - known) < 0.03
