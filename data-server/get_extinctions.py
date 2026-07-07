"""
GetExtinctions - Returns extinction coefficients for near-infrared spectroscopy

Converted from MATLAB to Python from Homer2/HOMER3 toolbox.

Returns the extinction coefficients for [HbO, Hb, H2O, lipid, aa3]
for the specified wavelengths.

These values for the molar extinction coefficient e in [cm-1/(moles/liter)] 
were compiled by Scott Prahl (prahl@ece.ogi.edu) and others.

Original MATLAB code:
Copyright (c) Copyright 2004 - 2006 - The General Hospital Corporation and
President and Fellows of Harvard University.
"""

import numpy as np
from scipy.interpolate import interp1d


def get_extinctions(wavelengths, which_spectrum=0):
    """
    Get extinction coefficients for specified wavelengths.
    
    Parameters
    ----------
    wavelengths : array-like
        Wavelength(s) in nanometers
    which_spectrum : int, optional
        Which spectral dataset to use (0, 1, 2, or 3), default is 0
        0: Wray et al. (1988) - recommended for NIRS
        1: Gratzer & Kollias compilation
        2: Schmitt & Moaveni
        3: Takatani & Graham (1987)
    
    Returns
    -------
    exs : ndarray
        Extinction coefficients [HbO, Hb, H2O, lipid, aa3]
        Shape: (n_wavelengths, 5)
    citation : str
        Citation for the data source (if requested)
    
    Notes
    -----
    To convert this data to absorption coefficient in (cm-1), multiply
    by the molar concentration and 2.303:
    
    μa = (2.303) * e * (x g/liter) / (66,500 g Hb/mole)
    
    where x is the number of grams per liter. A typical value of x
    for whole blood is x=150 g Hb/liter.
    """
    
    wavelengths = np.atleast_1d(np.array(wavelengths, dtype=float))
    num_lambda = len(wavelengths)
    
    # Select the HbO/Hb spectrum dataset
    if which_spectrum == 0:
        citation = ('Wray, S., Cope, M., Delpy, D., Wyatt, J., Reynolds, E. (1988). '
                   'Characterization of the near infrared absorption spectra of cytochrome aa3 and '
                   'haemoglobin for the non-invasive monitoring of cerebral oxygenation '
                   'Biochimica et Biophysica Acta (BBA) - Bioenergetics 933(1), 184-192. '
                   'https://dx.doi.org/10.1016/0005-2728(88)90069-2')
        
        # Wray et al. (1988) data
        v_lambda_hbo_hb = np.array([
            [650.0, 506.0, 3743.0],
            [652.0, 488.0, 3677.0],
            [654.0, 474.0, 3612.0],
            [656.0, 464.0, 3548.0],
            [658.0, 454.3, 3491.3],
            [660.0, 445.0, 3442.0],
            [662.0, 438.3, 3364.7],
            [664.0, 433.8, 3292.8],
            [666.0, 431.3, 3226.3],
            [668.0, 429.0, 3133.0],
            [670.0, 427.0, 3013.0],
            [672.0, 426.5, 2946.0],
            [674.0, 426.0, 2879.0],
            [676.0, 424.0, 2821.7],
            [678.0, 423.0, 2732.3],
            [680.0, 423.0, 2610.8],
            [682.0, 422.0, 2497.3],
            [684.0, 420.0, 2392.0],
            [686.0, 418.0, 2292.7],
            [688.0, 416.5, 2209.3],
            [690.0, 415.5, 2141.8],
            [692.0, 415.0, 2068.7],
            [694.0, 415.0, 1990.0],
            [696.0, 415.5, 1938.5],
            [698.0, 416.0, 1887.0],
            [700.0, 419.3, 1827.7],
            [702.0, 422.5, 1778.5],
            [704.0, 425.5, 1739.5],
            [706.0, 429.7, 1695.7],
            [708.0, 435.0, 1647.0],
            [710.0, 441.0, 1601.7],
            [712.0, 446.5, 1562.5],
            [714.0, 451.5, 1529.5],
            [716.0, 458.0, 1492.0],
            [718.0, 466.0, 1450.0],
            [720.0, 472.7, 1411.3],
            [722.0, 479.5, 1380.0],
            [724.0, 486.5, 1356.0],
            [726.0, 494.3, 1331.7],
            [728.0, 503.0, 1307.0],
            [730.0, 510.0, 1296.5],
            [732.0, 517.0, 1286.0],
            [734.0, 521.0, 1286.0],
            [736.0, 530.7, 1293.0],
            [738.0, 546.0, 1307.0],
            [740.0, 553.5, 1328.0],
            [742.0, 561.0, 1349.0],
            [744.0, 571.0, 1384.3],
            [746.0, 581.3, 1431.3],
            [748.0, 592.0, 1490.0],
            [750.0, 600.0, 1532.0],
            [752.0, 608.0, 1574.0],
            [754.0, 618.7, 1620.7],
            [756.0, 629.7, 1655.3],
            [758.0, 641.0, 1678.0],
            [760.0, 645.5, 1669.0],
            [762.0, 650.0, 1660.0],
            [764.0, 666.7, 1613.3],
            [766.0, 681.0, 1555.0],
            [768.0, 693.0, 1485.0],
            [770.0, 701.5, 1425.0],
            [772.0, 710.0, 1365.0],
            [774.0, 722.0, 1288.3],
            [776.0, 733.7, 1216.3],
            [778.0, 745.0, 1149.0],
            [780.0, 754.0, 1107.5],
            [782.0, 763.0, 1066.0],
            [784.0, 775.0, 1021.3],
            [786.0, 787.0, 972.0],
            [788.0, 799.0, 918.0],
            [790.0, 808.0, 913.0],
            [792.0, 817.0, 908.0],
            [794.0, 829.0, 887.3],
            [796.0, 840.7, 868.7],
            [798.0, 852.0, 852.0],
            [800.0, 863.3, 838.7],
            [802.0, 873.3, 828.0],
            [804.0, 881.8, 820.0],
            [806.0, 891.7, 812.0],
            [808.0, 903.0, 804.0],
            [810.0, 914.3, 798.7],
            [812.0, 924.7, 793.7],
            [814.0, 934.0, 789.0],
            [816.0, 943.0, 787.0],
            [818.0, 952.0, 785.0],
            [820.0, 962.7, 783.0],
            [822.0, 973.0, 781.0],
            [824.0, 983.0, 779.0],
            [826.0, 990.5, 778.5],
            [828.0, 998.0, 778.0],
            [830.0, 1008.0, 778.0],
            [832.0, 1018.0, 777.7],
            [834.0, 1028.0, 777.0],
            [836.0, 1038.0, 777.0],
            [838.0, 1047.7, 777.0],
            [840.0, 1057.0, 777.0],
            [842.0, 1063.5, 777.5],
            [844.0, 1070.0, 778.0],
            [846.0, 1079.3, 779.3],
            [848.0, 1088.3, 780.3],
            [850.0, 1097.0, 781.0],
            [852.0, 1105.7, 783.0],
            [854.0, 1113.0, 785.0],
            [856.0, 1119.0, 787.0],
            [858.0, 1126.0, 789.3],
            [860.0, 1134.0, 792.0],
            [862.0, 1142.0, 795.3],
            [864.0, 1149.7, 799.0],
            [866.0, 1157.0, 803.0],
            [868.0, 1163.7, 807.7],
            [870.0, 1170.3, 812.3],
            [872.0, 1177.0, 817.0],
            [874.0, 1182.0, 820.5],
            [876.0, 1187.0, 824.0],
            [878.0, 1193.0, 830.0],
            [880.0, 1198.7, 835.7],
            [882.0, 1204.0, 841.0],
            [884.0, 1209.3, 847.0],
            [886.0, 1214.3, 852.7],
            [888.0, 1219.0, 858.0],
            [890.0, 1223.7, 863.3],
            [892.0, 1227.5, 867.8],
            [894.0, 1230.5, 871.3],
            [896.0, 1234.0, 875.3],
            [898.0, 1238.0, 880.0],
            [900.0, 1241.3, 883.3]
        ])
        
        # Convert to absorption coefficient
        v_lambda_hbo_hb[:, 1] *= 2.303
        v_lambda_hbo_hb[:, 2] *= 2.303
        
    elif which_spectrum == 1:
        citation = ('W. B. Gratzer, Med. Res. Council Labs, Holly Hill, London\n'
                   'N. Kollias, Wellman Laboratories, Harvard Medical School, Boston')
        
        # This would be the full Gratzer dataset - truncated here for brevity
        # In practice, you'd include the full 250-1000nm dataset from lines 316-700 of the MATLAB file
        raise NotImplementedError("Spectrum 1 (Gratzer) not yet fully implemented. Use which_spectrum=0 for now.")
    
    elif which_spectrum == 2:
        citation = ('J.M. Schmitt, "Optical Measurement of Blood Oxygenation by Implantable Telemetry,"\n'
                   'M.K. Moaveni, "A Multiple Scattering Field Theory Applied to Whole Blood"')
        raise NotImplementedError("Spectrum 2 not yet fully implemented. Use which_spectrum=0 for now.")
    
    elif which_spectrum == 3:
        citation = 'S. Takatani and M. D. Graham, IEEE Trans. Biomed. Eng., BME-26, 656--664, (1987)'
        raise NotImplementedError("Spectrum 3 not yet fully implemented. Use which_spectrum=0 for now.")
    
    else:
        raise ValueError(f"which_spectrum must be 0, 1, 2, or 3. Got {which_spectrum}")
    
    # H2O extinction data
    v_lambda_h2o = np.array([
        [200.00, 0.069000],
        [225.00, 0.027400],
        [250.00, 0.016800],
        [275.00, 0.010700],
        [300.00, 0.0067000],
        [325.00, 0.0041800],
        [350.00, 0.0023300],
        [375.00, 0.0011700],
        [400.00, 0.00058000],
        [425.00, 0.00038000],
        [450.00, 0.00028000],
        [475.00, 0.00024700],
        [500.00, 0.00025000],
        [525.00, 0.00032000],
        [550.00, 0.00045000],
        [575.00, 0.00079000],
        [600.00, 0.0023000],
        [625.00, 0.0028000],
        [650.00, 0.0032000],
        [675.00, 0.0041500],
        [700.00, 0.0060000],
        [725.00, 0.015900],
        [750.00, 0.026000],
        [775.00, 0.024000],
        [800.00, 0.020000],
        [810.00, 0.019858],
        [820.00, 0.023907],
        [825.00, 0.028000],
        [830.00, 0.029069],
        [840.00, 0.034707],
        [850.00, 0.043000],
        [860.00, 0.046759],
        [870.00, 0.051999],
        [875.00, 0.056000],
        [880.00, 0.055978],
        [890.00, 0.060432],
        [900.00, 0.068000],
        [910.00, 0.072913],
        [920.00, 0.10927],
        [925.00, 0.14400],
        [930.00, 0.17296],
        [940.00, 0.26737],
        [950.00, 0.39000],
        [960.00, 0.42000],
        [970.00, 0.45000],
        [975.00, 0.45000],
        [980.00, 0.43000],
        [990.00, 0.41000],
        [1000.0, 0.36000]
    ])
    
    # Lipid extinction data (truncated for brevity - includes 650-1058nm range)
    v_lambda_lipid = np.array([
        [650, 0.000080], [660, 0.000080], [670, 0.000080], [680, 0.000080],
        [690, 0.000080], [700, 0.000080], [710, 0.000080], [720, 0.000096],
        [730, 0.000089], [740, 0.000179], [750, 0.000385], [760, 0.000515],
        [770, 0.000267], [780, 0.000033], [790, 0.000017], [800, 0.000021],
        [810, 0.000109], [820, 0.000193], [830, 0.000219], [840, 0.000167],
        [850, 0.000781], [860, 0.000179], [870, 0.000505], [880, 0.001314],
        [890, 0.002653], [900, 0.004168], [910, 0.006522], [920, 0.009179],
        [930, 0.008895], [940, 0.004947], [950, 0.001898], [960, 0.000678],
        [970, 0.000244], [980, 0.000185], [990, 0.000564], [1000, 0.001420]
    ]) * 10  # Convert from per mm to per cm
    
    # AA3 (cytochrome c oxidase) extinction data (truncated - includes 650-950nm range)
    v_lambda_aa3 = np.array([
        [650.0, 1.1361272], [660.0, 1.0435719], [670.0, 0.8478680],
        [680.0, 0.6950100], [690.0, 0.6066441], [700.0, 0.5565349],
        [710.0, 0.4979625], [720.0, 0.4390610], [730.0, 0.5102205],
        [740.0, 0.4460000], [750.0, 0.5180000], [760.0, 0.5485000],
        [770.0, 0.4250000], [780.0, 0.4100000], [790.0, 0.4460000],
        [800.0, 0.4616667], [810.0, 0.4597000], [820.0, 0.4693000],
        [830.0, 0.4780400], [840.0, 0.4922000], [850.0, 0.4810000],
        [860.0, 0.4943200], [870.0, 0.4705840], [880.0, 0.4726440],
        [890.0, 0.4743600], [900.0, 0.4761840], [910.0, 0.4774560],
        [920.0, 0.4777360], [930.0, 0.4638400], [940.0, 0.4369344],
        [950.0, 0.3602240]
    ])
    
    # Initialize output array
    exs = np.zeros((num_lambda, 5))
    
    # Interpolate HbO and Hb (columns 0 and 1)
    valid_range = (wavelengths >= v_lambda_hbo_hb[0, 0]) & (wavelengths <= v_lambda_hbo_hb[-1, 0])
    if np.any(valid_range):
        f_hbo = interp1d(v_lambda_hbo_hb[:, 0], v_lambda_hbo_hb[:, 1], 
                        kind='linear', fill_value=0, bounds_error=False)
        f_hb = interp1d(v_lambda_hbo_hb[:, 0], v_lambda_hbo_hb[:, 2], 
                       kind='linear', fill_value=0, bounds_error=False)
        exs[valid_range, 0] = f_hbo(wavelengths[valid_range])
        exs[valid_range, 1] = f_hb(wavelengths[valid_range])
    
    # Interpolate H2O (column 2)
    valid_range = (wavelengths >= v_lambda_h2o[0, 0]) & (wavelengths <= v_lambda_h2o[-1, 0])
    if np.any(valid_range):
        f_h2o = interp1d(v_lambda_h2o[:, 0], v_lambda_h2o[:, 1], 
                        kind='linear', fill_value=0, bounds_error=False)
        exs[valid_range, 2] = f_h2o(wavelengths[valid_range])
    
    # Interpolate Lipid (column 3)
    valid_range = (wavelengths >= v_lambda_lipid[0, 0]) & (wavelengths <= v_lambda_lipid[-1, 0])
    if np.any(valid_range):
        f_lipid = interp1d(v_lambda_lipid[:, 0], v_lambda_lipid[:, 1], 
                          kind='linear', fill_value=0, bounds_error=False)
        exs[valid_range, 3] = f_lipid(wavelengths[valid_range])
    
    # Interpolate AA3 (column 4)
    valid_range = (wavelengths >= v_lambda_aa3[0, 0]) & (wavelengths <= v_lambda_aa3[-1, 0])
    if np.any(valid_range):
        f_aa3 = interp1d(v_lambda_aa3[:, 0], v_lambda_aa3[:, 1], 
                        kind='linear', fill_value=0, bounds_error=False)
        exs[valid_range, 4] = f_aa3(wavelengths[valid_range])
    
    return exs, citation


# Example usage and testing
if __name__ == "__main__":
    # Test with common NIRS wavelengths
    wavelengths = np.array([690, 750, 780, 800, 830, 850])
    exs, citation = get_extinctions(wavelengths, which_spectrum=0)
    
    print("Extinction Coefficients Test")
    print("=" * 70)
    print(f"\nUsing: {citation[:80]}...")
    print(f"\nWavelengths (nm): {wavelengths}")
    print(f"\nExtinction coefficients [cm-1/(moles/liter)]:")
    print(f"{'Wavelength':<12} {'HbO':<12} {'Hb':<12} {'H2O':<12} {'Lipid':<12} {'AA3':<12}")
    print("-" * 70)
    for i, wl in enumerate(wavelengths):
        print(f"{wl:<12.1f} {exs[i,0]:<12.2f} {exs[i,1]:<12.2f} {exs[i,2]:<12.6f} "
              f"{exs[i,3]:<12.6f} {exs[i,4]:<12.6f}")
