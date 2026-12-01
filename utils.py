"""
Helper functions: log-axis formatting, extinction-coefficient parametrisations
for cloud liquid, cloud ice, rain and snow (input mixing ratio in kg/kg, output
extinction coefficient in 1/m), conversion between extinction coefficient and
visibility (m), and journal figure widths.
"""

def set_nice_log_ticks(ax, which='both'):
    import matplotlib.ticker as mticker
    if which in ['both', 'y']:
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs='auto'))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())  # usually minor ticks have no labels
        ax.yaxis.grid(which='minor', linestyle=':', linewidth=0.5)

        # Show main ticks as plain numbers, not in scientific notation
        formatter = mticker.ScalarFormatter(useMathText=False)
        formatter.set_scientific(False)
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)

    if which in ['both', 'x']:
        # Show minor ticks on log scale
        ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs='auto'))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())  # usually minor ticks have no labels
        ax.xaxis.grid(which='minor', linestyle=':', linewidth=0.5)

        # Show main ticks as plain numbers, not in scientific notation
        formatter = mticker.ScalarFormatter(useMathText=False)
        formatter.set_scientific(False)
        formatter.set_useOffset(False)
        ax.xaxis.set_major_formatter(formatter)


def compute_extinction_coefficient_liq(q_l, density=1.2):
    import numpy as np
    N_l = 50 # number concentration in #/cm3  * 1e6  # number concentration in #/m3
    # N_l = 50 * 1e6  # number concentration in #/m3
    e = 0.02
    q_l = q_l * density  # Convert from kg/kg to kg/m3 assuming density of air ~1.2 kg/m3
    q_l = q_l * 1.e3  # Convert from kg/m3 to g/m3
    b_liq = -np.log(e) / (1.002*1.e3) * (q_l * N_l)**0.6473
    return b_liq

def compute_extinction_coefficient_ice(q_i, density=1.2):
    q_i = q_i * density  # Convert from kg/kg to kg/m3 assuming density of air ~1.2 kg/m3
    q_i = q_i * 1.e3  # Convert from kg/m3 to g/m3
    b_ice = 163.9 * 1.e-3 * q_i
    return b_ice

def compute_extinction_coefficient_rain(q_r, density=1.2):
    q_r = q_r * density  # Convert from kg/kg to kg/m3 assuming density of air ~1.2 kg/m3
    q_r = q_r * 1.e3  # Convert from kg/m3 to g/m3
    b_rain = 5.0 * 1.e-3 * q_r**0.75
    return b_rain

def compute_extinction_coefficient_snow(q_s, density=1.2):
    q_s = q_s * density  # Convert from kg/kg to kg/m3 assuming density of air ~1.2 kg/m3
    q_s = q_s * 1.e3  # Convert from kg/m3 to g/m3
    b_snow = 4.0 * 1.e-3 * q_s**0.78
    return b_snow

def vis_from_extinction_coefficient(extinction_coefficient, contrast_threshold=0.02):
    import numpy as np
    # Convert extinction coefficient to visibility using the formula: vis = -ln eps / b
    # eps is the contrast threshold, typically around 0.02 for human vision
    # b is the extinction coefficient in 1/m, vis will be in meters
    vis = -np.log(contrast_threshold) / extinction_coefficient
    return vis

def extinction_coefficient_from_vis(vis, contrast_threshold=0.02):
    import numpy as np
    # Convert visibility to extinction coefficient using the formula: b = -ln eps / vis
    # eps is the contrast threshold, typically around 0.02 for human vision
    # vis is the visibility in meters, b will be in 1/m
    extinction_coefficient = -np.log(contrast_threshold) / vis
    return extinction_coefficient

def get_figure_width(kind='double', unit='inch'):
    if kind=='double':
        mm = 190
    elif kind=='single':
        mm = 90
    elif kind=='1.5':
        mm = 140
    else:
        print('Unknown figure kind')
        return None

    if unit=='inch':
        return mm / 25.4 
    else:
        return mm

