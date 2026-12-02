"""
Function library used by 5_evaluate_forecasts.py: TAF parsing, verification
metrics (POD, FAR, bias, CSI, ETS, Brier score, SEEPS) and plotting.

Maintainer: L.L. Donati - lorenzo.luca.donati@misu.su.se
Paper: "A user-oriented approach to improving visibility forecasts over the Arctic Ocean"
by L. Schulte, L.L. Donati, V. Lopez Garcia, L. Magnusson, N. Juuso, G. Svensson, I.M. Brooks
"""

#%% Imports
import re
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from metar_taf_parser.parser.parser import TAFParser
from sklearn.calibration import calibration_curve
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

#%% Publication style
# Font-size hierarchy used by every figure: titles 10 pt, legends 8 pt, everything else 9 pt.
# Figure widths (mm) used for the journal layout.
MM = 1 / 25.4
FULL_WIDTH_MM = 190
MID_WIDTH_MM = 140
HALF_WIDTH_MM = 90

# Publication typography: all font sizes in points (pt).
FONT_BASE = 8
FONT_TITLE = 8
FONT_PANEL_LABEL = 8
FONT_AXIS_LABEL = 7
FONT_TICK = 7
FONT_LEGEND = 8
FONT_BIAS_LABEL = 7

# Line widths in points.
BIAS_LINEWIDTH = 0.45
INSET_BIAS_LINEWIDTH = 0.35


def set_paper_style():
    """Seaborn 'paper' context + whitegrid, then enforce the font-size hierarchy."""
    sns.set_context("paper")
    sns.set_style("whitegrid")
    plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": FONT_BASE,
    "axes.titlesize": FONT_TITLE,
    "axes.labelsize": FONT_AXIS_LABEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "legend.title_fontsize": FONT_LEGEND,
    "figure.titlesize": FONT_TITLE,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

set_paper_style()

#%% Functions
def TAF_parser(taf_string, debug=False):
    """
    Parses a raw TAF string into a structured TAF object.

    Parameters
    ----------
    taf_string : str
        The raw TAF text (e.g., 'TAF EBBR 121130Z...').
    debug : bool
        Whether to print debugging info or not.

    Returns
    -------
    taf : metar_taf_parser.model.taf.Taf
        A structured TAF object containing visibility and trend information.
    """
    clean_taf = taf_string.strip()
    # Remove line breaks and pressure groups (e.g. 'QNH 1011'): the parser
    # otherwise reads the QNH value as a visibility in the preceding trend.
    clean_taf = re.sub(r'\s+', ' ', clean_taf)
    clean_taf = re.sub(r'\bQNH\s?\d{4}\b', '', clean_taf)
    if not clean_taf.startswith('TAF'):
        clean_taf = 'TAF ' + clean_taf
    
    taf = TAFParser().parse(clean_taf)

    if debug:
        # Trends (TEMPO, BECMG, etc.)
        base_vis = taf.visibility.distance  # in meters
        print("Base visibility:", base_vis)
        for trend in taf.trends:
            trend_type = trend.type.name  # TEMPO, BECMG, etc.
            trend_vis = trend.visibility.distance if trend.visibility else None
            start_hour = trend.validity.start_hour
            end_hour = trend.validity.end_hour
            print(f"{trend_type}: {trend_vis}, from {start_hour:02d}:00 to {end_hour:02d}:00")
    return taf

def df_TAF_gen(taf_table, time_vec, debug):
    """
    Generates a DataFrame of TAF visibility data by parsing TAF strings and extracting
    base visibility, BECMG trends (with linear interpolation), and TEMPO/PROB variations.

    Parameters
    ----------
    taf_table : pd.DataFrame
        DataFrame containing 'TAF Oden' column (raw TAF strings) and 'Date' column 
        (in format 'M/D/YYYY', e.g., '8/17/2025').
    time_vec : pd.DatetimeIndex
        The time index for the output DataFrame (hourly or sub-hourly timestamps).
    debug : bool
        Whether to print debugging info or not.

    Returns
    -------
    df : pd.DataFrame
        DataFrame indexed by time_vec with columns:
        - 'base': Base visibility from TAF (km)
        - 'tempo': TEMPO trend visibility (km)
        - 'becmg': BECMG trend visibility (km)
        - 'prob30': PROB30 trend visibility (km)
        - 'prob40': PROB40 trend visibility (km)
        - 'main_vis': Primary visibility scenario (base with BECMG interpolation applied)
        - 'is_valid': Boolean indicating if a TAF was active at that time

    Notes
    -----
    - BECMG trends are interpolated linearly from current to target visibility.
    - TEMPO and PROB trends are assigned as-is (no interpolation).
    - Visibility values are in kilometers (km).
    - Missing or invalid TAF strings are skipped with error logging.
    """
    columns = [
        'base','tempo','becmg',"prob30","prob40",
        "main_vis",
        "is_valid",
        "is_valid_first_half",
        "is_valid_second_half"
    ]
    df = pd.DataFrame(np.nan, index=time_vec, columns=columns)
    df['is_valid'] = False 
    df['is_valid_first_half'] = False
    df['is_valid_second_half'] = False

    for idx, row in taf_table.iterrows():
        try:
            raw_taf = str(row['TAF Oden'])
            if 'nan' in raw_taf.lower() or len(raw_taf) < 10: 
                continue 
            
            # safe date & time handling
            taf_date = pd.to_datetime(row['Date']).normalize() 
            taf = TAF_parser(raw_taf,debug)
            taf_start = taf_date + pd.Timedelta(hours=taf.validity.start_hour)
            taf_end = taf_date + pd.Timedelta(hours=taf.validity.end_hour)
            if taf_end <= taf_start:
                taf_end += pd.Timedelta(days=1)

            # Set validity mask
            df.loc[taf_start:taf_end, 'is_valid'] = True

           # Calculate duration in discrete hours or integer offset
            taf_duration = taf_end - taf_start

            # Midpoint rounded down to the nearest hour
            half_seconds = taf_duration.total_seconds() // 2  # // to ensure non overlapping halves
            midpoint = taf_start + pd.Timedelta(seconds=half_seconds)

            # Half-open intervals avoid boundary double-counting
            # First half: [taf_start, midpoint) -> incl start, excl midpoint
            df.loc[(df.index >= taf_start) & (df.index < midpoint), 'is_valid_first_half'] = True
            # Second half: [midpoint, taf_end] -> incl midpoint, incl end
            df.loc[(df.index >= midpoint) & (df.index <= taf_end), 'is_valid_second_half'] = True

            def parse_vis_dist(dist_str):

                # Handle "9999" (10km+) or "CAVOK" strings specifically
                if dist_str == "> 10km":
                    num_part = 10000
                else:
                    # Remove non-numeric except decimal points
                    num_part = ''.join(c for c in dist_str if c.isdigit() or c == '.')
                    
                return float(num_part)

            base_viz = parse_vis_dist(taf.visibility.distance)/1000
            
            df.loc[taf_start:taf_end, 'base'] = base_viz
            df.loc[taf_start:taf_end, 'main_vis'] = base_viz

            # HAndle trends
            for trend in taf.trends:
                start_t = taf_date + pd.Timedelta(hours=trend.validity.start_hour) 
                end_t = taf_date + pd.Timedelta(hours=trend.validity.end_hour)
                if end_t <= start_t: end_t += pd.Timedelta(days=1)
                
                t_vis = parse_vis_dist(trend.visibility.distance)/1000 if trend.visibility else None

                if trend.type.name == 'BECMG' and t_vis is not None:
                    # 1. Get the current visibility right BEFORE this trend starts
                    v_start = df.loc[:start_t, 'main_vis'].ffill().iloc[-1]
                    
                    if pd.isna(v_start): 
                        v_start = base_viz

                    # 2. Identify the range
                    target_indices = df.loc[start_t:end_t].index
                    
                    if len(target_indices) > 1:
                        # Create the linear transition
                        ramp = np.linspace(v_start, t_vis, len(target_indices))
                        df.loc[target_indices, 'main_vis'] = ramp
                    else:
                        # If the window is too small for the time_vec resolution, jupm to target
                        df.at[start_t, 'main_vis'] = t_vis
                    
                    # Update the state for the remainder of the TAF 
                    # so the NEXT trend starts from this new height
                    df.loc[end_t:taf_end, 'main_vis'] = t_vis

                elif trend.type.name in ['TEMPO', 'PROB'] and t_vis is not None:
                    # The parser labels PROB30/PROB40 groups as 'PROB' and stores
                    # the probability separately (trend.probability = 30 or 40).
                    col = 'tempo' if trend.type.name == 'TEMPO' else f'prob{trend.probability}'
                    df.loc[start_t:end_t, col] = t_vis
        except Exception as e:
            print(f"Error parsing row {idx}: {e}")
            continue
    return df

def assign_event_probabilities(df, fog_thresh, higher_than_fog_thresh):
    """
    Maps TAF categorical trends to numerical event probabilities $P(\text{Vis} >< fog_{thresh})$.
    Priority follows: Main (100%) > PROB40 (40%) > PROB30 (30%) > TEMPO (10%).
    Useful if a probability-based approach is used instead of strict categorical bins and best/worst/base
    visibility scenarios.

    Parameters
    ----------
    df : pd.DataFrame
        TAF DataFrame with scenario columns.
    fog_thresh : float 
        The visibility threshold (km) defining the "event" (e.g., fog), by default 1.0.
    higher_than_fog_thresh : bool
        If True, the "event" is defined as visibility > fog_thresh (opportunity). 
        If False, the "event" is defined as visibility <= fog_thresh (hazard), by default False.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with the 'p_event' column added.
    """

    # Initialize based on the Main Scenario
    if higher_than_fog_thresh:
        # Event is "Clear": Probability is 1.0 if main > threshold, else 0.0
        df['p_event'] = (df['main_scenario'] > fog_thresh).astype(float)
    else:
        # Event is "Fog": Probability is 1.0 if main <= threshold, else 0.0
        df['p_event'] = (df['main_scenario'] <= fog_thresh).astype(float)

    # Process Trends (TEMPO, PROB30, PROB40)
    for col, weight in [('tempo', 0.1), ('prob30', 0.3), ('prob40', 0.4)]:
        mask_trend_exists = df[col].notna()
        
        if higher_than_fog_thresh:
            mask_trend_is_clear = df[col] > fog_thresh
            mask_trend_is_fog = df[col] <= fog_thresh
            
            # If main was Fog (prob 0) but trend is Clear, ADD probability
            df.loc[mask_trend_exists & mask_trend_is_clear & (df['main_scenario'] <= fog_thresh), 'p_event'] += weight
            # If main was Clear (prob 1) but trend is Fog, SUBTRACT probability
            df.loc[mask_trend_exists & mask_trend_is_fog & (df['main_scenario'] > fog_thresh), 'p_event'] -= weight
            
        else:
            mask_trend_is_fog = df[col] <= fog_thresh
            mask_trend_is_clear = df[col] > fog_thresh
            
            # If main was Clear (prob 0) but trend is Fog, ADD probability
            df.loc[mask_trend_exists & mask_trend_is_fog & (df['main_scenario'] > fog_thresh), 'p_event'] += weight
            # If main was Fog (prob 1) but trend is Clear, SUBTRACT probability
            df.loc[mask_trend_exists & mask_trend_is_clear & (df['main_scenario'] <= fog_thresh), 'p_event'] -= weight

    # Ensure probabilities stay within [0, 1]
    df['p_event'] = df['p_event'].clip(0.0, 1.0)
    
    # Invalidate where no TAF exists
    df.loc[df['is_valid'] == False, 'p_event'] = np.nan
    return df

def calculate_scenarios(df):
    """
    Computes the deterministic 'Main' scenario and the probabilistic 'Best/Worst' 
    visibility bounds based on all available TAF trends (TEMPO, PROB).

    Parameters
    ----------
    df : pd.DataFrame
        TAF DataFrame containing 'main_vis', 'tempo', and 'prob' columns.

    Returns
    -------
    df : pd.DataFrame
        Updated DataFrame with 'worst_vis', 'best_vis', and 'main_scenario'.
    """
    comparison_cols = ['main_vis', 'tempo', 'prob30', 'prob40']
    df['worst_vis'] = df[comparison_cols].min(axis=1)
    df['best_vis'] = df[comparison_cols].max(axis=1)
    df['main_scenario'] = df['main_vis']
    return df

def get_metrics(forecast_bool, obs_bool):
    """
    Calculates standard binary verification metrics based on a $2 \times 2$ 
    contingency table.

    Metrics calculated:
    - $POD = \frac{a}{a+c}$
    - $FAR = \frac{b}{a+b}$
    - $Bias = \frac{a+b}{a+c}$
    - $CSI = \frac{a}{a+b+c}$

    Parameters
    ----------
    forecast_bool : pd.Series (bool)
        Boolean series indicating if the event was predicted.
    obs_bool : pd.Series (bool)
        Boolean series indicating if the event was observed.

    Returns
    -------
    metrics : dict
        Dictionary containing POD, FAR, Bias, CSI, Hits, and Misses.
    """
    # Ensure inputs are pandas Series
    f = pd.Series(forecast_bool)
    o = pd.Series(obs_bool)

    # Convert to boolean, treating NaN as False
    valid = (~f.isna()) & (~o.isna())

    f_bin = f[valid].astype(bool)
    o_bin = o[valid].astype(bool)

    a = (f_bin & o_bin).sum()    # Hit
    b = (f_bin & ~o_bin).sum()   # False Alarm
    c = (~f_bin & o_bin).sum()   # Miss
    d = (~f_bin & ~o_bin).sum()  # Correct Negative
    
    pod = a / (a + c) if (a + c) > 0 else np.nan
    far = b / (a + b) if (a + b) > 0 else np.nan
    bias = (a + b) / (a + c) if (a + c) > 0 else np.nan
    csi = a / (a + b + c) if (a + b + c) > 0 else np.nan
    
    return {"POD": pod, "FAR": far, "Bias": bias, "CSI": csi, "Hits": a, "Misses": c, "False alarms": b, "Correct negatives" : d}

def compute_all_metrics(truth, event_library):
    """
    Computes standard binary verification metrics for all forecasts in the event library.

    Parameters
    ----------
    truth : pd.Series (bool)
        Boolean series indicating observed events.
    event_library : dict
        Dictionary mapping forecast names to boolean event series.
        { 'ModelName': pd.Series(bool), ... }

    Returns
    -------
    metrics_df : pd.DataFrame
        DataFrame with models/forecasters as rows and metrics (POD, FAR, Bias, CSI, Hits, Misses) 
        as columns.
    """
    all_metrics = {}
    for name, event_series in event_library.items():
        all_metrics[name] = get_metrics(event_series, truth)
    
    return pd.DataFrame(all_metrics).T

def get_evaluation_library(model_dict, obs_series, fog_thresh, higher_than_fog_thresh):
    """
    Creates a standardized library of boolean event series for all models.

    Parameters
    ----------
    model_dict : dict
        Dictionary mapping model names to visibility series { 'Name': pd.Series(vis_km) }.
    obs_series : pd.Series
        Observed visibility time series (km).
    fog_thresh : float 
        Visibility threshold for defining fog event (km), by default 1.0.
        Event occurs when visibility < fog_thresh.
    higher_than_fog_thresh : bool
        If True, the "event" is defined as visibility > fog_thresh (opportunity). 
        If False, the "event" is defined as visibility <= fog_thresh (hazard), by default False.

    Returns
    -------
    truth : pd.Series (bool)
        Boolean series indicating observed fog events.
    event_library : dict
        Dictionary mapping forecast names to boolean event series.
        { 'Forecaster': pd.Series(bool), 'ModelName': pd.Series(bool), ... }
    """
    # 1. Start with the observations (Truth)
    if higher_than_fog_thresh:
        truth = (obs_series > fog_thresh)
    else:
        truth = (obs_series <= fog_thresh)
    
    # 2. Build the Event Library
    event_library = {}
    
    # 3. Add all numerical models
    for name, vis_series in model_dict.items():
        if higher_than_fog_thresh:
            event_library[name] = (vis_series > fog_thresh)
        else:
            event_library[name] = (vis_series <= fog_thresh)
        
    return truth, event_library

def calculate_stacked_probabilities(df):
    """
    Groups TAF scenarios and trends into discrete visibility bins to create 
    a "Forecaster Ensemble" probability distribution.

    Parameters
    ----------
    df : pd.DataFrame
        TAF DataFrame containing 'main_scenario', 'tempo', 'prob30', 'prob40', 
        and 'is_valid' columns.

    Returns
    -------
    prob_df : pd.DataFrame
        DataFrame indexed by time with columns for each visibility bin.
        Each cell contains a probability (0.0 to 1.0) representing the likelihood 
        of visibility falling within that bin, based on TAF scenarios and trends.
        
    Notes
    -----
    - Main scenario receives a base probability of 1.0.
    - TEMPO trends add 0.1 probability weight.
    - PROB30 trends add 0.3 probability weight.
    - PROB40 trends add 0.4 probability weight.
    - Probabilities are clipped to [0, 1] range.
    - Invalid TAF periods are skipped (is_valid == False).
    """
    bins = [0, 0.15, 0.35, 0.6, 0.8, 1.5, 3.0, 5.0, 10.0]
    bin_names = ['<150m', '150-350m', '350-600m', '600-800m', '0.8-1.5km', '1.5-3km', '3-5km', '5-10km']
    prob_df = pd.DataFrame(0.0, index=df.index, columns=bin_names)
    
    for i, row in df.iterrows():
        if not row['is_valid']: continue
        main_val = row['main_scenario']
        main_bin_idx = np.digitize(main_val, bins) - 1
        main_exists = 0 <= main_bin_idx < len(bin_names)
        if main_exists: prob_df.at[i, bin_names[main_bin_idx]] = 1.0
            
        for col, weight in [('tempo', 0.1), ('prob30', 0.3), ('prob40', 0.4)]:
            val = row[col]
            if pd.notna(val):
                trend_bin_idx = np.digitize(val, bins) - 1
                if 0 <= trend_bin_idx < len(bin_names):
                    prob_df.at[i, bin_names[trend_bin_idx]] += weight
                    if main_exists: prob_df.at[i, bin_names[main_bin_idx]] -= weight
                    
    return prob_df.clip(lower=0, upper=1)

def compute_brier_score(f, o):
    """
    Computes the Brier Score, a measure of forecast probability accuracy.
    
    The Brier Score is the mean squared difference between forecasted probabilities 
    and observed binary outcomes. Lower values indicate better calibration.
    
    Parameters
    ----------
    f : pd.Series
        Forecasted probabilities (0.0 to 1.0).
    o : pd.Series
        Observed binary events (0 or 1).
    
    Returns
    -------
    brier_score : float
        Mean squared error between forecasts and observations.
    """
    # Ensure no NaNs from your masks interfere
    valid_mask = f.notna() & o.notna()

    return ((f[valid_mask] - o[valid_mask])**2).mean()


def calculate_ets(a, b, c, d):
    """
    Calculates the Equitable Threat Score (ETS).
    
    Parameters:
    -----------
    a : int/float
        Hits
    b : int/float
        False Alarms
    c : int/float
        Misses
    d : int/float
        Correct Negatives
    
    Returns:
    -----------
    ets : float 
        ETS value (range -1/3 to 1. 1 is perfect, 0 is no skill).
    """
    
    n = a + b + c + d
    
    # 1. Calculate hits expected by chance (a_ref)
    # (Total Forecast Yes * Total Observed Yes) / Total Events
    a_ref = float((a + b) * (a + c)) / n
    
    # 2. Calculate ETS
    numerator = a - a_ref
    denominator = a + b + c - a_ref
    
    # Extreme case handling
    if denominator == 0:
        return np.nan
        
    ets = numerator / denominator
    
    return ets


def compute_seeps_visibility(obs, forecasts, thresholds_km = (0.8, 5.0),  climatology_obs = None):
    """
    Comptue a three-category SEEPS score for visibility.

    Visibility categories
    ---------------------
    Category 1 : V <= threshold_1
    Category 2 : threshold_1 < V <= threshold_2
    Category 3 : V > threshold_2

    Parameters
    ----------
    obs : pd.Series
        Observed visibility in km.

    forecasts : dict[str, pd.Series]
        Dictionary containing deterministic visibility forecasts in km.

    thresholds_km : tuple(float, float), optional
        Lower and upper visibility thresholds in km.
        Default is (0.8, 2.0).

    climatology_obs : pd.Series, optional
        Observations used to estimate the climatological probabilities
        p1, p2 and p3 entering the SEEPS scoring matrix as in Rodwell et al.'s paper.

        If None, "obs" itself is used.

        For comparisons between multiple verification periods, it is
        preferable to pass the SAME climatology_obs to all calls so that
        every period uses the same SEEPS scoring matrix.

    Returns
    -------
    results : pd.DataFrame
        One row per forecast, with columns:
        - SEEPS_error
        - SEEPS_skill
        - N
        - p1
        - p2
        - p3
    score_matrix : np.ndarray, shape (3, 3)
        SEEPS error matrix. Rows correspond to forecast categories and
        columns to observed categories.
    category_probabilities : pd.Series
        Climatological probabilities p1,p2 and p3.
    """

    # Converts obs to pandas series
    if not isinstance(obs, pd.Series):
        obs = pd.Series(obs)
    if climatology_obs is None:
        climatology_obs = obs.dropna().astype(float)

    # Get and check thresholds
    thresh_1, thresh_2 = thresholds_km
    if thresh_1>=thresh_2:
        raise ValueError(f"Expected threshold_1 < threshold_2, received {thresh_1} >= {thresh_2}.")

    # Estimate climatological category probabilities OVER THE ENTIRE PERIOD
    p1 = np.mean(climatology_obs <= thresh_1)
    p2 = np.mean((climatology_obs > thresh_1) & (climatology_obs <= thresh_2))
    p3 = np.mean(climatology_obs > thresh_2)

    probabilities = pd.Series(
        {
            "p1": p1,
            "p2": p2,
            "p3": p3,
        },
        name="climatological_probability",
    )

    # Eq. (15) from Rodwell et al. contains 1/p1, 1/(1-p1), 1/p3, 1/(1-p3).
    # So add check for matrix singularity
    if min(p1, p3, 1.0 - p1, 1.0 - p3) < 0.05:
        print("One SEEPS climatological probability is close to a ")
        print("singular limit. Off-diagonal penalties may become very large. ")
        print(f"p1={p1:.3f}, p2={p2:.3f}, p3={p3:.3f}")

    # Then compute score matrix itself
    # Rows    -> forecast category
    # Columns -> observed category
    score_matrix = 0.5 * np.array(
        [
            [
                0.0,
                1.0 / (1.0 - p1),
                1.0 / p3 + 1.0 / (1.0 - p1),
            ],
            [
                1.0 / p1,
                0.0,
                1.0 / p3,
            ],
            [
                1.0 / p1 + 1.0 / (1.0 - p3),
                1.0 / (1.0 - p3),
                0.0,
            ],
        ],  # it's a cost-error (or "penalty") matrix
        dtype=float,
    )

    # Internal category mapping
    #     0 -> low visibility
    #     1 -> intermediate visibility
    #     2 -> high visibility
    def visibility_category(values):
        return np.select(
            [
                values <= thresh_1,
                (values > thresh_1) & (values <= thresh_2),
                values > thresh_2,
            ],
            [
                0,
                1,
                2,
            ],
            default=-1,
        ).astype(int)

    # Actual scoritng of the different forecasts
    results = {}
    for model_name, forecast in forecasts.items():
        if not isinstance(forecast, pd.Series):
            forecast = pd.Series(forecast, index=obs.index)

        # Explicit timestamp alignment
        comparison = pd.concat(
            [
                obs.rename("obs"),  # change names for columns in the resulting dataframe
                forecast.rename("forecast"),
            ],
            axis=1, # match by putting them side by side in two columns, matching indices
            join="inner",
        ).dropna()  # 2-column DataFrame containing (valid) temporally-matched forecast-observation pairs

        n_valid = len(comparison)

        obs_category = visibility_category(comparison["obs"].values)
        forecast_category = visibility_category(comparison["forecast"].values)

        # score_matrix.shape       = (3, 3)
        # forecast_category.shape  = (N,)
        # obs_category.shape      = (N,)
        # individual_errors.shape  = (N,)
        individual_errors = score_matrix[
            forecast_category,
            obs_category,
        ]  # for every N verification time, advanced indexing gives one element of the 3x3 SEEPS matrix

        seeps_error = np.mean(individual_errors)
        seeps_skill = 1.0 - seeps_error

        results[model_name] = {
            "SEEPS_error": seeps_error,
            "SEEPS_skill": seeps_skill,
            "N": n_valid,
            "p1": p1,
            "p2": p2,
            "p3": p3,
        }

    results = pd.DataFrame.from_dict(results, orient="index")

    return results, score_matrix, probabilities

def plot_metrics_summary(metrics_df):
    """
    Visualizes verification metrics as two subplots: ratios and absolute counts.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        DataFrame output from compute_all_metrics with models as rows and 
        metrics (POD, FAR, CSI, Bias, Hits, Misses) as columns.

    Returns
    -------
    fig1 : matplotlib.figure.Figure
        Figure containing bar plot of POD, FAR, CSI, and Bias (0-1 scale).
    fig2 : matplotlib.figure.Figure
        Figure containing bar plot of absolute hit, miss,false alarms and correct negatives counts.
    """
    # 1. Plot ratios (POD, FAR, CSI, Bias)
    ratios = metrics_df[['POD', 'FAR', 'CSI', 'Bias']]
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ratios.plot(kind='bar', ax=ax1, rot=0, edgecolor='black', alpha=0.8)
    ax1.set_ylim(0, 1.2) # Bias might go > 1, so 1.2 is a safe cap
    ax1.set_title('Performance Ratios (POD, FAR, CSI)')
    ax1.grid(axis='y', linestyle=':', alpha=0.6)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha='right')
    
    # 2. Plot absolute counts (Hits, Misses)
    counts = metrics_df[['Hits', 'Misses','False alarms','Correct negatives']]
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    counts.plot(kind='bar', ax=ax2, rot=0, edgecolor='black', alpha=0.8,width=0.8)
    ax2.set_title('Absolute Frequency (Hits vs Misses)')
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha='right')
    
    # Add value labels on bars
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%.0f')
    return fig1, fig2

def plot_vis_summary(df, series_dict, fog_thresh, start_date=None, end_date=None, 
                     y_lim=(0.01, 10), show_taf_uncertainty=True, show_fog_threshold=True):
    """
    Plots a log-scale time series comparison of visibility series (flexible, modular).

    Parameters
    ----------
    df : pd.DataFrame
        TAF DataFrame containing 'worst_vis', 'best_vis', 'main_scenario', and 'is_valid' columns.
    series_dict : dict
        Dictionary mapping series names to tuples of (pd.Series, color, linestyle, linewidth, marker).
        Example: {
            'Observations': (vis_obs, 'crimson', '-', 2, None),
            'IFS Model': (vis_mod1, 'blue', '--', 1.5, None),
        }
    fog_thresh : float
        Visibility threshold for fog definition (km).
    start_date : str or pd.Timestamp, optional
        Start date for the plot window. If None, uses full time range.
    end_date : str or pd.Timestamp, optional
        End date for the plot window. If None, uses full time range.
    y_lim : tuple, optional
        Y-axis limits (min, max). Default is (0.04, 15).
    show_taf_uncertainty : bool, optional
        Whether to show TAF uncertainty band. Default is True.
    show_fog_threshold : bool, optional
        Whether to show fog threshold line. Default is True.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the log-scale visibility comparison plot.
    ax : matplotlib.axes.Axes
        Axes object for further customization.
    """
    fig, ax = plt.subplots(figsize=(21, 7))
    
    # Time window selection
    if start_date and end_date:
        plot_df = df.loc[start_date:end_date]
    else:
        plot_df = df
    
    # Plot TAF uncertainty band
    if show_taf_uncertainty and 'worst_vis' in df.columns and 'best_vis' in df.columns:
        ax.fill_between(plot_df.index, plot_df['worst_vis'], plot_df['best_vis'], 
                        color='lightgray', alpha=0.5, label='TAF Uncertainty (TEMPO/PROB)')
    
    # Plot main scenario
    if 'main_scenario' in df.columns:
        ax.plot(plot_df.index, plot_df['main_scenario'], color='black', linewidth=1.2, 
                label='TAF Main (Base/BECMG)')
    
    # Plot each series from series_dict
    for series_name, (series, color, linestyle, linewidth, marker) in series_dict.items():
        aligned_series = series.reindex(df.index, method='nearest')
        plot_series = aligned_series.loc[plot_df.index]
        ax.plot(plot_df.index, plot_series, color=color, linestyle=linestyle, 
                linewidth=linewidth, label=series_name, marker=marker)
    
    # Formatting
    ax.set_yscale('log')
    ax.set_ylim(*y_lim)
    y_ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([str(t) for t in y_ticks])
    
    if show_fog_threshold:
        ax.axhline(y=fog_thresh, color='red', linestyle=':', alpha=0.5, label='Fog Threshold (0.8 km)')
    
    ax.set_ylabel('Visibility [km] (Log Scale)')
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
    
    # Highlight invalid TAF periods
    if 'is_valid' in df.columns:
        ax.fill_between(plot_df.index, 0, 1, where=~plot_df['is_valid'], 
                        color='yellow', alpha=0.1, transform=ax.get_xaxis_transform(), label='No TAF')

    ax.legend(loc='lower right', frameon=True, ncol=2)
    plt.tight_layout()
    return fig, ax

def plot_reliability_diagram(prob_forecast, obs_binary, n_bins=10):
    """
    Plots a reliability diagram showing forecast calibration.
    
    Compares forecasted probabilities against observed frequencies binned into 
    discrete probability intervals. Perfect calibration lies on the diagonal.

    Parameters
    ----------
    prob_forecast : pd.Series
        Forecasted probabilities (0.0 to 1.0).
    obs_binary : pd.Series
        Observed binary events (0 or 1).
    n_bins : int 
        Number of probability bins for calibration analysis, by default 10.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the reliability diagram.
    ax : matplotlib.axes.Axes
        Axes object for further customization.
    """
    # prob_forecast: 0.0 to 1.0 (Ens_Prob)
    # obs_binary: 0 or 1 (obs_event)
    
    # Remove NaNs
    valid = prob_forecast.notna() & obs_binary.notna()
    y_true = obs_binary[valid]
    y_prob = prob_forecast[valid]
    
    # Calculate calibration
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    ax.plot(prob_pred, prob_true, "s-", label="Ensemble")
    
    ax.set_xlabel("Forecasted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title("Reliability Diagram")
    ax.legend()
    plt.grid(True)
    return fig,ax

def plot_talagrand_histogram(ens_data, obs_data):
    """
    Plots a Talagrand (rank) histogram to assess ensemble calibration.
    
    The Talagrand histogram shows how often observations fall within the range 
    of ensemble members. A perfectly calibrated ensemble produces a flat histogram.
    Bias toward low ranks indicates overconfidence; bias toward high ranks 
    indicates the ensemble is too dispersed.

    Parameters
    ----------
    ens_data : xarray.DataArray
        Ensemble visibility data with dimensions (time, member).
        Each 'member' represents an individual ensemble member.
    obs_data : pd.Series
        Observed visibility time series (km), indexed by datetime.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the rank histogram.
    ax : matplotlib.axes.Axes
        Axes object for further customization.
        
    Notes
    -----
    The rank is defined as the number of ensemble members with values less than 
    the observation. A uniform distribution across all ranks indicates good calibration.
    """

    # 1. Find the intersection of timestamps where both have valid data
    ens_times = ens_data.time.to_index()
    obs_times = obs_data.dropna().index
    common_time = ens_times.intersection(obs_times)

    if len(common_time) == 0:
        print("Error: No overlapping timestamps found between ensemble and observations.")
        return

    # 2. Subset both to the common timestamps
    ens_subset = ens_data.sel(time=common_time)
    obs_subset = obs_data.loc[common_time].values  # Convert to numpy for broadcasting

    # 3. Vectorized Rank Calculation
    # Compare the observation (time, 1) to the ensemble (time, member)
    # Sum across the 'member' dimension yields the rank for each time step
    ranks = (ens_subset < obs_subset[:, np.newaxis]).sum(dim='member').values

    # 4. Plotting
    n_members = len(ens_data.member)
    fig, ax = plt.subplots(figsize=(HALF_WIDTH_MM * MM, 2.7))   # half page width (90 mm)

    # Bins for each possible rank (0 to n_members)
    ax.hist(ranks, bins=np.arange(n_members + 2) - 0.5,
            density=True, edgecolor='white', linewidth=0.3, color="darkgreen", zorder=3)

    # The "ideal" line for a  calibrated ensemble
    ax.axhline(1 / (n_members + 1), color='#C8553D', linestyle='--', lw=1.2,
               label='Uniform distribution', zorder=4)

    ax.set_xlabel('Rank (no. of members with visibility < observed)')
    ax.set_ylabel('Relative frequency')
    # ax.set_title(f'Talagrand Diagram (Rank Histogram)\nN = {n_members} members', fontweight='bold')
    ax.set_xticks(range(0, n_members + 1, max(1, n_members // 10)))
    ax.set_xlim(-0.5 - 0.5, n_members + 0.5 + 0.5)
    ax.legend(frameon=True, loc='upper right')
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis='both', which='major', labelsize=FONT_TICK, length=2.5, width=0.6,
            pad=1.5, color='0.3', direction='out', bottom=True, left=True)   # seaborn style hides ticks by default
                    
    fig.tight_layout()

    return fig, ax

def plot_seeps_skill(skill_table, thresholds_km=(0.8, 2.0), model_style_map=None, 
                     constant_models=None, highlight_period="Entire Cruise", periods_to_plot=None):
    """
    Plot multi-model SEEPS skill scores across verification periods.

    Parameters
    ----------
    skill_table : pd.DataFrame
        Rows are verification periods and columns are forecast/model names.
        Values are SEEPS skill scores.

    thresholds_km : tuple(float, float), optional
        Visibility category thresholds in km.

    model_style_map : dict, optional
        Mapping ``model_name -> matplotlib color``.

    constant_models : iterable[str], optional
        Names of constant-category baseline forecasts. These receive
        hatch patterns and black edges so that they are visually distinct
        from the physical forecast systems.

    title : str, optional
        Figure title.

    highlight_period : str or None, optional
        Name of the period to shade in the background.
    
    periods_to_plot : str or None, optional
        Which periods to plot. If None, plot all

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    if not isinstance(skill_table, pd.DataFrame):
        raise TypeError("skill_table must be a pandas DataFrame.")

    if skill_table.empty:
        raise ValueError("skill_table is empty.")

    # Optionally, only plot certain periods
    if periods_to_plot is not None:
        missing_periods = [
            period
            for period in periods_to_plot
            if period not in skill_table.index
        ]
        if missing_periods:
            raise ValueError(
                "Requested periods are not present in skill_table: "
                f"{missing_periods}"
            )
        skill_table = skill_table.loc[periods_to_plot]


    model_style_map = (
        {} if model_style_map is None else model_style_map.copy()
    )
    constant_models = (
        set() if constant_models is None else set(constant_models)
    )
    period_names = list(skill_table.index)
    # Persistence goes last (rightmost bar in every group)
    model_names = ([m for m in skill_table.columns if m != "Persistence"]
                   + [m for m in skill_table.columns if m == "Persistence"])
    n_periods = len(period_names)
    n_models = len(model_names)

    fig, ax = plt.subplots(figsize=(MID_WIDTH_MM * MM, 3.6), layout="constrained")   # 140 mm wide
    # cosmetics
    group_x = np.arange(n_periods)
    total_group_width = 0.82
    bar_width = total_group_width / max(n_models, 1)
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_width
    hatch_cycle = ["///", "\\\\\\", "xx", "..", "++"]
    constant_counter = 0

    # Background highlight for requested period
    if (highlight_period is not None
        and highlight_period in period_names):
        idx = period_names.index(highlight_period)

        ax.axvspan(idx -0.5, idx + 0.5, color="yellow", alpha=0.2, zorder=0)

    [ax.axvline(idx + 0.5, ls="--",lw=0.7,c="k", zorder=1) for idx in range(len(period_names))]
    # Bars
    for model_idx, model_name in enumerate(model_names):
        values = skill_table[model_name].values.astype(float)
        color = model_style_map.get(model_name, None)
        bar_kwargs = {
            "x": group_x + offsets[model_idx],
            "height": values,
            "width": bar_width * 0.92,
            "label": model_name,
            "zorder": 3,
        }
        if color is not None:
            bar_kwargs["color"] = color
        if model_name in constant_models:
            bar_kwargs["edgecolor"] = "black"
            bar_kwargs["linewidth"] = 1.2
            bar_kwargs["hatch"] = hatch_cycle[
                constant_counter % len(hatch_cycle)
            ]
            constant_counter += 1
        ax.bar(**bar_kwargs)

    # Labels and formatting
    ax.axhline(0.0,color="crimson", ls="--", linewidth=1.0, zorder=5,)
    ax.set_xticks(group_x)
    ax.set_xticklabels(period_names, fontsize=FONT_TICK)
    ax.set_ylabel("SEEPS skill score")
    ax.set_xlabel("Evaluation window")

    # Light grey horizontal grid at the y ticks, drawn behind the bars
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis='y', which='major', labelsize=FONT_TICK, length=2.5, width=0.6,
        pad=1.5, color='0.3', direction='out', left=True)   # seaborn style hides ticks by default
                    

    # Legend below the axes; entries read left-to-right, row by row, in the same
    # order as the bars (matplotlib fills legend columns first, so reorder handles).
    handles, labels = ax.get_legend_handles_labels()
    ncol = 5
    nrows = int(np.ceil(len(handles) / ncol))
    order = [r * ncol + c for c in range(ncol) for r in range(nrows) if r * ncol + c < len(handles)]
    fig.legend([handles[k] for k in order], [labels[k] for k in order],
               loc="outside lower center", ncol=ncol, frameon=True,
               handlelength=1.2, columnspacing=1.2)

    return fig, ax


def plot_multi_period_performance_matrix(results_high, results_low, period_names, model_style_map, all_periods=True, insets=True, plot_halves=True, height_in=None, width_mm=None, legend_loc='right', panel_aspect=1.2):
    r"""
    Generates a structured performance diagram matrix in a unified geometric layout,
    comparing verification metrics for high-visibility and low-visibility forecast regimes.

    The plot maps the joint behavior of the Probability of Detection (POD) and the Success
    Ratio (SR, or $1 - \text{FAR}$) onto a Roebber performance diagram. The background space
    is contoured by the Critical Success Index (CSI) defined as:

    $$\text{CSI} = \left( \frac{1}{\text{SR}} + \frac{1}{\text{POD}} - 1 \right)^{-1}$$

    Dashed diagonal lines radiating from the origin indicate the Frequency Bias score ($B = \text{POD}/\text{SR}$).
    Each model configuration or interpretive TAF variant is plotted as a lead-time skill trajectory
    tracking performance evolution from the first half of the forecast window ('1') to the full
    window, and finally to the second half ('2').

    Layout (all_periods=True)
    -------------------------
    The figure is a full-page figure (default 190 mm wide). The 4 x 2 panels are as large
    as the page allows (square by default, see `panel_aspect`); margins are fitted to the measured text extents (no dead space at the top).
    The legend and CSI colourbar go in a column on the right or in a strip at the bottom (`legend_loc`).

    Parameters
    ----------
    results_high : list of dict
        List containing nested evaluation metrics for the high-visibility threshold regime
        (e.g., windows of opportunity where visibility $> 0.8$ km). Each dictionary represents
        a distinct period and must strictly contain the following structural nesting:
        `dict['splits'][split_name]` where `split_name` is 'Full', 'First_Half', or 'Second_Half',
        returning a pandas.DataFrame indexed by model/scenario name with columns ['POD', 'FAR'].
    results_low : list of dict
        List containing nested evaluation metrics for the low-visibility threshold regime
        (e.g., fog events where visibility $\le 0.8$ km). Must mirror the exact structure
        and period sequence of `results_high`.
    period_names : list of str
        Chronological titles or descriptors for each tracking period. The last item in this list
        is assumed to represent the integrated "Entire Cruise" evaluation window.
    model_style_map : dict
        Mapping registry where keys are string identities of the models/TAF interpretive choices
        (matching the DataFrame index names) and values are matplotlib-compatible color strings
        or hex codes.
    all_periods : bool, default=True
        Controls the grid geometry of the generated canvas:
        - If True: Compiles a publication-ready vertical $4 \times 2$ matrix page. Row 0 tracks
          the "Entire Cruise" with reinforced black framing, while rows 1-3 track specific sub-periods.
        - If False: Compiles a compact, horizontal $1 \times 2$ matrix panel containing exclusively
          the integrated "Entire Cruise" summary benchmarks.
    insets : bool, default=True
        Controls whether to plot insets in the subplots or not.
    plot_halves : bool, default=True
        Controls whether to plot 1st/2nd halves for each periods or not (markers "1" and "2")
    height_in : float, optional
        Figure height in inches. Defaults: 9.2 (all_periods) / 3.9. The panel size of the 4 x 2 figure is limited by
        this height (panels are square), so a taller figure gives larger panels.
    width_mm : float, optional
        Figure width in mm (default 190, i.e. `FULL_WIDTH_MM`).
    legend_loc : {'right', 'bottom', 'auto'}, default='right'
        Only for all_periods=True. Where the legend + CSI colourbar go: 'bottom' = strip below the panels
        (colourbar on top of the legend, both centred under the panels; the legend text and the gap
        between the two panel columns are adjusted so that the legend is as wide as the panels),
        'right' = column to the right of the panels, 'auto' = whichever allows the larger panels.
    panel_aspect : float or None, default=1.2
        Only for all_periods=True. Panel width / height. 1.0 = square, 1.2 = slightly wider than tall (as large as the page height allows, the
        block is then centred if the figure is wider). A larger value (e.g. 1.3) makes the panels wider to use more
        of the page width; None fills the full width (panels as wide as possible).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The initialized figure handle containing the formatted performance grid layout.
    plot_axs : numpy.ndarray
        A 2D array of matplotlib.axes.Axes objects containing only the verification plot panels,
        cleared of the trailing dedicated colorbar axis geometry.
    """

    # Compact mode (multi-row figure): fewer repeated labels, smaller symbols, one shared colorbar.
    compact = all_periods
    fig_w_in = (width_mm or FULL_WIDTH_MM) * MM

    # Helper function to handle nans
    # Convert POD/FAR metrics to coordinates on the performance diagram.
    # Undefined metrics are placed on the corresponding boundary so that
    # every evaluated forecast remains visible.
    def metric_row_to_plot_point(row):
        pod = row['POD']
        far = row['FAR']

        pod_plot = 0.0 if pd.isna(pod) else float(pod)
        far_plot = 0.0 if pd.isna(far) else float(far)

        sr_plot = 1.0 - far_plot

        return sr_plot, pod_plot

    # Create markers for different data halves (Assumes get_text_marker is defined)
    my_marker_1 = get_text_marker("1")
    my_marker_2 = get_text_marker("2")

    # Marker shape encodes the forecast group (colour-blind friendly); colours are unchanged.
    def group_marker(name):
        if name == "Persistence":
            return "*"
        if name.startswith("Ens_"):
            return "o"
        if name.startswith("TAF_"):
            return "s"
        return "^"   # IFS, LowLvlMean (deterministic NWP)

    # Setup Data Meshgrids for Background CSI
    x = np.linspace(0.001, 1, 100)
    y = np.linspace(0.001, 1, 100)
    SR_grid, POD_grid = np.meshgrid(x, y)
    CSI = 1 / (1/SR_grid + 1/POD_grid - 1)
    grid_data = (SR_grid, POD_grid, CSI)

    # Dynamically determine rows based on display scope
    n_rows = 4 if all_periods else 1

    if all_periods:
        # Panels are placed by hand later on (physical units, measured text extents), so just create them.
        fig = plt.figure(figsize=(fig_w_in, height_in or 9.2))
        plot_axs = np.array([[fig.add_axes([0.1, 0.1, 0.3, 0.3]) for _ in range(2)] for _ in range(n_rows)])
        cbar_axs = None
    else:
        # A 1x3 configuration preserves identical plot dimensions across both columns
        fig, axs = plt.subplots(n_rows, 3, figsize=(fig_w_in, height_in or 3.9),
                                gridspec_kw={'width_ratios': [1, 1, 0.04]})
        # Force 2D structure for uniform downstream indexing layout matching
        axs = axs.reshape(1, 3)
        plot_axs = axs[:, :2]   # 1x2 array for your performance plots
        cbar_axs = axs[:, 2]    # Length 1 array for the colorbar

    contour_mappable = None

    # Inset axis configurations mapped to row indices
    inset_configs_high = {
        0: {'bounds': [0.08, 0.18, 0.50, 0.56], 'xlim': [0.76, 1.0] if all_periods else [0.76, 0.98], 'ylim': [0.82, 1.025] if all_periods else [0.82, 1.015]},
        1: {'bounds': [0.08, 0.10, 0.70, 0.30], 'xlim': [0.38, 0.64], 'ylim': [0.82, 1.03]},
        2: {'bounds': [0.08, 0.15, 0.5, 0.67], 'xlim': [0.82, 1.01], 'ylim': [0.71, 1.02]},
        3: {'bounds': [0.08, 0.15, 0.45, 0.62], 'xlim': [0.75, 1.01], 'ylim': [0.85, 1.02]}
    }

    inset_configs_low = {
        0: {'bounds': None,                     'xlim': [0,0],         'ylim': [0,0]},
        1: {'bounds': [0.08, 0.15, 0.30, 0.70], 'xlim': [0.84,  1.02],  'ylim': [0.47, 0.75]},
        2: {'bounds': [0.50, 0.20, 0.30, 0.70], 'xlim': [-0.015, 0.235],   'ylim': [-0.015, 0.46]},
        3: {'bounds': None,                     'xlim': [0,0],         'ylim': [0,0]}
    }

    reordered_high = [results_high[-1]] + results_high[:-1]
    reordered_low  = [results_low[-1]] + results_low[:-1]

    if all_periods:
        reordered_periods = [period_names[-1]] + period_names[:-1]
        panel_labels = [['a', 'b'], ['c', 'd'], ['e', 'f'], ['g', 'h']]
    else:
        reordered_periods = [period_names[-1]]
        panel_labels = [['a', 'b']]

    data_sources = [reordered_low, reordered_high]

    # ------------------------------------------------------------------ #
    # Pass 1: panel furniture (background, titles, ticks, labels) - no data yet.
    # Doing this first lets the layout be fitted to the real text sizes before the insets are sized.
    # ------------------------------------------------------------------ #
    for i, p_name in enumerate(reordered_periods):
        for j in range(2):
            ax = plot_axs[i, j]

            if i == 0 and compact:
                for spine in ax.spines.values():
                    spine.set_linewidth(1.2)
                    spine.set_color('black')
                    spine.set_zorder(10)

            contour_mappable = draw_perf_background(ax, grid_data, line_w=BIAS_LINEWIDTH, line_alpha=0.5, contour_alpha=0.2, show_text=True,
                                                    label_top=(i == 0 or not compact), label_right=(j == 1 or not compact),
                                                    label_size=(plt.rcParams['font.size'] - 1) if compact else None)
            draw_hatching(ax, alpha=0.7, borders=True)

            col_suffix = "Windows of opportunity" if j == 1 else "Low visibility events"
            p_letter = panel_labels[i][j]

            # Centered period title above each panel (top row: extra room for the bias labels).
            ax.set_title(p_name, loc="center", pad=15 if i == 0 else 8, fontweight="normal", fontsize=FONT_TITLE)

            # Panel identifier inside the axes, at the upper-left.
            ax.text(0.055, 0.95, f"{p_letter})", transform=ax.transAxes, ha="left", va="top",
                    fontsize=FONT_PANEL_LABEL, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9),
                    zorder=20)

            # Column descriptor above the first row.
            if i == 0:
                ax.annotate(col_suffix, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 29),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=FONT_TITLE, fontweight="bold")

            ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
            ax.grid(True, linestyle=':', alpha=0.4)

    # Explicit ticks on every main panel; numbers only on the bottom row (x) and left column (y).
    for i in range(n_rows):
        for j in range(2):
            ax_ = plot_axs[i, j]
            ax_.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax_.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax_.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax_.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax_.tick_params(axis="both", bottom=True, left=True, labelbottom=(i == n_rows - 1), labelleft=(j == 0),
                            direction="out", length=3.0, width=0.6, labelsize=FONT_TICK)
    for j in range(2):
        plot_axs[-1, j].set_xlabel("Success Ratio (1 - FAR)", fontsize=FONT_AXIS_LABEL)
    if not all_periods:
        plot_axs[0, 0].set_ylabel("Probability of Detection (POD)", fontsize=FONT_AXIS_LABEL)   # 4x2: shared label, added below

    # ------------------------------------------------------------------ #
    # Legend (built from the style map, so that it can be measured before the layout is fitted)
    # ------------------------------------------------------------------ #
    model_entries = []
    for model_name, color in model_style_map.items():
        # low-visibility column naming/colours (the legend sits next to column 0)
        if model_name == "Ens_P20":
            model_name = "Ens_Pessimistic"
        elif model_name == "Ens_P80":
            model_name = "Ens_Optimistic"
        model_entries.append(Line2D([0], [0], color="none", markerfacecolor=color, label=model_name, marker=group_marker(model_name), markeredgecolor='black', markeredgewidth=0.4, markersize=7 if model_name == "Persistence" else 4.5))

    window_entries = [Line2D([0], [0], color='none', marker='o', markerfacecolor='white', markeredgecolor='black', markeredgewidth=0.6, label='Full window metric', markersize=4.5)]
    if plot_halves:
        window_entries.extend([
            Line2D([0], [0], color='none', marker=my_marker_1, markerfacecolor='white', markeredgecolor='black', markeredgewidth=0.5, label='First half window (1)', markersize=7, alpha=1),
            Line2D([0], [0], color='none', marker=my_marker_2, markerfacecolor='white', markeredgecolor='black', markeredgewidth=0.5, label='Second half window (2)', markersize=7, alpha=1),
        ])
    bias_entry = Line2D([0], [0], color='gray', linestyle='--', linewidth=0.8, label='Frequency bias')
    blank = lambda: Line2D([0], [0], color='none', label='')

    def build_legend(variant, fs):
        """(handles, kwargs) of the legend for the given placement variant."""
        if variant == 'right':       # one column
            return (model_entries + window_entries + [bias_entry],
                    dict(ncols=1, fontsize=fs, labelspacing=0.45, borderpad=0.6, handletextpad=0.5,
                         handlelength=1.4, loc='upper left', frameon=True, borderaxespad=0))
        # 'bottom': 4 columns x 4 rows: models in groups of three (one column each), then full/1/2 + bias.
        cols = [model_entries[k:k + 3] for k in range(0, len(model_entries), 3)] + [window_entries + [bias_entry]]
        n_leg_rows = max(len(c) for c in cols)
        handles = [h_ for c in cols for h_ in c + [blank() for _ in range(n_leg_rows - len(c))]]
        return (handles, dict(ncols=len(cols), fontsize=fs, labelspacing=0.3, columnspacing=1.0, handletextpad=0.3,
                              borderpad=0.4, handlelength=1.3, markerscale=0.9, loc='lower center', frameon=True,
                              borderaxespad=0))

    cbar_ax = None
    if compact:
        W, H = fig.get_size_inches()
        rend = fig.canvas.get_renderer()
        dpi = fig.dpi
        pad = 0.03                                                    # inches kept free around everything

        ylab = fig.text(0.0, 0.5, 'Probability of Detection (POD)', rotation=90, ha='left', va='center',
                        fontsize=FONT_AXIS_LABEL)
        ylab_w = ylab.get_window_extent(rend).width / dpi

        def legend_size(variant, fs):
            handles, kw = build_legend(variant, fs)
            tmp = fig.legend(handles=handles, **kw)
            ext = tmp.get_window_extent(rend)
            tmp.remove()
            return ext.width / dpi, ext.height / dpi

        def panel_wh(avail_h, avail_w):
            """Panel (width, height) in inches from the free height / width (aspect = w/h, None = fill the width)."""
            if panel_aspect is None:
                return avail_w / 2, avail_h / n_rows
            ph_ = min(avail_h / n_rows, avail_w / (2 * panel_aspect))
            return panel_aspect * ph_, ph_

        def place(pw_, ph_, ml, mt, gx, gy_eff):
            y_top = H - mt
            for i in range(n_rows):
                y0 = y_top - ph_
                for j in range(2):
                    plot_axs[i, j].set_position([(ml + j * (pw_ + gx)) / W, y0 / H, pw_ / W, ph_ / H])
                y_top = y0 - (gy_eff[i] if i < n_rows - 1 else 0)

        def fit(variant):
            """Square panels as large as the page allows, margins = measured overhang of tick labels, titles, ..."""
            fs = FONT_LEGEND
            leg_w, leg_h = legend_size(variant, fs)
            if variant == 'bottom':
                # the legend must fit the figure width
                while leg_w > W - 2 * pad - 0.1 and fs > 5:
                    fs -= 0.25
                    leg_w, leg_h = legend_size(variant, fs)
                strip_h, side_w = leg_h + 0.50, 0.0                   # below the x label: legend + colourbar (stacked)
            else:
                strip_h, side_w = 0.0, leg_w + 0.30                   # legend column right of the panels
            ml, mr, mt, mb = 0.5, 0.3, 0.6, 0.45
            gx, gy = 0.1, [0.2] * (n_rows - 1)
            for _ in range(3):
                pw_, ph_ = panel_wh(H - mt - mb - strip_h - sum(gy), W - ml - mr - gx - side_w)
                place(pw_, ph_, ml, mt, gx, gy)
                ovh = np.zeros((n_rows, 2, 4))                        # overhang (in) left, right, bottom, top
                for i in range(n_rows):
                    for j in range(2):
                        bb = plot_axs[i, j].get_window_extent(rend)
                        tb = plot_axs[i, j].get_tightbbox(rend)
                        ovh[i, j] = [(bb.x0 - tb.x0) / dpi, (tb.x1 - bb.x1) / dpi,
                                     (bb.y0 - tb.y0) / dpi, (tb.y1 - bb.y1) / dpi]
                ml = pad + ylab_w + 0.04 + ovh[:, 0, 0].max()
                mr = pad + ovh[:, 1, 1].max()
                gx = ovh[:, 0, 1].max() + ovh[:, 1, 0].max() + 0.07
                gy = [ovh[i, :, 2].max() + ovh[i + 1, :, 3].max() + 0.05 for i in range(n_rows - 1)]
                mt = pad + ovh[0, :, 3].max()
                mb = pad + ovh[-1, :, 2].max()
            pw_, ph_ = panel_wh(H - mt - mb - strip_h - sum(gy), W - ml - mr - gx - side_w)
            return dict(variant=variant, s=pw_ * ph_, pw=pw_, ph=ph_, ml=ml, mr=mr, mt=mt, mb=mb, gx=gx, gy=gy, ovh=ovh, fs=fs,
                        leg_w=leg_w, leg_h=leg_h, strip_h=strip_h, side_w=side_w)

        if legend_loc == 'auto':
            fits = [fit('right'), fit('bottom')]
            F = max(fits, key=lambda f: f['s'] + (1e-6 if f['variant'] == 'right' else 0))   # larger panel area; ties -> right
        else:
            F = fit(legend_loc)
        variant, pw_, ph_, ml, mt, mb, gx, ovh = F['variant'], F['pw'], F['ph'], F['ml'], F['mt'], F['mb'], F['gx'], F['ovh']
        leg_w, leg_h = F['leg_w'], F['leg_h']
        if variant == 'bottom':
            # balance legend and panels: shrink the legend text a bit and/or open the gap between the two panel columns
            fs_, span0 = F['fs'], 2 * pw_ + gx
            while leg_w > span0 + 0.30 and fs_ > 6.5:
                fs_ -= 0.25
                leg_w, leg_h = legend_size('bottom', fs_)
            gx += min(max(leg_w - span0, 0.0), 0.30)
            F['fs'] = fs_

        # spare height (if width-limited) goes into the row gaps; spare width centres the panel block (bottom variant)
        extra = (H - mt - mb - F['strip_h'] - n_rows * ph_ - sum(F['gy'])) / (n_rows - 1)
        gy = [g + extra for g in F['gy']]
        x_off = 0.0
        if variant == 'bottom':
            x_off = max((W - (ml + 2 * pw_ + gx + F['mr'] + F['side_w'])) / 2, 0)
        place(pw_, ph_, ml + x_off, mt, gx, gy)
        panel_w_mm, panel_h_mm = pw_ / MM, ph_ / MM
        y_bottom = H - mt - n_rows * ph_ - sum(gy)

        # y label centred on the panel block
        ylab.set_x((x_off + pad) / W)
        ylab.set_y((y_bottom + (H - mt - y_bottom) / 2) / H)

        handles, kw = build_legend(variant, F['fs'])
        if variant == 'right':
            # column centred in the space right of the panels: legend on top, vertical CSI colourbar level with the last row
            x_free0 = ml + 2 * pw_ + gx + ovh[:, 1, 1].max()
            col_x = x_free0 + 0.3 + 0.5 * max(W - pad - leg_w - x_free0 - 0.3, 0)
            kw.update(bbox_to_anchor=(col_x / W, (H - mt) / H))
            fig.legend(handles=handles, **kw)
            cbar_ax = fig.add_axes([col_x / W, y_bottom / H, 0.13 / W, (2 * ph_ + gy[-1]) / H])   # two panels high
        else:
            # strip below the panels: legend (centred, bottom) with the horizontal CSI colourbar centred above it
            x_c = x_off + ml + (2 * pw_ + gx) / 2                      # centre of the two panel columns
            kw.update(bbox_to_anchor=(x_c / W, pad / H), bbox_transform=fig.transFigure)
            fig.legend(handles=handles, **kw)
            cb_w, cb_h = min(2.6, 0.6 * leg_w), 0.10
            cb_y0 = pad + leg_h + 0.08 + 0.17                          # tick labels hang below the bar
            cbar_ax = fig.add_axes([(x_c - cb_w / 2) / W, cb_y0 / H, cb_w / W, cb_h / H])
    else:
        panel_w_mm, panel_h_mm = 80.0, 80.0                            # (only used for the inset margins below)

    # ------------------------------------------------------------------ #
    # Pass 2: insets and data
    # ------------------------------------------------------------------ #
    for i, p_name in enumerate(reordered_periods):
        for j in range(2):
            ax = plot_axs[i, j]
            is_high_thresh_col = (j == 1)

            results = data_sources[j][i]
            splits = results['splits']

            # Generate and configure Inset Axis
            target_axs = [ax]
            cfg = inset_configs_high[i] if is_high_thresh_col else inset_configs_low[i]
            if insets:
                if cfg["bounds"] is not None:
                    # leave room (inside the parent axes) for the inset's own tick labels
                    bx, by, bw, bh = cfg['bounds']
                    if compact:   # margins in physical units (4.4 x 3.9 mm), so they do not stretch with the panel
                        dx, dy = 4.4 / panel_w_mm, 3.9 / panel_h_mm
                    else:
                        dx, dy = (0.12, 0.07)
                    bx, bw = bx + dx, max(bw - dx, 0.15)
                    by, bh = by + dy, max(bh - dy, 0.15)
                    ax_ins = ax.inset_axes([bx, by, bw, bh])
                    ax_ins.set_xlim(cfg['xlim'])
                    ax_ins.set_ylim(cfg['ylim'])
                    ax_ins.set_aspect('auto')

                    ax_ins.xaxis.set_major_locator(MaxNLocator(nbins=2 if compact else 3))
                    ax_ins.yaxis.set_major_locator(MaxNLocator(nbins=3))
                    ax_ins.tick_params(axis='both', which='major', labelsize=FONT_TICK - 1, length=2.5, width=0.6,
                                       pad=1.5, color='0.3', direction='out', bottom=True, left=True)   # seaborn style hides ticks by default
                    draw_hatching(ax_ins)
                    draw_perf_background(ax_ins, grid_data, line_w=INSET_BIAS_LINEWIDTH, line_alpha=0.3, contour_alpha=0.15, show_text=False)
                    target_axs.append(ax_ins)
                    ax.indicate_inset_zoom(ax_ins, edgecolor="grey", alpha=1, lw=0.7)

            # --- UNIFORM TRAJECTORY PLOTTING BLOCK ---
            if all(k in splits for k in ['Full', 'First_Half', 'Second_Half']):
                df_full = splits['Full']
                df_1st  = splits['First_Half']
                df_2nd  = splits['Second_Half']

                for model_name, color in model_style_map.items():
                    if model_name in df_full.index and model_name in df_1st.index and model_name in df_2nd.index:
                        row_full = df_full.loc[model_name]
                        row_1st  = df_1st.loc[model_name]
                        row_2nd  = df_2nd.loc[model_name]

                        pt_full = metric_row_to_plot_point(row_full)
                        pt_1st  = metric_row_to_plot_point(row_1st)
                        pt_2nd  = metric_row_to_plot_point(row_2nd)

                        mrkr = group_marker(model_name)
                        k_sz = 1 if compact else 1.25
                        sz = 22 * k_sz * (2.0 if model_name == "Persistence" else 1.0)   # star glyph looks small otherwise
                        sz_digit = 55 * k_sz

                        if is_high_thresh_col:
                            # Divide "Pessimistic" and "optimistic" based on windows of oppportunity or low vis
                            if model_name == "Ens_P20":
                                color = model_style_map["Ens_P80"]
                                model_name = "Ens_Optimistic"
                            elif model_name == "Ens_P80":
                                color = model_style_map["Ens_P20"]
                                model_name = "Ens_Pessimistic"
                        else:
                            if model_name == "Ens_P20":
                                color = model_style_map["Ens_P20"]
                                model_name = "Ens_Pessimistic"
                            elif model_name == "Ens_P80":
                                color = model_style_map["Ens_P80"]
                                model_name = "Ens_Optimistic"

                        for t_ax in target_axs:
                            t_ax.scatter(*pt_full, s=sz, c=color, marker=mrkr, edgecolor='black', linewidths=0.4, zorder=5, alpha=0.9)
                            if plot_halves:
                                t_ax.scatter(*pt_1st, s=sz_digit, c=color, marker=my_marker_1, edgecolor=color, linewidths=0.3, zorder=4, alpha=0.8)
                                t_ax.scatter(*pt_1st, s=1.5, c=color, marker="o", edgecolor=color, zorder=4, alpha=0.35)

                                t_ax.scatter(*pt_2nd, s=sz_digit, c=color, marker=my_marker_2, edgecolor=color, linewidths=0.3, zorder=4, alpha=0.8)
                                t_ax.scatter(*pt_2nd, s=1.5, c=color, marker="o", edgecolor=color, zorder=4, alpha=0.35)

                                t_ax.plot([pt_1st[0], pt_full[0], pt_2nd[0]], [pt_1st[1], pt_full[1], pt_2nd[1]],
                                      color=color, linestyle='-', linewidth=0.6, alpha=0.45, zorder=3)

    # ------------------------------------------------------------------ #
    # Colourbar + legend (non-compact figure keeps its own colourbar axis and tight_layout)
    # ------------------------------------------------------------------ #
    if compact:
        if variant == 'right':
            cb = fig.colorbar(contour_mappable, cax=cbar_ax, orientation='vertical')
            cbar_ax.set_title('CSI', loc='left', pad=4, fontsize=FONT_AXIS_LABEL)
        else:
            cb = fig.colorbar(contour_mappable, cax=cbar_ax, orientation='horizontal')
            cbar_ax.set_ylabel('CSI', rotation=0, ha='right', va='center', labelpad=4, fontsize=FONT_AXIS_LABEL)
        cb.ax.tick_params(length=2, pad=1.5, labelsize=FONT_TICK)
    else:
        for i in range(n_rows):
            cb_ = fig.colorbar(contour_mappable, cax=cbar_axs[i])
            cb_.set_label('CSI')
            cb_.ax.tick_params(labelsize=FONT_TICK)
        # Legend outside the panels, at the bottom of the figure (reserve room for it, then tight_layout the rest)
        legend_elements = model_entries + window_entries + [bias_entry]
        legend_elements += [blank() for _ in range((-len(legend_elements)) % 3)]
        leg = fig.legend(handles=legend_elements, loc='lower center', ncols=len(legend_elements) // 3, frameon=True,
                         handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)
        fig.canvas.draw()
        leg_h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
        fig.tight_layout(rect=(0, leg_h + 0.005, 1, 1))
    return fig, plot_axs

# ================ #
# HELPER FUNCTIONS #
# ================ #

def draw_perf_background(ax, grid_data, line_w, line_alpha, contour_alpha, show_text=False,
                         label_top=True, label_right=True, label_size=None):
    """Draws the CSI contours and dashed Bias lines on a given axis with an opaque background."""
    SR_grid, POD_grid, CSI = grid_data
    
    white_mask = plt.Rectangle((0, 0), 1, 1, transform=ax.transData, 
                               color='white', clip_on=True,zorder=2)
    ax.add_patch(white_mask)
    
    # 1. Contour Fill
    # Ensure zorder is higher than the mask (e.g., zord 6)
    mappable = ax.contourf(SR_grid, POD_grid, CSI, 
                           levels=np.arange(0, 1.1, 0.1), 
                           cmap='Greys', 
                           alpha=contour_alpha,zorder=3)
    
    # 2. Bias Lines
    # Ensure lines are on top of the contour (e.g., zorder=7)
    for b in [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 4]:
        end_x, end_y = (1, b) if b <= 1 else (1/b, 1)
        ax.plot([0, end_x], [0, end_y], color='gray', linestyle='--', 
                linewidth=line_w, alpha=line_alpha)
        
        if show_text:
            if b <= 1 and label_right:
                # Labels on the right boundary (X=1)
                # Use x=1.02 to push it slightly outside the right spine
                ax.text(1.03, end_y, f'{b:g}', 
                        transform=ax.transData,
                        fontsize=(
                                    label_size
                                    if label_size is not None
                                    else FONT_BIAS_LABEL
                                ), alpha=0.7,
                        ha='left', va='center',
                        clip_on=False, zorder=8)
            elif b > 1 and label_top:
                # Labels on the top boundary (Y=1)
                # Use y=1.02 to push it slightly above the top spine
                ax.text(end_x, 1.02, f'{b:g}', 
                        transform=ax.transData,
                        fontsize=(
                                    label_size
                                    if label_size is not None
                                    else FONT_BIAS_LABEL
                                ), alpha=0.7,
                        ha='center', va='bottom',
                        clip_on=False, zorder=8)
    return mappable

def draw_hatching(ax,alpha=1,borders=False):
    """
    Creates a hatched buffer region beyond the [0, 1] domain.
    """
    # Create the hatched regions for the four sides beyond the [0, 1] box
    hatch_style = '///' 
    color = 'lightgray'
    
    # Left
    ax.axvspan(-0.1, 0, facecolor='none', hatch=hatch_style, edgecolor=color, zorder=1, alpha=alpha)
    # Right 
    ax.axvspan(1, 1.1, facecolor='none', hatch=hatch_style, edgecolor=color, zorder=1, alpha=alpha)
    # Bottom 
    ax.axhspan(-0.1, 0, facecolor='none', hatch=hatch_style, edgecolor=color, zorder=1, alpha=alpha)
    # Top 
    ax.axhspan(1, 1.1, facecolor='none', hatch=hatch_style, edgecolor=color, zorder=1, alpha=alpha)

    if borders:
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color='black', linewidth=0.8, zorder=2,alpha=0.45)

def get_text_marker(text, size=20):
    # Create a TextPath object
    fp = FontProperties(family='sans-serif',style="normal")
    return TextPath((0, 0), text, size=size, prop=fp)

# ================================= #
# LEGACY FUNCTIONS (not maintained) #
# ================================= #

# def plot_ens_meteogram(prob_df, model_dict, vis_obs, start_date, end_date, resample_freq='3H'):
#     """
#     Plots TAF probabilities as a stacked bar chart with model visibility rows below.

#     Parameters
#     ----------
#     prob_df : pd.DataFrame
#         DataFrame indexed by time with columns for each visibility bin.
#         Each cell contains a probability (0.0 to 1.0) for that bin.
#     model_dict : dict
#         Dictionary mapping model names to visibility series { 'ModelName': pd.Series(vis_km) }.
#     vis_obs : pd.Series
#         Observed visibility time series (km).
#     start_date : str or pd.Timestamp
#         Start date for the plot window.
#     end_date : str or pd.Timestamp
#         End date for the plot window.
#     resample_freq : str 
#         Resampling frequency for aggregating probabilities, by default '3H'.

#     Returns
#     -------
#     None
#         Displays matplotlib figure with meteogram
#     """
#     start_date, end_date = str(start_date), str(end_date)
#     p_sub = prob_df.loc[start_date:end_date].resample(resample_freq).mean()
#     obs_3h = vis_obs.reindex(p_sub.index, method='nearest')
    
#     bins = [0, 0.15, 0.35, 0.6, 0.8, 1.5, 3.0, 5.0, 10.0]
#     colors = ['#191970', '#E31A1C', '#FF7F00', '#FFFF33', '#00FFFF', '#1F78B4', '#33A02C', '#B2DF8A']

#     fig, ax = plt.subplots(figsize=(13, 3 + (len([model for model in model_dict if "Ens" not in model]) * 1.5)))
#     fig.suptitle(f"TAF-Based Meteogram with (deterministic) model comparison\n({start_date} to {end_date})", fontweight='bold', fontsize=14)
    
#     # 1. Plot Probability Stack
#     bottom = np.zeros(len(p_sub))
#     for i, col in enumerate(p_sub.columns):
#         ax.bar(p_sub.index, p_sub[col] * 100, bottom=bottom, width=0.08, 
#                color=colors[i], label=col, align='center', edgecolor='white', linewidth=0.1)
#         bottom += p_sub[col].values * 100

#     # 2. Plot Observation Row (Fixed at bottom)
#     for t in p_sub.index:
#         o_idx = np.digitize(obs_3h.loc[t], bins) - 1
#         ax.plot(t, -5, marker='s', markersize=10, color=colors[o_idx] if 0 <= o_idx < len(colors) else '#E0E0E0')

#     # 3. Plot Each Model Row
#     i = 0
#     for (name, vis_series) in (model_dict.items()):
#         if "Ens" not in name:
#             y_pos = -15 - (i * 10) # Each model gets a new row
#             right_x = p_sub.index.max() + (p_sub.index.max() - p_sub.index.min()) *0.01
#             mod_3h = vis_series.reindex(p_sub.index, method='nearest')
            
#             for t in p_sub.index:
#                 m_idx = np.digitize(mod_3h.loc[t], bins) - 1
#                 ax.plot(t, y_pos, marker='s', markersize=10, 
#                         color=colors[m_idx] if 0 <= m_idx < len(colors) else '#E0E0E0')
            
#             ax.text(right_x, y_pos, f'{name}  ', ha='left', va='center', fontweight='bold', fontsize=9)
#             i += 1

#     ax.text(right_x, -5, 'Observations  ', ha='left', va='center', fontweight='bold', fontsize=9, color='crimson')
#     ax.set_ylim(-15 - (len([model for model in model_dict if "Ens" not in model]) * 10), 105)
#     ax.set_ylabel('Forecaster Probability [%]')
#     ax.xaxis.set_major_formatter(mdates.DateFormatter('%a %d\n%H:%M'))
    
#     # Clean up aesthetics
#     ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', title="Visibility Bins", frameon=False)
#     for day in pd.date_range(start_date, end_date, freq='D'):
#         ax.axvline(day, c='k', alpha=0.3, lw=0.5)
#     plt.tight_layout()

# def plot_taf_window(df, fog_thresh, start_time, end_time):
#     """
#     Plots the Main, Best, and Worst TAF scenarios for a specific time window.
    
#     Useful for detailed case studies of specific fog events.

#     Parameters
#     ----------
#     df : pd.DataFrame
#         TAF DataFrame containing 'best_vis', 'worst_vis', and 'main_vis' columns.
#     fog_thresh : float
#         Visibility threshold for fog definition (km).
#     start_time : str or pd.Timestamp
#         Start time for the plot window.
#     end_time : str or pd.Timestamp
#         End time for the plot window.

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#         Figure object containing the TAF scenarios plot.
#     ax : matplotlib.axes.Axes
#         Axes object for further customization.
#     """
#     fig, ax = plt.subplots(figsize=(12, 6))
#     pdf = df.loc[start_time:end_time]
    
#     ax.plot(pdf.index, pdf.best_vis, c="forestgreen", ls="--", alpha=0.7, label="Best Case")
#     ax.plot(pdf.index, pdf.worst_vis, c="crimson", ls="--", alpha=0.7, label="Worst Case")
#     ax.plot(pdf.index, pdf.main_vis, c="k", lw=1.8, label="Main Scenario (Base/BECMG)", drawstyle='steps-post')
    
#     ax.axhline(fog_thresh, c='r', ls=":", alpha=0.8, label=f"Fog Threshold ({fog_thresh} km)")
#     ax.set_ylabel("Visibility [km]", fontsize=12)
#     ax.set_ylim(0, 10.5)
#     ax.set_title(f"TAF Scenarios: {start_time} to {end_time}", fontweight='bold')
    
#     locator = mdates.AutoDateLocator()
#     ax.xaxis.set_major_locator(locator)
#     ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    
#     for day in pd.date_range(pdf.index.min(), pdf.index.max(), freq='D'):
#         ax.axvline(day, c='k', alpha=0.3, lw=0.8, zorder=0)
        
#     ax.legend(frameon=True, loc='upper right', fontsize='small')
#     ax.grid(True, axis='y', alpha=0.3)
#     plt.tight_layout()
#     return fig, ax

# def plot_taf_components(df):
#     """
#     Visualizes raw TAF components (Base, TEMPO, BECMG) as recorded.
    
#     Useful for assessing how forecasters utilize specific TAF change-indicators.

#     Parameters
#     ----------
#     df : pd.DataFrame
#         TAF DataFrame containing 'base', 'tempo', and 'becmg' columns.

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#         Figure object containing the TAF components plot.
#     ax : matplotlib.axes.Axes
#         Axes object for further customization.
#     """
#     fig, ax = plt.subplots(figsize=(15, 5))
#     ax.plot(df.index, df['base'], label='Base Visibility', color='royalblue', lw=1.5)
#     ax.plot(df.index, df['tempo'], label='TEMPO', color='darkorange', marker='.', markersize=2, ls='')
#     ax.plot(df.index, df['becmg'], label='BECMG', color='seagreen', lw=2)
    
#     ax.set_ylim(0, 10.5)
#     ax.set_ylabel('Visibility [km]')
#     ax.set_title('Raw TAF Components (Evolution over Cruise)', fontweight='bold')

#     days = pd.date_range(df.index.min().normalize(), df.index.max().normalize(), freq='D')
#     for i, day in enumerate(days[:-1]):
#         if i % 2 == 0:
#             ax.axvspan(day, day + pd.Timedelta(days=1), color='gray', alpha=0.1, zorder=0)

#     ax.legend(loc='upper right', ncol=3)
#     plt.tight_layout()
#     return fig, ax

# def plot_ensemble_spaghetti(ens_xr, obs_series, start_t, end_t, fog_thresh):
#     """
#     Plots individual ensemble members as 'spaghetti' lines to visualize forecast spread
#     and uncertainty relative to observations.

#     Parameters
#     ----------
#     ens_xr : xarray.DataArray
#         Ensemble visibility data with dimensions (time, member).
#         Each 'member' represents an individual ensemble member.
#     obs_series : pd.Series
#         Observed visibility time series (km), indexed by datetime.
#     start_t : str or pd.Timestamp
#         Start time for the plot window.
#     end_t : str or pd.Timestamp
#         End time for the plot window.
#     fog_thresh : float 
#         Visibility threshold for fog definition (km), by default 0.8.

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#         Figure object containing the spaghetti plot.
#     ax : matplotlib.axes.Axes
#         Axes object for further customization.
#     """
    
#     # Slice data for the window
#     window_ens = ens_xr.sel(time=slice(start_t, end_t))
#     window_obs = obs_series.loc[start_t:end_t]
    
#     fig, ax = plt.subplots(figsize=(12, 6))
    
#     # Plot individual members (Thin and Transparent)
#     for i in window_ens.member.values:
#         ax.plot(window_ens.time, window_ens.sel(member=i), 
#                 color='gray', alpha=0.5, lw=0.5, zorder=1)
    
#     # obs
#     ax.plot(window_obs.index, window_obs, 
#             color='red', label='Observations', zorder=3)

#     # ens mediam
#     ax.plot(window_ens.time, window_ens.median(dim='member'), 
#             color='k',  label='Ensemble Median', zorder=2, lw=0.8)
    
#     # fog threshold
#     ax.axhline(fog_thresh, color='black', ls='--', alpha=0.6, label='Fog Threshold')
    
#     ax.set_ylim(0, 10.5) 
#     ax.set_ylabel('Visibility [km]')
#     ax.set_title(f'Ensemble Spread vs. Observations ({start_t} to {end_t})')
#     ax.legend()
#     plt.tight_layout()
#     return fig, ax

# def plot_visibility_pdfs_cdfs(ds_obs, time_vec, periods, quant_vars, fog_thresh):
#     """
#     Generate probability density function (PDF) and cumulative distribution function (CDF) plots for visibility data.
#     This function creates a 2x3 subplot grid displaying PDFs in the top row and empirical CDFs (ECDFs) 
#     in the bottom row for different time periods. The plots highlight fog conditions based on a specified 
#     visibility threshold.

#     Parameters
#     ----------
#     ds_obs : xarray.Dataset
#         Dataset containing observational visibility data with variables corresponding to quant_vars.
#     time_vec : pandas.DatetimeIndex
#         Time vector for reindexing the data to align observations with a common temporal grid.
#     periods : list of tuple
#         List of tuples containing ((start_time, end_time), period_name) pairs defining the time periods 
#         to analyze and their descriptive names.
#     quant_vars : list of str
#         List of variable names representing different visibility measurement sources or types. 
#         The first 4 variables are plotted in the PDFs and CDFs.
#     fog_thresh : float
#         Visibility threshold (in km) below which conditions are considered foggy. Used to highlight 
#         the fog zone and set x-axis limits for the ECDF plots.

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#         Figure object containing the reliability diagram.
#     axs : matplotlib.axes.Axes
#         Axes object for further customization.
#     """
#     raw_data = {}
#     for v in quant_vars:
#         raw_data[v] = ds_obs[v].to_series().reindex(time_vec, method='nearest', tolerance='5min') * 1e-3
    
#     fig, axs = plt.subplots(2, 3, figsize=(16, 10))
#     axs1 = axs[0, :] 
#     axs2 = axs[1, :] 
    
#     for i, (bounds, period_name) in enumerate(periods):    
#         p_start, p_end = bounds
        
#         for var_name, ls in zip(quant_vars[:4], ["-", "--", ":", "-."]):
#             # 1. Extract period subset
#             subset = raw_data[var_name].loc[p_start:p_end].dropna()
#             if subset.empty:
#                 continue

#             # --- PDF Plotting ---
#             sns.histplot(subset, stat="density", element="poly", label=var_name, 
#                          bins=50, kde=False, fill=False, linestyle=ls, ax=axs1[i])
            
#             # --- CDF Plotting ---
#             # Sort full subset to get the true ECDF of the period
#             x_sorted = np.sort(subset.values)
#             # Probability P(X <= x)
#             y_values = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
            
#             axs2[i].plot(x_sorted, y_values, label=var_name, linestyle=ls, 
#                          marker='.', markersize=6, alpha=0.6, lw=0.5)

#         axs1[i].set_title(f"Visibility PDF: {period_name}")
#         axs1[i].set_xlim(0, 20)
#         axs1[i].axvspan(0, fog_thresh, color='yellow', alpha=0.2, label='Fog Zone')
#         axs1[i].axvline(fog_thresh, color='k', linestyle=':', alpha=0.5, label='Fog Threshold')
#         axs2[i].set_title(f"Visibility ECDF (Fog Zoom): {period_name}")
#         axs2[i].set_xlabel("Visibility (km)")
#         axs2[i].set_ylabel("Cumulative Probability")
        
#         axs2[i].set_xlim(0, fog_thresh * 1.5) 
#         axs2[i].grid(True, which='both', alpha=0.3)
#         axs2[i].axvspan(0, fog_thresh, color='yellow', alpha=0.1)
#         axs2[i].axvline(fog_thresh, color='k', linestyle=':', alpha=0.5, label='Fog Threshold')

#     axs1[0].legend()
#     axs2[0].legend()
#     plt.tight_layout()
#     return fig,axs

# def plot_multi_period_performance(results_list, period_names, model_style_map, higher_than_fog_thresh):
#     """
#     Generates a 2x2 performance diagram comparing models and dual forecaster thresholds 
#     across multiple time periods, using both 5-min and 15-min observations.

#     Parameters
#     ----------
#     results_list : list of dict
#         List containing dictionaries of metrics for each period.
#     period_names : list of str
#         Titles for each subplot (e.g., ['Period 1', 'Period 2', ...]).
#     model_style_map : dict
#         Mapping of model names to their styling colors.
#     higher_than_fog_thresh : bool
#         Flag indicating whether to evaluate higher-than-fog threshold.

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#         Figure object containing the performance diagram.
#     axs : matplotlib.axes.Axes
#         Axes object for further customization.
#     """

#     # Create markers for different data halves
#     my_marker_1 = get_text_marker("1")
#     my_marker_2 = get_text_marker("2")

#     # 1. Setup Data Meshgrids for Background CSI
#     x = np.linspace(0.001, 1, 100)
#     y = np.linspace(0.001, 1, 100)
#     SR_grid, POD_grid = np.meshgrid(x, y)
#     CSI = 1 / (1/SR_grid + 1/POD_grid - 1)
#     grid_data = (SR_grid, POD_grid, CSI)

#     fig, axs = plt.subplots(2, 2, figsize=(16, 14))
#     axs = axs.flatten()
#     contour_mappable = None

#     # Hardcoded Inset Axis Windows Config
#     inset_configs = {
#         0: {'bounds': [0.08, 0.15, 0.50, 0.56], 'xlim': [0.75, 1.0], 'ylim': [0.8, 1.0]},
#         1: {'bounds': [0.08, 0.15, 0.70, 0.27], 'xlim': [0.2,  0.9], 'ylim': [0.8, 1.0]},
#         2: {'bounds': [0.08, 0.15, 0.45, 0.62], 'xlim': [0.85, 1.0], 'ylim': [0.7, 1.0]},
#         3: {'bounds': [0.08, 0.15, 0.35, 0.46], 'xlim': [0.8,  1.0], 'ylim': [0.9, 1.0]}
#     }

#     # Reorder layout sequence: entire period first
#     reordered_results = [results_list[-1]] + results_list[:-1]
#     reordered_periods = [period_names[-1]] + period_names[:-1]

#     for i, (period_data, p_name) in enumerate(zip(reordered_results, reordered_periods)):
#         ax = axs[i]

#         # Style first subplot panel
#         if i == 0:
#             for spine in ax.spines.values():
#                 spine.set_linewidth(1.8)       
#                 spine.set_color('black')       
#                 spine.set_zorder(10)           
        
#         # Draw background
#         contour_mappable = draw_perf_background(ax, grid_data, line_w=0.8, line_alpha=0.5, contour_alpha=0.2, show_text=True)

#         # Generate Inset Axis if requested
#         target_axs = [ax]
#         if higher_than_fog_thresh:
#             cfg = inset_configs[i]
#             ax_ins = ax.inset_axes(cfg['bounds'])
#             ax_ins.set_xlim(cfg['xlim'])
#             ax_ins.set_ylim(cfg['ylim'])
#             ax_ins.set_aspect('auto')
#             ax_ins.set_facecolor('white')
#             ax_ins.tick_params(axis='both', which='major', labelsize=6)
            
#             # Draw Inset Background
#             draw_perf_background(ax_ins, grid_data, line_w=0.6, line_alpha=0.3, contour_alpha=0.15, show_text=False)
#             target_axs.append(ax_ins)

#         # --- UNIFORM TRAJECTORY (lines) PLOTTING BLOCK ---
#         splits = period_data['splits']
        
#         # Verify all necessary sub-period slices are verified in data structures
#         if all(k in splits for k in ['Full', 'First_Half', 'Second_Half']):
#             df_full = splits['Full']
#             df_1st  = splits['First_Half']
#             df_2nd  = splits['Second_Half']

#             for model_name, color in model_style_map.items():
#                 # Verify identity existence inside current period split metrics
#                 if model_name in df_full.index and model_name in df_1st.index and model_name in df_2nd.index:
#                     row_full = df_full.loc[model_name]
#                     row_1st  = df_1st.loc[model_name]
#                     row_2nd  = df_2nd.loc[model_name]

#                     # Parse coordinates: Success Ratio (1 - FAR) vs Probability of Detection (POD)
#                     pt_full = (1 - row_full['FAR'], row_full['POD'])
#                     pt_1st  = (1 - row_1st['FAR'],  row_1st['POD'])
#                     pt_2nd  = (1 - row_2nd['FAR'],  row_2nd['POD'])

#                     # Set marker logic based on model type
#                     mrkr = "*" if model_name == "Persistence" else "o"
#                     sz = 180 if model_name == "Persistence" else 120

#                     for t_ax in target_axs:
#                         # First Half 
#                         t_ax.scatter(*pt_1st, s=sz, c=color, marker=my_marker_1, edgecolor='black', zorder=4, alpha=0.7)
                        
#                         # Second Half  
#                         t_ax.scatter(*pt_2nd, s=sz, c=color, marker=my_marker_2, edgecolor='black', zorder=4, alpha=0.3)
                        
#                         # Full Window Frame 
#                         t_ax.scatter(*pt_full, s=sz, c=color, marker=mrkr, edgecolor='black', zorder=5)

#                         # Draw the evolution trajectory connection line
#                         t_ax.plot([pt_1st[0], pt_full[0], pt_2nd[0]], [pt_1st[1], pt_full[1], pt_2nd[1]], 
#                                   color=color, linestyle='-', linewidth=1.2, alpha=0.4, zorder=3)

#         ax.set_title(p_name, pad=20, fontweight='bold')
#         ax.text(0.05, 0.95, f"{chr(97+i)})", transform=ax.transAxes, fontsize=14, fontweight='bold', 
#                 va='top', bbox=dict(boxstyle="square,pad=0.3", facecolor="white", alpha=1))
#         ax.set_xlim(0, 1); ax.set_ylim(0, 1)
#         ax.grid(True, linestyle=':', alpha=0.4)

#     axs[2].set_xlabel('Success Ratio (1 - FAR)', fontsize=14)
#     axs[3].set_xlabel('Success Ratio (1 - FAR)', fontsize=14)
#     axs[0].set_ylabel('Probability of Detection (POD)', fontsize=14)
#     axs[2].set_ylabel('Probability of Detection (POD)', fontsize=14)

#     legend_elements = []
#         # Track models and scenario colors
#     for l, c in model_style_map.items():
#         mrkr = '*' if l == "Persistence" else 'o'
#         legend_elements.append(Line2D([0], [0], color="none", markerfacecolor=c, label=l, marker=mrkr, markeredgecolor='black', markersize=10))
    
#     legend_elements.extend([
#         Line2D([0], [0], color='none', marker=my_marker_1, markerfacecolor='gray', markeredgecolor='black', label='First Half Window', markersize=12, alpha=0.7),
#         Line2D([0], [0], color='none', marker='o', markerfacecolor='gray', markeredgecolor='black', label='Full Window Metric', markersize=10),
#         Line2D([0], [0], color='none', marker=my_marker_2, markerfacecolor='gray', markeredgecolor='black', label='Second Half Window', markersize=12, alpha=0.3),
#         Line2D([0], [0], color='black', linestyle='-', linewidth=1.2, alpha=0.4, label='Lead-Time Trajectory')
#     ])
    
#     axs[0].legend(handles=legend_elements, frameon=True, loc='lower right', prop={'size': 7}, ncols=3)

#     # 4. Axes Colorbars Setup
#     for idx in [1, 3]:
#         divider = make_axes_locatable(axs[idx])
#         cax = divider.append_axes("right", size="5%", pad=0.6)
#         fig.colorbar(contour_mappable, cax=cax).set_label('CSI', fontsize=10)

#     plt.tight_layout()
#     return fig, axs
