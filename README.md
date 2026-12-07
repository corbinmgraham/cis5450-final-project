# Predicting MLB Swinging Strikes Using 2026 Statcast Data
**CIS 5450: Big Data Analytics — Final Project**
**By:** Alan Lin, Clara Krafft, Corbin Graham, Kyle Sohn

---

## 1. Introduction & Problem Statement

### 1.1 Background & Definition

A swinging strike, or whiff, is defined in the [Baseball Almanac](https://www.baseball-almanac.com/dictionary-term.php?term=whiff) as to swing at a pitch without touching the ball. Whiff rate is a common metric used to evaluate pitchers and hitters. While traditionally players have been evaluated on outcomes (like a hit or an out), most modern baseball technology allows teams and managers to better project player value using processes and traits.

### 1.2 Research Question

Among pitches that induce a swing, how well can pitch and game-context features predict a swing-and-miss? Does regularization applied to logistic models or does a nonlinear random forest improve upon simple baselines?

### 1.3 Value Proposition

A calibrated probability of a whiff can help coaches, scouts and analysts compare pitch effectiveness under observed conditions. This is an observational prediction study, not a causal estimate or a pre-pitch forecasting system: realized pitch measurements may be used, but swing mechanics and outcome measurements must not be predictors. This project uses pitch-by-pitch data pulled from MLB's Statcast service to examine each pitch thrown in the 2026 MLB regular season and extract insights on meaningful features that contextualize whiffing.


```python
import time
import warnings
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import altair as alt
import plotly.express as px
from pathlib import Path
from scipy import stats

import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Silence non-critical warnings and allow Altair to handle large DataFrames cleanly
alt.data_transformers.disable_max_rows()
plt.rcParams["figure.dpi"] = 110
```

## 2. Data Loading, Cleaning & Feature Engineering
We load in the raw dataset (which was obtained by pulling every single pitch thrown in the 2026 MLB regular season). The dataset has 716792 rows and 119 columns. We perform backward feature selection by dropping columns that are either unnecessary for our analysis, bias our analysis, or have too many `NaN` rows for imputation. We will also only keep rows that correspond to either whiffing or contact situations. The full column documentation can be found at MLB's Statcast CSV Search [documentation](https://baseballsavant.mlb.com/csv-docs).


```python
# TODO: Update this path with the dataset location if it changes
CSV_PATH = Path.cwd() / "data" / "raw" / "mlb_pitches_2026_raw.csv"
CSV_PATH
```




    PosixPath('/Users/corbin/Desktop/School/Penn/CIS5450/cis5450-final-project/data/raw/mlb_pitches_2026_raw.csv')




```python
raw_data = pd.read_csv(CSV_PATH)
display(raw_data.head())
print(f"Total pitches in 2026 dataset: {len(raw_data):,}")
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>pitch_type</th>
      <th>game_date</th>
      <th>release_speed</th>
      <th>release_pos_x</th>
      <th>release_pos_z</th>
      <th>player_name</th>
      <th>batter</th>
      <th>pitcher</th>
      <th>events</th>
      <th>description</th>
      <th>...</th>
      <th>batter_days_until_next_game</th>
      <th>api_break_z_with_gravity</th>
      <th>api_break_x_arm</th>
      <th>api_break_x_batter_in</th>
      <th>arm_angle</th>
      <th>attack_angle</th>
      <th>attack_direction</th>
      <th>swing_path_tilt</th>
      <th>intercept_ball_minus_batter_pos_x_inches</th>
      <th>intercept_ball_minus_batter_pos_y_inches</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SL</td>
      <td>2026-09-27</td>
      <td>85.9</td>
      <td>-2.24</td>
      <td>5.85</td>
      <td>Imai, Tatsuya</td>
      <td>672016</td>
      <td>837227</td>
      <td>strikeout</td>
      <td>swinging_strike</td>
      <td>...</td>
      <td>NaN</td>
      <td>2.60</td>
      <td>0.22</td>
      <td>0.22</td>
      <td>30.6</td>
      <td>29.219715</td>
      <td>-44.217358</td>
      <td>37.718503</td>
      <td>33.513220</td>
      <td>63.065029</td>
    </tr>
    <tr>
      <th>1</th>
      <td>FF</td>
      <td>2026-09-27</td>
      <td>95.2</td>
      <td>-2.15</td>
      <td>5.56</td>
      <td>Imai, Tatsuya</td>
      <td>672016</td>
      <td>837227</td>
      <td>NaN</td>
      <td>swinging_strike</td>
      <td>...</td>
      <td>NaN</td>
      <td>1.58</td>
      <td>1.19</td>
      <td>1.19</td>
      <td>28.9</td>
      <td>-1.752138</td>
      <td>11.651549</td>
      <td>29.176004</td>
      <td>25.242091</td>
      <td>21.609779</td>
    </tr>
    <tr>
      <th>2</th>
      <td>FF</td>
      <td>2026-09-27</td>
      <td>95.4</td>
      <td>-2.26</td>
      <td>5.46</td>
      <td>Imai, Tatsuya</td>
      <td>672016</td>
      <td>837227</td>
      <td>NaN</td>
      <td>called_strike</td>
      <td>...</td>
      <td>NaN</td>
      <td>1.41</td>
      <td>1.11</td>
      <td>1.11</td>
      <td>25.6</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SL</td>
      <td>2026-09-27</td>
      <td>83.7</td>
      <td>-2.23</td>
      <td>5.83</td>
      <td>Imai, Tatsuya</td>
      <td>811965</td>
      <td>837227</td>
      <td>field_out</td>
      <td>hit_into_play</td>
      <td>...</td>
      <td>NaN</td>
      <td>2.92</td>
      <td>0.22</td>
      <td>0.22</td>
      <td>31.3</td>
      <td>8.361628</td>
      <td>-6.452138</td>
      <td>25.711833</td>
      <td>35.570114</td>
      <td>45.381904</td>
    </tr>
    <tr>
      <th>4</th>
      <td>SL</td>
      <td>2026-09-27</td>
      <td>84.3</td>
      <td>-2.25</td>
      <td>5.83</td>
      <td>Imai, Tatsuya</td>
      <td>695720</td>
      <td>837227</td>
      <td>field_out</td>
      <td>hit_into_play</td>
      <td>...</td>
      <td>NaN</td>
      <td>3.22</td>
      <td>0.33</td>
      <td>0.33</td>
      <td>32.5</td>
      <td>9.680133</td>
      <td>-1.572133</td>
      <td>28.116071</td>
      <td>44.436093</td>
      <td>32.564172</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 119 columns</p>
</div>


    Total pitches in 2026 dataset: 716,792



```python
# Audit missing values in raw dataset
na_summary = (
    raw_data.isna()
    .sum()
    .loc[lambda x: x > 0]
    .sort_values(ascending=False)
    .reset_index()
    .set_axis(["column_name", "na_count"], axis=1)
)
print(f"Columns with missing values: {len(na_summary)}")
display(na_summary.head(20))
```

    Columns with missing values: 72



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>column_name</th>
      <th>na_count</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>sv_id</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>1</th>
      <td>umpire</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>2</th>
      <td>tfs_zulu_deprecated</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>3</th>
      <td>tfs_deprecated</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>4</th>
      <td>spin_dir</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>5</th>
      <td>spin_rate_deprecated</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>6</th>
      <td>break_angle_deprecated</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>7</th>
      <td>break_length_deprecated</td>
      <td>716792</td>
    </tr>
    <tr>
      <th>8</th>
      <td>on_3b</td>
      <td>647122</td>
    </tr>
    <tr>
      <th>9</th>
      <td>miss_distance</td>
      <td>640209</td>
    </tr>
    <tr>
      <th>10</th>
      <td>estimated_slg_using_speedangle</td>
      <td>594710</td>
    </tr>
    <tr>
      <th>11</th>
      <td>estimated_ba_using_speedangle</td>
      <td>594710</td>
    </tr>
    <tr>
      <th>12</th>
      <td>launch_speed_angle</td>
      <td>592692</td>
    </tr>
    <tr>
      <th>13</th>
      <td>hc_x</td>
      <td>592243</td>
    </tr>
    <tr>
      <th>14</th>
      <td>hc_y</td>
      <td>592243</td>
    </tr>
    <tr>
      <th>15</th>
      <td>bb_type</td>
      <td>592178</td>
    </tr>
    <tr>
      <th>16</th>
      <td>on_2b</td>
      <td>579135</td>
    </tr>
    <tr>
      <th>17</th>
      <td>hit_location</td>
      <td>557083</td>
    </tr>
    <tr>
      <th>18</th>
      <td>estimated_woba_using_speedangle</td>
      <td>534885</td>
    </tr>
    <tr>
      <th>19</th>
      <td>woba_denom</td>
      <td>533803</td>
    </tr>
  </tbody>
</table>
</div>


### Column Filtering Rationale
1. `game_date`: Excluded to focus on pitch-level mechanics and game state rather than calendar drift.
2. `player_name`, `batter`, `pitcher`: High-cardinality player IDs/names dropped so models generalize from physical pitch characteristics and game context rather than memorizing player identities.
3. `des`: Free-text play description leaks outcome information.
4. `spin_rate_deprecated`, `break_angle_deprecated`, `break_length_deprecated`, `tfs_deprecated`, `tfs_zulu_deprecated`: Deprecated all-null Statcast fields.
5. `game_type`, `game_year`: Constant across all 2026 regular-season pitches.
6. `bb_type`: Batted-ball type is only populated on balls in play (missing by definition on whiffs).
7. `spin_dir`, `sv_id`, `umpire`: 100% null in Statcast exports.
8. `game_pk`: Retained temporarily for **game-clustered bootstrap resampling**, then removed from predictor matrix `X` prior to modeling.
9. `fielder_2`–`fielder_9`: Defensive player IDs add noise without pitch-level signal.
10. Post-pitch batting/win-expectancy outcomes (`estimated_ba_using_speedangle`, `woba_value`, `babip_value`, `iso_value`, `launch_speed_angle`, `post_*`, `delta_*`, `home_win_exp`, `bat_win_exp`): Target leakage from post-contact outcomes.
11. Redundant score columns (`home_score`, `away_score`, `fld_score`, `bat_score`, `home_score_diff`): Summarized cleanly by `bat_score_diff`.
12. `pitcher_days_since_prev_game`, `batter_days_since_prev_game`, `pitcher_days_until_next_game`, `batter_days_until_next_game`: Excluded to avoid schedule/rest noise and missingness.
13. `age_pit`, `age_bat`: Kept standardized mid-season age columns (6/30 convention).
14. `pitch_type`: Redundant shorthand for `pitch_name`.
15. `type`: Gives us the result of what happens on the pitch (strike, ball, put into play), which presents target leakage.


```python
cols_to_drop = [
    "game_date", "player_name", "batter", "pitcher", "des",
    "spin_rate_deprecated", "break_angle_deprecated", "break_length_deprecated",
    "tfs_deprecated", "tfs_zulu_deprecated", "game_type", "bb_type", "game_year",
    "spin_dir", "sv_id", "umpire",
    "fielder_2", "fielder_3", "fielder_4", "fielder_5",
    "fielder_6", "fielder_7", "fielder_8", "fielder_9",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle", "woba_value", "woba_denom",
    "babip_value", "iso_value", "launch_speed_angle",
    "home_score", "away_score", "fld_score", "bat_score", "home_score_diff",
    "post_away_score", "post_home_score", "post_bat_score", "post_fld_score",
    "delta_home_win_exp", "delta_run_exp", "delta_pitcher_run_exp",
    "home_win_exp", "bat_win_exp",
    "pitcher_days_since_prev_game", "batter_days_since_prev_game",
    "pitcher_days_until_next_game", "batter_days_until_next_game",
    "age_pit", "age_bat", "pitch_type", "type"
]

# Drop only columns that exist in raw_data (safe against schema differences)
prelim_data = raw_data.drop(columns=[c for c in cols_to_drop if c in raw_data.columns]).copy()

# Convert runner IDs on 1B/2B/3B into binary occupancy indicators (1 = runner on base, 0 = empty)
for base_col in ["on_1b", "on_2b", "on_3b"]:
    if base_col in prelim_data.columns:
        prelim_data[base_col] = prelim_data[base_col].notna().astype(int)

# Drop columns where >= 50% of entries are missing, then drop remaining incomplete rows (<1% of data)
half_len = len(prelim_data) / 2
prelim_data = prelim_data.dropna(axis=1, thresh=half_len)
cleaned_overall_data = prelim_data.dropna().copy()
print(f"Rows remaining after dropping sparse columns & incomplete rows: {len(cleaned_overall_data):,}")
```

    Rows remaining after dropping sparse columns & incomplete rows: 710,775


We now create our target outcome variable `is_whiff` that is 1 if the swing description was a swinging strike/blocked swinging strike or 0 if the description was a hit in play, foul, or foul tip. We also print out the number of rows remaining after filtering for only these cases and then outputted the balance of whiffs vs non-whiffs.


```python
# Filter to competitive swings (excluding bunts and non-swing pitches)
swing_descriptions = [
    "swinging_strike",
    "swinging_strike_blocked",
    "hit_into_play",
    "foul",
    "foul_tip",
]
whiff_descriptions = ["swinging_strike", "swinging_strike_blocked"]

analysis_df = (
    cleaned_overall_data[cleaned_overall_data["description"].isin(swing_descriptions)]
    .copy()
    .assign(is_whiff=lambda d: d["description"].isin(whiff_descriptions).astype(int))
    .drop(columns=["description"])
)

print(f"Final swing dataset rows: {len(analysis_df):,}")
print(f"Overall whiff rate: {analysis_df['is_whiff'].mean():.4%}")
display(analysis_df.head())
```

    Final swing dataset rows: 337,083
    Overall whiff rate: 22.9273%



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>release_speed</th>
      <th>release_pos_x</th>
      <th>release_pos_z</th>
      <th>zone</th>
      <th>stand</th>
      <th>p_throws</th>
      <th>home_team</th>
      <th>away_team</th>
      <th>balls</th>
      <th>strikes</th>
      <th>...</th>
      <th>bat_score_diff</th>
      <th>age_pit_legacy</th>
      <th>age_bat_legacy</th>
      <th>n_thruorder_pitcher</th>
      <th>n_priorpa_thisgame_player_at_bat</th>
      <th>api_break_z_with_gravity</th>
      <th>api_break_x_arm</th>
      <th>api_break_x_batter_in</th>
      <th>arm_angle</th>
      <th>is_whiff</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>85.9</td>
      <td>-2.24</td>
      <td>5.85</td>
      <td>13.0</td>
      <td>R</td>
      <td>R</td>
      <td>ATH</td>
      <td>HOU</td>
      <td>0</td>
      <td>2</td>
      <td>...</td>
      <td>-9</td>
      <td>28</td>
      <td>26</td>
      <td>1</td>
      <td>1</td>
      <td>2.60</td>
      <td>0.22</td>
      <td>0.22</td>
      <td>30.6</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>95.2</td>
      <td>-2.15</td>
      <td>5.56</td>
      <td>11.0</td>
      <td>R</td>
      <td>R</td>
      <td>ATH</td>
      <td>HOU</td>
      <td>0</td>
      <td>1</td>
      <td>...</td>
      <td>-9</td>
      <td>28</td>
      <td>26</td>
      <td>1</td>
      <td>1</td>
      <td>1.58</td>
      <td>1.19</td>
      <td>1.19</td>
      <td>28.9</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>83.7</td>
      <td>-2.23</td>
      <td>5.83</td>
      <td>3.0</td>
      <td>R</td>
      <td>R</td>
      <td>ATH</td>
      <td>HOU</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>-9</td>
      <td>28</td>
      <td>23</td>
      <td>1</td>
      <td>3</td>
      <td>2.92</td>
      <td>0.22</td>
      <td>0.22</td>
      <td>31.3</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>84.3</td>
      <td>-2.25</td>
      <td>5.83</td>
      <td>14.0</td>
      <td>R</td>
      <td>R</td>
      <td>ATH</td>
      <td>HOU</td>
      <td>1</td>
      <td>2</td>
      <td>...</td>
      <td>-9</td>
      <td>28</td>
      <td>23</td>
      <td>1</td>
      <td>1</td>
      <td>3.22</td>
      <td>0.33</td>
      <td>0.33</td>
      <td>32.5</td>
      <td>0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>83.6</td>
      <td>-2.27</td>
      <td>5.87</td>
      <td>14.0</td>
      <td>R</td>
      <td>R</td>
      <td>ATH</td>
      <td>HOU</td>
      <td>1</td>
      <td>2</td>
      <td>...</td>
      <td>-9</td>
      <td>28</td>
      <td>23</td>
      <td>1</td>
      <td>1</td>
      <td>3.34</td>
      <td>-0.05</td>
      <td>-0.05</td>
      <td>31.3</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 49 columns</p>
</div>


With only about 22.9% of the data being whiffs, we must focus on tuning the resulting models on their Precision-Recall curve performance.

## 3. Exploratory Data Analysis (EDA)
We start by printing out the summary statistics for our numeric variables, allowing us to gauge some information about the spread and characteristics of these features.


```python
# Summary statistics & outlier check on key numeric variables
display(
    analysis_df.drop(columns=["game_pk"], errors="ignore")
    .describe()
    .T[["count", "mean", "std", "min", "50%", "max"]]
    .round(2)
)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>50%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>release_speed</th>
      <td>337083.0</td>
      <td>89.86</td>
      <td>6.09</td>
      <td>30.60</td>
      <td>90.70</td>
      <td>105.50</td>
    </tr>
    <tr>
      <th>release_pos_x</th>
      <td>337083.0</td>
      <td>-0.69</td>
      <td>1.96</td>
      <td>-4.90</td>
      <td>-1.48</td>
      <td>5.08</td>
    </tr>
    <tr>
      <th>release_pos_z</th>
      <td>337083.0</td>
      <td>5.72</td>
      <td>0.51</td>
      <td>1.06</td>
      <td>5.76</td>
      <td>8.08</td>
    </tr>
    <tr>
      <th>zone</th>
      <td>337083.0</td>
      <td>7.66</td>
      <td>4.21</td>
      <td>1.00</td>
      <td>7.00</td>
      <td>14.00</td>
    </tr>
    <tr>
      <th>balls</th>
      <td>337083.0</td>
      <td>1.02</td>
      <td>0.99</td>
      <td>0.00</td>
      <td>1.00</td>
      <td>3.00</td>
    </tr>
    <tr>
      <th>strikes</th>
      <td>337083.0</td>
      <td>1.09</td>
      <td>0.81</td>
      <td>0.00</td>
      <td>1.00</td>
      <td>2.00</td>
    </tr>
    <tr>
      <th>pfx_x</th>
      <td>337083.0</td>
      <td>-0.14</td>
      <td>0.90</td>
      <td>-2.92</td>
      <td>-0.22</td>
      <td>2.30</td>
    </tr>
    <tr>
      <th>pfx_z</th>
      <td>337083.0</td>
      <td>0.58</td>
      <td>0.69</td>
      <td>-1.86</td>
      <td>0.62</td>
      <td>2.48</td>
    </tr>
    <tr>
      <th>plate_x</th>
      <td>337083.0</td>
      <td>0.02</td>
      <td>0.59</td>
      <td>-3.03</td>
      <td>0.02</td>
      <td>3.23</td>
    </tr>
    <tr>
      <th>plate_z</th>
      <td>337083.0</td>
      <td>2.30</td>
      <td>0.72</td>
      <td>-1.72</td>
      <td>2.32</td>
      <td>5.28</td>
    </tr>
    <tr>
      <th>on_3b</th>
      <td>337083.0</td>
      <td>0.10</td>
      <td>0.30</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>on_2b</th>
      <td>337083.0</td>
      <td>0.20</td>
      <td>0.40</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>on_1b</th>
      <td>337083.0</td>
      <td>0.32</td>
      <td>0.46</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>outs_when_up</th>
      <td>337083.0</td>
      <td>0.99</td>
      <td>0.82</td>
      <td>0.00</td>
      <td>1.00</td>
      <td>2.00</td>
    </tr>
    <tr>
      <th>inning</th>
      <td>337083.0</td>
      <td>4.97</td>
      <td>2.59</td>
      <td>1.00</td>
      <td>5.00</td>
      <td>13.00</td>
    </tr>
    <tr>
      <th>vx0</th>
      <td>337083.0</td>
      <td>2.10</td>
      <td>5.84</td>
      <td>-15.73</td>
      <td>4.09</td>
      <td>17.61</td>
    </tr>
    <tr>
      <th>vy0</th>
      <td>337083.0</td>
      <td>-130.72</td>
      <td>8.82</td>
      <td>-153.35</td>
      <td>-132.02</td>
      <td>-41.50</td>
    </tr>
    <tr>
      <th>vz0</th>
      <td>337083.0</td>
      <td>-3.54</td>
      <td>2.54</td>
      <td>-14.04</td>
      <td>-3.63</td>
      <td>13.88</td>
    </tr>
    <tr>
      <th>ax</th>
      <td>337083.0</td>
      <td>-2.34</td>
      <td>11.18</td>
      <td>-33.31</td>
      <td>-2.54</td>
      <td>28.36</td>
    </tr>
    <tr>
      <th>ay</th>
      <td>337083.0</td>
      <td>27.47</td>
      <td>4.15</td>
      <td>3.17</td>
      <td>27.36</td>
      <td>46.44</td>
    </tr>
    <tr>
      <th>az</th>
      <td>337083.0</td>
      <td>-24.20</td>
      <td>8.67</td>
      <td>-49.38</td>
      <td>-24.63</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>sz_top</th>
      <td>337083.0</td>
      <td>3.21</td>
      <td>0.10</td>
      <td>2.91</td>
      <td>3.21</td>
      <td>3.54</td>
    </tr>
    <tr>
      <th>sz_bot</th>
      <td>337083.0</td>
      <td>1.62</td>
      <td>0.05</td>
      <td>1.47</td>
      <td>1.62</td>
      <td>1.79</td>
    </tr>
    <tr>
      <th>effective_speed</th>
      <td>337083.0</td>
      <td>90.12</td>
      <td>6.25</td>
      <td>27.10</td>
      <td>91.00</td>
      <td>107.80</td>
    </tr>
    <tr>
      <th>release_spin_rate</th>
      <td>337083.0</td>
      <td>2260.44</td>
      <td>372.64</td>
      <td>15.00</td>
      <td>2302.00</td>
      <td>3599.00</td>
    </tr>
    <tr>
      <th>release_extension</th>
      <td>337083.0</td>
      <td>6.44</td>
      <td>0.45</td>
      <td>2.80</td>
      <td>6.50</td>
      <td>8.60</td>
    </tr>
    <tr>
      <th>release_pos_y</th>
      <td>337083.0</td>
      <td>54.06</td>
      <td>0.45</td>
      <td>51.85</td>
      <td>54.05</td>
      <td>57.68</td>
    </tr>
    <tr>
      <th>at_bat_number</th>
      <td>337083.0</td>
      <td>38.75</td>
      <td>22.58</td>
      <td>1.00</td>
      <td>38.00</td>
      <td>121.00</td>
    </tr>
    <tr>
      <th>pitch_number</th>
      <td>337083.0</td>
      <td>3.30</td>
      <td>1.82</td>
      <td>1.00</td>
      <td>3.00</td>
      <td>17.00</td>
    </tr>
    <tr>
      <th>spin_axis</th>
      <td>337083.0</td>
      <td>180.07</td>
      <td>71.70</td>
      <td>0.00</td>
      <td>202.00</td>
      <td>360.00</td>
    </tr>
    <tr>
      <th>bat_score_diff</th>
      <td>337083.0</td>
      <td>-0.05</td>
      <td>3.18</td>
      <td>-22.00</td>
      <td>0.00</td>
      <td>22.00</td>
    </tr>
    <tr>
      <th>age_pit_legacy</th>
      <td>337083.0</td>
      <td>28.96</td>
      <td>3.77</td>
      <td>21.00</td>
      <td>28.00</td>
      <td>43.00</td>
    </tr>
    <tr>
      <th>age_bat_legacy</th>
      <td>337083.0</td>
      <td>27.78</td>
      <td>3.68</td>
      <td>20.00</td>
      <td>27.00</td>
      <td>40.00</td>
    </tr>
    <tr>
      <th>n_thruorder_pitcher</th>
      <td>337083.0</td>
      <td>1.48</td>
      <td>0.70</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>4.00</td>
    </tr>
    <tr>
      <th>n_priorpa_thisgame_player_at_bat</th>
      <td>337083.0</td>
      <td>1.53</td>
      <td>1.26</td>
      <td>0.00</td>
      <td>1.00</td>
      <td>6.00</td>
    </tr>
    <tr>
      <th>api_break_z_with_gravity</th>
      <td>337083.0</td>
      <td>2.29</td>
      <td>1.08</td>
      <td>0.22</td>
      <td>2.19</td>
      <td>26.34</td>
    </tr>
    <tr>
      <th>api_break_x_arm</th>
      <td>337083.0</td>
      <td>0.38</td>
      <td>0.83</td>
      <td>-2.92</td>
      <td>0.56</td>
      <td>2.58</td>
    </tr>
    <tr>
      <th>api_break_x_batter_in</th>
      <td>337083.0</td>
      <td>-0.13</td>
      <td>0.90</td>
      <td>-2.31</td>
      <td>-0.24</td>
      <td>2.92</td>
    </tr>
    <tr>
      <th>arm_angle</th>
      <td>337083.0</td>
      <td>37.25</td>
      <td>12.66</td>
      <td>-66.50</td>
      <td>38.20</td>
      <td>83.30</td>
    </tr>
    <tr>
      <th>is_whiff</th>
      <td>337083.0</td>
      <td>0.23</td>
      <td>0.42</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1.00</td>
    </tr>
  </tbody>
</table>
</div>


We do not see any prominent outliers that cannot be explained. For example, the 15 RPM pitch (minimum of `release_spin_rate`) can be attributed to Milwaukee Brewers first baseman Andrew Vaughn, who threw a 15 RPM (and 12 RPM!) knuckleball in his [appearance as pitcher](https://www.youtube.com/watch?v=4GsWWdgrkpw) during the Brewers' blowout loss to the San Francisco Giants on July 29. 

Before visualizing individual distributions and training linear/logistic models, we screen our numeric predictors for severe multicollinearity ($\vert{}r\vert{} \ge 0.85$). 

Since Statcast exports both raw kinematics (accelerations and 3D velocity components) and derived pitch metrics (movement in feet and release speed), retaining deterministic duplicates can inflate coefficient variance in unregularized regression and dilute feature importance in tree ensembles.


```python
# Correlation check among numeric features
num_eda_cols = [
    c for c in analysis_df.select_dtypes(include=["number"]).columns
    if c not in ["is_whiff", "game_pk"]
]
corr_matrix = analysis_df[num_eda_cols].corr()

# Identify highly correlated pairs (|r| >= 0.85)
high_corr = (
    corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    .stack()
    .reset_index()
    .set_axis(["Feature 1", "Feature 2", "Correlation"], axis=1)
    .loc[lambda d: d["Correlation"].abs() >= 0.85]
    .sort_values("Correlation", key=abs, ascending=False)
)
print("Highly correlated numeric pairs (|r| >= 0.85):")
display(high_corr.round(4))
```

    Highly correlated numeric pairs (|r| >= 0.85):



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Feature 1</th>
      <th>Feature 2</th>
      <th>Correlation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>588</th>
      <td>sz_top</td>
      <td>sz_bot</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>15</th>
      <td>release_speed</td>
      <td>vy0</td>
      <td>-0.9998</td>
    </tr>
    <tr>
      <th>650</th>
      <td>release_extension</td>
      <td>release_pos_y</td>
      <td>-0.9979</td>
    </tr>
    <tr>
      <th>494</th>
      <td>vy0</td>
      <td>effective_speed</td>
      <td>-0.9922</td>
    </tr>
    <tr>
      <th>22</th>
      <td>release_speed</td>
      <td>effective_speed</td>
      <td>0.9917</td>
    </tr>
    <tr>
      <th>257</th>
      <td>pfx_z</td>
      <td>az</td>
      <td>0.9852</td>
    </tr>
    <tr>
      <th>224</th>
      <td>pfx_x</td>
      <td>ax</td>
      <td>0.9821</td>
    </tr>
    <tr>
      <th>453</th>
      <td>inning</td>
      <td>at_bat_number</td>
      <td>0.9755</td>
    </tr>
    <tr>
      <th>51</th>
      <td>release_pos_x</td>
      <td>vx0</td>
      <td>-0.9421</td>
    </tr>
    <tr>
      <th>584</th>
      <td>az</td>
      <td>api_break_z_with_gravity</td>
      <td>-0.9088</td>
    </tr>
    <tr>
      <th>506</th>
      <td>vy0</td>
      <td>api_break_z_with_gravity</td>
      <td>0.8793</td>
    </tr>
    <tr>
      <th>34</th>
      <td>release_speed</td>
      <td>api_break_z_with_gravity</td>
      <td>-0.8792</td>
    </tr>
    <tr>
      <th>632</th>
      <td>effective_speed</td>
      <td>api_break_z_with_gravity</td>
      <td>-0.8771</td>
    </tr>
    <tr>
      <th>272</th>
      <td>pfx_z</td>
      <td>api_break_z_with_gravity</td>
      <td>-0.8738</td>
    </tr>
  </tbody>
</table>
</div>


The correlation matrix confirms several near-exact physics identities ($\vert{}r\vert{} > 0.97$): `release_speed` vs. `vy0` ($r = -0.9998$) and `effective_speed` ($r = 0.9917$), `release_extension` vs. `release_pos_y` ($r = -0.9979$), movement (`pfx_x`, `pfx_z`) vs. raw accelerations (`ax`, `az`), and `inning` vs. `at_bat_number` ($r = 0.9755$). We first use `vy0` alongside `vx0` and `vz0` in our 3D velocity-vector visualization below to inspect initial trajectory separation in native Statcast coordinates, and then prune the redundant duplicates prior to modeling.

We choose to retain these columns for now so we can utilize them to give us some information about our dataset itself. We make paired interactive bar charts and histograms using Altair to examine the difference in whiff rate vs contact rate with respect to specific categorical or numerical features.


```python
# Interactive Categorical Breakdown (Altair)
categories = [
    c for c in ["pitch_name", "zone", "inning", "stand", "p_throws", "balls", "strikes", "outs_when_up"]
    if c in analysis_df.columns
]

def assign_sort_order(df):
    order = pd.Series(0.0, index=df.index)
    num_mask = df["category"].isin(["zone", "inning"])
    order[num_mask] = pd.to_numeric(df.loc[num_mask, "value"], errors="coerce")

    stand_mask = df["category"] == "stand"
    order[stand_mask] = df.loc[stand_mask, "value"].map({"L": 1, "R": 2}).fillna(99)

    pt_mask = df["category"] == "pitch_name"
    order[pt_mask] = -df.loc[pt_mask, "swings"]
    return order

agg_df = (
    analysis_df.assign(swing_result=lambda d: d["is_whiff"].map({1: "Whiff", 0: "Non-Whiff"}))
    .melt(id_vars=["swing_result"], value_vars=categories, var_name="category", value_name="value")
    .dropna(subset=["value", "swing_result"])
    .assign(
        value=lambda d: d["value"].apply(
            lambda x: str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
        )
    )
    .groupby(["swing_result", "category", "value"], as_index=False)
    .size()
    .rename(columns={"size": "swings"})
    .assign(
        pct=lambda d: d["swings"] / d.groupby(["swing_result", "category"])["swings"].transform("sum"),
        sort_order=assign_sort_order,
    )
)

cat_dropdown = alt.binding_select(options=categories, name="Group By: ")
cat_select = alt.selection_point(fields=["category"], bind=cat_dropdown, value=categories[0])

cat_chart = (
    alt.Chart(agg_df)
    .mark_bar()
    .encode(
        x=alt.X("value:N", title="Selected Parameter", sort=alt.SortField(field="sort_order", order="ascending")),
        y=alt.Y("pct:Q", title="Share of Swings", axis=alt.Axis(format=".0%")),
        color=alt.Color(
            "swing_result:N",
            legend=None,
            scale=alt.Scale(domain=["Whiff", "Non-Whiff"], range=["#e45756", "#4c78a8"]),
        ),
        tooltip=[
            alt.Tooltip("swing_result:N", title="Result"),
            alt.Tooltip("category:N", title="Grouped By"),
            alt.Tooltip("value:N", title="Category Value"),
            alt.Tooltip("pct:Q", title="Share", format=".1%"),
            alt.Tooltip("swings:Q", title="True Swing Count", format=","),
        ],
    )
    .transform_filter(cat_select)
    .properties(width=350, height=350)
    .facet(
        column=alt.Column(
            "swing_result:N",
            title=None,
            sort=["Whiff", "Non-Whiff"],
            header=alt.Header(labelFontSize=14, labelFontWeight="bold"),
        )
    )
    .add_params(cat_select)
    .resolve_scale(x="independent")
)
cat_chart
```





<style>
  #altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29.vega-embed {
    width: 100%;
    display: flex;
  }

  #altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29.vega-embed details,
  #altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29.vega-embed details summary {
    position: relative;
  }
</style>
<div id="altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29"></div>
<script type="text/javascript">
  var VEGA_DEBUG = (typeof VEGA_DEBUG == "undefined") ? {} : VEGA_DEBUG;
  (function(spec, embedOpt){
    let outputDiv = document.currentScript.previousElementSibling;
    if (outputDiv.id !== "altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29") {
      outputDiv = document.getElementById("altair-viz-f8a277b7b21c4c6c81fe797e3c8fde29");
    }

    const paths = {
      "vega": "https://cdn.jsdelivr.net/npm/vega@6?noext",
      "vega-lib": "https://cdn.jsdelivr.net/npm/vega-lib?noext",
      "vega-lite": "https://cdn.jsdelivr.net/npm/vega-lite@6.4.1?noext",
      "vega-embed": "https://cdn.jsdelivr.net/npm/vega-embed@7?noext",
    };

    function maybeLoadScript(lib, version) {
      var key = `${lib.replace("-", "")}_version`;
      return (VEGA_DEBUG[key] == version) ?
        Promise.resolve(paths[lib]) :
        new Promise(function(resolve, reject) {
          var s = document.createElement('script');
          document.getElementsByTagName("head")[0].appendChild(s);
          s.async = true;
          s.onload = () => {
            VEGA_DEBUG[key] = version;
            return resolve(paths[lib]);
          };
          s.onerror = () => reject(`Error loading script: ${paths[lib]}`);
          s.src = paths[lib];
        });
    }

    function showError(err) {
      outputDiv.innerHTML = `<div class="error" style="color:red;">${err}</div>`;
      throw err;
    }

    function displayChart(vegaEmbed) {
      vegaEmbed(outputDiv, spec, embedOpt)
        .catch(err => showError(`Javascript Error: ${err.message}<br>This usually means there's a typo in your chart specification. See the javascript console for the full traceback.`));
    }

    if(typeof define === "function" && define.amd) {
      requirejs.config({paths});
      let deps = ["vega-embed"];
      require(deps, displayChart, err => showError(`Error loading script: ${err.message}`));
    } else {
      maybeLoadScript("vega", "6")
        .then(() => maybeLoadScript("vega-lite", "6.4.1"))
        .then(() => maybeLoadScript("vega-embed", "7"))
        .catch(showError)
        .then(() => displayChart(vegaEmbed));
    }
  })({"config": {"view": {"continuousWidth": 300, "continuousHeight": 300}}, "data": {"name": "data-25aa65d37675791b3d3c124c25dbf1bf"}, "facet": {"column": {"field": "swing_result", "header": {"labelFontSize": 14, "labelFontWeight": "bold"}, "sort": ["Whiff", "Non-Whiff"], "title": null, "type": "nominal"}}, "spec": {"mark": {"type": "bar"}, "encoding": {"color": {"field": "swing_result", "legend": null, "scale": {"domain": ["Whiff", "Non-Whiff"], "range": ["#e45756", "#4c78a8"]}, "type": "nominal"}, "tooltip": [{"field": "swing_result", "title": "Result", "type": "nominal"}, {"field": "category", "title": "Grouped By", "type": "nominal"}, {"field": "value", "title": "Category Value", "type": "nominal"}, {"field": "pct", "format": ".1%", "title": "Share", "type": "quantitative"}, {"field": "swings", "format": ",", "title": "True Swing Count", "type": "quantitative"}], "x": {"field": "value", "sort": {"field": "sort_order", "order": "ascending"}, "title": "Selected Parameter", "type": "nominal"}, "y": {"axis": {"format": ".0%"}, "field": "pct", "title": "Share of Swings", "type": "quantitative"}}, "height": 350, "name": "view_19d8b9bc423c93b5_0", "transform": [{"filter": {"param": "param_b9302aefc5d499f8"}}], "width": 350}, "params": [{"name": "param_b9302aefc5d499f8", "select": {"type": "point", "fields": ["category"]}, "bind": {"input": "select", "options": ["pitch_name", "zone", "inning", "stand", "p_throws", "balls", "strikes", "outs_when_up"], "name": "Group By: "}, "value": "pitch_name", "views": ["view_19d8b9bc423c93b5_0"]}], "resolve": {"scale": {"x": "independent"}}, "$schema": "https://vega.github.io/schema/vega-lite/v6.4.1.json", "datasets": {"data-25aa65d37675791b3d3c124c25dbf1bf": [{"swing_result": "Non-Whiff", "category": "balls", "value": "0", "swings": 95601, "pct": 0.3679806311802586, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "balls", "value": "1", "swings": 82368, "pct": 0.3170451002505783, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "balls", "value": "2", "swings": 53873, "pct": 0.207364154596438, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "balls", "value": "3", "swings": 27957, "pct": 0.10761011397272507, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "1", "swings": 29404, "pct": 0.11317980438723782, "sort_order": 1.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "10", "swings": 2227, "pct": 0.008572011439612932, "sort_order": 10.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "11", "swings": 597, "pct": 0.0022979303230574407, "sort_order": 11.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "12", "swings": 220, "pct": 0.0008468084942590234, "sort_order": 12.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "13", "swings": 36, "pct": 0.0001385686626969311, "sort_order": 13.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "2", "swings": 28594, "pct": 0.11006200947655688, "sort_order": 2.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "3", "swings": 29420, "pct": 0.11324139045954758, "sort_order": 3.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "4", "swings": 29536, "pct": 0.11368788948379324, "sort_order": 4.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "5", "swings": 29639, "pct": 0.11408434982428724, "sort_order": 5.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "6", "swings": 29375, "pct": 0.11306817963117641, "sort_order": 6.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "7", "swings": 28962, "pct": 0.11147848913968106, "sort_order": 7.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "8", "swings": 29619, "pct": 0.11400736723390005, "sort_order": 8.0}, {"swing_result": "Non-Whiff", "category": "inning", "value": "9", "swings": 22170, "pct": 0.08533520144419339, "sort_order": 9.0}, {"swing_result": "Non-Whiff", "category": "outs_when_up", "value": "0", "swings": 89762, "pct": 0.3455055639167202, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "outs_when_up", "value": "1", "swings": 86547, "pct": 0.3331306125119804, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "outs_when_up", "value": "2", "swings": 83490, "pct": 0.32136382357129933, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "p_throws", "value": "L", "swings": 77828, "pct": 0.29957005223268757, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "p_throws", "value": "R", "swings": 181971, "pct": 0.7004299477673124, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "4-Seam Fastball", "swings": 86640, "pct": 0.33348858155728084, "sort_order": -86640.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Changeup", "swings": 27912, "pct": 0.1074369031443539, "sort_order": -27912.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Curveball", "swings": 12870, "pct": 0.04953829691415287, "sort_order": -12870.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Cutter", "swings": 22186, "pct": 0.08539678751650315, "sort_order": -22186.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Eephus", "swings": 488, "pct": 0.0018783752054472881, "sort_order": -488.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Forkball", "swings": 115, "pct": 0.0004426498947263076, "sort_order": -115.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Knuckle Curve", "swings": 3537, "pct": 0.01361437110997348, "sort_order": -3537.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Knuckleball", "swings": 99, "pct": 0.0003810638224165605, "sort_order": -99.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Other", "swings": 343, "pct": 0.0013202514251402044, "sort_order": -343.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Sinker", "swings": 47550, "pct": 0.18302610864552982, "sort_order": -47550.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Slider", "swings": 30630, "pct": 0.1178988371779722, "sort_order": -30630.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Slow Curve", "swings": 39, "pct": 0.00015011605125500867, "sort_order": -39.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Slurve", "swings": 940, "pct": 0.003618181748197645, "sort_order": -940.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Split-Finger", "swings": 7867, "pct": 0.030281101928798803, "sort_order": -7867.0}, {"swing_result": "Non-Whiff", "category": "pitch_name", "value": "Sweeper", "swings": 18583, "pct": 0.07152837385825196, "sort_order": -18583.0}, {"swing_result": "Non-Whiff", "category": "stand", "value": "L", "swings": 127136, "pct": 0.48936293057325086, "sort_order": 1.0}, {"swing_result": "Non-Whiff", "category": "stand", "value": "R", "swings": 132663, "pct": 0.5106370694267491, "sort_order": 2.0}, {"swing_result": "Non-Whiff", "category": "strikes", "value": "0", "swings": 74579, "pct": 0.2870642304242895, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "strikes", "value": "1", "swings": 86022, "pct": 0.33110981951431684, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "strikes", "value": "2", "swings": 99198, "pct": 0.38182595006139364, "sort_order": 0.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "1", "swings": 15837, "pct": 0.0609586641980916, "sort_order": 1.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "11", "swings": 15744, "pct": 0.0606006951527912, "sort_order": 11.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "12", "swings": 14310, "pct": 0.05508104342203011, "sort_order": 12.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "13", "swings": 17469, "pct": 0.0672404435736858, "sort_order": 13.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "14", "swings": 19509, "pct": 0.07509266779317857, "sort_order": 14.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "2", "swings": 22954, "pct": 0.088352918987371, "sort_order": 2.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "3", "swings": 14491, "pct": 0.05577773586503412, "sort_order": 3.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "4", "swings": 23405, "pct": 0.09008887640060201, "sort_order": 4.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "5", "swings": 34437, "pct": 0.13255247325817265, "sort_order": 5.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "6", "swings": 23510, "pct": 0.09049303500013473, "sort_order": 6.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "7", "swings": 15867, "pct": 0.061074138083672375, "sort_order": 7.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "8", "swings": 24952, "pct": 0.09604347976705069, "sort_order": 8.0}, {"swing_result": "Non-Whiff", "category": "zone", "value": "9", "swings": 17314, "pct": 0.06664382849818513, "sort_order": 9.0}, {"swing_result": "Whiff", "category": "balls", "value": "0", "swings": 31694, "pct": 0.4100978210237565, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "balls", "value": "1", "swings": 25745, "pct": 0.33312199161534084, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "balls", "value": "2", "swings": 14176, "pct": 0.18342735883235858, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "balls", "value": "3", "swings": 5669, "pct": 0.07335282852854406, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "inning", "value": "1", "swings": 9112, "pct": 0.11790280006210858, "sort_order": 1.0}, {"swing_result": "Whiff", "category": "inning", "value": "10", "swings": 652, "pct": 0.008436416334558253, "sort_order": 10.0}, {"swing_result": "Whiff", "category": "inning", "value": "11", "swings": 192, "pct": 0.002484343460483412, "sort_order": 11.0}, {"swing_result": "Whiff", "category": "inning", "value": "12", "swings": 53, "pct": 0.0006857823094042751, "sort_order": 12.0}, {"swing_result": "Whiff", "category": "inning", "value": "13", "swings": 9, "pct": 0.00011645359971015993, "sort_order": 13.0}, {"swing_result": "Whiff", "category": "inning", "value": "2", "swings": 8785, "pct": 0.11367165260597277, "sort_order": 2.0}, {"swing_result": "Whiff", "category": "inning", "value": "3", "swings": 8257, "pct": 0.1068397080896434, "sort_order": 3.0}, {"swing_result": "Whiff", "category": "inning", "value": "4", "swings": 8257, "pct": 0.1068397080896434, "sort_order": 4.0}, {"swing_result": "Whiff", "category": "inning", "value": "5", "swings": 8174, "pct": 0.10576574711453858, "sort_order": 5.0}, {"swing_result": "Whiff", "category": "inning", "value": "6", "swings": 8587, "pct": 0.11110967341234926, "sort_order": 6.0}, {"swing_result": "Whiff", "category": "inning", "value": "7", "swings": 8893, "pct": 0.11506909580249469, "sort_order": 7.0}, {"swing_result": "Whiff", "category": "inning", "value": "8", "swings": 8911, "pct": 0.11530200300191501, "sort_order": 8.0}, {"swing_result": "Whiff", "category": "inning", "value": "9", "swings": 7402, "pct": 0.0957766161171782, "sort_order": 9.0}, {"swing_result": "Whiff", "category": "outs_when_up", "value": "0", "swings": 24583, "pct": 0.3180865379638735, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "outs_when_up", "value": "1", "swings": 26048, "pct": 0.3370425961389162, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "outs_when_up", "value": "2", "swings": 26653, "pct": 0.3448708658972103, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "p_throws", "value": "L", "swings": 23251, "pct": 0.30085140520676984, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "p_throws", "value": "R", "swings": 54033, "pct": 0.6991485947932302, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "4-Seam Fastball", "swings": 19984, "pct": 0.25857874851198176, "sort_order": -19984.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Changeup", "swings": 11834, "pct": 0.15312354433000364, "sort_order": -11834.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Curveball", "swings": 5281, "pct": 0.06833238445215051, "sort_order": -5281.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Cutter", "swings": 5776, "pct": 0.07473733243620931, "sort_order": -5776.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Eephus", "swings": 17, "pct": 0.00021996791056363543, "sort_order": -17.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Forkball", "swings": 82, "pct": 0.0010610216862481237, "sort_order": -82.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Knuckle Curve", "swings": 1687, "pct": 0.021828580301226645, "sort_order": -1687.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Knuckleball", "swings": 26, "pct": 0.00033642151027379533, "sort_order": -26.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Other", "swings": 19, "pct": 0.0002458464882770043, "sort_order": -19.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Sinker", "swings": 6262, "pct": 0.08102582682055794, "sort_order": -6262.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Slider", "swings": 14260, "pct": 0.18451425909632008, "sort_order": -14260.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Slow Curve", "swings": 19, "pct": 0.0002458464882770043, "sort_order": -19.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Slurve", "swings": 378, "pct": 0.004891051187826717, "sort_order": -378.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Split-Finger", "swings": 3837, "pct": 0.04964805134309818, "sort_order": -3837.0}, {"swing_result": "Whiff", "category": "pitch_name", "value": "Sweeper", "swings": 7822, "pct": 0.10121111743698566, "sort_order": -7822.0}, {"swing_result": "Whiff", "category": "stand", "value": "L", "swings": 36875, "pct": 0.4771362765902386, "sort_order": 1.0}, {"swing_result": "Whiff", "category": "stand", "value": "R", "swings": 40409, "pct": 0.5228637234097614, "sort_order": 2.0}, {"swing_result": "Whiff", "category": "strikes", "value": "0", "swings": 22806, "pct": 0.29509342166554525, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "strikes", "value": "1", "swings": 26428, "pct": 0.3419595259044563, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "strikes", "value": "2", "swings": 28050, "pct": 0.3629470524299985, "sort_order": 0.0}, {"swing_result": "Whiff", "category": "zone", "value": "1", "swings": 3283, "pct": 0.04247968531649501, "sort_order": 1.0}, {"swing_result": "Whiff", "category": "zone", "value": "11", "swings": 6403, "pct": 0.08285026654935045, "sort_order": 11.0}, {"swing_result": "Whiff", "category": "zone", "value": "12", "swings": 5720, "pct": 0.07401273226023498, "sort_order": 12.0}, {"swing_result": "Whiff", "category": "zone", "value": "13", "swings": 13685, "pct": 0.17707416800372652, "sort_order": 13.0}, {"swing_result": "Whiff", "category": "zone", "value": "14", "swings": 20179, "pct": 0.26110190983903525, "sort_order": 14.0}, {"swing_result": "Whiff", "category": "zone", "value": "2", "swings": 4618, "pct": 0.05975363594016873, "sort_order": 2.0}, {"swing_result": "Whiff", "category": "zone", "value": "3", "swings": 3134, "pct": 0.04055173127684902, "sort_order": 3.0}, {"swing_result": "Whiff", "category": "zone", "value": "4", "swings": 2652, "pct": 0.03431499404792713, "sort_order": 4.0}, {"swing_result": "Whiff", "category": "zone", "value": "5", "swings": 3476, "pct": 0.0449769680658351, "sort_order": 5.0}, {"swing_result": "Whiff", "category": "zone", "value": "6", "swings": 2911, "pct": 0.0376662698618084, "sort_order": 6.0}, {"swing_result": "Whiff", "category": "zone", "value": "7", "swings": 3248, "pct": 0.04202681020651105, "sort_order": 7.0}, {"swing_result": "Whiff", "category": "zone", "value": "8", "swings": 4105, "pct": 0.053115780756689615, "sort_order": 8.0}, {"swing_result": "Whiff", "category": "zone", "value": "9", "swings": 3870, "pct": 0.05007504787536877, "sort_order": 9.0}]}}, {"mode": "vega-lite"});
</script>



As expected, whiff and non-whiff rates are highest with 4-seam fastballs, due to the selection bias stemming from the sheer volume of 4-seamers thrown at all levels of baseball. It also makes sense how sliders, changeups, and sweepers (traditionally thrown for hitters to chase) are so high up on the list (at about 18.5%, 15.3%, and 10.1%, respectively, of overall whiffs). \
We expected hitters to mostly whiff on pitches outside the zone (when they chase), but we were surprised to find the sheer number of players in the modern game who are "fishing" for pitches by whiffing when the ball is thrown in zones 13 and 14 (below the strike zone). By contrast, it makes sense that the most contact is made by batters when the pitches are thrown in the "middle" sections of the plate (zones 2, 4, 5, 6, and 8 form a cross), with the highest contact rate coming "middle-middle" (in zone 5). An actual heatmap with an arbitrary strike zone is shown below, as well as the MLB definition of boxes in the strike zone for labeling. \
It also is interesting how whiff rate trends downwards as the game progresses, and then jumps back up in the 6th, 7th, and 8th innings (when relievers come in and throw new arsenals of pitches that batters don't get as many repetitions to see and time). In the ninth, potentially due to selection bias of home teams not batting in a successful save situation, or simply because losing teams are more disciplined at the plate to try and rally for a score, we see the whiff rates fall drastically compared to earlier innings. The extra innings are included here for reference, but due to their small sample sizes, they are completely dwarfed by the other inning values. \
What surprised us a bit was how right-handed hitters whiffed more than lefties, with hitters overall whiffing markedly more against southpaws than right-handed pitchers. \
Also expected was hitters whiffing and making less contact as the number of balls in an at-bat (AB) increases. Traditionally speaking, players are much more likely to take pitches than swing when up in the count, unless they are confident in their ability to recognize the incoming pitch with their advantage in the count. \
Similarly, we observe that hitters are whiffing more as the number of strikes in the count increases. As the number of strikes increases, hitters are taught to "defend the plate", where they attempt to "break up" pitches with their bats (make contact) and live to fight another day. With this in mind, pitchers will often throw off-speed pitches or pitches outside the zone intentionally to force the batters into compromised positions where their swing outcomes become sub-optimal. \
Finally, batters don't seem to obviously whiff more or make more contact depending on the out situation, which is an interesting but logical observation, since batters are taught to treat every AB as independent and approach it the same way.

![MLB strike zone](zones.png) \
Above is an image showing the specific breakdown of the MLB strike zone.


```python
# Whiffs by strike zone (whiffs only)
loc = analysis_df.dropna(subset=["plate_x", "plate_z"]).copy()
loc["x_bin"] = pd.cut(loc["plate_x"], bins=np.arange(-2, 2.01, 0.25))
loc["z_bin"] = pd.cut(loc["plate_z"], bins=np.arange(0, 5.01, 0.25))

grid = loc.pivot_table(index="z_bin", columns="x_bin", values="is_whiff",
                       aggfunc="mean", observed=False)
counts = loc.pivot_table(index="z_bin", columns="x_bin", values="is_whiff",
                         aggfunc="size", observed=False)
grid = grid.where(counts >= 50)

fig, ax = plt.subplots(figsize=(6, 7))
im = ax.imshow(grid, origin="lower", extent=[-2, 2, 0, 5], cmap="Reds", aspect="auto")
ax.add_patch(plt.Rectangle((-0.83, 1.5), 1.66, 2.0, fill=False, color="black", lw=2))
fig.colorbar(im, label="Whiff rate")
ax.set_xlabel("Horizontal location, catcher's view (ft)")
ax.set_ylabel("Height (ft)")
ax.set_title("Whiff Rate by Pitch Location")
plt.show()
```


    
![png](final_project_clean_files/final_project_clean_21_0.png)
    


This heatmap above correlates with our analysis in the interactive bar chart. We see that hitters are whiffing mostly when the pitches are thrown below the zone (darkest red regions), whereas hitters are more disciplined with whiffing above the zone. An interesting (and comforting) observation is that hitters are rarely whiffing in the zone (which is a great thing for fans to see)! 

We also create a heatmap that shows batter whiff rate by count (note that we are also only focusing on whiffs here). The count in any particular AB in baseball can be:
1) 0-0 (beginning of an AB)
2) 0-1 (one strike, no balls, advantage to pitcher)
3) 0-2 (two strikes, no balls, most advantageous to pitcher)
4) 1-0 (one ball, no strikes, slight advantage to batter)
5) 2-0 (two balls, no strikes, moderately advantageous to batter)
6) 3-0 (three balls, no strikes, most advantageous to batter)
7) 1-1 (one ball, one strike, slight advantage to pitcher)
8) 1-2 (one ball, two strikes, advantage to pitcher because next strike ends the AB in their favor)
9) 2-1 (two balls, one strike, advantageous to batter)
10) 2-2 (even count, slightly advantageous to pitcher)
11) 3-1 (three balls, one strike, highly advantageous to batter)
12) 3-2 (full count, highest leverage situation, next pitch can decide the AB in either pitcher or batter's favor)


```python
count_grid = analysis_df[analysis_df["balls"] <= 3].pivot_table(
    index="balls", columns="strikes", values="is_whiff", aggfunc="mean")

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(count_grid, cmap="Reds")
for i in range(count_grid.shape[0]):
    for j in range(count_grid.shape[1]):
        ax.text(j, i, f"{count_grid.iloc[i, j]:.3f}", ha="center", va="center")
ax.set_xticks(range(count_grid.shape[1]), count_grid.columns)
ax.set_yticks(range(count_grid.shape[0]), count_grid.index)
ax.set_xlabel("Strikes")
ax.set_ylabel("Balls")
ax.set_title("Whiff Rate by Count")
fig.colorbar(im, label="Whiff rate")
plt.show()
```


    
![png](final_project_clean_files/final_project_clean_23_0.png)
    


We see that hitters whiff the least when the count is in their favor (3 ball-counts), whereas they whiff the most when the count is in the pitcher's favor (2-strike counts), and the maximum whiff cases occur when there are no balls (most advantageous counts for the pitcher). This is all corroborated by conventional baseball wisdom, and does not come as a surprise for our analysis.

We now move to the interactive histograms created using Altair for our numeric features.


```python
# Interactive Numeric Distributions (Altair)
metrics = [
    c for c in [
        "release_speed", "release_pos_x", "release_pos_y", "release_pos_z", "release_spin_rate",
        "pfx_x", "pfx_z", "plate_x", "plate_z", "api_break_z_with_gravity",
        "api_break_x_arm", "api_break_x_batter_in", "arm_angle", "pitch_number"
    ]
    if c in analysis_df.columns
]
num_bins = 20

binned_dfs = []
clean_pitches = analysis_df.assign(
    swing_result=lambda d: d["is_whiff"].map({1: "Whiff", 0: "Non-Whiff"})
).dropna(subset=["swing_result"])

for col in metrics:
    sub = clean_pitches[["swing_result", col]].replace([np.inf, -np.inf], np.nan).dropna()
    if sub.empty:
        continue

    c_min, c_max = sub[col].min(), sub[col].max()
    bins = np.linspace(c_min - 0.5, c_max + 0.5, num_bins + 1) if c_min == c_max else np.linspace(c_min, c_max, num_bins + 1)
    sub["bin_interval"] = pd.cut(sub[col], bins=bins, include_lowest=True)

    grouped = (
        sub.groupby(["swing_result", "bin_interval"], observed=False)
        .size()
        .reset_index(name="swings")
    )
    grouped["metric"] = col
    grouped["bin_start"] = grouped["bin_interval"].apply(lambda x: float(x.left))
    grouped["bin_end"] = grouped["bin_interval"].apply(lambda x: float(x.right))
    grouped["pct"] = grouped["swings"] / grouped.groupby("swing_result")["swings"].transform("sum")
    binned_dfs.append(grouped.drop(columns=["bin_interval"]))

hist_df = pd.concat(binned_dfs, ignore_index=True)

metric_dropdown = alt.binding_select(options=metrics, name="Select Metric: ")
metric_select = alt.selection_point(fields=["metric"], bind=metric_dropdown, value=metrics[0])

hist_chart = (
    alt.Chart(hist_df)
    .mark_rect(stroke="white", strokeWidth=0.5)
    .encode(
        x=alt.X("bin_start:Q", title="Selected Metric Value", scale=alt.Scale(zero=False)),
        x2="bin_end:Q",
        y=alt.Y("pct:Q", title="Share of Swings", axis=alt.Axis(format=".0%")),
        y2=alt.datum(0),
        color=alt.Color(
            "swing_result:N",
            legend=None,
            scale=alt.Scale(domain=["Whiff", "Non-Whiff"], range=["#e45756", "#4c78a8"]),
        ),
        tooltip=[
            alt.Tooltip("swing_result:N", title="Result"),
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("bin_start:Q", title="Bin Start", format=".2f"),
            alt.Tooltip("bin_end:Q", title="Bin End", format=".2f"),
            alt.Tooltip("pct:Q", title="Share", format=".1%"),
            alt.Tooltip("swings:Q", title="True Swing Count", format=","),
        ],
    )
    .transform_filter(metric_select)
    .properties(width=280, height=300)
    .facet(
        column=alt.Column(
            "swing_result:N",
            title=None,
            sort=["Whiff", "Non-Whiff"],
            header=alt.Header(labelFontSize=14, labelFontWeight="bold"),
        )
    )
    .add_params(metric_select)
    .resolve_scale(x="independent")
)
hist_chart
```





<style>
  #altair-viz-af567081d06a4d96811fb1675f9a462b.vega-embed {
    width: 100%;
    display: flex;
  }

  #altair-viz-af567081d06a4d96811fb1675f9a462b.vega-embed details,
  #altair-viz-af567081d06a4d96811fb1675f9a462b.vega-embed details summary {
    position: relative;
  }
</style>
<div id="altair-viz-af567081d06a4d96811fb1675f9a462b"></div>
<script type="text/javascript">
  var VEGA_DEBUG = (typeof VEGA_DEBUG == "undefined") ? {} : VEGA_DEBUG;
  (function(spec, embedOpt){
    let outputDiv = document.currentScript.previousElementSibling;
    if (outputDiv.id !== "altair-viz-af567081d06a4d96811fb1675f9a462b") {
      outputDiv = document.getElementById("altair-viz-af567081d06a4d96811fb1675f9a462b");
    }

    const paths = {
      "vega": "https://cdn.jsdelivr.net/npm/vega@6?noext",
      "vega-lib": "https://cdn.jsdelivr.net/npm/vega-lib?noext",
      "vega-lite": "https://cdn.jsdelivr.net/npm/vega-lite@6.4.1?noext",
      "vega-embed": "https://cdn.jsdelivr.net/npm/vega-embed@7?noext",
    };

    function maybeLoadScript(lib, version) {
      var key = `${lib.replace("-", "")}_version`;
      return (VEGA_DEBUG[key] == version) ?
        Promise.resolve(paths[lib]) :
        new Promise(function(resolve, reject) {
          var s = document.createElement('script');
          document.getElementsByTagName("head")[0].appendChild(s);
          s.async = true;
          s.onload = () => {
            VEGA_DEBUG[key] = version;
            return resolve(paths[lib]);
          };
          s.onerror = () => reject(`Error loading script: ${paths[lib]}`);
          s.src = paths[lib];
        });
    }

    function showError(err) {
      outputDiv.innerHTML = `<div class="error" style="color:red;">${err}</div>`;
      throw err;
    }

    function displayChart(vegaEmbed) {
      vegaEmbed(outputDiv, spec, embedOpt)
        .catch(err => showError(`Javascript Error: ${err.message}<br>This usually means there's a typo in your chart specification. See the javascript console for the full traceback.`));
    }

    if(typeof define === "function" && define.amd) {
      requirejs.config({paths});
      let deps = ["vega-embed"];
      require(deps, displayChart, err => showError(`Error loading script: ${err.message}`));
    } else {
      maybeLoadScript("vega", "6")
        .then(() => maybeLoadScript("vega-lite", "6.4.1"))
        .then(() => maybeLoadScript("vega-embed", "7"))
        .catch(showError)
        .then(() => displayChart(vegaEmbed));
    }
  })({"config": {"view": {"continuousWidth": 300, "continuousHeight": 300}}, "data": {"name": "data-6cf766ffed6d76fcccc30b7dd3c9ea9c"}, "facet": {"column": {"field": "swing_result", "header": {"labelFontSize": 14, "labelFontWeight": "bold"}, "sort": ["Whiff", "Non-Whiff"], "title": null, "type": "nominal"}}, "spec": {"mark": {"type": "rect", "stroke": "white", "strokeWidth": 0.5}, "encoding": {"color": {"field": "swing_result", "legend": null, "scale": {"domain": ["Whiff", "Non-Whiff"], "range": ["#e45756", "#4c78a8"]}, "type": "nominal"}, "tooltip": [{"field": "swing_result", "title": "Result", "type": "nominal"}, {"field": "metric", "title": "Metric", "type": "nominal"}, {"field": "bin_start", "format": ".2f", "title": "Bin Start", "type": "quantitative"}, {"field": "bin_end", "format": ".2f", "title": "Bin End", "type": "quantitative"}, {"field": "pct", "format": ".1%", "title": "Share", "type": "quantitative"}, {"field": "swings", "format": ",", "title": "True Swing Count", "type": "quantitative"}], "x": {"field": "bin_start", "scale": {"zero": false}, "title": "Selected Metric Value", "type": "quantitative"}, "x2": {"field": "bin_end"}, "y": {"axis": {"format": ".0%"}, "field": "pct", "title": "Share of Swings", "type": "quantitative"}, "y2": {"datum": 0}}, "height": 300, "name": "view_0d08c13b8b620bfc_0", "transform": [{"filter": {"param": "param_f88e256b338da3a8"}}], "width": 280}, "params": [{"name": "param_f88e256b338da3a8", "select": {"type": "point", "fields": ["metric"]}, "bind": {"input": "select", "options": ["release_speed", "release_pos_x", "release_pos_y", "release_pos_z", "release_spin_rate", "pfx_x", "pfx_z", "plate_x", "plate_z", "api_break_z_with_gravity", "api_break_x_arm", "api_break_x_batter_in", "arm_angle", "pitch_number"], "name": "Select Metric: "}, "value": "release_speed", "views": ["view_0d08c13b8b620bfc_0"]}], "resolve": {"scale": {"x": "independent"}}, "$schema": "https://vega.github.io/schema/vega-lite/v6.4.1.json", "datasets": {"data-6cf766ffed6d76fcccc30b7dd3c9ea9c": [{"swing_result": "Non-Whiff", "swings": 13, "metric": "release_speed", "bin_start": 30.599, "bin_end": 34.345, "pct": 5.003868375166956e-05}, {"swing_result": "Non-Whiff", "swings": 65, "metric": "release_speed", "bin_start": 34.345, "bin_end": 38.09, "pct": 0.0002501934187583478}, {"swing_result": "Non-Whiff", "swings": 121, "metric": "release_speed", "bin_start": 38.09, "bin_end": 41.835, "pct": 0.0004657446718424628}, {"swing_result": "Non-Whiff", "swings": 93, "metric": "release_speed", "bin_start": 41.835, "bin_end": 45.58, "pct": 0.00035796904530040533}, {"swing_result": "Non-Whiff", "swings": 93, "metric": "release_speed", "bin_start": 45.58, "bin_end": 49.325, "pct": 0.00035796904530040533}, {"swing_result": "Non-Whiff", "swings": 90, "metric": "release_speed", "bin_start": 49.325, "bin_end": 53.07, "pct": 0.0003464216567423277}, {"swing_result": "Non-Whiff", "swings": 72, "metric": "release_speed", "bin_start": 53.07, "bin_end": 56.815, "pct": 0.0002771373253938622}, {"swing_result": "Non-Whiff", "swings": 58, "metric": "release_speed", "bin_start": 56.815, "bin_end": 60.56, "pct": 0.00022324951212283342}, {"swing_result": "Non-Whiff", "swings": 54, "metric": "release_speed", "bin_start": 60.56, "bin_end": 64.305, "pct": 0.00020785299404539663}, {"swing_result": "Non-Whiff", "swings": 63, "metric": "release_speed", "bin_start": 64.305, "bin_end": 68.05, "pct": 0.0002424951597196294}, {"swing_result": "Non-Whiff", "swings": 262, "metric": "release_speed", "bin_start": 68.05, "bin_end": 71.795, "pct": 0.0010084719340721095}, {"swing_result": "Non-Whiff", "swings": 1762, "metric": "release_speed", "bin_start": 71.795, "bin_end": 75.54, "pct": 0.006782166213110905}, {"swing_result": "Non-Whiff", "swings": 7976, "metric": "release_speed", "bin_start": 75.54, "bin_end": 79.285, "pct": 0.030700657046408956}, {"swing_result": "Non-Whiff", "swings": 22331, "metric": "release_speed", "bin_start": 79.285, "bin_end": 83.03, "pct": 0.08595491129681022}, {"swing_result": "Non-Whiff", "swings": 39605, "metric": "release_speed", "bin_start": 83.03, "bin_end": 86.775, "pct": 0.15244477461422098}, {"swing_result": "Non-Whiff", "swings": 45889, "metric": "release_speed", "bin_start": 86.775, "bin_end": 90.52, "pct": 0.1766327045138742}, {"swing_result": "Non-Whiff", "swings": 64540, "metric": "release_speed", "bin_start": 90.52, "bin_end": 94.265, "pct": 0.24842281917944256}, {"swing_result": "Non-Whiff", "swings": 64872, "metric": "release_speed", "bin_start": 94.265, "bin_end": 98.01, "pct": 0.24970073017986982}, {"swing_result": "Non-Whiff", "swings": 11470, "metric": "release_speed", "bin_start": 98.01, "bin_end": 101.755, "pct": 0.044149515587049985}, {"swing_result": "Non-Whiff", "swings": 370, "metric": "release_speed", "bin_start": 101.755, "bin_end": 105.5, "pct": 0.0014241779221629029}, {"swing_result": "Whiff", "swings": 3, "metric": "release_speed", "bin_start": 30.599, "bin_end": 34.345, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 7, "metric": "release_speed", "bin_start": 34.345, "bin_end": 38.09, "pct": 9.057502199679106e-05}, {"swing_result": "Whiff", "swings": 4, "metric": "release_speed", "bin_start": 38.09, "bin_end": 41.835, "pct": 5.175715542673774e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "release_speed", "bin_start": 41.835, "bin_end": 45.58, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 2, "metric": "release_speed", "bin_start": 45.58, "bin_end": 49.325, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "release_speed", "bin_start": 49.325, "bin_end": 53.07, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "release_speed", "bin_start": 53.07, "bin_end": 56.815, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "release_speed", "bin_start": 56.815, "bin_end": 60.56, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 4, "metric": "release_speed", "bin_start": 60.56, "bin_end": 64.305, "pct": 5.175715542673774e-05}, {"swing_result": "Whiff", "swings": 8, "metric": "release_speed", "bin_start": 64.305, "bin_end": 68.05, "pct": 0.00010351431085347549}, {"swing_result": "Whiff", "swings": 106, "metric": "release_speed", "bin_start": 68.05, "bin_end": 71.795, "pct": 0.0013715646188085502}, {"swing_result": "Whiff", "swings": 662, "metric": "release_speed", "bin_start": 71.795, "bin_end": 75.54, "pct": 0.008565809223125097}, {"swing_result": "Whiff", "swings": 3057, "metric": "release_speed", "bin_start": 75.54, "bin_end": 79.285, "pct": 0.039555406034884326}, {"swing_result": "Whiff", "swings": 9024, "metric": "release_speed", "bin_start": 79.285, "bin_end": 83.03, "pct": 0.11676414264272035}, {"swing_result": "Whiff", "swings": 17176, "metric": "release_speed", "bin_start": 83.03, "bin_end": 86.775, "pct": 0.22224522540241187}, {"swing_result": "Whiff", "swings": 16768, "metric": "release_speed", "bin_start": 86.775, "bin_end": 90.52, "pct": 0.21696599554888463}, {"swing_result": "Whiff", "swings": 13242, "metric": "release_speed", "bin_start": 90.52, "bin_end": 94.265, "pct": 0.17134206304021532}, {"swing_result": "Whiff", "swings": 13715, "metric": "release_speed", "bin_start": 94.265, "bin_end": 98.01, "pct": 0.17746234666942703}, {"swing_result": "Whiff", "swings": 3282, "metric": "release_speed", "bin_start": 98.01, "bin_end": 101.755, "pct": 0.04246674602763832}, {"swing_result": "Whiff", "swings": 212, "metric": "release_speed", "bin_start": 101.755, "bin_end": 105.5, "pct": 0.0027431292376171004}, {"swing_result": "Non-Whiff", "swings": 49, "metric": "release_pos_x", "bin_start": -4.901000000000001, "bin_end": -4.401, "pct": 0.00018860734644860066}, {"swing_result": "Non-Whiff", "swings": 1218, "metric": "release_pos_x", "bin_start": -4.401, "bin_end": -3.902, "pct": 0.004688239754579502}, {"swing_result": "Non-Whiff", "swings": 3266, "metric": "release_pos_x", "bin_start": -3.902, "bin_end": -3.403, "pct": 0.012571257010227137}, {"swing_result": "Non-Whiff", "swings": 9183, "metric": "release_pos_x", "bin_start": -3.403, "bin_end": -2.904, "pct": 0.035346556376275505}, {"swing_result": "Non-Whiff", "swings": 24323, "metric": "release_pos_x", "bin_start": -2.904, "bin_end": -2.405, "pct": 0.09362237729937374}, {"swing_result": "Non-Whiff", "swings": 46146, "metric": "release_pos_x", "bin_start": -2.405, "bin_end": -1.906, "pct": 0.1776219308003495}, {"swing_result": "Non-Whiff", "swings": 52505, "metric": "release_pos_x", "bin_start": -1.906, "bin_end": -1.407, "pct": 0.20209854541395464}, {"swing_result": "Non-Whiff", "swings": 32008, "metric": "release_pos_x", "bin_start": -1.407, "bin_end": -0.908, "pct": 0.12320293765564917}, {"swing_result": "Non-Whiff", "swings": 10268, "metric": "release_pos_x", "bin_start": -0.908, "bin_end": -0.409, "pct": 0.039522861904780236}, {"swing_result": "Non-Whiff", "swings": 2828, "metric": "release_pos_x", "bin_start": -0.409, "bin_end": 0.09, "pct": 0.010885338280747808}, {"swing_result": "Non-Whiff", "swings": 3115, "metric": "release_pos_x", "bin_start": 0.09, "bin_end": 0.589, "pct": 0.011990038452803898}, {"swing_result": "Non-Whiff", "swings": 6384, "metric": "release_pos_x", "bin_start": 0.589, "bin_end": 1.088, "pct": 0.024572842851589113}, {"swing_result": "Non-Whiff", "swings": 12622, "metric": "release_pos_x", "bin_start": 1.088, "bin_end": 1.587, "pct": 0.04858371279335178}, {"swing_result": "Non-Whiff", "swings": 17225, "metric": "release_pos_x", "bin_start": 1.587, "bin_end": 2.086, "pct": 0.06630125597096216}, {"swing_result": "Non-Whiff", "swings": 16448, "metric": "release_pos_x", "bin_start": 2.086, "bin_end": 2.585, "pct": 0.06331048233442008}, {"swing_result": "Non-Whiff", "swings": 13931, "metric": "release_pos_x", "bin_start": 2.585, "bin_end": 3.084, "pct": 0.053622223334192975}, {"swing_result": "Non-Whiff", "swings": 5441, "metric": "release_pos_x", "bin_start": 3.084, "bin_end": 3.583, "pct": 0.02094311371483339}, {"swing_result": "Non-Whiff", "swings": 2441, "metric": "release_pos_x", "bin_start": 3.583, "bin_end": 4.082, "pct": 0.0093957251567558}, {"swing_result": "Non-Whiff", "swings": 387, "metric": "release_pos_x", "bin_start": 4.082, "bin_end": 4.581, "pct": 0.0014896131239920092}, {"swing_result": "Non-Whiff", "swings": 11, "metric": "release_pos_x", "bin_start": 4.581, "bin_end": 5.08, "pct": 4.2340424712951167e-05}, {"swing_result": "Whiff", "swings": 14, "metric": "release_pos_x", "bin_start": -4.901000000000001, "bin_end": -4.401, "pct": 0.00018115004399358212}, {"swing_result": "Whiff", "swings": 315, "metric": "release_pos_x", "bin_start": -4.401, "bin_end": -3.902, "pct": 0.004075875989855597}, {"swing_result": "Whiff", "swings": 900, "metric": "release_pos_x", "bin_start": -3.902, "bin_end": -3.403, "pct": 0.011645359971015993}, {"swing_result": "Whiff", "swings": 2779, "metric": "release_pos_x", "bin_start": -3.403, "bin_end": -2.904, "pct": 0.03595828373272605}, {"swing_result": "Whiff", "swings": 7462, "metric": "release_pos_x", "bin_start": -2.904, "bin_end": -2.405, "pct": 0.09655297344857927}, {"swing_result": "Whiff", "swings": 13657, "metric": "release_pos_x", "bin_start": -2.405, "bin_end": -1.906, "pct": 0.17671186791573934}, {"swing_result": "Whiff", "swings": 15550, "metric": "release_pos_x", "bin_start": -1.906, "bin_end": -1.407, "pct": 0.201205941721443}, {"swing_result": "Whiff", "swings": 9338, "metric": "release_pos_x", "bin_start": -1.407, "bin_end": -0.908, "pct": 0.12082707934371927}, {"swing_result": "Whiff", "swings": 2978, "metric": "release_pos_x", "bin_start": -0.908, "bin_end": -0.409, "pct": 0.03853320221520625}, {"swing_result": "Whiff", "swings": 965, "metric": "release_pos_x", "bin_start": -0.409, "bin_end": 0.09, "pct": 0.012486413746700481}, {"swing_result": "Whiff", "swings": 954, "metric": "release_pos_x", "bin_start": 0.09, "bin_end": 0.589, "pct": 0.012344081569276952}, {"swing_result": "Whiff", "swings": 1947, "metric": "release_pos_x", "bin_start": 0.589, "bin_end": 1.088, "pct": 0.0251927954039646}, {"swing_result": "Whiff", "swings": 3923, "metric": "release_pos_x", "bin_start": 1.088, "bin_end": 1.587, "pct": 0.050760830184773044}, {"swing_result": "Whiff", "swings": 5304, "metric": "release_pos_x", "bin_start": 1.587, "bin_end": 2.086, "pct": 0.06862998809585426}, {"swing_result": "Whiff", "swings": 4697, "metric": "release_pos_x", "bin_start": 2.086, "bin_end": 2.585, "pct": 0.0607758397598468}, {"swing_result": "Whiff", "swings": 4209, "metric": "release_pos_x", "bin_start": 2.585, "bin_end": 3.084, "pct": 0.0544614667977848}, {"swing_result": "Whiff", "swings": 1554, "metric": "release_pos_x", "bin_start": 3.084, "bin_end": 3.583, "pct": 0.020107654883287616}, {"swing_result": "Whiff", "swings": 648, "metric": "release_pos_x", "bin_start": 3.583, "bin_end": 4.082, "pct": 0.008384659179131514}, {"swing_result": "Whiff", "swings": 88, "metric": "release_pos_x", "bin_start": 4.082, "bin_end": 4.581, "pct": 0.0011386574193882305}, {"swing_result": "Whiff", "swings": 2, "metric": "release_pos_x", "bin_start": 4.581, "bin_end": 5.08, "pct": 2.587857771336887e-05}, {"swing_result": "Non-Whiff", "swings": 9, "metric": "release_pos_y", "bin_start": 51.849000000000004, "bin_end": 52.142, "pct": 3.4642165674232774e-05}, {"swing_result": "Non-Whiff", "swings": 12, "metric": "release_pos_y", "bin_start": 52.142, "bin_end": 52.433, "pct": 4.618955423231036e-05}, {"swing_result": "Non-Whiff", "swings": 211, "metric": "release_pos_y", "bin_start": 52.433, "bin_end": 52.724, "pct": 0.0008121663285847906}, {"swing_result": "Non-Whiff", "swings": 2219, "metric": "release_pos_y", "bin_start": 52.724, "bin_end": 53.016, "pct": 0.008541218403458058}, {"swing_result": "Non-Whiff", "swings": 8103, "metric": "release_pos_y", "bin_start": 53.016, "bin_end": 53.308, "pct": 0.031189496495367574}, {"swing_result": "Non-Whiff", "swings": 23015, "metric": "release_pos_y", "bin_start": 53.308, "bin_end": 53.599, "pct": 0.08858771588805192}, {"swing_result": "Non-Whiff", "swings": 57764, "metric": "release_pos_y", "bin_start": 53.599, "bin_end": 53.89, "pct": 0.22234111755626465}, {"swing_result": "Non-Whiff", "swings": 71879, "metric": "release_pos_y", "bin_start": 53.89, "bin_end": 54.182, "pct": 0.2766715807220197}, {"swing_result": "Non-Whiff", "swings": 54962, "metric": "release_pos_y", "bin_start": 54.182, "bin_end": 54.474, "pct": 0.21155585664302018}, {"swing_result": "Non-Whiff", "swings": 26829, "metric": "release_pos_y", "bin_start": 54.474, "bin_end": 54.765, "pct": 0.1032682958748879}, {"swing_result": "Non-Whiff", "swings": 10434, "metric": "release_pos_y", "bin_start": 54.765, "bin_end": 55.056, "pct": 0.04016181740499386}, {"swing_result": "Non-Whiff", "swings": 2747, "metric": "release_pos_y", "bin_start": 55.056, "bin_end": 55.348, "pct": 0.010573558789679714}, {"swing_result": "Non-Whiff", "swings": 550, "metric": "release_pos_y", "bin_start": 55.348, "bin_end": 55.64, "pct": 0.0021170212356475585}, {"swing_result": "Non-Whiff", "swings": 298, "metric": "release_pos_y", "bin_start": 55.64, "bin_end": 55.931, "pct": 0.0011470405967690406}, {"swing_result": "Non-Whiff", "swings": 329, "metric": "release_pos_y", "bin_start": 55.931, "bin_end": 56.222, "pct": 0.0012663636118691757}, {"swing_result": "Non-Whiff", "swings": 148, "metric": "release_pos_y", "bin_start": 56.222, "bin_end": 56.514, "pct": 0.0005696711688651611}, {"swing_result": "Non-Whiff", "swings": 140, "metric": "release_pos_y", "bin_start": 56.514, "bin_end": 56.806, "pct": 0.0005388781327102875}, {"swing_result": "Non-Whiff", "swings": 84, "metric": "release_pos_y", "bin_start": 56.806, "bin_end": 57.097, "pct": 0.00032332687962617255}, {"swing_result": "Non-Whiff", "swings": 56, "metric": "release_pos_y", "bin_start": 57.097, "bin_end": 57.388, "pct": 0.00021555125308411502}, {"swing_result": "Non-Whiff", "swings": 10, "metric": "release_pos_y", "bin_start": 57.388, "bin_end": 57.68, "pct": 3.849129519359197e-05}, {"swing_result": "Whiff", "swings": 1, "metric": "release_pos_y", "bin_start": 51.849000000000004, "bin_end": 52.142, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 6, "metric": "release_pos_y", "bin_start": 52.142, "bin_end": 52.433, "pct": 7.763573314010662e-05}, {"swing_result": "Whiff", "swings": 67, "metric": "release_pos_y", "bin_start": 52.433, "bin_end": 52.724, "pct": 0.0008669323533978573}, {"swing_result": "Whiff", "swings": 778, "metric": "release_pos_y", "bin_start": 52.724, "bin_end": 53.016, "pct": 0.010066766730500491}, {"swing_result": "Whiff", "swings": 2685, "metric": "release_pos_y", "bin_start": 53.016, "bin_end": 53.308, "pct": 0.03474199058019771}, {"swing_result": "Whiff", "swings": 7245, "metric": "release_pos_y", "bin_start": 53.308, "bin_end": 53.599, "pct": 0.09374514776667875}, {"swing_result": "Whiff", "swings": 17532, "metric": "release_pos_y", "bin_start": 53.599, "bin_end": 53.89, "pct": 0.22685161223539155}, {"swing_result": "Whiff", "swings": 21153, "metric": "release_pos_y", "bin_start": 53.89, "bin_end": 54.182, "pct": 0.2737047771854459}, {"swing_result": "Whiff", "swings": 16266, "metric": "release_pos_y", "bin_start": 54.182, "bin_end": 54.474, "pct": 0.21047047254282905}, {"swing_result": "Whiff", "swings": 7619, "metric": "release_pos_y", "bin_start": 54.474, "bin_end": 54.765, "pct": 0.09858444179907873}, {"swing_result": "Whiff", "swings": 2925, "metric": "release_pos_y", "bin_start": 54.765, "bin_end": 55.056, "pct": 0.037847419905801975}, {"swing_result": "Whiff", "swings": 758, "metric": "release_pos_y", "bin_start": 55.056, "bin_end": 55.348, "pct": 0.009807980953366803}, {"swing_result": "Whiff", "swings": 114, "metric": "release_pos_y", "bin_start": 55.348, "bin_end": 55.64, "pct": 0.0014750789296620259}, {"swing_result": "Whiff", "swings": 49, "metric": "release_pos_y", "bin_start": 55.64, "bin_end": 55.931, "pct": 0.0006340251539775374}, {"swing_result": "Whiff", "swings": 66, "metric": "release_pos_y", "bin_start": 55.931, "bin_end": 56.222, "pct": 0.0008539930645411728}, {"swing_result": "Whiff", "swings": 10, "metric": "release_pos_y", "bin_start": 56.222, "bin_end": 56.514, "pct": 0.00012939288856684435}, {"swing_result": "Whiff", "swings": 2, "metric": "release_pos_y", "bin_start": 56.514, "bin_end": 56.806, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "release_pos_y", "bin_start": 56.806, "bin_end": 57.097, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 5, "metric": "release_pos_y", "bin_start": 57.097, "bin_end": 57.388, "pct": 6.469644428342218e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "release_pos_y", "bin_start": 57.388, "bin_end": 57.68, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 437, "metric": "release_pos_z", "bin_start": 1.0590000000000002, "bin_end": 1.411, "pct": 0.001682069599959969}, {"swing_result": "Non-Whiff", "swings": 6, "metric": "release_pos_z", "bin_start": 1.411, "bin_end": 1.762, "pct": 2.309477711615518e-05}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "release_pos_z", "bin_start": 1.762, "bin_end": 2.113, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "release_pos_z", "bin_start": 2.113, "bin_end": 2.464, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 3, "metric": "release_pos_z", "bin_start": 2.464, "bin_end": 2.815, "pct": 1.154738855807759e-05}, {"swing_result": "Non-Whiff", "swings": 257, "metric": "release_pos_z", "bin_start": 2.815, "bin_end": 3.166, "pct": 0.0009892262864753137}, {"swing_result": "Non-Whiff", "swings": 300, "metric": "release_pos_z", "bin_start": 3.166, "bin_end": 3.517, "pct": 0.001154738855807759}, {"swing_result": "Non-Whiff", "swings": 626, "metric": "release_pos_z", "bin_start": 3.517, "bin_end": 3.868, "pct": 0.002409555079118857}, {"swing_result": "Non-Whiff", "swings": 691, "metric": "release_pos_z", "bin_start": 3.868, "bin_end": 4.219, "pct": 0.002659748497877205}, {"swing_result": "Non-Whiff", "swings": 2095, "metric": "release_pos_z", "bin_start": 4.219, "bin_end": 4.57, "pct": 0.008063926343057517}, {"swing_result": "Non-Whiff", "swings": 9162, "metric": "release_pos_z", "bin_start": 4.57, "bin_end": 4.921, "pct": 0.035265724656368964}, {"swing_result": "Non-Whiff", "swings": 26170, "metric": "release_pos_z", "bin_start": 4.921, "bin_end": 5.272, "pct": 0.10073171952163018}, {"swing_result": "Non-Whiff", "swings": 60468, "metric": "release_pos_z", "bin_start": 5.272, "bin_end": 5.623, "pct": 0.23274916377661192}, {"swing_result": "Non-Whiff", "swings": 80915, "metric": "release_pos_z", "bin_start": 5.623, "bin_end": 5.974, "pct": 0.31145231505894944}, {"swing_result": "Non-Whiff", "swings": 56544, "metric": "release_pos_z", "bin_start": 5.974, "bin_end": 6.325, "pct": 0.21764517954264642}, {"swing_result": "Non-Whiff", "swings": 18881, "metric": "release_pos_z", "bin_start": 6.325, "bin_end": 6.676, "pct": 0.072675414455021}, {"swing_result": "Non-Whiff", "swings": 2227, "metric": "release_pos_z", "bin_start": 6.676, "bin_end": 7.027, "pct": 0.008572011439612932}, {"swing_result": "Non-Whiff", "swings": 949, "metric": "release_pos_z", "bin_start": 7.027, "bin_end": 7.378, "pct": 0.003652823913871878}, {"swing_result": "Non-Whiff", "swings": 62, "metric": "release_pos_z", "bin_start": 7.378, "bin_end": 7.729, "pct": 0.0002386460302002702}, {"swing_result": "Non-Whiff", "swings": 6, "metric": "release_pos_z", "bin_start": 7.729, "bin_end": 8.08, "pct": 2.309477711615518e-05}, {"swing_result": "Whiff", "swings": 64, "metric": "release_pos_z", "bin_start": 1.0590000000000002, "bin_end": 1.411, "pct": 0.0008281144868278039}, {"swing_result": "Whiff", "swings": 1, "metric": "release_pos_z", "bin_start": 1.411, "bin_end": 1.762, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "release_pos_z", "bin_start": 1.762, "bin_end": 2.113, "pct": 0.0}, {"swing_result": "Whiff", "swings": 0, "metric": "release_pos_z", "bin_start": 2.113, "bin_end": 2.464, "pct": 0.0}, {"swing_result": "Whiff", "swings": 1, "metric": "release_pos_z", "bin_start": 2.464, "bin_end": 2.815, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 27, "metric": "release_pos_z", "bin_start": 2.815, "bin_end": 3.166, "pct": 0.0003493607991304798}, {"swing_result": "Whiff", "swings": 76, "metric": "release_pos_z", "bin_start": 3.166, "bin_end": 3.517, "pct": 0.0009833859531080172}, {"swing_result": "Whiff", "swings": 148, "metric": "release_pos_z", "bin_start": 3.517, "bin_end": 3.868, "pct": 0.0019150147507892967}, {"swing_result": "Whiff", "swings": 241, "metric": "release_pos_z", "bin_start": 3.868, "bin_end": 4.219, "pct": 0.0031183686144609494}, {"swing_result": "Whiff", "swings": 554, "metric": "release_pos_z", "bin_start": 4.219, "bin_end": 4.57, "pct": 0.007168366026603178}, {"swing_result": "Whiff", "swings": 2628, "metric": "release_pos_z", "bin_start": 4.57, "bin_end": 4.921, "pct": 0.0340044511153667}, {"swing_result": "Whiff", "swings": 7844, "metric": "release_pos_z", "bin_start": 4.921, "bin_end": 5.272, "pct": 0.10149578179183272}, {"swing_result": "Whiff", "swings": 18098, "metric": "release_pos_z", "bin_start": 5.272, "bin_end": 5.623, "pct": 0.23417524972827494}, {"swing_result": "Whiff", "swings": 23700, "metric": "release_pos_z", "bin_start": 5.623, "bin_end": 5.974, "pct": 0.30666114590342114}, {"swing_result": "Whiff", "swings": 17185, "metric": "release_pos_z", "bin_start": 5.974, "bin_end": 6.325, "pct": 0.22236167900212203}, {"swing_result": "Whiff", "swings": 5795, "metric": "release_pos_z", "bin_start": 6.325, "bin_end": 6.676, "pct": 0.0749831789244863}, {"swing_result": "Whiff", "swings": 593, "metric": "release_pos_z", "bin_start": 6.676, "bin_end": 7.027, "pct": 0.007672998292013871}, {"swing_result": "Whiff", "swings": 322, "metric": "release_pos_z", "bin_start": 7.027, "bin_end": 7.378, "pct": 0.004166451011852389}, {"swing_result": "Whiff", "swings": 6, "metric": "release_pos_z", "bin_start": 7.378, "bin_end": 7.729, "pct": 7.763573314010662e-05}, {"swing_result": "Whiff", "swings": 1, "metric": "release_pos_z", "bin_start": 7.729, "bin_end": 8.08, "pct": 1.2939288856684436e-05}, {"swing_result": "Non-Whiff", "swings": 53, "metric": "release_spin_rate", "bin_start": 14.999, "bin_end": 194.2, "pct": 0.00020400386452603745}, {"swing_result": "Non-Whiff", "swings": 62, "metric": "release_spin_rate", "bin_start": 194.2, "bin_end": 373.4, "pct": 0.0002386460302002702}, {"swing_result": "Non-Whiff", "swings": 130, "metric": "release_spin_rate", "bin_start": 373.4, "bin_end": 552.6, "pct": 0.0005003868375166956}, {"swing_result": "Non-Whiff", "swings": 369, "metric": "release_spin_rate", "bin_start": 552.6, "bin_end": 731.8, "pct": 0.0014203287926435437}, {"swing_result": "Non-Whiff", "swings": 660, "metric": "release_spin_rate", "bin_start": 731.8, "bin_end": 911.0, "pct": 0.00254042548277707}, {"swing_result": "Non-Whiff", "swings": 1505, "metric": "release_spin_rate", "bin_start": 911.0, "bin_end": 1090.2, "pct": 0.005792939926635592}, {"swing_result": "Non-Whiff", "swings": 2441, "metric": "release_spin_rate", "bin_start": 1090.2, "bin_end": 1269.4, "pct": 0.0093957251567558}, {"swing_result": "Non-Whiff", "swings": 4216, "metric": "release_spin_rate", "bin_start": 1269.4, "bin_end": 1448.6, "pct": 0.016227930053618375}, {"swing_result": "Non-Whiff", "swings": 7566, "metric": "release_spin_rate", "bin_start": 1448.6, "bin_end": 1627.8, "pct": 0.029122513943471685}, {"swing_result": "Non-Whiff", "swings": 7930, "metric": "release_spin_rate", "bin_start": 1627.8, "bin_end": 1807.0, "pct": 0.03052359708851843}, {"swing_result": "Non-Whiff", "swings": 13465, "metric": "release_spin_rate", "bin_start": 1807.0, "bin_end": 1986.2, "pct": 0.051828528978171584}, {"swing_result": "Non-Whiff", "swings": 38618, "metric": "release_spin_rate", "bin_start": 1986.2, "bin_end": 2165.4, "pct": 0.14864568377861348}, {"swing_result": "Non-Whiff", "swings": 74513, "metric": "release_spin_rate", "bin_start": 2165.4, "bin_end": 2344.6, "pct": 0.2868101878760118}, {"swing_result": "Non-Whiff", "swings": 60194, "metric": "release_spin_rate", "bin_start": 2344.6, "bin_end": 2523.8, "pct": 0.23169450228830749}, {"swing_result": "Non-Whiff", "swings": 29836, "metric": "release_spin_rate", "bin_start": 2523.8, "bin_end": 2703.0, "pct": 0.114842628339601}, {"swing_result": "Non-Whiff", "swings": 12353, "metric": "release_spin_rate", "bin_start": 2703.0, "bin_end": 2882.2, "pct": 0.04754829695264416}, {"swing_result": "Non-Whiff", "swings": 4265, "metric": "release_spin_rate", "bin_start": 2882.2, "bin_end": 3061.4, "pct": 0.016416537400066974}, {"swing_result": "Non-Whiff", "swings": 1267, "metric": "release_spin_rate", "bin_start": 3061.4, "bin_end": 3240.6, "pct": 0.004876847101028103}, {"swing_result": "Non-Whiff", "swings": 298, "metric": "release_spin_rate", "bin_start": 3240.6, "bin_end": 3419.8, "pct": 0.0011470405967690406}, {"swing_result": "Non-Whiff", "swings": 58, "metric": "release_spin_rate", "bin_start": 3419.8, "bin_end": 3599.0, "pct": 0.00022324951212283342}, {"swing_result": "Whiff", "swings": 15, "metric": "release_spin_rate", "bin_start": 14.999, "bin_end": 194.2, "pct": 0.00019408933285026655}, {"swing_result": "Whiff", "swings": 16, "metric": "release_spin_rate", "bin_start": 194.2, "bin_end": 373.4, "pct": 0.00020702862170695097}, {"swing_result": "Whiff", "swings": 77, "metric": "release_spin_rate", "bin_start": 373.4, "bin_end": 552.6, "pct": 0.0009963252419647017}, {"swing_result": "Whiff", "swings": 222, "metric": "release_spin_rate", "bin_start": 552.6, "bin_end": 731.8, "pct": 0.002872522126183945}, {"swing_result": "Whiff", "swings": 320, "metric": "release_spin_rate", "bin_start": 731.8, "bin_end": 911.0, "pct": 0.004140572434139019}, {"swing_result": "Whiff", "swings": 636, "metric": "release_spin_rate", "bin_start": 911.0, "bin_end": 1090.2, "pct": 0.008229387712851302}, {"swing_result": "Whiff", "swings": 1025, "metric": "release_spin_rate", "bin_start": 1090.2, "bin_end": 1269.4, "pct": 0.013262771078101547}, {"swing_result": "Whiff", "swings": 1677, "metric": "release_spin_rate", "bin_start": 1269.4, "bin_end": 1448.6, "pct": 0.0216991874126598}, {"swing_result": "Whiff", "swings": 3171, "metric": "release_spin_rate", "bin_start": 1448.6, "bin_end": 1627.8, "pct": 0.04103048496454635}, {"swing_result": "Whiff", "swings": 3303, "metric": "release_spin_rate", "bin_start": 1627.8, "bin_end": 1807.0, "pct": 0.042738471093628695}, {"swing_result": "Whiff", "swings": 4066, "metric": "release_spin_rate", "bin_start": 1807.0, "bin_end": 1986.2, "pct": 0.05261114849127892}, {"swing_result": "Whiff", "swings": 8395, "metric": "release_spin_rate", "bin_start": 1986.2, "bin_end": 2165.4, "pct": 0.10862532995186584}, {"swing_result": "Whiff", "swings": 17550, "metric": "release_spin_rate", "bin_start": 2165.4, "bin_end": 2344.6, "pct": 0.22708451943481187}, {"swing_result": "Whiff", "swings": 17089, "metric": "release_spin_rate", "bin_start": 2344.6, "bin_end": 2523.8, "pct": 0.22111950727188034}, {"swing_result": "Whiff", "swings": 11412, "metric": "release_spin_rate", "bin_start": 2523.8, "bin_end": 2703.0, "pct": 0.14766316443248279}, {"swing_result": "Whiff", "swings": 5694, "metric": "release_spin_rate", "bin_start": 2703.0, "bin_end": 2882.2, "pct": 0.07367631074996119}, {"swing_result": "Whiff", "swings": 1927, "metric": "release_spin_rate", "bin_start": 2882.2, "bin_end": 3061.4, "pct": 0.02493400962683091}, {"swing_result": "Whiff", "swings": 535, "metric": "release_spin_rate", "bin_start": 3061.4, "bin_end": 3240.6, "pct": 0.006922519538326174}, {"swing_result": "Whiff", "swings": 117, "metric": "release_spin_rate", "bin_start": 3240.6, "bin_end": 3419.8, "pct": 0.001513896796232079}, {"swing_result": "Whiff", "swings": 37, "metric": "release_spin_rate", "bin_start": 3419.8, "bin_end": 3599.0, "pct": 0.00047875368769732416}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "pfx_x", "bin_start": -2.921, "bin_end": -2.659, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 2, "metric": "pfx_x", "bin_start": -2.659, "bin_end": -2.398, "pct": 7.698259038718394e-06}, {"swing_result": "Non-Whiff", "swings": 14, "metric": "pfx_x", "bin_start": -2.398, "bin_end": -2.137, "pct": 5.3887813271028756e-05}, {"swing_result": "Non-Whiff", "swings": 153, "metric": "pfx_x", "bin_start": -2.137, "bin_end": -1.876, "pct": 0.0005889168164619572}, {"swing_result": "Non-Whiff", "swings": 2192, "metric": "pfx_x", "bin_start": -1.876, "bin_end": -1.615, "pct": 0.00843729190643536}, {"swing_result": "Non-Whiff", "swings": 17034, "metric": "pfx_x", "bin_start": -1.615, "bin_end": -1.354, "pct": 0.06556607223276456}, {"swing_result": "Non-Whiff", "swings": 28505, "metric": "pfx_x", "bin_start": -1.354, "bin_end": -1.093, "pct": 0.1097194369493339}, {"swing_result": "Non-Whiff", "swings": 27574, "metric": "pfx_x", "bin_start": -1.093, "bin_end": -0.832, "pct": 0.10613589736681049}, {"swing_result": "Non-Whiff", "swings": 26911, "metric": "pfx_x", "bin_start": -0.832, "bin_end": -0.571, "pct": 0.10358392449547535}, {"swing_result": "Non-Whiff", "swings": 23774, "metric": "pfx_x", "bin_start": -0.571, "bin_end": -0.31, "pct": 0.09150920519324554}, {"swing_result": "Non-Whiff", "swings": 18518, "metric": "pfx_x", "bin_start": -0.31, "bin_end": -0.049, "pct": 0.0712781804394936}, {"swing_result": "Non-Whiff", "swings": 20118, "metric": "pfx_x", "bin_start": -0.049, "bin_end": 0.212, "pct": 0.07743678767046833}, {"swing_result": "Non-Whiff", "swings": 22366, "metric": "pfx_x", "bin_start": 0.212, "bin_end": 0.473, "pct": 0.0860896308299878}, {"swing_result": "Non-Whiff", "swings": 18291, "metric": "pfx_x", "bin_start": 0.473, "bin_end": 0.734, "pct": 0.07040442803859907}, {"swing_result": "Non-Whiff", "swings": 16072, "metric": "pfx_x", "bin_start": 0.734, "bin_end": 0.995, "pct": 0.06186320963514101}, {"swing_result": "Non-Whiff", "swings": 18065, "metric": "pfx_x", "bin_start": 0.995, "bin_end": 1.256, "pct": 0.0695345247672239}, {"swing_result": "Non-Whiff", "swings": 15052, "metric": "pfx_x", "bin_start": 1.256, "bin_end": 1.517, "pct": 0.05793709752539463}, {"swing_result": "Non-Whiff", "swings": 4704, "metric": "pfx_x", "bin_start": 1.517, "bin_end": 1.778, "pct": 0.01810630525906566}, {"swing_result": "Non-Whiff", "swings": 427, "metric": "pfx_x", "bin_start": 1.778, "bin_end": 2.039, "pct": 0.001643578304766377}, {"swing_result": "Non-Whiff", "swings": 27, "metric": "pfx_x", "bin_start": 2.039, "bin_end": 2.3, "pct": 0.00010392649702269831}, {"swing_result": "Whiff", "swings": 2, "metric": "pfx_x", "bin_start": -2.921, "bin_end": -2.659, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "pfx_x", "bin_start": -2.659, "bin_end": -2.398, "pct": 0.0}, {"swing_result": "Whiff", "swings": 6, "metric": "pfx_x", "bin_start": -2.398, "bin_end": -2.137, "pct": 7.763573314010662e-05}, {"swing_result": "Whiff", "swings": 61, "metric": "pfx_x", "bin_start": -2.137, "bin_end": -1.876, "pct": 0.0007892966202577506}, {"swing_result": "Whiff", "swings": 697, "metric": "pfx_x", "bin_start": -1.876, "bin_end": -1.615, "pct": 0.009018684333109052}, {"swing_result": "Whiff", "swings": 4119, "metric": "pfx_x", "bin_start": -1.615, "bin_end": -1.354, "pct": 0.05329693080068319}, {"swing_result": "Whiff", "swings": 7217, "metric": "pfx_x", "bin_start": -1.354, "bin_end": -1.093, "pct": 0.09338284767869158}, {"swing_result": "Whiff", "swings": 7658, "metric": "pfx_x", "bin_start": -1.093, "bin_end": -0.832, "pct": 0.09908907406448941}, {"swing_result": "Whiff", "swings": 7283, "metric": "pfx_x", "bin_start": -0.832, "bin_end": -0.571, "pct": 0.09423684074323276}, {"swing_result": "Whiff", "swings": 6520, "metric": "pfx_x", "bin_start": -0.571, "bin_end": -0.31, "pct": 0.08436416334558253}, {"swing_result": "Whiff", "swings": 5889, "metric": "pfx_x", "bin_start": -0.31, "bin_end": -0.049, "pct": 0.07619947207701465}, {"swing_result": "Whiff", "swings": 7122, "metric": "pfx_x", "bin_start": -0.049, "bin_end": 0.212, "pct": 0.09215361523730656}, {"swing_result": "Whiff", "swings": 7625, "metric": "pfx_x", "bin_start": 0.212, "bin_end": 0.473, "pct": 0.09866207753221883}, {"swing_result": "Whiff", "swings": 6077, "metric": "pfx_x", "bin_start": 0.473, "bin_end": 0.734, "pct": 0.07863205838207132}, {"swing_result": "Whiff", "swings": 5307, "metric": "pfx_x", "bin_start": 0.734, "bin_end": 0.995, "pct": 0.0686688059624243}, {"swing_result": "Whiff", "swings": 5658, "metric": "pfx_x", "bin_start": 0.995, "bin_end": 1.256, "pct": 0.07321049635112055}, {"swing_result": "Whiff", "swings": 4463, "metric": "pfx_x", "bin_start": 1.256, "bin_end": 1.517, "pct": 0.05774804616738264}, {"swing_result": "Whiff", "swings": 1413, "metric": "pfx_x", "bin_start": 1.517, "bin_end": 1.778, "pct": 0.01828321515449511}, {"swing_result": "Whiff", "swings": 153, "metric": "pfx_x", "bin_start": 1.778, "bin_end": 2.039, "pct": 0.0019797111950727187}, {"swing_result": "Whiff", "swings": 14, "metric": "pfx_x", "bin_start": 2.039, "bin_end": 2.3, "pct": 0.00018115004399358212}, {"swing_result": "Non-Whiff", "swings": 49, "metric": "pfx_z", "bin_start": -1.861, "bin_end": -1.643, "pct": 0.00018860734644860066}, {"swing_result": "Non-Whiff", "swings": 695, "metric": "pfx_z", "bin_start": -1.643, "bin_end": -1.426, "pct": 0.002675145015954642}, {"swing_result": "Non-Whiff", "swings": 2297, "metric": "pfx_z", "bin_start": -1.426, "bin_end": -1.209, "pct": 0.008841450505968075}, {"swing_result": "Non-Whiff", "swings": 3360, "metric": "pfx_z", "bin_start": -1.209, "bin_end": -0.992, "pct": 0.012933075185046902}, {"swing_result": "Non-Whiff", "swings": 3983, "metric": "pfx_z", "bin_start": -0.992, "bin_end": -0.775, "pct": 0.015331082875607681}, {"swing_result": "Non-Whiff", "swings": 4754, "metric": "pfx_z", "bin_start": -0.775, "bin_end": -0.558, "pct": 0.01829876173503362}, {"swing_result": "Non-Whiff", "swings": 7234, "metric": "pfx_z", "bin_start": -0.558, "bin_end": -0.341, "pct": 0.02784460294304443}, {"swing_result": "Non-Whiff", "swings": 12254, "metric": "pfx_z", "bin_start": -0.341, "bin_end": -0.124, "pct": 0.0471672331302276}, {"swing_result": "Non-Whiff", "swings": 20187, "metric": "pfx_z", "bin_start": -0.124, "bin_end": 0.093, "pct": 0.07770237760730411}, {"swing_result": "Non-Whiff", "swings": 25661, "metric": "pfx_z", "bin_start": 0.093, "bin_end": 0.31, "pct": 0.09877251259627635}, {"swing_result": "Non-Whiff", "swings": 29386, "metric": "pfx_z", "bin_start": 0.31, "bin_end": 0.527, "pct": 0.11311052005588935}, {"swing_result": "Non-Whiff", "swings": 30034, "metric": "pfx_z", "bin_start": 0.527, "bin_end": 0.744, "pct": 0.11560475598443412}, {"swing_result": "Non-Whiff", "swings": 26063, "metric": "pfx_z", "bin_start": 0.744, "bin_end": 0.961, "pct": 0.10031986266305874}, {"swing_result": "Non-Whiff", "swings": 25946, "metric": "pfx_z", "bin_start": 0.961, "bin_end": 1.178, "pct": 0.09986951450929372}, {"swing_result": "Non-Whiff", "swings": 35310, "metric": "pfx_z", "bin_start": 1.178, "bin_end": 1.395, "pct": 0.13591276332857324}, {"swing_result": "Non-Whiff", "swings": 26080, "metric": "pfx_z", "bin_start": 1.395, "bin_end": 1.612, "pct": 0.10038529786488785}, {"swing_result": "Non-Whiff", "swings": 6048, "metric": "pfx_z", "bin_start": 1.612, "bin_end": 1.829, "pct": 0.02327953533308442}, {"swing_result": "Non-Whiff", "swings": 416, "metric": "pfx_z", "bin_start": 1.829, "bin_end": 2.046, "pct": 0.001601237880053426}, {"swing_result": "Non-Whiff", "swings": 31, "metric": "pfx_z", "bin_start": 2.046, "bin_end": 2.263, "pct": 0.0001193230151001351}, {"swing_result": "Non-Whiff", "swings": 11, "metric": "pfx_z", "bin_start": 2.263, "bin_end": 2.48, "pct": 4.2340424712951167e-05}, {"swing_result": "Whiff", "swings": 30, "metric": "pfx_z", "bin_start": -1.861, "bin_end": -1.643, "pct": 0.0003881786657005331}, {"swing_result": "Whiff", "swings": 396, "metric": "pfx_z", "bin_start": -1.643, "bin_end": -1.426, "pct": 0.005123958387247037}, {"swing_result": "Whiff", "swings": 1006, "metric": "pfx_z", "bin_start": -1.426, "bin_end": -1.209, "pct": 0.013016924589824543}, {"swing_result": "Whiff", "swings": 1348, "metric": "pfx_z", "bin_start": -1.209, "bin_end": -0.992, "pct": 0.01744216137881062}, {"swing_result": "Whiff", "swings": 1675, "metric": "pfx_z", "bin_start": -0.992, "bin_end": -0.775, "pct": 0.02167330883494643}, {"swing_result": "Whiff", "swings": 2158, "metric": "pfx_z", "bin_start": -0.775, "bin_end": -0.558, "pct": 0.027922985352725013}, {"swing_result": "Whiff", "swings": 3314, "metric": "pfx_z", "bin_start": -0.558, "bin_end": -0.341, "pct": 0.042880803271052224}, {"swing_result": "Whiff", "swings": 5561, "metric": "pfx_z", "bin_start": -0.341, "bin_end": -0.124, "pct": 0.07195538533202216}, {"swing_result": "Whiff", "swings": 8316, "metric": "pfx_z", "bin_start": -0.124, "bin_end": 0.093, "pct": 0.10760312613218778}, {"swing_result": "Whiff", "swings": 9360, "metric": "pfx_z", "bin_start": 0.093, "bin_end": 0.31, "pct": 0.12111174369856632}, {"swing_result": "Whiff", "swings": 9359, "metric": "pfx_z", "bin_start": 0.31, "bin_end": 0.527, "pct": 0.12109880440970965}, {"swing_result": "Whiff", "swings": 7426, "metric": "pfx_z", "bin_start": 0.527, "bin_end": 0.744, "pct": 0.09608715904973862}, {"swing_result": "Whiff", "swings": 5492, "metric": "pfx_z", "bin_start": 0.744, "bin_end": 0.961, "pct": 0.07106257440091093}, {"swing_result": "Whiff", "swings": 5216, "metric": "pfx_z", "bin_start": 0.961, "bin_end": 1.178, "pct": 0.06749133067646602}, {"swing_result": "Whiff", "swings": 7923, "metric": "pfx_z", "bin_start": 1.178, "bin_end": 1.395, "pct": 0.10251798561151079}, {"swing_result": "Whiff", "swings": 6702, "metric": "pfx_z", "bin_start": 1.395, "bin_end": 1.612, "pct": 0.08671911391749909}, {"swing_result": "Whiff", "swings": 1842, "metric": "pfx_z", "bin_start": 1.612, "bin_end": 1.829, "pct": 0.02383417007401273}, {"swing_result": "Whiff", "swings": 157, "metric": "pfx_z", "bin_start": 1.829, "bin_end": 2.046, "pct": 0.0020314683504994565}, {"swing_result": "Whiff", "swings": 3, "metric": "pfx_z", "bin_start": 2.046, "bin_end": 2.263, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "pfx_z", "bin_start": 2.263, "bin_end": 2.48, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "plate_x", "bin_start": -3.029, "bin_end": -2.715, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "plate_x", "bin_start": -2.715, "bin_end": -2.402, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 2, "metric": "plate_x", "bin_start": -2.402, "bin_end": -2.09, "pct": 7.698259038718394e-06}, {"swing_result": "Non-Whiff", "swings": 47, "metric": "plate_x", "bin_start": -2.09, "bin_end": -1.777, "pct": 0.00018090908740988224}, {"swing_result": "Non-Whiff", "swings": 531, "metric": "plate_x", "bin_start": -1.777, "bin_end": -1.464, "pct": 0.0020438877747797337}, {"swing_result": "Non-Whiff", "swings": 3400, "metric": "plate_x", "bin_start": -1.464, "bin_end": -1.151, "pct": 0.01308704036582127}, {"swing_result": "Non-Whiff", "swings": 12330, "metric": "plate_x", "bin_start": -1.151, "bin_end": -0.839, "pct": 0.0474597669736989}, {"swing_result": "Non-Whiff", "swings": 28743, "metric": "plate_x", "bin_start": -0.839, "bin_end": -0.526, "pct": 0.1106355297749414}, {"swing_result": "Non-Whiff", "swings": 46445, "metric": "plate_x", "bin_start": -0.526, "bin_end": -0.213, "pct": 0.1787728205266379}, {"swing_result": "Non-Whiff", "swings": 55853, "metric": "plate_x", "bin_start": -0.213, "bin_end": 0.0996, "pct": 0.21498543104476922}, {"swing_result": "Non-Whiff", "swings": 51751, "metric": "plate_x", "bin_start": 0.0996, "bin_end": 0.412, "pct": 0.1991963017563578}, {"swing_result": "Non-Whiff", "swings": 35635, "metric": "plate_x", "bin_start": 0.412, "bin_end": 0.725, "pct": 0.137163730422365}, {"swing_result": "Non-Whiff", "swings": 17922, "metric": "plate_x", "bin_start": 0.725, "bin_end": 1.038, "pct": 0.06898409924595553}, {"swing_result": "Non-Whiff", "swings": 5807, "metric": "plate_x", "bin_start": 1.038, "bin_end": 1.351, "pct": 0.022351895118918857}, {"swing_result": "Non-Whiff", "swings": 1188, "metric": "plate_x", "bin_start": 1.351, "bin_end": 1.663, "pct": 0.004572765868998726}, {"swing_result": "Non-Whiff", "swings": 129, "metric": "plate_x", "bin_start": 1.663, "bin_end": 1.976, "pct": 0.0004965377079973365}, {"swing_result": "Non-Whiff", "swings": 15, "metric": "plate_x", "bin_start": 1.976, "bin_end": 2.289, "pct": 5.773694279038795e-05}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "plate_x", "bin_start": 2.289, "bin_end": 2.602, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "plate_x", "bin_start": 2.602, "bin_end": 2.914, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "plate_x", "bin_start": 2.914, "bin_end": 3.227, "pct": 0.0}, {"swing_result": "Whiff", "swings": 4, "metric": "plate_x", "bin_start": -3.029, "bin_end": -2.715, "pct": 5.175715542673774e-05}, {"swing_result": "Whiff", "swings": 12, "metric": "plate_x", "bin_start": -2.715, "bin_end": -2.402, "pct": 0.00015527146628021324}, {"swing_result": "Whiff", "swings": 46, "metric": "plate_x", "bin_start": -2.402, "bin_end": -2.09, "pct": 0.000595207287407484}, {"swing_result": "Whiff", "swings": 173, "metric": "plate_x", "bin_start": -2.09, "bin_end": -1.777, "pct": 0.0022384969722064074}, {"swing_result": "Whiff", "swings": 745, "metric": "plate_x", "bin_start": -1.777, "bin_end": -1.464, "pct": 0.009639770198229905}, {"swing_result": "Whiff", "swings": 2118, "metric": "plate_x", "bin_start": -1.464, "bin_end": -1.151, "pct": 0.027405413798457637}, {"swing_result": "Whiff", "swings": 4419, "metric": "plate_x", "bin_start": -1.151, "bin_end": -0.839, "pct": 0.05717871745768852}, {"swing_result": "Whiff", "swings": 7851, "metric": "plate_x", "bin_start": -0.839, "bin_end": -0.526, "pct": 0.1015863568138295}, {"swing_result": "Whiff", "swings": 11168, "metric": "plate_x", "bin_start": -0.526, "bin_end": -0.213, "pct": 0.1445059779514518}, {"swing_result": "Whiff", "swings": 12891, "metric": "plate_x", "bin_start": -0.213, "bin_end": 0.0996, "pct": 0.16680037265151906}, {"swing_result": "Whiff", "swings": 12725, "metric": "plate_x", "bin_start": 0.0996, "bin_end": 0.412, "pct": 0.16465245070130946}, {"swing_result": "Whiff", "swings": 10507, "metric": "plate_x", "bin_start": 0.412, "bin_end": 0.725, "pct": 0.13595310801718338}, {"swing_result": "Whiff", "swings": 7448, "metric": "plate_x", "bin_start": 0.725, "bin_end": 1.038, "pct": 0.09637182340458568}, {"swing_result": "Whiff", "swings": 4410, "metric": "plate_x", "bin_start": 1.038, "bin_end": 1.351, "pct": 0.057062263857978364}, {"swing_result": "Whiff", "swings": 1928, "metric": "plate_x", "bin_start": 1.351, "bin_end": 1.663, "pct": 0.024946948915687595}, {"swing_result": "Whiff", "swings": 618, "metric": "plate_x", "bin_start": 1.663, "bin_end": 1.976, "pct": 0.007996480513430982}, {"swing_result": "Whiff", "swings": 162, "metric": "plate_x", "bin_start": 1.976, "bin_end": 2.289, "pct": 0.0020961647947828786}, {"swing_result": "Whiff", "swings": 43, "metric": "plate_x", "bin_start": 2.289, "bin_end": 2.602, "pct": 0.0005563894208374308}, {"swing_result": "Whiff", "swings": 12, "metric": "plate_x", "bin_start": 2.602, "bin_end": 2.914, "pct": 0.00015527146628021324}, {"swing_result": "Whiff", "swings": 4, "metric": "plate_x", "bin_start": 2.914, "bin_end": 3.227, "pct": 5.175715542673774e-05}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "plate_z", "bin_start": -1.716, "bin_end": -1.365, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "plate_z", "bin_start": -1.365, "bin_end": -1.016, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "plate_z", "bin_start": -1.016, "bin_end": -0.666, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 4, "metric": "plate_z", "bin_start": -0.666, "bin_end": -0.317, "pct": 1.539651807743679e-05}, {"swing_result": "Non-Whiff", "swings": 3, "metric": "plate_z", "bin_start": -0.317, "bin_end": 0.033, "pct": 1.154738855807759e-05}, {"swing_result": "Non-Whiff", "swings": 60, "metric": "plate_z", "bin_start": 0.033, "bin_end": 0.383, "pct": 0.0002309477711615518}, {"swing_result": "Non-Whiff", "swings": 585, "metric": "plate_z", "bin_start": 0.383, "bin_end": 0.732, "pct": 0.00225174076882513}, {"swing_result": "Non-Whiff", "swings": 3623, "metric": "plate_z", "bin_start": 0.732, "bin_end": 1.082, "pct": 0.01394539624863837}, {"swing_result": "Non-Whiff", "swings": 12733, "metric": "plate_z", "bin_start": 1.082, "bin_end": 1.431, "pct": 0.049010966170000655}, {"swing_result": "Non-Whiff", "swings": 28439, "metric": "plate_z", "bin_start": 1.431, "bin_end": 1.781, "pct": 0.1094653944010562}, {"swing_result": "Non-Whiff", "swings": 45981, "metric": "plate_z", "bin_start": 1.781, "bin_end": 2.131, "pct": 0.17698682442965524}, {"swing_result": "Non-Whiff", "swings": 55257, "metric": "plate_z", "bin_start": 2.131, "bin_end": 2.48, "pct": 0.21269134985123114}, {"swing_result": "Non-Whiff", "swings": 50973, "metric": "plate_z", "bin_start": 2.48, "bin_end": 2.83, "pct": 0.19620167899029634}, {"swing_result": "Non-Whiff", "swings": 36109, "metric": "plate_z", "bin_start": 2.83, "bin_end": 3.18, "pct": 0.13898821781454124}, {"swing_result": "Non-Whiff", "swings": 18614, "metric": "plate_z", "bin_start": 3.18, "bin_end": 3.529, "pct": 0.0716476968733521}, {"swing_result": "Non-Whiff", "swings": 6151, "metric": "plate_z", "bin_start": 3.529, "bin_end": 3.879, "pct": 0.02367599567357842}, {"swing_result": "Non-Whiff", "swings": 1131, "metric": "plate_z", "bin_start": 3.879, "bin_end": 4.228, "pct": 0.004353365486395252}, {"swing_result": "Non-Whiff", "swings": 121, "metric": "plate_z", "bin_start": 4.228, "bin_end": 4.578, "pct": 0.0004657446718424628}, {"swing_result": "Non-Whiff", "swings": 10, "metric": "plate_z", "bin_start": 4.578, "bin_end": 4.928, "pct": 3.849129519359197e-05}, {"swing_result": "Non-Whiff", "swings": 3, "metric": "plate_z", "bin_start": 4.928, "bin_end": 5.277, "pct": 1.154738855807759e-05}, {"swing_result": "Whiff", "swings": 6, "metric": "plate_z", "bin_start": -1.716, "bin_end": -1.365, "pct": 7.763573314010662e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "plate_z", "bin_start": -1.365, "bin_end": -1.016, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 37, "metric": "plate_z", "bin_start": -1.016, "bin_end": -0.666, "pct": 0.00047875368769732416}, {"swing_result": "Whiff", "swings": 105, "metric": "plate_z", "bin_start": -0.666, "bin_end": -0.317, "pct": 0.0013586253299518658}, {"swing_result": "Whiff", "swings": 342, "metric": "plate_z", "bin_start": -0.317, "bin_end": 0.033, "pct": 0.004425236788986077}, {"swing_result": "Whiff", "swings": 1290, "metric": "plate_z", "bin_start": 0.033, "bin_end": 0.383, "pct": 0.01669168262512292}, {"swing_result": "Whiff", "swings": 3503, "metric": "plate_z", "bin_start": 0.383, "bin_end": 0.732, "pct": 0.045326328864965584}, {"swing_result": "Whiff", "swings": 7472, "metric": "plate_z", "bin_start": 0.732, "bin_end": 1.082, "pct": 0.09668236633714611}, {"swing_result": "Whiff", "swings": 11005, "metric": "plate_z", "bin_start": 1.082, "bin_end": 1.431, "pct": 0.14239687386781222}, {"swing_result": "Whiff", "swings": 11011, "metric": "plate_z", "bin_start": 1.431, "bin_end": 1.781, "pct": 0.14247450960095234}, {"swing_result": "Whiff", "swings": 8723, "metric": "plate_z", "bin_start": 1.781, "bin_end": 2.131, "pct": 0.11286941669685834}, {"swing_result": "Whiff", "swings": 6982, "metric": "plate_z", "bin_start": 2.131, "bin_end": 2.48, "pct": 0.09034211479737074}, {"swing_result": "Whiff", "swings": 7074, "metric": "plate_z", "bin_start": 2.48, "bin_end": 2.83, "pct": 0.0915325293721857}, {"swing_result": "Whiff", "swings": 7613, "metric": "plate_z", "bin_start": 2.83, "bin_end": 3.18, "pct": 0.09850680606593862}, {"swing_result": "Whiff", "swings": 6743, "metric": "plate_z", "bin_start": 3.18, "bin_end": 3.529, "pct": 0.08724962476062316}, {"swing_result": "Whiff", "swings": 3981, "metric": "plate_z", "bin_start": 3.529, "bin_end": 3.879, "pct": 0.051511308938460745}, {"swing_result": "Whiff", "swings": 1199, "metric": "plate_z", "bin_start": 3.879, "bin_end": 4.228, "pct": 0.01551420733916464}, {"swing_result": "Whiff", "swings": 180, "metric": "plate_z", "bin_start": 4.228, "bin_end": 4.578, "pct": 0.0023290719942031988}, {"swing_result": "Whiff", "swings": 14, "metric": "plate_z", "bin_start": 4.578, "bin_end": 4.928, "pct": 0.00018115004399358212}, {"swing_result": "Whiff", "swings": 1, "metric": "plate_z", "bin_start": 4.928, "bin_end": 5.277, "pct": 1.2939288856684436e-05}, {"swing_result": "Non-Whiff", "swings": 82369, "metric": "api_break_z_with_gravity", "bin_start": 0.219, "bin_end": 1.526, "pct": 0.3170489493800977}, {"swing_result": "Non-Whiff", "swings": 109134, "metric": "api_break_z_with_gravity", "bin_start": 1.526, "bin_end": 2.832, "pct": 0.4200709009657466}, {"swing_result": "Non-Whiff", "swings": 55723, "metric": "api_break_z_with_gravity", "bin_start": 2.832, "bin_end": 4.138, "pct": 0.21448504420725253}, {"swing_result": "Non-Whiff", "swings": 11469, "metric": "api_break_z_with_gravity", "bin_start": 4.138, "bin_end": 5.444, "pct": 0.04414566645753063}, {"swing_result": "Non-Whiff", "swings": 617, "metric": "api_break_z_with_gravity", "bin_start": 5.444, "bin_end": 6.75, "pct": 0.0023749129134446245}, {"swing_result": "Non-Whiff", "swings": 102, "metric": "api_break_z_with_gravity", "bin_start": 6.75, "bin_end": 8.056, "pct": 0.0003926112109746381}, {"swing_result": "Non-Whiff", "swings": 77, "metric": "api_break_z_with_gravity", "bin_start": 8.056, "bin_end": 9.362, "pct": 0.0002963829729906582}, {"swing_result": "Non-Whiff", "swings": 62, "metric": "api_break_z_with_gravity", "bin_start": 9.362, "bin_end": 10.668, "pct": 0.0002386460302002702}, {"swing_result": "Non-Whiff", "swings": 51, "metric": "api_break_z_with_gravity", "bin_start": 10.668, "bin_end": 11.974, "pct": 0.00019630560548731905}, {"swing_result": "Non-Whiff", "swings": 55, "metric": "api_break_z_with_gravity", "bin_start": 11.974, "bin_end": 13.28, "pct": 0.00021170212356475584}, {"swing_result": "Non-Whiff", "swings": 57, "metric": "api_break_z_with_gravity", "bin_start": 13.28, "bin_end": 14.586, "pct": 0.00021940038260347423}, {"swing_result": "Non-Whiff", "swings": 30, "metric": "api_break_z_with_gravity", "bin_start": 14.586, "bin_end": 15.892, "pct": 0.0001154738855807759}, {"swing_result": "Non-Whiff", "swings": 23, "metric": "api_break_z_with_gravity", "bin_start": 15.892, "bin_end": 17.198, "pct": 8.852997894526153e-05}, {"swing_result": "Non-Whiff", "swings": 9, "metric": "api_break_z_with_gravity", "bin_start": 17.198, "bin_end": 18.504, "pct": 3.4642165674232774e-05}, {"swing_result": "Non-Whiff", "swings": 9, "metric": "api_break_z_with_gravity", "bin_start": 18.504, "bin_end": 19.81, "pct": 3.4642165674232774e-05}, {"swing_result": "Non-Whiff", "swings": 5, "metric": "api_break_z_with_gravity", "bin_start": 19.81, "bin_end": 21.116, "pct": 1.9245647596795985e-05}, {"swing_result": "Non-Whiff", "swings": 4, "metric": "api_break_z_with_gravity", "bin_start": 21.116, "bin_end": 22.422, "pct": 1.539651807743679e-05}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 22.422, "bin_end": 23.728, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 23.728, "bin_end": 25.034, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 25.034, "bin_end": 26.34, "pct": 3.849129519359197e-06}, {"swing_result": "Whiff", "swings": 19338, "metric": "api_break_z_with_gravity", "bin_start": 0.219, "bin_end": 1.526, "pct": 0.2502199679105636}, {"swing_result": "Whiff", "swings": 28700, "metric": "api_break_z_with_gravity", "bin_start": 1.526, "bin_end": 2.832, "pct": 0.37135759018684333}, {"swing_result": "Whiff", "swings": 24330, "metric": "api_break_z_with_gravity", "bin_start": 2.832, "bin_end": 4.138, "pct": 0.3148128978831323}, {"swing_result": "Whiff", "swings": 4660, "metric": "api_break_z_with_gravity", "bin_start": 4.138, "bin_end": 5.444, "pct": 0.060297086072149474}, {"swing_result": "Whiff", "swings": 232, "metric": "api_break_z_with_gravity", "bin_start": 5.444, "bin_end": 6.75, "pct": 0.003001915014750789}, {"swing_result": "Whiff", "swings": 4, "metric": "api_break_z_with_gravity", "bin_start": 6.75, "bin_end": 8.056, "pct": 5.175715542673774e-05}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_z_with_gravity", "bin_start": 8.056, "bin_end": 9.362, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 3, "metric": "api_break_z_with_gravity", "bin_start": 9.362, "bin_end": 10.668, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_z_with_gravity", "bin_start": 10.668, "bin_end": 11.974, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_z_with_gravity", "bin_start": 11.974, "bin_end": 13.28, "pct": 0.0}, {"swing_result": "Whiff", "swings": 3, "metric": "api_break_z_with_gravity", "bin_start": 13.28, "bin_end": 14.586, "pct": 3.881786657005331e-05}, {"swing_result": "Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 14.586, "bin_end": 15.892, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 15.892, "bin_end": 17.198, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 4, "metric": "api_break_z_with_gravity", "bin_start": 17.198, "bin_end": 18.504, "pct": 5.175715542673774e-05}, {"swing_result": "Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 18.504, "bin_end": 19.81, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_z_with_gravity", "bin_start": 19.81, "bin_end": 21.116, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_z_with_gravity", "bin_start": 21.116, "bin_end": 22.422, "pct": 0.0}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_z_with_gravity", "bin_start": 22.422, "bin_end": 23.728, "pct": 0.0}, {"swing_result": "Whiff", "swings": 1, "metric": "api_break_z_with_gravity", "bin_start": 23.728, "bin_end": 25.034, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_z_with_gravity", "bin_start": 25.034, "bin_end": 26.34, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "api_break_x_arm", "bin_start": -2.921, "bin_end": -2.645, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "api_break_x_arm", "bin_start": -2.645, "bin_end": -2.37, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 26, "metric": "api_break_x_arm", "bin_start": -2.37, "bin_end": -2.095, "pct": 0.00010007736750333912}, {"swing_result": "Non-Whiff", "swings": 330, "metric": "api_break_x_arm", "bin_start": -2.095, "bin_end": -1.82, "pct": 0.001270212741388535}, {"swing_result": "Non-Whiff", "swings": 2212, "metric": "api_break_x_arm", "bin_start": -1.82, "bin_end": -1.545, "pct": 0.008514274496822544}, {"swing_result": "Non-Whiff", "swings": 6593, "metric": "api_break_x_arm", "bin_start": -1.545, "bin_end": -1.27, "pct": 0.025377310921135186}, {"swing_result": "Non-Whiff", "swings": 9202, "metric": "api_break_x_arm", "bin_start": -1.27, "bin_end": -0.995, "pct": 0.03541968983714333}, {"swing_result": "Non-Whiff", "swings": 9918, "metric": "api_break_x_arm", "bin_start": -0.995, "bin_end": -0.72, "pct": 0.038175666573004516}, {"swing_result": "Non-Whiff", "swings": 14250, "metric": "api_break_x_arm", "bin_start": -0.72, "bin_end": -0.445, "pct": 0.054850095650868555}, {"swing_result": "Non-Whiff", "swings": 26289, "metric": "api_break_x_arm", "bin_start": -0.445, "bin_end": -0.17, "pct": 0.10118976593443393}, {"swing_result": "Non-Whiff", "swings": 20547, "metric": "api_break_x_arm", "bin_start": -0.17, "bin_end": 0.105, "pct": 0.07908806423427342}, {"swing_result": "Non-Whiff", "swings": 18175, "metric": "api_break_x_arm", "bin_start": 0.105, "bin_end": 0.38, "pct": 0.06995792901435341}, {"swing_result": "Non-Whiff", "swings": 28872, "metric": "api_break_x_arm", "bin_start": 0.38, "bin_end": 0.655, "pct": 0.11113206748293873}, {"swing_result": "Non-Whiff", "swings": 37103, "metric": "api_break_x_arm", "bin_start": 0.655, "bin_end": 0.93, "pct": 0.1428142525567843}, {"swing_result": "Non-Whiff", "swings": 37686, "metric": "api_break_x_arm", "bin_start": 0.93, "bin_end": 1.205, "pct": 0.1450582950665707}, {"swing_result": "Non-Whiff", "swings": 37692, "metric": "api_break_x_arm", "bin_start": 1.205, "bin_end": 1.48, "pct": 0.14508138984368685}, {"swing_result": "Non-Whiff", "swings": 10413, "metric": "api_break_x_arm", "bin_start": 1.48, "bin_end": 1.755, "pct": 0.04008098568508732}, {"swing_result": "Non-Whiff", "swings": 477, "metric": "api_break_x_arm", "bin_start": 1.755, "bin_end": 2.03, "pct": 0.0018360347807343368}, {"swing_result": "Non-Whiff", "swings": 12, "metric": "api_break_x_arm", "bin_start": 2.03, "bin_end": 2.305, "pct": 4.618955423231036e-05}, {"swing_result": "Non-Whiff", "swings": 2, "metric": "api_break_x_arm", "bin_start": 2.305, "bin_end": 2.58, "pct": 7.698259038718394e-06}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_x_arm", "bin_start": -2.921, "bin_end": -2.645, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_x_arm", "bin_start": -2.645, "bin_end": -2.37, "pct": 0.0}, {"swing_result": "Whiff", "swings": 9, "metric": "api_break_x_arm", "bin_start": -2.37, "bin_end": -2.095, "pct": 0.00011645359971015993}, {"swing_result": "Whiff", "swings": 145, "metric": "api_break_x_arm", "bin_start": -2.095, "bin_end": -1.82, "pct": 0.0018761968842192433}, {"swing_result": "Whiff", "swings": 904, "metric": "api_break_x_arm", "bin_start": -1.82, "bin_end": -1.545, "pct": 0.011697117126442731}, {"swing_result": "Whiff", "swings": 2646, "metric": "api_break_x_arm", "bin_start": -1.545, "bin_end": -1.27, "pct": 0.03423735831478702}, {"swing_result": "Whiff", "swings": 3853, "metric": "api_break_x_arm", "bin_start": -1.27, "bin_end": -0.995, "pct": 0.049855079964805135}, {"swing_result": "Whiff", "swings": 4274, "metric": "api_break_x_arm", "bin_start": -0.995, "bin_end": -0.72, "pct": 0.05530252057346928}, {"swing_result": "Whiff", "swings": 5958, "metric": "api_break_x_arm", "bin_start": -0.72, "bin_end": -0.445, "pct": 0.07709228300812587}, {"swing_result": "Whiff", "swings": 9931, "metric": "api_break_x_arm", "bin_start": -0.445, "bin_end": -0.17, "pct": 0.12850007763573315}, {"swing_result": "Whiff", "swings": 7239, "metric": "api_break_x_arm", "bin_start": -0.17, "bin_end": 0.105, "pct": 0.09366751203353864}, {"swing_result": "Whiff", "swings": 4678, "metric": "api_break_x_arm", "bin_start": 0.105, "bin_end": 0.38, "pct": 0.06052999327156979}, {"swing_result": "Whiff", "swings": 6879, "metric": "api_break_x_arm", "bin_start": 0.38, "bin_end": 0.655, "pct": 0.08900936804513224}, {"swing_result": "Whiff", "swings": 9437, "metric": "api_break_x_arm", "bin_start": 0.655, "bin_end": 0.93, "pct": 0.12210806894053103}, {"swing_result": "Whiff", "swings": 9715, "metric": "api_break_x_arm", "bin_start": 0.93, "bin_end": 1.205, "pct": 0.1257051912426893}, {"swing_result": "Whiff", "swings": 8928, "metric": "api_break_x_arm", "bin_start": 1.205, "bin_end": 1.48, "pct": 0.11552197091247865}, {"swing_result": "Whiff", "swings": 2499, "metric": "api_break_x_arm", "bin_start": 1.48, "bin_end": 1.755, "pct": 0.032335282852854405}, {"swing_result": "Whiff", "swings": 181, "metric": "api_break_x_arm", "bin_start": 1.755, "bin_end": 2.03, "pct": 0.002342011283059883}, {"swing_result": "Whiff", "swings": 6, "metric": "api_break_x_arm", "bin_start": 2.03, "bin_end": 2.305, "pct": 7.763573314010662e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_x_arm", "bin_start": 2.305, "bin_end": 2.58, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 44, "metric": "api_break_x_batter_in", "bin_start": -2.311, "bin_end": -2.048, "pct": 0.00016936169885180467}, {"swing_result": "Non-Whiff", "swings": 414, "metric": "api_break_x_batter_in", "bin_start": -2.048, "bin_end": -1.787, "pct": 0.0015935396210147075}, {"swing_result": "Non-Whiff", "swings": 5335, "metric": "api_break_x_batter_in", "bin_start": -1.787, "bin_end": -1.526, "pct": 0.020535105985781316}, {"swing_result": "Non-Whiff", "swings": 21114, "metric": "api_break_x_batter_in", "bin_start": -1.526, "bin_end": -1.264, "pct": 0.08127052067175008}, {"swing_result": "Non-Whiff", "swings": 26970, "metric": "api_break_x_batter_in", "bin_start": -1.264, "bin_end": -1.002, "pct": 0.10381102313711754}, {"swing_result": "Non-Whiff", "swings": 26801, "metric": "api_break_x_batter_in", "bin_start": -1.002, "bin_end": -0.741, "pct": 0.10316052024834584}, {"swing_result": "Non-Whiff", "swings": 27199, "metric": "api_break_x_batter_in", "bin_start": -0.741, "bin_end": -0.48, "pct": 0.1046924737970508}, {"swing_result": "Non-Whiff", "swings": 23247, "metric": "api_break_x_batter_in", "bin_start": -0.48, "bin_end": -0.218, "pct": 0.08948071393654325}, {"swing_result": "Non-Whiff", "swings": 19009, "metric": "api_break_x_batter_in", "bin_start": -0.218, "bin_end": 0.0435, "pct": 0.07316810303349898}, {"swing_result": "Non-Whiff", "swings": 20065, "metric": "api_break_x_batter_in", "bin_start": 0.0435, "bin_end": 0.305, "pct": 0.07723278380594228}, {"swing_result": "Non-Whiff", "swings": 19414, "metric": "api_break_x_batter_in", "bin_start": 0.305, "bin_end": 0.566, "pct": 0.07472700048883944}, {"swing_result": "Non-Whiff", "swings": 17191, "metric": "api_break_x_batter_in", "bin_start": 0.566, "bin_end": 0.828, "pct": 0.06617038556730395}, {"swing_result": "Non-Whiff", "swings": 17425, "metric": "api_break_x_batter_in", "bin_start": 0.828, "bin_end": 1.09, "pct": 0.067071081874834}, {"swing_result": "Non-Whiff", "swings": 20730, "metric": "api_break_x_batter_in", "bin_start": 1.09, "bin_end": 1.351, "pct": 0.07979245493631615}, {"swing_result": "Non-Whiff", "swings": 12862, "metric": "api_break_x_batter_in", "bin_start": 1.351, "bin_end": 1.613, "pct": 0.04950750387799799}, {"swing_result": "Non-Whiff", "swings": 1863, "metric": "api_break_x_batter_in", "bin_start": 1.613, "bin_end": 1.874, "pct": 0.007170928294566184}, {"swing_result": "Non-Whiff", "swings": 111, "metric": "api_break_x_batter_in", "bin_start": 1.874, "bin_end": 2.136, "pct": 0.00042725337664887083}, {"swing_result": "Non-Whiff", "swings": 3, "metric": "api_break_x_batter_in", "bin_start": 2.136, "bin_end": 2.397, "pct": 1.154738855807759e-05}, {"swing_result": "Non-Whiff", "swings": 2, "metric": "api_break_x_batter_in", "bin_start": 2.397, "bin_end": 2.659, "pct": 7.698259038718394e-06}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "api_break_x_batter_in", "bin_start": 2.659, "bin_end": 2.92, "pct": 0.0}, {"swing_result": "Whiff", "swings": 18, "metric": "api_break_x_batter_in", "bin_start": -2.311, "bin_end": -2.048, "pct": 0.00023290719942031985}, {"swing_result": "Whiff", "swings": 199, "metric": "api_break_x_batter_in", "bin_start": -2.048, "bin_end": -1.787, "pct": 0.0025749184824802028}, {"swing_result": "Whiff", "swings": 1759, "metric": "api_break_x_batter_in", "bin_start": -1.787, "bin_end": -1.526, "pct": 0.022760209098907924}, {"swing_result": "Whiff", "swings": 6412, "metric": "api_break_x_batter_in", "bin_start": -1.526, "bin_end": -1.264, "pct": 0.0829667201490606}, {"swing_result": "Whiff", "swings": 8727, "metric": "api_break_x_batter_in", "bin_start": -1.264, "bin_end": -1.002, "pct": 0.11292117385228508}, {"swing_result": "Whiff", "swings": 8123, "metric": "api_break_x_batter_in", "bin_start": -1.002, "bin_end": -0.741, "pct": 0.10510584338284767}, {"swing_result": "Whiff", "swings": 7624, "metric": "api_break_x_batter_in", "bin_start": -0.741, "bin_end": -0.48, "pct": 0.09864913824336215}, {"swing_result": "Whiff", "swings": 7123, "metric": "api_break_x_batter_in", "bin_start": -0.48, "bin_end": -0.218, "pct": 0.09216655452616324}, {"swing_result": "Whiff", "swings": 6415, "metric": "api_break_x_batter_in", "bin_start": -0.218, "bin_end": 0.0435, "pct": 0.08300553801563067}, {"swing_result": "Whiff", "swings": 6892, "metric": "api_break_x_batter_in", "bin_start": 0.0435, "bin_end": 0.305, "pct": 0.08917757880026914}, {"swing_result": "Whiff", "swings": 6271, "metric": "api_break_x_batter_in", "bin_start": 0.305, "bin_end": 0.566, "pct": 0.0811422804202681}, {"swing_result": "Whiff", "swings": 5311, "metric": "api_break_x_batter_in", "bin_start": 0.566, "bin_end": 0.828, "pct": 0.06872056311785105}, {"swing_result": "Whiff", "swings": 4638, "metric": "api_break_x_batter_in", "bin_start": 0.828, "bin_end": 1.09, "pct": 0.060012421717302415}, {"swing_result": "Whiff", "swings": 4530, "metric": "api_break_x_batter_in", "bin_start": 1.09, "bin_end": 1.351, "pct": 0.0586149785207805}, {"swing_result": "Whiff", "swings": 2689, "metric": "api_break_x_batter_in", "bin_start": 1.351, "bin_end": 1.613, "pct": 0.03479374773562445}, {"swing_result": "Whiff", "swings": 512, "metric": "api_break_x_batter_in", "bin_start": 1.613, "bin_end": 1.874, "pct": 0.006624915894622431}, {"swing_result": "Whiff", "swings": 37, "metric": "api_break_x_batter_in", "bin_start": 1.874, "bin_end": 2.136, "pct": 0.00047875368769732416}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_x_batter_in", "bin_start": 2.136, "bin_end": 2.397, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "api_break_x_batter_in", "bin_start": 2.397, "bin_end": 2.659, "pct": 0.0}, {"swing_result": "Whiff", "swings": 2, "metric": "api_break_x_batter_in", "bin_start": 2.659, "bin_end": 2.92, "pct": 2.587857771336887e-05}, {"swing_result": "Non-Whiff", "swings": 365, "metric": "arm_angle", "bin_start": -66.501, "bin_end": -59.01, "pct": 0.0014049322745661068}, {"swing_result": "Non-Whiff", "swings": 80, "metric": "arm_angle", "bin_start": -59.01, "bin_end": -51.52, "pct": 0.00030793036154873576}, {"swing_result": "Non-Whiff", "swings": 3, "metric": "arm_angle", "bin_start": -51.52, "bin_end": -44.03, "pct": 1.154738855807759e-05}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "arm_angle", "bin_start": -44.03, "bin_end": -36.54, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "arm_angle", "bin_start": -36.54, "bin_end": -29.05, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 250, "metric": "arm_angle", "bin_start": -29.05, "bin_end": -21.56, "pct": 0.0009622823798397992}, {"swing_result": "Non-Whiff", "swings": 188, "metric": "arm_angle", "bin_start": -21.56, "bin_end": -14.07, "pct": 0.000723636349639529}, {"swing_result": "Non-Whiff", "swings": 281, "metric": "arm_angle", "bin_start": -14.07, "bin_end": -6.58, "pct": 0.0010816053949399343}, {"swing_result": "Non-Whiff", "swings": 919, "metric": "arm_angle", "bin_start": -6.58, "bin_end": 0.91, "pct": 0.003537350028291102}, {"swing_result": "Non-Whiff", "swings": 2146, "metric": "arm_angle", "bin_start": 0.91, "bin_end": 8.4, "pct": 0.008260231948544836}, {"swing_result": "Non-Whiff", "swings": 7994, "metric": "arm_angle", "bin_start": 8.4, "bin_end": 15.89, "pct": 0.03076994137775742}, {"swing_result": "Non-Whiff", "swings": 19451, "metric": "arm_angle", "bin_start": 15.89, "bin_end": 23.38, "pct": 0.07486941828105574}, {"swing_result": "Non-Whiff", "swings": 39402, "metric": "arm_angle", "bin_start": 23.38, "bin_end": 30.87, "pct": 0.15166340132179107}, {"swing_result": "Non-Whiff", "swings": 60927, "metric": "arm_angle", "bin_start": 30.87, "bin_end": 38.36, "pct": 0.2345159142259978}, {"swing_result": "Non-Whiff", "swings": 67344, "metric": "arm_angle", "bin_start": 38.36, "bin_end": 45.85, "pct": 0.25921577835172577}, {"swing_result": "Non-Whiff", "swings": 40059, "metric": "arm_angle", "bin_start": 45.85, "bin_end": 53.34, "pct": 0.15419227941601008}, {"swing_result": "Non-Whiff", "swings": 15718, "metric": "arm_angle", "bin_start": 53.34, "bin_end": 60.83, "pct": 0.060500617785287855}, {"swing_result": "Non-Whiff", "swings": 3564, "metric": "arm_angle", "bin_start": 60.83, "bin_end": 68.32, "pct": 0.013718297606996178}, {"swing_result": "Non-Whiff", "swings": 1024, "metric": "arm_angle", "bin_start": 68.32, "bin_end": 75.81, "pct": 0.003941508627823818}, {"swing_result": "Non-Whiff", "swings": 83, "metric": "arm_angle", "bin_start": 75.81, "bin_end": 83.3, "pct": 0.00031947775010681334}, {"swing_result": "Whiff", "swings": 45, "metric": "arm_angle", "bin_start": -66.501, "bin_end": -59.01, "pct": 0.0005822679985507997}, {"swing_result": "Whiff", "swings": 20, "metric": "arm_angle", "bin_start": -59.01, "bin_end": -51.52, "pct": 0.0002587857771336887}, {"swing_result": "Whiff", "swings": 2, "metric": "arm_angle", "bin_start": -51.52, "bin_end": -44.03, "pct": 2.587857771336887e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "arm_angle", "bin_start": -44.03, "bin_end": -36.54, "pct": 0.0}, {"swing_result": "Whiff", "swings": 0, "metric": "arm_angle", "bin_start": -36.54, "bin_end": -29.05, "pct": 0.0}, {"swing_result": "Whiff", "swings": 29, "metric": "arm_angle", "bin_start": -29.05, "bin_end": -21.56, "pct": 0.00037523937684384864}, {"swing_result": "Whiff", "swings": 36, "metric": "arm_angle", "bin_start": -21.56, "bin_end": -14.07, "pct": 0.0004658143988406397}, {"swing_result": "Whiff", "swings": 67, "metric": "arm_angle", "bin_start": -14.07, "bin_end": -6.58, "pct": 0.0008669323533978573}, {"swing_result": "Whiff", "swings": 239, "metric": "arm_angle", "bin_start": -6.58, "bin_end": 0.91, "pct": 0.0030924900367475805}, {"swing_result": "Whiff", "swings": 612, "metric": "arm_angle", "bin_start": 0.91, "bin_end": 8.4, "pct": 0.007918844780290875}, {"swing_result": "Whiff", "swings": 2267, "metric": "arm_angle", "bin_start": 8.4, "bin_end": 15.89, "pct": 0.029333367838103617}, {"swing_result": "Whiff", "swings": 5410, "metric": "arm_angle", "bin_start": 15.89, "bin_end": 23.38, "pct": 0.0700015527146628}, {"swing_result": "Whiff", "swings": 11675, "metric": "arm_angle", "bin_start": 23.38, "bin_end": 30.87, "pct": 0.1510661974017908}, {"swing_result": "Whiff", "swings": 18298, "metric": "arm_angle", "bin_start": 30.87, "bin_end": 38.36, "pct": 0.23676310749961182}, {"swing_result": "Whiff", "swings": 20297, "metric": "arm_angle", "bin_start": 38.36, "bin_end": 45.85, "pct": 0.262628745924124}, {"swing_result": "Whiff", "swings": 12022, "metric": "arm_angle", "bin_start": 45.85, "bin_end": 53.34, "pct": 0.1555561306350603}, {"swing_result": "Whiff", "swings": 4670, "metric": "arm_angle", "bin_start": 53.34, "bin_end": 60.83, "pct": 0.06042647896071632}, {"swing_result": "Whiff", "swings": 1221, "metric": "arm_angle", "bin_start": 60.83, "bin_end": 68.32, "pct": 0.015798871694011698}, {"swing_result": "Whiff", "swings": 347, "metric": "arm_angle", "bin_start": 68.32, "bin_end": 75.81, "pct": 0.0044899332332695}, {"swing_result": "Whiff", "swings": 27, "metric": "arm_angle", "bin_start": 75.81, "bin_end": 83.3, "pct": 0.0003493607991304798}, {"swing_result": "Non-Whiff", "swings": 43669, "metric": "pitch_number", "bin_start": 0.999, "bin_end": 1.8, "pct": 0.16808763698089677}, {"swing_result": "Non-Whiff", "swings": 56426, "metric": "pitch_number", "bin_start": 1.8, "bin_end": 2.6, "pct": 0.21719098225936204}, {"swing_result": "Non-Whiff", "swings": 51154, "metric": "pitch_number", "bin_start": 2.6, "bin_end": 3.4, "pct": 0.19689837143330036}, {"swing_result": "Non-Whiff", "swings": 41453, "metric": "pitch_number", "bin_start": 3.4, "bin_end": 4.2, "pct": 0.15955796596599678}, {"swing_result": "Non-Whiff", "swings": 32039, "metric": "pitch_number", "bin_start": 4.2, "bin_end": 5.0, "pct": 0.1233222606707493}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 5.0, "bin_end": 5.8, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 20427, "metric": "pitch_number", "bin_start": 5.8, "bin_end": 6.6, "pct": 0.07862616869195031}, {"swing_result": "Non-Whiff", "swings": 8916, "metric": "pitch_number", "bin_start": 6.6, "bin_end": 7.4, "pct": 0.0343188387946066}, {"swing_result": "Non-Whiff", "swings": 3538, "metric": "pitch_number", "bin_start": 7.4, "bin_end": 8.2, "pct": 0.013618220239492839}, {"swing_result": "Non-Whiff", "swings": 1344, "metric": "pitch_number", "bin_start": 8.2, "bin_end": 9.0, "pct": 0.005173230074018761}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 9.0, "bin_end": 9.8, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 525, "metric": "pitch_number", "bin_start": 9.8, "bin_end": 10.6, "pct": 0.0020207929976635785}, {"swing_result": "Non-Whiff", "swings": 195, "metric": "pitch_number", "bin_start": 10.6, "bin_end": 11.4, "pct": 0.0007505802562750434}, {"swing_result": "Non-Whiff", "swings": 70, "metric": "pitch_number", "bin_start": 11.4, "bin_end": 12.2, "pct": 0.00026943906635514377}, {"swing_result": "Non-Whiff", "swings": 27, "metric": "pitch_number", "bin_start": 12.2, "bin_end": 13.0, "pct": 0.00010392649702269831}, {"swing_result": "Non-Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 13.0, "bin_end": 13.8, "pct": 0.0}, {"swing_result": "Non-Whiff", "swings": 12, "metric": "pitch_number", "bin_start": 13.8, "bin_end": 14.6, "pct": 4.618955423231036e-05}, {"swing_result": "Non-Whiff", "swings": 2, "metric": "pitch_number", "bin_start": 14.6, "bin_end": 15.4, "pct": 7.698259038718394e-06}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "pitch_number", "bin_start": 15.4, "bin_end": 16.2, "pct": 3.849129519359197e-06}, {"swing_result": "Non-Whiff", "swings": 1, "metric": "pitch_number", "bin_start": 16.2, "bin_end": 17.0, "pct": 3.849129519359197e-06}, {"swing_result": "Whiff", "swings": 14081, "metric": "pitch_number", "bin_start": 0.999, "bin_end": 1.8, "pct": 0.18219812639097355}, {"swing_result": "Whiff", "swings": 18163, "metric": "pitch_number", "bin_start": 1.8, "bin_end": 2.6, "pct": 0.2350163035039594}, {"swing_result": "Whiff", "swings": 16257, "metric": "pitch_number", "bin_start": 2.6, "bin_end": 3.4, "pct": 0.2103540189431189}, {"swing_result": "Whiff", "swings": 12406, "metric": "pitch_number", "bin_start": 3.4, "bin_end": 4.2, "pct": 0.16052481755602713}, {"swing_result": "Whiff", "swings": 8577, "metric": "pitch_number", "bin_start": 4.2, "bin_end": 5.0, "pct": 0.1109802805237824}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 5.0, "bin_end": 5.8, "pct": 0.0}, {"swing_result": "Whiff", "swings": 4826, "metric": "pitch_number", "bin_start": 5.8, "bin_end": 6.6, "pct": 0.06244500802235909}, {"swing_result": "Whiff", "swings": 1878, "metric": "pitch_number", "bin_start": 6.6, "bin_end": 7.4, "pct": 0.02429998447285337}, {"swing_result": "Whiff", "swings": 702, "metric": "pitch_number", "bin_start": 7.4, "bin_end": 8.2, "pct": 0.009083380777392475}, {"swing_result": "Whiff", "swings": 264, "metric": "pitch_number", "bin_start": 8.2, "bin_end": 9.0, "pct": 0.003415972258164691}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 9.0, "bin_end": 9.8, "pct": 0.0}, {"swing_result": "Whiff", "swings": 68, "metric": "pitch_number", "bin_start": 9.8, "bin_end": 10.6, "pct": 0.0008798716422545417}, {"swing_result": "Whiff", "swings": 45, "metric": "pitch_number", "bin_start": 10.6, "bin_end": 11.4, "pct": 0.0005822679985507997}, {"swing_result": "Whiff", "swings": 11, "metric": "pitch_number", "bin_start": 11.4, "bin_end": 12.2, "pct": 0.0001423321774235288}, {"swing_result": "Whiff", "swings": 5, "metric": "pitch_number", "bin_start": 12.2, "bin_end": 13.0, "pct": 6.469644428342218e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 13.0, "bin_end": 13.8, "pct": 0.0}, {"swing_result": "Whiff", "swings": 1, "metric": "pitch_number", "bin_start": 13.8, "bin_end": 14.6, "pct": 1.2939288856684436e-05}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 14.6, "bin_end": 15.4, "pct": 0.0}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 15.4, "bin_end": 16.2, "pct": 0.0}, {"swing_result": "Whiff", "swings": 0, "metric": "pitch_number", "bin_start": 16.2, "bin_end": 17.0, "pct": 0.0}]}}, {"mode": "vega-lite"});
</script>



As expected, release speed tends to be higher for contact cases than with whiff cases. Since most pitchers will throw off-speed pitches in order to get batters to chase and whiff, we corroborate that time-old story with the histogram. We also note how non-contact rate drops tremendously at about the 100 mph point, which corresponds to extremely hard-throwing fastball velocities. \
The x release position tells an interesting story, which can be explained by selection bias. Both the whiff and non-whiff cases are higher in the negative values (which represents the release path of a right handed pitcher), so we explain it by appealing to the larger number of right handed pitchers in the league. \
Though there isn't an obvious difference, we can see that for whiffs, the mean of y-coordinate release position looks slightly lower than that of non-whiffs. This would correspond with the fact that lower y-coordinates in release positions lead to less distance for the ball to travel between the pitcher and the batter, taking away valuable reaction time for the hitter.
The z-axis release position (how far above ground) of the pitches don't show us much information about the whiff and non-whiff cases for batters, with both peaking around the 5.5 ft mark and having outliers at 1 ft for submariners like [Tyler Rogers](https://www.mlb.com/video/tyler-rogers-in-play-out-s-to-rafael-devers). \
Release spin rate is where we see a big change. While the distribution shapes look similar for both cases, the spread of spin rate is wider for the whiffs. This can be attributed to the usage of off-speed pitches (which naturally have less spin) to generate chases (as mentioned above). \
Batters were surprisingly better at hitting pitches that were moving to the right (from the catcher's perspective), showing that right handed hitters were better at making contact on pitches that ran across the plate and left handed hitters were better at making contact on pitches that were moving in towards their body. This can also potentially be attributed to the sampling bias that we mentioned earlier on (due to the higher number of right handed pitchers artificially inflating the numbers for the pattern we observed). \
Interestingly, batters whiffed the most on pitches that didn't really move vertically. The distribution of `pfx_z` is intended to be left skewed due to the natural physical limitations on how much a pitch can "rise" (against the laws of gravity), but it surprised us how batters seemed to whiff most on pitches that just stayed level to their release height, which is counterintuitive because of the apparent "ease" that comes with having to judge one less field of depth perception. \
We are unsurprised by the batter's abilities to make solid contact at the middle of the plate (horizontally), but we are surprised by the observation that batters were whiffing the most on pitches that were in the middle (horizontally speaking) as well. \
By the same token, we observe similar patterns with whiffing vs non-whiffs with respect to the ball's vertical position when crossing the plate. \
Unsurprisingly, there isn't much difference in the ability of a batter to limit whiffs when looking at the break of a pitch with gravity effect accounted for, as well as similar patterns for the arm side and inside break of pitches for these batters. \
We were intrigued to see that the distribution and shape of whiffs vs non-whiffs was about the same regardless of arm angle for the pitcher, even when accounting for submariners (lower bound of outliers). \
Finally, we see that batters were whiffing much less as the number of pitches in an AB increased, though that same pattern is observed for contact as well, which is peculiar. We suspect that this can be attributed to batters either falling behind early in the count (say in an 0-2 position) and making less contact as the pitcher gains more advantage from repeatedly challenging the batter to continue fouling off pitches.

We now generate an interactive 3D pitch velocity cloud using the `Plotly` library, allowing us to examine whether there exist obvious groups in the initial velocity of the x, y, and z directions for whiffs vs non-whiffs.


```python
# Interactive 3D Pitch Velocity Cloud (Plotly)
plot_df = (
    analysis_df[["vx0", "vy0", "vz0", "is_whiff", "pitch_name"]]
    .dropna()
    .sample(n=min(8000, len(analysis_df)), random_state=42)
    .assign(Outcome=lambda d: d["is_whiff"].map({1: "Whiff", 0: "Non-Whiff"}))
)

fig_3d = px.scatter_3d(
    plot_df,
    x="vx0",
    y="vy0",
    z="vz0",
    color="Outcome",
    color_discrete_map={"Whiff": "#e45756", "Non-Whiff": "#4c78a8"},
    hover_data=["pitch_name"],
    opacity=0.6,
    title="Initial Pitch Velocity Components (vx0, vy0, vz0) by Swing Outcome",
)
fig_3d.update_traces(marker=dict(size=3))
fig_3d.update_layout(
    scene=dict(
        xaxis_title="vx0 (ft/s)",
        yaxis_title="vy0 (ft/s)",
        zaxis_title="vz0 (ft/s)",
    ),
    margin=dict(l=0, r=0, b=0, t=40),
)
fig_3d.show()
```



The visualization doesn't show us many patterns, but we do see two things of note:
1) As expected, there appear to be two groups that most pitches fall into, with the groups split by the plane `vx0` $=0$. This corresponds to pure sidespin, so the groups can be split into topspin pitches (`vx0` $>0$) and backspin pitches (`vx0` $<0$), with the two groups not offering significant differences outside of that. Note that topspin pitches are off-speed options like 12-6 curveballs, knuckle-curves, and slurves, while backspin pitches represent "heaters" like four-seam fastballs, sinkers, and cutters.
2) There is an "outlier" group of about 15 pitches that are broken off from the main "cloud" of points, with these having less negative `vy0` values compared to the rest. As the values get more negative, the pitches are moving faster towards home plate, so these really low values represent pitches that are traveling relatively "slowly" towards the batter. As a result, we can understand why this group is all blue (corresponding to contact being made). 

Guided by the correlation screening above, we now drop the seven redundant kinematic and game-counter duplicates (vy0, effective_speed, release_pos_y, az, api_break_z_with_gravity, ax, and at_bat_number), retaining the most physically interpretable representative from each cluster (release_speed, release_extension, pfx_x, pfx_z, and inning) before splitting the data for modeling.


```python
# Drop redundant collinear Statcast features identified in EDA (|r| > 0.90)
collinear_cols_to_drop = [
    "vy0",                       # r = -0.9998 with release_speed
    "effective_speed",           # r =  0.9917 with release_speed
    "release_pos_y",             # r = -0.9979 with release_extension
    "az",                        # r =  0.9852 with pfx_z
    "api_break_z_with_gravity",  # r = -0.9088 with az / -0.8738 with pfx_z
    "ax",                        # r =  0.9821 with pfx_x
    "at_bat_number",             # r =  0.9755 with inning
]

analysis_df = analysis_df.drop(
    columns=[c for c in collinear_cols_to_drop if c in analysis_df.columns]
)
print(f"Remaining columns for modeling: {analysis_df.shape[1]}")
```

    Remaining columns for modeling: 42


## 4. Data Splitting & Unified Preprocessing Pipeline
We partition the dataset into **60% Training**, **20% Validation**, and **20% Holdout Test** sets using stratified sampling (`random_state=42`) *before* fitting any transformers to prevent data leakage.
Stratification maintains label split proportion. We use the training and validation sets for model opptimization and parameter tuning, and the test set to verify the model maintains similar performance in deployment.
- `game_pk` is saved separately for game-level bootstrap resampling on the test set and excluded from the model feature matrix `X`.


```python
# Separate target, game IDs (for test-set clustered bootstrap), and predictors
y = analysis_df["is_whiff"].copy()
game_pk_series = analysis_df["game_pk"].copy() if "game_pk" in analysis_df.columns else None

X = analysis_df.drop(columns=[c for c in ["is_whiff", "game_pk"] if c in analysis_df.columns]).copy()

# Treat strike-zone region ('zone') as a nominal category rather than a continuous number
if "zone" in X.columns:
    X["zone"] = X["zone"].astype("category")

# Treat inning as a nominal category rather than a continuous number
if "inning" in X.columns:
    X["inning"] = X["inning"].astype("category")

# Stratified 60 / 20 / 20 split (locked across all models)
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp
)
print(f"Train rows: {len(X_train):,} | Validation rows: {len(X_val):,} | Test rows: {len(X_test):,}")
```

    Train rows: 202,249 | Validation rows: 67,417 | Test rows: 67,417
    Numeric features (30): ['release_speed', 'release_pos_x', 'release_pos_z', 'balls', 'strikes', 'pfx_x', 'pfx_z', 'plate_x', 'plate_z', 'on_3b', 'on_2b', 'on_1b', 'outs_when_up', 'vx0', 'vz0', 'ay', 'sz_top', 'sz_bot', 'release_spin_rate', 'release_extension', 'pitch_number', 'spin_axis', 'bat_score_diff', 'age_pit_legacy', 'age_bat_legacy', 'n_thruorder_pitcher', 'n_priorpa_thisgame_player_at_bat', 'api_break_x_arm', 'api_break_x_batter_in', 'arm_angle']
    Categorical features (10): ['zone', 'stand', 'p_throws', 'home_team', 'away_team', 'inning', 'inning_topbot', 'pitch_name', 'if_fielding_alignment', 'of_fielding_alignment']
    Transformed design matrix shape: 202,249 rows x 142 features


### Column Transformation

We are imputing the remaining missing values rather than dropping rows, since this step was already performed for columns with many missing rows; this retains pitches with _partially_ missing predictors. We apply a standard scalar to numeric features and one-hot encode categorical features -- some of the categorical features are labeled numerically and need to be pre-processed. We apply the scalar so the coefficients are on the same scale for comparison. The one-hot encoded categorical features don't follow a scale so we treat each independently. One-hot encoding does introduce several potential consequences:
- Dimension Explosion: If there are many categories we end up with a lot of features, massively increasing the footprint of the model
- Extreme Sparsity: Every unapplied category will be a 0, creating a sparsity of 1s
- Strict Multicollinearity (Dummy Variable Trap): Multicollinearity destabalizes linear models because features become perfectly predictable from another feature. _During our EDA step, we already analyzed columns for their multicollinearity potential._
- Tree Inefficiency: Tree models need to add a layer of depth for each feature leading to depth explosion from expanding categorical columns

Column Selection:
- Nominal spatial variables (`zone`) are cast to `category` so `OneHotEncoder` assigns each strike-zone region its own indicator rather than imposing an artificial linear order.
- A single unified `ColumnTransformer` (`StandardScaler` for numeric features, `OneHotEncoder(handle_unknown="ignore")` for categorical features) is shared across all model families for an apples-to-apples comparison.


```python
# Automatically route columns by dtype
category_columns = X_train.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()

print(f"Numeric features ({len(numeric_columns)}): {numeric_columns}")
print(f"Categorical features ({len(category_columns)}): {category_columns}")

# Unified ColumnTransformer shared across all models
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), category_columns),
    ]
)

# Pre-fit a single reference transformer on X_train for fast hyperparameter sweeps
fitted_preprocessor = clone(preprocessor).fit(X_train)
Xtr = fitted_preprocessor.transform(X_train)
Xva = fitted_preprocessor.transform(X_val)
Xte = fitted_preprocessor.transform(X_test)
feature_names = fitted_preprocessor.get_feature_names_out()
print(f"Transformed design matrix shape: {Xtr.shape[0]:,} rows x {Xtr.shape[1]:,} features")
```

## 5. Model Training & Validation Tuning

**Model Selection**: We chose to use interpretable supervised learning models since we had the true values for our predicted class and wanted to understand which features were most relevant to predicting whiffs.

We evaluate five modeling approaches on the exact same train/validation split:
1. **Base Rate Classifier (`DummyClassifier`)**: Naive prior-probability baseline.
2. **Unregularized Logistic Regression (`C=1`, `lbfgs`)**: Standard linear log-odds baseline.
3. **Regularized Logistic Regression (Ridge L2 & Lasso L1)**: Tuned across a logarithmic penalty grid $C \in [10^{-4}, 1]$ using validation log-loss; Lasso additionally performs embedded feature selection.
4. **Single Decision Tree (`DecisionTreeClassifier`)**: Interpretable non-linear baseline tuned over `max_depth` and `min_samples_leaf` on validation PR-AUC.
5. **Random Forest (`RandomForestClassifier`)**: Bagged ensemble of decision trees tuned on validation PR-AUC.


```python
def pick_threshold(y_true, scores):
    """Select probability threshold maximizing F1 on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    precisions, recalls = precisions[:-1], recalls[:-1]
    denom = precisions + recalls
    f1_scores = np.divide(2 * precisions * recalls, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[np.argmax(f1_scores)])


def fit_quietly(model, X_mat, y_vec):
    """Fit a model and capture convergence status without flooding output."""
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_mat, y_vec)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged, time.time() - start


# Check sklearn version to determine whether to use new penalty API (>= 1.8) or legacy API (< 1.8)
NEW_PENALTY_API = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)

def make_logreg(kind, C, solver, **kwargs):
    if NEW_PENALTY_API:
        return LogisticRegression(
            C=C, l1_ratio=1.0 if kind == "lasso" else 0.0, solver=solver, random_state=42, **kwargs
        )
    return LogisticRegression(
        penalty="l1" if kind == "lasso" else "l2", C=C, solver=solver, random_state=42, **kwargs
    )
```

### 5.1 Baselines & Logistic Regression (Baseline, Ridge L2, Lasso L1)

Logistic regression is a supervised binary classification model that examines the relationship between linear features and an output variable. Logistic regression outputs a discrete probability, and a threshold is used to determine the class that the probability belongs to. Our baseline takes our features and outputs 1 for whiffs and 0 for non-whiffs if the probability of 1 is greater than the probability of 0.

Logistic Odds: $$z = \beta_0 + \beta^T X$$

Linear Decision Boundary: $$\sigma (z) = \frac{1}{1+e^{-z}}$$

As an extension, we implement Ridge (L2) and Lasso (L1) regularization to investigate whether penalizing large coefficients improves the generalizability of logistic regression. Ridge penalizes the sum of squared coefficients, shrinking their magnitudes, while Lasso penalizes the sum of absolute coefficients and can set coefficients exactly to zero, effectively performing feature selection.

L1 Penalty: $$\lambda \Sigma^m_{j=1} |w_j|$$

L2 Penalty: $$\lambda \Sigma^m_{j=1} w^2_j$$

We tune `C` across nine logarithmically spaced values from 0.0001 to 1. Smaller values of `C` correspond to stronger regularization. We select the optimal value for each penalty by minimizing validation log-loss, without using the holdout test set. Our baseline logistic regression also uses an L2 penalty with `C=1`; it is a default-regularization baseline rather than a strictly unregularized model.


```python
# 1. Base-rate dummy classifier (predicts majority class)
base_rate_model = DummyClassifier(strategy="prior").fit(Xtr, y_train)

# 2. Baseline model; Unregularized Logistic Regression (C = np.inf, lbfgs)
logistic_baseline, _, secs = fit_quietly(
    make_logreg("ridge", C=np.inf, solver="lbfgs", max_iter=1000), Xtr, y_train
)
print(f"Baseline Logistic Regression (Unregularized) fitted in {secs:.1f}s")

# 3. Regularization Path: Ridge (L2) vs. Lasso (L1)
C_GRID = np.logspace(-4, 0, 9)  # 0.0001 to 1.0
SOLVERS = {"ridge": "lbfgs", "lasso": "liblinear"}  # liblinear is fast & exact for L1 on tabular data

path_rows, path_models = [], {}
for kind, solver in SOLVERS.items():
    for C in C_GRID:
        clf = make_logreg(kind, C=C, solver=solver, max_iter=1000)
        clf, converged, secs = fit_quietly(clf, Xtr, y_train)
        path_models[(kind, C)] = copy.deepcopy(clf)
        coef = clf.coef_.ravel()
        p_val = clf.predict_proba(Xva)[:, 1]
        path_rows.append({
            "penalty": kind,
            "C": C,
            "val log loss": log_loss(y_val, p_val),
            "val PR AUC": average_precision_score(y_val, p_val),
            "val ROC AUC": roc_auc_score(y_val, p_val),
            "non-zero coefs": int(np.count_nonzero(coef)),
            "converged": converged,
            "seconds": round(secs, 1),
        })
        print(
            f"{kind:>5} | C={C:<8.3g} | Val LogLoss={path_rows[-1]['val log loss']:.5f} | "
            f"Val PR-AUC={path_rows[-1]['val PR AUC']:.4f} | non-zero={path_rows[-1]['non-zero coefs']:>3} | {secs:4.1f}s"
        )

reg_path = pd.DataFrame(path_rows)
best_C = reg_path.loc[reg_path.groupby("penalty")["val log loss"].idxmin()].set_index("penalty")["C"]
print(f"\nBest C by validation log-loss -> Ridge: {best_C['ridge']:.3g}, Lasso: {best_C['lasso']:.3g}")

ridge_model = path_models[("ridge", best_C["ridge"])]
lasso_model = path_models[("lasso", best_C["lasso"])]
```

    Baseline Logistic Regression (Unregularized) fitted in 4.6s
    ridge | C=0.0001   | Val LogLoss=0.49678 | Val PR-AUC=0.4827 | non-zero=142 |  0.6s
    ridge | C=0.000316 | Val LogLoss=0.48268 | Val PR-AUC=0.4971 | non-zero=142 |  0.8s
    ridge | C=0.001    | Val LogLoss=0.47320 | Val PR-AUC=0.5081 | non-zero=142 |  1.6s
    ridge | C=0.00316  | Val LogLoss=0.46953 | Val PR-AUC=0.5129 | non-zero=142 |  1.8s
    ridge | C=0.01     | Val LogLoss=0.46821 | Val PR-AUC=0.5150 | non-zero=142 |  2.2s
    ridge | C=0.0316   | Val LogLoss=0.46745 | Val PR-AUC=0.5162 | non-zero=142 |  3.0s
    ridge | C=0.1      | Val LogLoss=0.46679 | Val PR-AUC=0.5175 | non-zero=142 |  3.0s
    ridge | C=0.316    | Val LogLoss=0.46636 | Val PR-AUC=0.5181 | non-zero=142 |  3.0s
    ridge | C=1        | Val LogLoss=0.46615 | Val PR-AUC=0.5180 | non-zero=142 |  3.4s
    lasso | C=0.0001   | Val LogLoss=0.53497 | Val PR-AUC=0.4565 | non-zero=  1 |  0.4s
    lasso | C=0.000316 | Val LogLoss=0.51444 | Val PR-AUC=0.4593 | non-zero=  7 |  0.9s
    lasso | C=0.001    | Val LogLoss=0.48348 | Val PR-AUC=0.4865 | non-zero= 22 |  2.6s
    lasso | C=0.00316  | Val LogLoss=0.47270 | Val PR-AUC=0.5095 | non-zero= 37 |  9.4s
    lasso | C=0.01     | Val LogLoss=0.46977 | Val PR-AUC=0.5148 | non-zero= 67 | 18.3s
    lasso | C=0.0316   | Val LogLoss=0.46704 | Val PR-AUC=0.5184 | non-zero=106 | 60.3s
    lasso | C=0.1      | Val LogLoss=0.46604 | Val PR-AUC=0.5194 | non-zero=126 | 95.9s
    lasso | C=0.316    | Val LogLoss=0.46599 | Val PR-AUC=0.5192 | non-zero=130 | 110.1s
    lasso | C=1        | Val LogLoss=0.46606 | Val PR-AUC=0.5190 | non-zero=135 | 129.8s
    
    Best C by validation log-loss -> Ridge: 1, Lasso: 0.316



```python
# Visualize Regularization Path (Validation Log-Loss, PR-AUC, and Sparsity)
val_ll_baseline = log_loss(y_val, logistic_baseline.predict_proba(Xva)[:, 1])
val_ll_base_rate = log_loss(y_val, np.full(len(y_val), y_train.mean()))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for kind, part in reg_path.groupby("penalty"):
    axes[0].plot(part["C"], part["val log loss"], marker="o", label=kind.capitalize())
    axes[0].scatter(best_C[kind], part["val log loss"].min(), s=150, facecolors="none", edgecolors="black", zorder=4)
    axes[1].plot(part["C"], part["val PR AUC"], marker="o", label=kind.capitalize())
    axes[2].plot(part["C"], part["non-zero coefs"], marker="o", label=kind.capitalize())

axes[0].axhline(val_ll_baseline, color="gray", linestyle="--", label="Baseline (C=1)")
axes[0].axhline(val_ll_base_rate, color="gray", linestyle=":", label="Base rate")
axes[0].set(title="Validation Log-Loss (lower is better)\ncircle = chosen C", ylabel="Log-Loss")
axes[1].set(title="Validation PR-AUC (higher is better)", ylabel="PR-AUC")
axes[2].set(title="Non-Zero Coefficients (Sparsity)", ylabel="Feature Count")

for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("C (smaller = stronger penalty)")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()
display(reg_path.round(5))
```


    
![png](final_project_clean_files/final_project_clean_40_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>penalty</th>
      <th>C</th>
      <th>val log loss</th>
      <th>val PR AUC</th>
      <th>val ROC AUC</th>
      <th>non-zero coefs</th>
      <th>converged</th>
      <th>seconds</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ridge</td>
      <td>0.00010</td>
      <td>0.49678</td>
      <td>0.48267</td>
      <td>0.67240</td>
      <td>142</td>
      <td>True</td>
      <td>0.6</td>
    </tr>
    <tr>
      <th>1</th>
      <td>ridge</td>
      <td>0.00032</td>
      <td>0.48268</td>
      <td>0.49712</td>
      <td>0.70553</td>
      <td>142</td>
      <td>True</td>
      <td>0.8</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ridge</td>
      <td>0.00100</td>
      <td>0.47320</td>
      <td>0.50808</td>
      <td>0.72717</td>
      <td>142</td>
      <td>True</td>
      <td>1.6</td>
    </tr>
    <tr>
      <th>3</th>
      <td>ridge</td>
      <td>0.00316</td>
      <td>0.46953</td>
      <td>0.51292</td>
      <td>0.73366</td>
      <td>142</td>
      <td>True</td>
      <td>1.8</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ridge</td>
      <td>0.01000</td>
      <td>0.46821</td>
      <td>0.51499</td>
      <td>0.73576</td>
      <td>142</td>
      <td>True</td>
      <td>2.2</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ridge</td>
      <td>0.03162</td>
      <td>0.46745</td>
      <td>0.51616</td>
      <td>0.73699</td>
      <td>142</td>
      <td>True</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>ridge</td>
      <td>0.10000</td>
      <td>0.46679</td>
      <td>0.51747</td>
      <td>0.73828</td>
      <td>142</td>
      <td>True</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ridge</td>
      <td>0.31623</td>
      <td>0.46636</td>
      <td>0.51806</td>
      <td>0.73925</td>
      <td>142</td>
      <td>True</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ridge</td>
      <td>1.00000</td>
      <td>0.46615</td>
      <td>0.51800</td>
      <td>0.73986</td>
      <td>142</td>
      <td>True</td>
      <td>3.4</td>
    </tr>
    <tr>
      <th>9</th>
      <td>lasso</td>
      <td>0.00010</td>
      <td>0.53497</td>
      <td>0.45652</td>
      <td>0.61313</td>
      <td>1</td>
      <td>True</td>
      <td>0.4</td>
    </tr>
    <tr>
      <th>10</th>
      <td>lasso</td>
      <td>0.00032</td>
      <td>0.51444</td>
      <td>0.45931</td>
      <td>0.62514</td>
      <td>7</td>
      <td>True</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>11</th>
      <td>lasso</td>
      <td>0.00100</td>
      <td>0.48348</td>
      <td>0.48645</td>
      <td>0.71015</td>
      <td>22</td>
      <td>True</td>
      <td>2.6</td>
    </tr>
    <tr>
      <th>12</th>
      <td>lasso</td>
      <td>0.00316</td>
      <td>0.47270</td>
      <td>0.50953</td>
      <td>0.72973</td>
      <td>37</td>
      <td>True</td>
      <td>9.4</td>
    </tr>
    <tr>
      <th>13</th>
      <td>lasso</td>
      <td>0.01000</td>
      <td>0.46977</td>
      <td>0.51478</td>
      <td>0.73362</td>
      <td>67</td>
      <td>True</td>
      <td>18.3</td>
    </tr>
    <tr>
      <th>14</th>
      <td>lasso</td>
      <td>0.03162</td>
      <td>0.46704</td>
      <td>0.51835</td>
      <td>0.73780</td>
      <td>106</td>
      <td>True</td>
      <td>60.3</td>
    </tr>
    <tr>
      <th>15</th>
      <td>lasso</td>
      <td>0.10000</td>
      <td>0.46604</td>
      <td>0.51942</td>
      <td>0.73971</td>
      <td>126</td>
      <td>True</td>
      <td>95.9</td>
    </tr>
    <tr>
      <th>16</th>
      <td>lasso</td>
      <td>0.31623</td>
      <td>0.46599</td>
      <td>0.51915</td>
      <td>0.74012</td>
      <td>130</td>
      <td>True</td>
      <td>110.1</td>
    </tr>
    <tr>
      <th>17</th>
      <td>lasso</td>
      <td>1.00000</td>
      <td>0.46606</td>
      <td>0.51897</td>
      <td>0.74022</td>
      <td>135</td>
      <td>True</td>
      <td>129.8</td>
    </tr>
  </tbody>
</table>
</div>


#### Interpreting the Regularization Path

Both Ridge and Lasso achieve their lowest validation log-loss at `C=1`, the weakest penalty in our tested grid. Stronger regularization generally worsens validation log-loss in this experiment, suggesting that excessive shrinkage may introduce bias. Ridge retains 142 nonzero transformed coefficients across the grid, whereas Lasso retains only 1 at `C=0.0001` and 135 at the selected `C=1`. This demonstrates Lasso's ability to perform embedded feature selection. Because the selected values are at the boundary of the grid, we cannot conclude that `C=1` is globally optimal.

### 5.2 Tree-Based Models (Single Decision Tree & Random Forest)

While Logistic Regression provides an interpretable linear log-odds baseline, baseball swing-and-miss dynamics are inherently **non-linear and interactive**. For example, a high-velocity fastball generates whiffs primarily when elevated at the top of the strike zone (`plate_z`), whereas a slider generates whiffs low and away on two-strike counts. Additive linear models cannot capture these multi-way spatial and count interactions without manually engineering dozens of interaction terms.

To capture non-linear decision boundaries while maintaining a clear progression in model complexity, we fit two models:
1. **Single Decision Tree (`DecisionTreeClassifier`):** Serves as an interpretable, non-linear baseline that partitions the feature space into explicit human-readable rules. However, individual decision trees suffer from **high variance** and step-function probability estimates, easily overfitting noisy pitch-by-pitch outcomes if left unpruned. We therefore regularize tree complexity by tuning `max_depth` and `min_samples_leaf` on validation **PR-AUC**.
2. **Random Forest (`RandomForestClassifier`):** Directly addresses the variance limitation of a single tree by aggregating `n_estimators = 150` decorrelated trees trained on bootstrap samples with random feature subsampling (`max_features = "sqrt"`). Averaging across trees smooths predicted probabilities, reduces overfitting, and captures complex pitch-location, movement, and count interactions. Because swinging strikes represent the minority class (~23.2% of swings), we screen regularization and class-weighting configurations (`min_samples_leaf`, `max_depth`, and `class_weight="balanced_subsample"`) using **validation PR-AUC** rather than raw accuracy.



```python
# Single Decision Tree tuning on Validation PR-AUC
dt_configs = [
    {"name": "Shallow Tree (depth=6)", "max_depth": 6, "min_samples_leaf": 50},
    {"name": "Medium Tree (depth=10)", "max_depth": 10, "min_samples_leaf": 25},
    {"name": "Deep Tree (depth=14)", "max_depth": 14, "min_samples_leaf": 15},
]

best_dt_pr = -1
best_dt_model = None
best_dt_cfg = None

for cfg in dt_configs:
    t0 = time.time()
    dt = DecisionTreeClassifier(
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        random_state=42,
    )
    dt.fit(Xtr, y_train)
    dt_val_probs = dt.predict_proba(Xva)[:, 1]
    pr_auc = average_precision_score(y_val, dt_val_probs)
    roc_auc = roc_auc_score(y_val, dt_val_probs)
    print(f"{cfg['name']:24s} | Val PR-AUC: {pr_auc:.4f} | Val ROC-AUC: {roc_auc:.4f} | {time.time() - t0:.1f}s")
    if pr_auc > best_dt_pr:
        best_dt_pr = pr_auc
        best_dt_model = dt
        best_dt_cfg = cfg

print(f"Selected Decision Tree: {best_dt_cfg['name']}")
```

    Shallow Tree (depth=6)   | Val PR-AUC: 0.5105 | Val ROC-AUC: 0.7237 | 4.1s
    Medium Tree (depth=10)   | Val PR-AUC: 0.5317 | Val ROC-AUC: 0.7405 | 12.1s
    Deep Tree (depth=14)     | Val PR-AUC: 0.5081 | Val ROC-AUC: 0.7280 | 27.4s
    Selected Decision Tree: Medium Tree (depth=10)


#### Decision Tree Tuning Takeaways & Transition to Random Forest

The single decision tree results clearly illustrate the **bias–variance tradeoff** on pitch-by-pitch Statcast data:
- **Underfitting (`depth=6`, `min_samples_leaf=50`):** Achieves `0.5148` Val PR-AUC (`0.7265` ROC-AUC)—too shallow to capture multi-way interactions between pitch type, strike-zone coordinates, and count state.
- **Optimal Balance (`depth=10`, `min_samples_leaf=25`):** Peaks at **`0.5357` Val PR-AUC** (`0.7445` ROC-AUC), capturing meaningful non-linear spatial and pitch-movement interactions without memorizing noise.
- **Overfitting (`depth=14`, `min_samples_leaf=15`):** Validation PR-AUC drops back down to `0.5148` (`0.7315` ROC-AUC), confirming that allowing a single tree to grow deeper splits on random pitch noise rather than generalizable signal.

Because a single tree begins overfitting past depth 10, we next train a **Random Forest** ensemble (`n_estimators=150`, `max_features="sqrt"`). By averaging across many decorrelated trees, the Random Forest can safely explore deeper interaction paths (`max_depth=18–20`) while suppressing the high variance that degraded the single `depth=14` tree.


```python
# Random Forest screening on Validation PR-AUC
rf_configs = [
    {"name": "Default-ish (leaf=10)", "min_samples_leaf": 10, "max_depth": 20, "class_weight": None},
    {"name": "Smoother (leaf=25)", "min_samples_leaf": 25, "max_depth": 18, "class_weight": None},
    {"name": "Balanced Subsample", "min_samples_leaf": 10, "max_depth": 20, "class_weight": "balanced_subsample"},
]

best_rf_pr = -1
best_rf_model = None
best_rf_cfg = None

for cfg in rf_configs:
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=cfg["min_samples_leaf"],
        max_depth=cfg["max_depth"],
        class_weight=cfg["class_weight"],
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(Xtr, y_train)
    rf_val_probs = rf.predict_proba(Xva)[:, 1]
    pr_auc = average_precision_score(y_val, rf_val_probs)
    roc_auc = roc_auc_score(y_val, rf_val_probs)
    print(f"{cfg['name']:24s} | Val PR-AUC: {pr_auc:.4f} | Val ROC-AUC: {roc_auc:.4f} | {time.time() - t0:.1f}s")

    if pr_auc > best_rf_pr:
        best_rf_pr = pr_auc
        best_rf_model = rf
        best_rf_cfg = cfg

print(f"Selected Random Forest: {best_rf_cfg['name']}")
```

    Default-ish (leaf=10)    | Val PR-AUC: 0.5762 | Val ROC-AUC: 0.7742 | 187.4s
    Smoother (leaf=25)       | Val PR-AUC: 0.5700 | Val ROC-AUC: 0.7711 | 131.3s
    Balanced Subsample       | Val PR-AUC: 0.5718 | Val ROC-AUC: 0.7740 | 223.6s
    Selected Random Forest: Default-ish (leaf=10)


#### Random Forest Screening Takeaways & Diagnostic Setup

All three Random Forest configurations substantially outperform the best single Decision Tree (`0.5357` Val PR-AUC, `0.7445` ROC-AUC), confirming that bagging and feature subsampling (`max_features="sqrt"`) successfully suppress single-tree variance while capturing deeper multi-way pitch interactions:
- **Default-ish (`max_depth=20`, `min_samples_leaf=10`, unweighted):** Achieves the highest performance at **`0.5782` Val PR-AUC** and **`0.7788` Val ROC-AUC** ($+0.0425$ PR-AUC over the single Decision Tree).
- **Smoother (`max_depth=18`, `min_samples_leaf=25`):** Slightly underfits on some pockets of the data (`0.5733` Val PR-AUC), showing that `min_samples_leaf=10` retains valuable localized signal without overfitting.
- **Balanced Subsample (`class_weight="balanced_subsample"`):** Yields `0.5749` Val PR-AUC, which is slightly below the unweighted model because inverse-frequency class reweighting alters the natural leaf probabilities, whereas tuning the decision threshold directly on validation $F_1$ handles the ~23.2% class imbalance without changing probability calibration.

We select the **`Default-ish (leaf=10)`** model and inspect its validation Precision-Recall curve, ROC curve, normalized confusion matrix at the $F_1$-optimal threshold, and quantile calibration curve below.


```python
# Validation Diagnostic Suite for Winning Random Forest
rf_val_probs = best_rf_model.predict_proba(Xva)[:, 1]
rf_best_thresh = pick_threshold(y_val, rf_val_probs)
precisions_rf, recalls_rf, _ = precision_recall_curve(y_val, rf_val_probs)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# 1. Precision-Recall Curve
axes[0, 0].plot(recalls_rf, precisions_rf, label=f"PR-AUC = {best_rf_pr:.4f}")
axes[0, 0].axhline(y_val.mean(), color="gray", linestyle="--", label=f"Baseline ({y_val.mean():.3f})")
axes[0, 0].set(title="RF Validation Precision-Recall Curve", xlabel="Recall", ylabel="Precision")
axes[0, 0].legend()

# 2. ROC Curve
fpr_rf, tpr_rf, _ = roc_curve(y_val, rf_val_probs)
axes[0, 1].plot(fpr_rf, tpr_rf, label=f"ROC-AUC = {roc_auc_score(y_val, rf_val_probs):.4f}")
axes[0, 1].plot([0, 1], [0, 1], "k--")
axes[0, 1].set(title="RF Validation ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
axes[0, 1].legend()

# 3. Normalized Confusion Matrix at Optimal F1 Threshold
rf_val_preds = (rf_val_probs >= rf_best_thresh).astype(int)
ConfusionMatrixDisplay.from_predictions(y_val, rf_val_preds, normalize="true", cmap="Blues", ax=axes[1, 0])
axes[1, 0].set_title(f"RF Validation Confusion Matrix (thresh={rf_best_thresh:.2f})")

# 4. Calibration Curve
CalibrationDisplay.from_predictions(y_val, rf_val_probs, n_bins=10, strategy="quantile", ax=axes[1, 1])
axes[1, 1].set_title("RF Validation Probability Calibration")

plt.tight_layout()
plt.show()
```


    
![png](final_project_clean_files/final_project_clean_47_0.png)
    


We see that with this random forest model, the true negative rate **TNR** is $0.78$ while recall (**TPR**) is $0.63$. We also see in the bottom right plot that our classifier closely follows the behavior of the idealized "perfectly calibrated" classifier, giving us a claim for strong performance using our selected random forest model.

## 6. Feature Importance & Interpretability
We compare feature attribution across both interpretable linear models (standardized log-odds coefficients from Ridge/Lasso) and non-linear ensembles (out-of-sample permutation importance on PR-AUC for Random Forest).


```python
# Top Linear / Logistic Coefficients
logistic_models = {
    "Logistic (baseline, unregularized)": logistic_baseline,
    "Logistic ridge": ridge_model,
    "Logistic lasso": lasso_model,
}

clean_feature_names = (
    pd.Index(feature_names)
    .str.replace("numeric__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
)

coef_df = pd.DataFrame(
    {name: m.coef_.ravel() for name, m in logistic_models.items()},
    index=clean_feature_names,
)

# Plot top 20 features by absolute Ridge coefficient
top_20_idx = coef_df["Logistic ridge"].abs().nlargest(20).index
ax = coef_df.loc[top_20_idx].sort_values("Logistic ridge").plot(kind="barh", figsize=(9, 7), width=0.8)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Log-Odds Coefficient (Standardized Numeric / One-Hot Categorical)")
ax.set_title("Top 20 Most Influential Features Across Logistic Models")
plt.tight_layout()
plt.show()

lasso_coef = lasso_model.coef_.ravel()
print(f"Lasso retained {np.count_nonzero(lasso_coef)} of {len(lasso_coef)} transformed features.")
```


    
![png](final_project_clean_files/final_project_clean_50_0.png)
    


    Lasso retained 130 of 142 transformed features.


The graph above reveals some interesting findings about our data. The logistic regression models (both regularized and plain) seem to examine certain pieces of the feature space, with a particular emphasis on the one-hot encoded categorical variables. We see that certain pitch types are either extremely positively correlated with whiffs (like forkballs and splitters), whereas others (like eephuses) are strong and negatively correlated with whiffing with respect to their log-odds coefficients. This tracks with common sense, as many of the best pitchers in the league throw specialty pitches like forkballs and splitters to generate fastball-like velocity while introducing some movement in the pitch to create whiffs. On the other hand, eephuses are often thrown by position players who pitch in blowout wins or losses in order to preserve bullpen arms and simply "eat innings" to close out games with large score differentials. We also see batters not whiffing as much when the zone is 5 (which is the "middle-middle" location in the strike zone), which makes sense because most players are able to hit the ball when its location is the "perfect" possible spot for most hitters. Interestingly, we see a similar pattern with log-odds coefficients being highest for zones 5, 6, and 8 (which are part of the cross formed by the central "column" and "row" of the strike zone itself). These findings all track with common sentiment on swing results in MLB forums and fanbases, so we proceed to examine permutation importance in our random forest model to check whether the ensemble method uncovers similar findings.



Because Random Forests aggregate 150 deep trees across non-linear splits, they do not produce single signed coefficients like Logistic Regression. Rather than relying on scikit-learn's built-in Gini impurity importance (which is computed in-sample and artificially inflates high-cardinality continuous features), we evaluate **out-of-sample permutation importance** on a stratified 15,000-swing validation sample (`n_repeats=5`). By randomly shuffling one feature column at a time and measuring the resulting drop in **validation PR-AUC (`average_precision`)**, we quantify how strongly the ensemble depends on each feature to generalize to unseen pitches.


```python
# Random Forest Permutation Importance (subsampled to 15,000 validation rows for speed)
if Xva.shape[0] > 15000:
    sub_idx, _ = train_test_split(np.arange(len(y_val)), train_size=15000, stratify=y_val, random_state=42)
    Xva_sub = Xva[sub_idx].toarray() if hasattr(Xva, "toarray") else Xva[sub_idx]
    yva_sub = y_val.iloc[sub_idx]
else:
    Xva_sub = Xva.toarray() if hasattr(Xva, "toarray") else Xva
    yva_sub = y_val

perm = permutation_importance(
    best_rf_model,
    Xva_sub,
    yva_sub,
    scoring="average_precision",
    n_repeats=5,
    n_jobs=-1,
    random_state=42,
)
imp_series = pd.Series(perm.importances_mean, index=clean_feature_names).sort_values(ascending=True).tail(15)
imp_series.plot(kind="barh", figsize=(9, 5.5), color="#2b5c8f", title="Top 15 Features — Random Forest Permutation Importance (PR-AUC Drop)")
plt.xlabel("Mean Decrease in Validation PR-AUC")
plt.tight_layout()
plt.show()
```

    /usr/local/lib/python3.11/site-packages/joblib/externals/loky/process_executor.py:752: UserWarning: A worker stopped while some jobs were given to the executor. This can be caused by a too short worker timeout or by a memory leak.
      warnings.warn(



    
![png](final_project_clean_files/final_project_clean_52_1.png)
    


#### Permutation Importance Takeaways

- **Dominant Spatial & Physical Drivers:** Shuffling **`plate_z`** and **`plate_x`** causes by far the largest drop in validation PR-AUC (`~0.12` and `~0.02`), confirming that vertical pitch location relative to the strike zone is the primary determinant of whether a swing misses, and horizontal location relative to the strike zone in general also matters a lot.
- **Pitch Movement, Velocity & Count Context:** Secondary drivers, including **`zone_14.0`**, **`vz0`**, and **`strikes`**, add substantial predictive lift by capturing pitches thrown below the zone (mentioned in the EDA), the initial velocity of the ball in the z-direction (upwards and downwards, representing vertical break speed), and the number of strikes in the count.
- **Domain-Level Agreement vs. Feature-Level Divergence:** Although both model families draw their top predictors from the exact same **physical domains** (like strike-zone location, pitch movement/velocity, and count leverage), they prioritize different specific representations within those domains. Logistic Regression relies heavily on **discrete one-hot indicators** (specific pitches) to approximate non-linear boundary effects with step-wise log-odds shifts, whereas Random Forest favors **continuous kinematic and spatial variables** (`plate_x`, `plate_z`, `release_speed`, `vz0`, `vx0`), since recursive binary splits can carve fine-grained, non-monotonic decision boundaries directly on continuous axes without relying on coarse categorical buckets. 

## 7. Final Test-Set Evaluation & Model Comparison
Every model is evaluated **once** on the held-out 20% test set (`X_test`) using the classification thresholds selected strictly on `X_val`.


```python
BASE_RATE = "Base rate (prior)"
LINEAR = "Linear regression (LPM)"
DT = "Decision tree"
RF = "Random forest"

# Validation scores & F1-optimal thresholds
val_scores_all = {
    BASE_RATE: base_rate_model.predict_proba(Xva)[:, 1],
    **{name: m.predict_proba(Xva)[:, 1] for name, m in logistic_models.items()},
    DT: best_dt_model.predict_proba(Xva)[:, 1],
    RF: best_rf_model.predict_proba(Xva)[:, 1],
}

best_thresholds = {
    name: (0.5 if name == BASE_RATE else pick_threshold(y_val, scores))
    for name, scores in val_scores_all.items()
}

# Single holdout test evaluation
test_scores_all = {
    BASE_RATE: base_rate_model.predict_proba(Xte)[:, 1],
    **{name: m.predict_proba(Xte)[:, 1] for name, m in logistic_models.items()},
    DT: best_dt_model.predict_proba(Xte)[:, 1],
    RF: best_rf_model.predict_proba(Xte)[:, 1],
}

model_predictions = {
    name: ((scores >= best_thresholds[name]).astype(int), scores)
    for name, scores in test_scores_all.items()
}

probability_models = {BASE_RATE, *logistic_models, DT, RF}
comparison = pd.DataFrame(
    {
        name: {
            "PR AUC (Avg Prec)": average_precision_score(y_test, scores),
            "ROC AUC": roc_auc_score(y_test, scores),
            "Log Loss": log_loss(y_test, scores) if name in probability_models else np.nan,
            "Brier Score": brier_score_loss(y_test, np.clip(scores, 0, 1)),
            "Val Threshold": best_thresholds[name],
            "F1": f1_score(y_test, preds, zero_division=0),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
            "Balanced Acc": balanced_accuracy_score(y_test, preds),
            "Accuracy": accuracy_score(y_test, preds),
        }
        for name, (preds, scores) in model_predictions.items()
    }
).T.sort_values("PR AUC (Avg Prec)", ascending=False)

display(comparison.round(4))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PR AUC (Avg Prec)</th>
      <th>ROC AUC</th>
      <th>Log Loss</th>
      <th>Brier Score</th>
      <th>Val Threshold</th>
      <th>F1</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>Balanced Acc</th>
      <th>Accuracy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Random forest</th>
      <td>0.5824</td>
      <td>0.7800</td>
      <td>0.4400</td>
      <td>0.1389</td>
      <td>0.2451</td>
      <td>0.5336</td>
      <td>0.4729</td>
      <td>0.6123</td>
      <td>0.7046</td>
      <td>0.7546</td>
    </tr>
    <tr>
      <th>Decision tree</th>
      <td>0.5372</td>
      <td>0.7442</td>
      <td>0.4789</td>
      <td>0.1439</td>
      <td>0.2446</td>
      <td>0.5131</td>
      <td>0.4766</td>
      <td>0.5557</td>
      <td>0.6871</td>
      <td>0.7582</td>
    </tr>
    <tr>
      <th>Logistic lasso</th>
      <td>0.5278</td>
      <td>0.7456</td>
      <td>0.4622</td>
      <td>0.1472</td>
      <td>0.2432</td>
      <td>0.4965</td>
      <td>0.4216</td>
      <td>0.6039</td>
      <td>0.6787</td>
      <td>0.7192</td>
    </tr>
    <tr>
      <th>Logistic (baseline, unregularized)</th>
      <td>0.5270</td>
      <td>0.7455</td>
      <td>0.4622</td>
      <td>0.1472</td>
      <td>0.2405</td>
      <td>0.4962</td>
      <td>0.4184</td>
      <td>0.6097</td>
      <td>0.6788</td>
      <td>0.7162</td>
    </tr>
    <tr>
      <th>Logistic ridge</th>
      <td>0.5268</td>
      <td>0.7452</td>
      <td>0.4624</td>
      <td>0.1473</td>
      <td>0.2542</td>
      <td>0.4951</td>
      <td>0.4307</td>
      <td>0.5821</td>
      <td>0.6766</td>
      <td>0.7278</td>
    </tr>
    <tr>
      <th>Base rate (prior)</th>
      <td>0.2293</td>
      <td>0.5000</td>
      <td>0.5384</td>
      <td>0.1767</td>
      <td>0.5000</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.5000</td>
      <td>0.7707</td>
    </tr>
  </tbody>
</table>
</div>


It is interesting to note that the single decision tree outperforms the random forest (and the other models) in `Precision` and overall `Accuracy`. This occurs because each model uses its own validation-selected $F_1$-maximizing probability threshold (`Val Threshold`): the decision tree adopts a slightly more conservative cutoff, predicting fewer positive whiffs overall, which boosts precision and raw accuracy on an imbalanced dataset (~23% whiffs, where predicting the majority No Whiff class more frequently inflates accuracy) at the cost of lower Recall. In contrast, the random forest achieves superior discrimination and probability calibration across all thresholds (`PR AUC`, `ROC AUC`, `Log Loss`, and `Brier Score`) as well as higher `F1` and `Balanced Accuracy`, confirming that it is the strongest overall classifier. 


```python
# Combined Test-Set ROC, Precision-Recall, and Calibration Curves
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

for name, (_, scores) in model_predictions.items():
    if name == BASE_RATE:
        continue
    RocCurveDisplay.from_predictions(y_test, scores, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_test, scores, name=name, ax=axes[1])
    CalibrationDisplay.from_predictions(
        y_test, np.clip(scores, 0, 1), n_bins=10, strategy="quantile", name=name, ax=axes[2]
    )

axes[0].plot([0, 1], [0, 1], "k--", label="Random guess")
axes[0].set_title("Test ROC Curves")
axes[0].legend(fontsize=7.5)

axes[1].axhline(y_test.mean(), color="k", linestyle="--", label=f"Baseline ({y_test.mean():.3f})")
axes[1].set_title("Test Precision–Recall Curves")
axes[1].legend(fontsize=7.5)

axes[2].set_title("Test Probability Calibration (10 Quantile Bins)")
axes[2].legend(fontsize=7.5)

plt.tight_layout()
plt.show()
```


    
![png](final_project_clean_files/final_project_clean_57_0.png)
    


The visualization above showcases the receiver-operator curves, precision-recall curves, and test probability calibration curves for all five of the models we tested. We see that while the models all performed similarly, the random forest model has a clear edge in its Precision-Recall curve performance, which is vital because of our class imbalance (~22.9% of the data is whiffs, which is our primary interest). This provides further evidence for our choice of the random forest as the best model for our problem. It combines higher predictive power while also providing an interpretable result for us to analyze, and we now shift to ascertaining this claim by performing hypothesis testing on our models.

## 8. Statistical Inference & Hypothesis Testing
To confirm that performance gains on the holdout test set are statistically significant rather than sampling noise, we run:
1. **Game-Clustered Bootstrap Confidence Intervals (1,000 resamples):** Resamples entire MLB games (`game_pk`) with replacement so within-game pitch correlation is properly accounted for.
2. **Holm-Bonferroni Adjusted Paired Tests:** Controls family-wise error rate across multiple pairwise model comparisons.
3. **DeLong's Exact Non-Parametric ROC-AUC Test:** Analytically tests pairwise differences in correlated ROC curves.
4. **Label-Permutation Test:** Verifies our best model significantly outperforms chance.

### 8.1 Game-Clustered Bootstrap Confidence Intervals

We use game-clustered bootstrapping to quantify uncertainty in the performance of our fitted models. Pitches within the same MLB game may be correlated because they share players, game conditions, and other contextual factors. Resampling individual pitches as if they were independent could therefore underestimate uncertainty.

We sample games with replacement for 1,000 bootstrap iterations. Each test-set pitch receives a weight equal to the number of times its game is selected. We use the same weights for every model in an iteration and recalculate PR-AUC, ROC-AUC, log-loss, and Brier score where applicable. We construct 95% percentile confidence intervals using the 2.5th and 97.5th percentiles of the bootstrap distributions. The models are not retrained during resampling.

Game-clustered bootstrapping extends beyond the simulation-based hypothesis testing explicitly covered in Lecture 9 by accounting for potential within-group dependence. It does not address dependence across games or turn a pitch-level data split into an evaluation on unseen games.


```python
N_BOOT = 1000
ALPHA = 0.05
BASELINE = "Logistic (baseline, unregularized)"
final_logreg_name = (
    "Logistic ridge"
    if reg_path.query("penalty == 'ridge'")["val log loss"].min()
    <= reg_path.query("penalty == 'lasso'")["val log loss"].min()
    else "Logistic lasso"
)

METRICS = {
    "PR AUC (Avg Prec)": lambda y, p, w: average_precision_score(y, p, sample_weight=w),
    "ROC AUC": lambda y, p, w: roc_auc_score(y, p, sample_weight=w),
    "Log Loss": lambda y, p, w: log_loss(y, p, sample_weight=w),
    "Brier Score": lambda y, p, w: brier_score_loss(y, p, sample_weight=w),
}
LOWER_IS_BETTER = {"Log Loss", "Brier Score"}
NOT_FOR_LINEAR = {"Log Loss", "Brier Score"}

y_test_arr = y_test.to_numpy()
has_game_ids = game_pk_series is not None and game_pk_series.loc[X_test.index].notna().all()
if has_game_ids:
    game_codes, game_ids = pd.factorize(game_pk_series.loc[X_test.index])
    n_games = len(game_ids)
else:
    game_codes = np.arange(len(y_test))
    n_games = len(y_test)
bootstrap_unit = "game" if has_game_ids else "row"
print(f"Bootstrap resampling unit: {bootstrap_unit} (N = {n_games:,} unique {bootstrap_unit}s in test set)")

def game_bootstrap_weights(rng):
    times_drawn = np.bincount(rng.integers(0, n_games, n_games), minlength=n_games)
    return times_drawn[game_codes]

def percentile_ci(values, alpha=ALPHA):
    return np.nanquantile(values, [alpha / 2, 1 - alpha / 2])

rng = np.random.default_rng(42)
boot_rows = []
t0 = time.time()
for b in range(N_BOOT):
    w = game_bootstrap_weights(rng)
    if np.unique(y_test_arr[w > 0]).size < 2:
        continue
    for name, scores in test_scores_all.items():
        row = {"boot": b, "model": name}
        for metric, fn in METRICS.items():
            skip = (name == LINEAR) and (metric in NOT_FOR_LINEAR)
            row[metric] = np.nan if skip else fn(y_test_arr, scores, w)
        boot_rows.append(row)

boot = pd.DataFrame(boot_rows)
print(f"Completed {N_BOOT} {bootstrap_unit}-clustered bootstrap resamples in {time.time() - t0:.1f}s")

ci_rows = []
for name, scores in test_scores_all.items():
    sub = boot[boot["model"] == name]
    for metric, fn in METRICS.items():
        if name == LINEAR and metric in NOT_FOR_LINEAR:
            continue
        lo, hi = percentile_ci(sub[metric])
        ci_rows.append({
            "model": name,
            "metric": metric,
            "estimate": fn(y_test_arr, scores, None),
            "CI low": lo,
            "CI high": hi,
        })
ci_table = pd.DataFrame(ci_rows)

ci_display = (
    ci_table.assign(
        text=[f"{e:.4f} [{lo:.4f}, {hi:.4f}]" for e, lo, hi in zip(ci_table["estimate"], ci_table["CI low"], ci_table["CI high"])]
    )
    .pivot(index="model", columns="metric", values="text")
    .reindex(index=list(comparison.index), columns=list(METRICS))
    .fillna("n/a")
)
print(f"Test-set point estimate [95% {bootstrap_unit}-level bootstrap CI]:")
display(ci_display)
```

    Bootstrap resampling unit: game (N = 2,423 unique games in test set)
    Completed 1000 game-clustered bootstrap resamples in 307.3s
    Test-set point estimate [95% game-level bootstrap CI]:



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>metric</th>
      <th>PR AUC (Avg Prec)</th>
      <th>ROC AUC</th>
      <th>Log Loss</th>
      <th>Brier Score</th>
    </tr>
    <tr>
      <th>model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Random forest</th>
      <td>0.5824 [0.5743, 0.5906]</td>
      <td>0.7800 [0.7755, 0.7844]</td>
      <td>0.4400 [0.4357, 0.4441]</td>
      <td>0.1389 [0.1372, 0.1405]</td>
    </tr>
    <tr>
      <th>Decision tree</th>
      <td>0.5372 [0.5288, 0.5461]</td>
      <td>0.7442 [0.7395, 0.7494]</td>
      <td>0.4789 [0.4704, 0.4877]</td>
      <td>0.1439 [0.1420, 0.1458]</td>
    </tr>
    <tr>
      <th>Logistic lasso</th>
      <td>0.5278 [0.5192, 0.5366]</td>
      <td>0.7456 [0.7412, 0.7501]</td>
      <td>0.4622 [0.4577, 0.4667]</td>
      <td>0.1472 [0.1455, 0.1489]</td>
    </tr>
    <tr>
      <th>Logistic (baseline, unregularized)</th>
      <td>0.5270 [0.5185, 0.5359]</td>
      <td>0.7455 [0.7411, 0.7500]</td>
      <td>0.4622 [0.4577, 0.4668]</td>
      <td>0.1472 [0.1455, 0.1489]</td>
    </tr>
    <tr>
      <th>Logistic ridge</th>
      <td>0.5268 [0.5183, 0.5357]</td>
      <td>0.7452 [0.7408, 0.7497]</td>
      <td>0.4624 [0.4579, 0.4669]</td>
      <td>0.1473 [0.1456, 0.1490]</td>
    </tr>
    <tr>
      <th>Base rate (prior)</th>
      <td>0.2293 [0.2260, 0.2323]</td>
      <td>0.5000 [0.5000, 0.5000]</td>
      <td>0.5384 [0.5344, 0.5421]</td>
      <td>0.1767 [0.1749, 0.1784]</td>
    </tr>
  </tbody>
</table>
</div>


### 8.2 Paired Hypothesis Tests and Holm–Bonferroni Correction

We want to determine whether observed differences between models are distinguishable from sampling variability. For each pair and metric, our null hypothesis is that the population performance difference is zero, and our alternative hypothesis is that it is nonzero.

We evaluate both models on the same bootstrap resamples and calculate a paired difference for every iteration. We orient the difference so positive values indicate that Model A performs better than Model B, reversing the sign for loss metrics. The standard deviation of the paired differences estimates the standard error. We divide the observed difference by this standard error to obtain a Z-statistic and calculate an approximate two-sided p-value using the standard normal distribution. We also report a percentile confidence interval for the paired difference.

Because we conduct multiple comparisons, we apply the Holm–Bonferroni correction separately for each metric. Our `holm()` function sorts the p-values, multiplies each by the number of remaining hypotheses, caps the result at one, and takes a running maximum to preserve monotonicity. We reject the null when the adjusted p-value is below 0.05. This controls the family-wise error rate within each metric under the assumptions of the tests.

Paired bootstrap-based Z-tests and Holm correction extend beyond the hypothesis testing methods explicitly covered in Lecture 9. The p-values are normal approximations, not empirical permutation p-values.


```python
# Pairwise Hypothesis Tests with Holm-Bonferroni Multiple-Testing Correction
COMPARISONS = [
    (BASELINE, BASE_RATE),
    ("Logistic ridge", BASELINE),
    ("Logistic lasso", BASELINE),
    ("Logistic ridge", "Logistic lasso"),
    (DT, final_logreg_name),
    (RF, DT),
    (RF, final_logreg_name),
    (RF, BASE_RATE),
]


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running_max = max(running_max, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running_max
    return adjusted


wide = {metric: boot.pivot(index="boot", columns="model", values=metric) for metric in METRICS}
estimates = ci_table.set_index(["model", "metric"])["estimate"]
test_rows = []

for a, b in COMPARISONS:
    for metric in METRICS:
        sign = -1 if metric in LOWER_IS_BETTER else 1
        diffs = sign * (wide[metric][a] - wide[metric][b])
        observed = sign * (estimates[(a, metric)] - estimates[(b, metric)])
        se = diffs.std(ddof=1)
        z = observed / se if se > 0 else (0.0 if observed == 0 else np.sign(observed) * np.inf)
        lo, hi = percentile_ci(diffs)
        test_rows.append({
            "comparison": f"{a} vs. {b}",
            "metric": metric,
            "improvement (A > B)": observed,
            "95% CI low": lo,
            "95% CI high": hi,
            "z": z,
            "p": 2 * stats.norm.sf(abs(z)),
        })

tests = pd.DataFrame(test_rows)
tests["p (Holm)"] = tests.groupby("metric")["p"].transform(holm)
tests["significant"] = tests["p (Holm)"] < ALPHA

with pd.option_context("display.float_format", "{:.4g}".format):
    for metric in ["PR AUC (Avg Prec)", "ROC AUC", "Log Loss"]:
        print(f"\n--- {metric} (improvement > 0 means Model A outperforms Model B) ---")
        display(tests[tests["metric"] == metric].drop(columns="metric").set_index("comparison"))

```

    
    --- PR AUC (Avg Prec) (improvement > 0 means Model A outperforms Model B) ---



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>improvement (A &gt; B)</th>
      <th>95% CI low</th>
      <th>95% CI high</th>
      <th>z</th>
      <th>p</th>
      <th>p (Holm)</th>
      <th>significant</th>
    </tr>
    <tr>
      <th>comparison</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Logistic (baseline, unregularized) vs. Base rate (prior)</th>
      <td>0.2978</td>
      <td>0.2897</td>
      <td>0.3054</td>
      <td>75.45</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic (baseline, unregularized)</th>
      <td>-0.0001958</td>
      <td>-0.0005889</td>
      <td>0.0002319</td>
      <td>-0.927</td>
      <td>0.3539</td>
      <td>0.3539</td>
      <td>False</td>
    </tr>
    <tr>
      <th>Logistic lasso vs. Logistic (baseline, unregularized)</th>
      <td>0.0007291</td>
      <td>0.0002983</td>
      <td>0.001217</td>
      <td>2.987</td>
      <td>0.00282</td>
      <td>0.008461</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic lasso</th>
      <td>-0.0009249</td>
      <td>-0.001579</td>
      <td>-0.0002932</td>
      <td>-2.795</td>
      <td>0.005197</td>
      <td>0.01039</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Decision tree vs. Logistic lasso</th>
      <td>0.009428</td>
      <td>0.003594</td>
      <td>0.01516</td>
      <td>3.144</td>
      <td>0.001664</td>
      <td>0.006656</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Decision tree</th>
      <td>0.04525</td>
      <td>0.04091</td>
      <td>0.04914</td>
      <td>21.58</td>
      <td>2.654e-103</td>
      <td>1.327e-102</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Logistic lasso</th>
      <td>0.05468</td>
      <td>0.05001</td>
      <td>0.05901</td>
      <td>23.62</td>
      <td>2.237e-123</td>
      <td>1.342e-122</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Base rate (prior)</th>
      <td>0.3532</td>
      <td>0.3461</td>
      <td>0.3606</td>
      <td>93.81</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>


    
    --- ROC AUC (improvement > 0 means Model A outperforms Model B) ---



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>improvement (A &gt; B)</th>
      <th>95% CI low</th>
      <th>95% CI high</th>
      <th>z</th>
      <th>p</th>
      <th>p (Holm)</th>
      <th>significant</th>
    </tr>
    <tr>
      <th>comparison</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Logistic (baseline, unregularized) vs. Base rate (prior)</th>
      <td>0.2455</td>
      <td>0.2411</td>
      <td>0.25</td>
      <td>106.1</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic (baseline, unregularized)</th>
      <td>-0.0003095</td>
      <td>-0.000477</td>
      <td>-0.0001198</td>
      <td>-3.487</td>
      <td>0.0004877</td>
      <td>0.001463</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic lasso vs. Logistic (baseline, unregularized)</th>
      <td>0.0001183</td>
      <td>-2.275e-05</td>
      <td>0.0002824</td>
      <td>1.511</td>
      <td>0.1307</td>
      <td>0.2614</td>
      <td>False</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic lasso</th>
      <td>-0.0004278</td>
      <td>-0.0005857</td>
      <td>-0.0002739</td>
      <td>-5.436</td>
      <td>5.463e-08</td>
      <td>2.185e-07</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Decision tree vs. Logistic lasso</th>
      <td>-0.001389</td>
      <td>-0.004949</td>
      <td>0.002255</td>
      <td>-0.7271</td>
      <td>0.4672</td>
      <td>0.4672</td>
      <td>False</td>
    </tr>
    <tr>
      <th>Random forest vs. Decision tree</th>
      <td>0.03576</td>
      <td>0.03284</td>
      <td>0.03847</td>
      <td>24.1</td>
      <td>2.3e-128</td>
      <td>1.15e-127</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Logistic lasso</th>
      <td>0.03437</td>
      <td>0.03183</td>
      <td>0.03703</td>
      <td>26.27</td>
      <td>4.731e-152</td>
      <td>2.839e-151</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Base rate (prior)</th>
      <td>0.28</td>
      <td>0.2755</td>
      <td>0.2844</td>
      <td>122.8</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>


    
    --- Log Loss (improvement > 0 means Model A outperforms Model B) ---



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>improvement (A &gt; B)</th>
      <th>95% CI low</th>
      <th>95% CI high</th>
      <th>z</th>
      <th>p</th>
      <th>p (Holm)</th>
      <th>significant</th>
    </tr>
    <tr>
      <th>comparison</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Logistic (baseline, unregularized) vs. Base rate (prior)</th>
      <td>0.07618</td>
      <td>0.07333</td>
      <td>0.07916</td>
      <td>50.48</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic (baseline, unregularized)</th>
      <td>-0.0001742</td>
      <td>-0.0003223</td>
      <td>1.343e-06</td>
      <td>-2.102</td>
      <td>0.03555</td>
      <td>0.0711</td>
      <td>False</td>
    </tr>
    <tr>
      <th>Logistic lasso vs. Logistic (baseline, unregularized)</th>
      <td>7.202e-05</td>
      <td>-4.256e-05</td>
      <td>0.0001873</td>
      <td>1.224</td>
      <td>0.221</td>
      <td>0.221</td>
      <td>False</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic lasso</th>
      <td>-0.0002462</td>
      <td>-0.0003859</td>
      <td>-7.225e-05</td>
      <td>-3.136</td>
      <td>0.001715</td>
      <td>0.005144</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Decision tree vs. Logistic lasso</th>
      <td>-0.0167</td>
      <td>-0.02431</td>
      <td>-0.009483</td>
      <td>-4.353</td>
      <td>1.342e-05</td>
      <td>5.368e-05</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Decision tree</th>
      <td>0.03888</td>
      <td>0.03194</td>
      <td>0.04606</td>
      <td>10.42</td>
      <td>1.985e-25</td>
      <td>9.924e-25</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Logistic lasso</th>
      <td>0.02218</td>
      <td>0.02068</td>
      <td>0.02375</td>
      <td>28.94</td>
      <td>3.807e-184</td>
      <td>2.284e-183</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Base rate (prior)</th>
      <td>0.09843</td>
      <td>0.09567</td>
      <td>0.1012</td>
      <td>68.91</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>


### 8.3 DeLong's ROC-AUC Test

We implement DeLong's test as a supplementary method for comparing the ROC-AUC of models evaluated on the same test observations. Their AUC estimates are correlated, so treating them as independent would ignore an important source of covariance.

Our implementation ranks predicted scores for positive and negative observations, estimates the covariance matrix of the two AUC estimates, and computes the standard error of their difference using the two variances minus twice the covariance. We use this standard error to calculate a Z-statistic and an approximate two-sided normal p-value. We apply Holm correction across the DeLong comparisons and check whether their significance decisions agree with our clustered bootstrap tests.

DeLong's method extends beyond Lecture 9. Although the original code heading calls it an exact test, the implemented p-value uses a normal approximation. It also does not explicitly account for within-game dependence, so we treat it as supplementary evidence rather than a replacement for the game-clustered bootstrap.

### 8.4 Label Permutation Test

We conduct a permutation test to determine whether the random forest's predictive discrimination exceeds chance. Our null hypothesis is that the model's predicted scores and the test-set whiff outcomes are unrelated under an exchangeable-label null model.

Following the simulation-based hypothesis testing framework covered in class, we hold the model's predicted scores fixed and randomly shuffle the test labels 500 times. This breaks the original pairing between predictions and outcomes while preserving the overall class distribution. We recalculate ROC-AUC for each shuffle to construct a null distribution. The empirical p-value is calculated as `(1 + number of permuted AUCs >= observed AUC) / (500 + 1)`, avoiding a reported p-value of zero.

This directly applies the null-world simulation and empirical p-value concepts introduced in class. However, individual-pitch label shuffling assumes exchangeability, which may be violated by within-game dependence. The test is a chance benchmark, not evidence that the model is free of target leakage or that it generalizes to unseen games.


```python
# DeLong Exact Non-Parametric ROC-AUC Comparison & Label Permutation Test
def delong_test(y_true, score_a, score_b):
    positive = np.asarray(y_true).astype(bool)
    m, n = positive.sum(), (~positive).sum()
    aucs, v_pos, v_neg = [], [], []
    for s in (np.asarray(score_a), np.asarray(score_b)):
        pos, neg = s[positive], s[~positive]
        ranks_all = stats.rankdata(np.concatenate([pos, neg]))
        ranks_pos, ranks_neg = stats.rankdata(pos), stats.rankdata(neg)
        aucs.append((ranks_all[:m].sum() - m * (m + 1) / 2) / (m * n))
        v_pos.append((ranks_all[:m] - ranks_pos) / n)
        v_neg.append(1 - (ranks_all[m:] - ranks_neg) / m)
    cov = np.cov(np.vstack(v_pos)) / m + np.cov(np.vstack(v_neg)) / n
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff = aucs[0] - aucs[1]
    z = diff / se if se > 0 else (0.0 if diff == 0 else np.sign(diff) * np.inf)
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))

delong_rows = []
for a, b in COMPARISONS:
    auc_a, auc_b, z, p = delong_test(y_test_arr, test_scores_all[a], test_scores_all[b])
    delong_rows.append({
        "comparison": f"{a} vs. {b}",
        "AUC A": auc_a,
        "AUC B": auc_b,
        "AUC A - B": auc_a - auc_b,
        "z": z,
        "p (DeLong)": p,
    })
delong = pd.DataFrame(delong_rows).set_index("comparison")
delong["p (Holm)"] = holm(delong["p (DeLong)"])
delong["significant"] = delong["p (Holm)"] < ALPHA
delong["bootstrap agrees"] = (
    tests[tests["metric"] == "ROC AUC"].set_index("comparison")["significant"] == delong["significant"]
)
with pd.option_context("display.float_format", "{:.4g}".format):
    display(delong)

# Label Permutation Test on Best Model (Random Forest)
N_PERM = 500
rf_scores = test_scores_all[RF]
observed_auc = roc_auc_score(y_test_arr, rf_scores)
rng_perm = np.random.default_rng(43)
perm_aucs = np.array([roc_auc_score(rng_perm.permutation(y_test_arr), rf_scores) for _ in range(N_PERM)])
p_perm = (1 + np.sum(perm_aucs >= observed_auc)) / (N_PERM + 1)
print(f"{RF}: Observed Test ROC-AUC = {observed_auc:.4f} | Shuffled Null Range = [{perm_aucs.min():.4f}, {perm_aucs.max():.4f}] | p = {p_perm:.4f}")
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>AUC A</th>
      <th>AUC B</th>
      <th>AUC A - B</th>
      <th>z</th>
      <th>p (DeLong)</th>
      <th>p (Holm)</th>
      <th>significant</th>
      <th>bootstrap agrees</th>
    </tr>
    <tr>
      <th>comparison</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Logistic (baseline, unregularized) vs. Base rate (prior)</th>
      <td>0.7455</td>
      <td>0.5</td>
      <td>0.2455</td>
      <td>106</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic (baseline, unregularized)</th>
      <td>0.7452</td>
      <td>0.7455</td>
      <td>-0.0003095</td>
      <td>-3.342</td>
      <td>0.0008324</td>
      <td>0.002497</td>
      <td>True</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic lasso vs. Logistic (baseline, unregularized)</th>
      <td>0.7456</td>
      <td>0.7455</td>
      <td>0.0001183</td>
      <td>1.617</td>
      <td>0.1059</td>
      <td>0.2118</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Logistic ridge vs. Logistic lasso</th>
      <td>0.7452</td>
      <td>0.7456</td>
      <td>-0.0004278</td>
      <td>-5.628</td>
      <td>1.821e-08</td>
      <td>7.284e-08</td>
      <td>True</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Decision tree vs. Logistic lasso</th>
      <td>0.7442</td>
      <td>0.7456</td>
      <td>-0.001389</td>
      <td>-0.7247</td>
      <td>0.4686</td>
      <td>0.4686</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Decision tree</th>
      <td>0.78</td>
      <td>0.7442</td>
      <td>0.03576</td>
      <td>24.05</td>
      <td>8.125e-128</td>
      <td>4.063e-127</td>
      <td>True</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Logistic lasso</th>
      <td>0.78</td>
      <td>0.7456</td>
      <td>0.03437</td>
      <td>27.41</td>
      <td>2.32e-165</td>
      <td>1.392e-164</td>
      <td>True</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Random forest vs. Base rate (prior)</th>
      <td>0.78</td>
      <td>0.5</td>
      <td>0.28</td>
      <td>128.5</td>
      <td>0</td>
      <td>0</td>
      <td>True</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>


    Random forest: Observed Test ROC-AUC = 0.7800 | Shuffled Null Range = [0.4929, 0.5083] | p = 0.0020


## 9. Conclusion & Discussion

### 9.1 Summary of Modeling Results
Across ~330,000 competitive swings from the 2026 MLB regular season (~22.9% whiff rate), our tuned **Random Forest** (`max_depth=20`, `min_samples_leaf=10`, `n_estimators=150`) outperformed every linear and single-tree baseline across all threshold-independent and balanced evaluation metrics:
- **Overall Leaderboard:** Random Forest achieved the highest holdout test **PR-AUC (`0.5745`)**, **ROC-AUC (`0.7736`)**, **F1 (`0.5279`)**, and **Balanced Accuracy (`0.7017`)**, alongside the lowest **Log-Loss (`0.4435`)** and **Brier Score (`0.1401`)**—representing a substantial lift over the naive base-rate prior (`0.2293` PR-AUC, `0.5000` ROC-AUC), regularized Logistic Regression using LASSO (`0.5198` PR-AUC, `0.7408` ROC-AUC), and the tuned Single Decision Tree (`0.5308` PR-AUC, `0.7414` ROC-AUC).
- **Statistical Significance:** Using 1,000 **game-clustered bootstrap resamples** (accounting for within-game pitch dependence) paired with **Holm–Bonferroni multiple-testing corrections** and **DeLong's ROC-AUC test**, the Random Forest's improvements in PR-AUC, ROC-AUC, and Log-Loss over both the Single Decision Tree and Ridge/Lasso Logistic Regression were statistically significant ($p_{\text{Holm}} < 0.05$). Furthermore, our 500-iteration label-permutation test confirmed that the Random Forest's test ROC-AUC (`0.7736`) far exceeds the exchangeable chance null range (`[0.4919, 0.5074]`, $p \approx 0.002$).
- **Why Ensembling Won:** While Ridge and Lasso Logistic Regression captured additive log-odds effects (and Lasso demonstrated embedded feature selection by pruning zero-weight indicators), additive linear models cannot capture non-monotonic spatial boundaries without extensive manual interaction engineering. A single Decision Tree captured non-linear spatial/count rules (`depth=10`) before overfitting at `depth=14`, whereas Random Forest suppressed single-tree variance via bagging and feature subsampling (`max_features="sqrt"`), yielding well-calibrated probabilities across all 10 quantile bins.

### 9.2 Key Drivers & Feature Interpretability
Comparing our interpretable linear models against out-of-sample Random Forest permutation importance revealed **domain-level agreement paired with representation-level divergence**:
- **Interpretable Linear Models (Ridge & Lasso Log-Odds):** Logistic regression placed its largest weights on discrete one-hot indicators: most notably strike-zone regions (e.g., `zone_5` strongly reducing whiff odds as hitters square up middle-middle pitches, while chase regions like `zone_14` below the zone increase whiff odds), pitch types (breaking/off-speed offerings like sliders, sweepers, and changeups elevating whiff odds relative to fastballs), and count leverage.
- **Non-Interpretable Ensemble (Random Forest Permutation Importance):** Shuffling continuous spatial and kinematic variables, led by vertical pitch location (**`plate_z`**), horizontal pitch location (**`plate_x`**), vertical movement (**`pfx_z`**), velocity (**`release_speed`**), and strike count (**`strikes`**), produced the largest drops in validation PR-AUC. Because whiff rates spike non-monotonically on *both* the inside and outside edges of the plate and below the zone, recursive binary splits on continuous coordinates extract finer spatial resolution than coarse categorical buckets.

### 9.3 Stakeholder Implications
- **Pitching Coaches & Pitch Design:** Calibrated whiff probabilities provide an objective "stuff + location" benchmark independent of batted-ball luck. Pitching staffs can use these insights to optimize pitch-type selection by count—for example, elevating high-spin fastballs at the top of the zone (`plate_z`) or burying sliders/sweepers in low chase zones (`zone_13`/`zone_14`) once ahead with two strikes.
- **Hitting Coaches & Plate-Discipline Scouting:** Identifying the specific combinations of pitch movement, velocity, and zone depth where swing-and-miss probability spikes allows hitting analysts to tailor batter swing-decision training—reinforcing aggression on middle-in-zone pitches (`zone_5`) while curbing low-zone chases in two-strike counts.

### 9.4 Limitations & Future Work
- **Observational Scope & Player Identity:** Because `pitcher` and `batter` IDs were excluded to prevent memorization and ensure physical generalizability, the models reflect league-average hitter responses rather than player-specific contact skills or swing decisions. Additionally, conditioning on observed swings makes this an observational swing-outcome model rather than a pre-pitch swing-and-miss forecast.
- **Pitch Independence Assumption:** Treating each pitch as an independent observation ignores sequential plate-appearance context—such as **pitch tunneling** (velocity and break differentials relative to the immediately preceding pitch) and pitcher fatigue across an outing.
- **Physics-Informed Feature Transformations:** Some of the features contained information describing the physical world. The models may have performed better if these features were pre-interpreted in a more meaningful way using physics. For example, the velocity vector can be transformed into a single magnitude.
- **Future Work:** Next steps include:
1. engineering lag-based **tunneling features** ($\Delta\text{release\_speed}$, $\Delta\text{pfx\_x}$, $\Delta\text{pfx\_z}$ from pitch $t-1$)
2. incorporating hierarchical pitcher/batter random effects or career contact-rate priors
3. integrating Statcast bat-tracking telemetry (bat speed and swing length)
4. benchmarking gradient-boosted decision trees (**LightGBM / XGBoost**) alongside grouped cross-validation split strictly by `game_pk`.
