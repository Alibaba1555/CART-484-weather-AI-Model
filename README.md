# CART 484 Accessible Weather Station — Version 5.0

## What's new in Version 5.0

Version 5.0 is still fully offline and uses the same three readings: **station pressure, air temperature and relative humidity**. The main change is reliability on the real device. Accuracy with a complete record improves only slightly.

- **It forecasts as soon as the station is switched on.** Version 4.0 needed 72 hours of history. Version 5.0 starts from one reading and is close to full accuracy after 12 to 24 hours.
- **An outage no longer stops the forecast.** Missing hours are filled in, for gaps of up to 24 hours. In Version 4.0 one missing required hour switched the model off.
- **Sensor calibration.** `calibration.json` removes a known temperature offset and corrects pressure for the elevation of the home.
- **A small neural network** is averaged with Version 4.0. It also reads the other hours of the last three days and averages of up to 30 days (the app supplies 14 days).

## Results

Test year: November 11, 2025 to November 10, 2026, Montréal–Trudeau airport. Both models were fitted only on earlier data. Mean absolute error in °C, 8,473 issue times; the interval is a 95% weekly block bootstrap.

| Forecast | Version 4.0 | Version 5.0 | Improvement (95% interval) |
|---|---:|---:|---:|
| Hours 1–12 | 1.36 | 1.35 | 0.6% (0.2 to 1.0) |
| Hours 1–24 | 1.87 | 1.85 | 0.9% (0.5 to 1.3) |
| Hours 25–48 | 3.00 | 2.97 | 0.9% (0.2 to 1.6) |
| Hours 49–72 | 3.24 | 3.25 | none (−1.2 to 0.8) |
| Tomorrow low / high | 2.15 / 2.61 | 2.13 / 2.58 | 1.1% / 0.9% |

Short history and outages, on 446 issue times from the same year. Version 4.0 gives no forecast in the switched-on, short-history and outage rows.

| Situation | Hours 1–12 | Hours 25–48 |
|---|---:|---:|
| Complete record | 1.38 | 2.99 |
| Just switched on, one reading | 1.53 | 3.13 |
| 1 hour of history | 1.44 | 3.09 |
| 12 hours of history | 1.41 | 3.06 |
| 24 hours of history | 1.39 | 3.02 |
| 3-hour outage that ended 1 hour ago | 1.38 | 3.00 |
| 12-hour outage that ended 1 hour ago | 1.43 | 3.03 |
| Sensor reads 2 °C too warm, not calibrated | 2.02 | 3.17 |

Precipitation chances are the Version 4.0 models. On the test year they matched what happened: for example, when the chance for the next 12 hours was about 70%, precipitation occurred 70% of the time.

More accuracy from these three sensors is unlikely. Larger networks, 206 more inputs and richer rain models were tested and gained about 1% or less. See `upgrade_v5/report_v5_test_year.json`.

## Calibrate the station

A sensor that reads 2 °C too warm raises the 12-hour error from 1.38 to 2.02 °C, so this matters more than the model.

1. Place a reliable thermometer beside the station outdoors, in the shade, for at least a day.
2. Compare several readings, including at night. Offset = station minus thermometer.
3. Copy `calibration.example.json` to `calibration.json` in `weather_model_v5/` and set `temperature_offset_c` (for example `2.0` if the station reads 2 °C too warm) and `elevation_m` (height of the station above sea level).

Calibration changes the forecast only. The current readings shown and spoken by the station are not changed.

## Run on the Pi

```sh
cd weather_model_v5
python3 forecast.py example_input.csv
python3 check_memory.py
```

Python 3.8+, standard library only. The weights file is 9.2 MB. On an x86-64 computer the process peaked at 27.4 MiB and one forecast took about 25 ms (Version 4.0: 23.7 MiB, 9 ms). The Pi has not been measured.

`forecast(rows, model, reference_time, calibration)` accepts any hourly rows, up to 30 days. The JSON keeps every Version 4.0 field and adds `history_hours`, `filled_hours` and `mode`.

## Retrain

```sh
pip install -r upgrade_v4/requirements.txt
python upgrade_v5/train_v5.py
```

Version 5.0 reuses the Version 4.0 weights file, so keep `weather_model_v4/`.

---

# Previous release — Version 4.0

## What's new in Version 4.0

Version 4.0 uses the same three sensor readings as Version 3.0 — **station pressure (kPa), air temperature (°C) and relative humidity (%)** at the latest hour and 1, 3, 6, 12, 24, 48 and 72 hours before it — and returns the same JSON fields, plus new precipitation chances.

- **74 years of training data.** The model was trained on hourly observations from Montréal–Trudeau airport from January 1953 to December 9, 2026: Environment and Climate Change Canada stations 5415 (1953–2013) and 51157 (2013 onward), about 648,000 hours. Version 3.0 used January 2023 – November 2026 (about 34,000 hours).
- **Temperature.** One ridge regression per issue hour (24 models, each trained on a 7-hour window around that hour) is blended with one all-hours regression. Gradient-boosted corrections then adjust hours 1–36 and tomorrow's low and high. An extra input, decades since 2000, lets the model account for Montréal's warming since the 1950s.
- **Daily highs** are now learned directly from observed calendar-day maxima, like the lows.
- **Humidity and pressure** for the next 12 hours come from new ridge regressions.
- **Precipitation chance (new).** Gradient-boosted classifiers trained on ECCC weather reports give a probability of precipitation for each of the next 12 hours, for the next 12 hours as a whole, and for each of the next three calendar days.
- **Sky descriptions.** The four French labels are unchanged. They now come from trained models instead of the humidity/pressure rule: an hour reads "Risque de précipitations" when its precipitation chance is at least 35% (a day: at least 60%); otherwise the most likely cloud class picks "Possiblement dégagé", "Partiellement nuageux" or "Nuageux".

Version 3.0 is untouched in `pi/` and `weather_model_v3/`, so switching back only means importing the old folder.

## Results

### New observations that neither model had seen

Version 3.0 is scored with its shipped weights (training labels before September 1, 2026). Version 4.0 was refit with labels before November 11, 2026 and scored on the following four weeks, November 11 – December 9, 2026: 411 hourly issue times with complete 96-hour targets. Errors are mean absolute errors in °C.

| Forecast | Version 3.0 | Version 4.0 |
|---|---:|---:|
| Hours 1–12 | 1.36 | 1.27 |
| Hours 1–24 | 1.90 | 1.74 |
| Hours 25–48 | 3.24 | 3.01 |
| Hours 49–72 | 4.15 | 4.04 |
| Tomorrow low / high | 1.94 / 3.34 | 1.57 / 2.91 |
| Second calendar day low / high | 2.30 / 5.03 | 2.41 / 4.22 |
| Third calendar day low / high | 2.76 / 5.70 | 2.91 / 5.27 |

In the same period, the old sky rule flagged precipitation in 15% of the hours that had it (critical success index 0.13). Version 4.0's label caught 90%, with 33% of its warnings false (critical success index 0.62). The precipitation chance for the next 12 hours separated wet from dry periods with an area under the ROC curve of 0.98. Cloud class accuracy over the next 12 hours rose from 36% to 46%, and pressure error fell from 0.21 to 0.19 kPa. Humidity error stayed at 7.2 percentage points.

Four early-winter weeks are a small sample and forecast windows overlap, so treat this table as a check on the shipped model rather than a precise score. Lows on days two and three were about 0.1 °C worse in this window.

### A full year of seasons (November 2025 – November 2026)

Both recipes were refit before each quarter of the test year and scored on that quarter: Version 3.0 on its own 2023-onward record, as designed, and Version 4.0 on everything before the quarter. Temperature only; 8,473 hourly issue times.

| Forecast | Version 3.0 | Version 4.0 |
|---|---:|---:|
| Hours 1–12 | 1.50 | 1.36 |
| Hours 1–24 | 2.03 | 1.87 |
| Hours 25–48 | 3.25 | 3.01 |
| Hours 49–72 | 3.51 | 3.24 |
| Tomorrow low / high | 2.34 / 2.86 | 2.16 / 2.61 |
| Second calendar day low / high | 3.04 / 3.39 | 2.86 / 3.14 |
| Third calendar day low / high | 3.24 / 3.47 | 2.95 / 3.25 |

Every row improved by 6–9%. An earlier version of the model was also checked once on this year, so the four fresh weeks above remain the cleaner test.

### How the model was chosen

Choices were made on four validation quarters from November 2024 to November 2025, each refit with labels before the quarter. Checked and not adopted:

- **Separate models by season** were worse beyond one day when tested on the 2023–2026 record alone.
- **A neural network** (two hidden layers of 256) beat ridge for hours 1–12 but was worse after 24 hours; the boosted corrections did better at short range.
- **Boosted corrections beyond 36 hours** made hours 49–72 and the day-three extremes slightly worse, so they fade out between hours 36 and 48.
- **Rain chances for days two and three** have little skill beyond the long-term monthly average, so the published value is halfway between the model and that average.

## Run on the Pi

Copy the **weather_model_v4** folder to the Pi. The runtime uses Python 3.8+ and only the standard library.

```sh
scp -r weather_model_v4 admin@meteo.local:~/weather-model-v4
ssh admin@meteo.local
cd ~/weather-model-v4
free -m
python3 forecast.py example_input.csv
python3 check_memory.py
```

The example replays the airport readings ending December 9, 2026 at 23:00 fixed UTC−5; its output is in `example_forecast.json`. For a live sensor CSV use `python3 forecast.py sensor_hourly.csv --live`.

The weights file is 6.3 MB (Version 3.0: 70 KB) because it holds 16,200 small decision trees. On an x86-64 Linux computer with Python 3.13, loading took 35 ms, one forecast took 9 ms and the process peaked at 23.7 MiB of resident memory. A Raspberry Pi will be several times slower; run `check_memory.py` on the Pi to measure it with the normal web and sensor services running.

`upgrade_v4/train_v4.py` checks the export on 424 random issue times covering all 24 hours: the standard-library runtime matches the NumPy/LightGBM pipeline to within 2×10⁻⁸ °C for hourly temperatures and 2×10⁻⁸ for probabilities (published daily values differ only by their rounding to 0.1 °C). The same output comes back whether the app passes all 73 hourly rows or only the eight required ones.

## Connect the website

Nothing changes for the Flask route except the import:

```python
from weather_model_v4.forecast import load_model, forecast
```

The input rules are the same as Version 3.0 (see below). The JSON keeps every Version 3.0 field and adds:

- `model_version` (`"4.0"`) and `precip_probability_next_12h_pct` at the top level
- `precip_probability_pct` on each of the 12 hourly entries and each of the 3 daily entries

Load the weights once per worker; loading takes longer than a forecast.

## Retrain

```sh
pip install -r upgrade_v4/requirements.txt
python upgrade_v4/train_v4.py            # fit on everything, export, verify the runtime (~10 min)
python upgrade_v4/eval_big.py fresh      # shipped v3 vs v4 on data after Nov 11, 2026
python upgrade_v4/eval_big.py testT      # rolling test year, temperature, v3 recipe vs v4
```

The hourly archive is `data/CART484-Montreal-hourly-1949-2026.zip`, downloaded from ECCC with `data/download_weather.py` (run it next to a copy of `raw/2023-01.csv`, which it uses as the column template). `train_v4.py` checks that the flattened trees reproduce LightGBM and that the standard-library runtime matches the NumPy pipeline on random issue times covering all 24 hours. Results are in `upgrade_v4/report_big_*.json` and `upgrade_v4/export_summary.json`.

## Limits

- The station has no wind, cloud or precipitation sensor, so skill drops quickly after the first day. Rain chances for days two and three are close to the monthly average.
- All training data come from the airport. The BME680 on the device may read warmer in sun or near a wall, which no airport backtest can show.
- Precipitation labels mean "precipitation reported in that hour or day", including flurries and drizzle; the model does not predict amounts.
- The hourly label is a 35% threshold on the hourly chance, so it can switch back and forth when chances hover near 35%. The app can read out `precip_probability_pct` instead.

---

# Previous release — Version 3.0

## What's new in Version 3.0

The Raspberry Pi forecasts the next 12 hours and summarizes the next three calendar days offline. Its only sensor inputs are **station pressure (kPa), air temperature (°C) and relative humidity (%)**. The timestamps supply the hour of day and season.

- **Short-term temperature.** The model combines changes in the three readings over the past 72 hours with the time of day and season. It uses the new regression for hours 1–12, then gradually shifts to the previous regression by hour 24.
- **Daily minimum temperature.** The model now learns each day's low directly from the lowest temperature observed on that calendar day. Daily highs still come from the hourly temperature curve.
- **Pi memory use.** The model stores its coefficients as 32-bit numbers and reads the sensor CSV a row at a time. The Pi runs the trained model using only Python's standard library.
- **Measured improvement.** Across 152 historical Montréal airport forecast times, mean absolute error fell from 1.72 to 1.52 °C for the first 12 hours and from 3.90 to 3.67 °C for the third day's low. The third day's high averaged 3.60 °C of error in both versions. See the temperature backtests below for dates and methods.

Copy the **pi** folder to Jimmy's Raspberry Pi. It contains the trained offline model, an example and a memory check. The root-level forecast command also uses the upgraded model. The Pi runtime uses Python 3.8+.

## Run on the Pi

From the extracted package on the development computer, copy the folder to the Pi. Substitute the account and hostname if needed.

```sh
scp -r pi admin@meteo.local:~/weather-model-v3
ssh admin@meteo.local
cd ~/weather-model-v3
free -m
python3 forecast.py example_input.csv
python3 check_memory.py
```

Copy to a fresh destination when using this example. The sample replays the airport readings ending November 10, 2026 at 23:00 fixed UTC−5. Its JSON output is in example_forecast.json. For a live outdoor sensor CSV, use `python3 forecast.py sensor_hourly.csv --live`. The forecast runtime requires only forecast.py, station_features.py and weights.bin.gz. Python's standard library handles all inference.

On an x86-64 Linux host running Python 3.12, the shipped model occupied 70,443 bytes on disk. Under a 48 MiB per-process virtual-address limit, the standalone CLI peaked at 10.5 MiB resident memory with the sample. Replaying the entire 33,795-row CSV also used about 10.5 MiB. The uploaded CLI used about 10.9 MiB with the same sample. A separate warm run of 100 forecasts including feature construction and output formatting as Python objects used 11.1 MiB peak RSS. Check `upgrade/benchmark.json` for its timings. The original and upgraded model can both fit comfortably if 100 MiB is available to the application. If the board has 100 MiB of total RAM, check the **available** column in `free -m` with the normal web and sensor services running. Device RAM, ARM speed, whole-service memory and battery life require measurements on the actual Pi.

## Connect the website

Import `load_model` and `forecast` from the deployed forecast.py. Load the weights once per worker and cache one result per new hourly sample. The normal web request can serve the cached JSON. Read from the existing sensor database so the forecast shares the device's sampling schedule.

- Query the latest 73 hourly slots. Supply a row at the latest clock hour and at offsets 1, 3, 6, 12, 24, 48 and 72 hours before it. The app can select the sample at the hour, or the most recent sample at or before it within the five-minute sampling interval. Mark the hour missing if none qualifies.
- Use the columns time_lst, temperature_c, humidity_pct and pressure_kpa. Supply station pressure. Convert sensor hPa to kPa once by dividing by 10. Normalize timestamps to fixed UTC−5 year-round, including Montréal summer time.
- Pass a naive datetime in fixed UTC−5 as reference_time on live calls. The model rejects future/stale latest observations, missing required lags, and non-finite sensor values. Label insufficient history as collecting data. Cached responses should still be checked for freshness.
- The JSON supplies next_12_hours and next_3_days with the same field names as the upload. Each daily summary represents a complete future calendar day. Values on an indoor or unshielded sensor may differ substantially from these airport backtests.

The supplied archive contains the inference module. Jimmy still needs to wire the site's Flask route to it and verify the installed outdoor sensor. Power and accuracy on the assembled station have not been measured.

## Forecast model details

The temperature regression uses the same eight sensor timestamps. New features combine time of day and season with observed temperature, humidity, pressure and their changes. Training uses hourly issuance times. The two recipes share a September 1, 2026 training-label cutoff. The uploaded model used 4,703 six-hourly training origins, and the new temperature fit uses 28,661 hourly origins from the same observation record. Adjacent origins share data.

The short-range model provides hours 1–12 and blends linearly into the original hourly model by hour 24. Later hourly temperatures and the humidity and pressure curves use the original regression. Daily lows are learned directly from observed calendar-day minima. Daily highs use the maximum of the original hourly temperature curve. When tomorrow begins within the next 12 hours, the published daily range includes the visible hourly estimates. Direct daily lows can fall below every point on the average hourly curve.

Weights are stored as packed 32-bit floats. The CLI streams CSV rows and bounds the hourly history in memory. Sky estimates use the previous French humidity/pressure rules. There is no new precipitation or cloud accuracy result.

## Temperature backtests

The archive identifies Environment and Climate Change Canada's MONTREAL INTL A station (ID 51157) as the source of 33,795 valid hourly observations from January 1, 2023 through November 10, 2026. Raw monthly files and download checksums are included. No additional source was introduced in the upgrade.

The table compares the two exported models on all 152 original six-hourly forecast origins from October 1 through November 7, 2026. Errors are mean absolute errors in degrees Celsius. Displayed daily summaries are scored at their published precision. Hourly temperatures are scored before rounding. Oct–Nov results informed the decision about which candidate outputs to deploy, so this comparison is a retrospective development benchmark.

| Forecast | Previous version | Version 3.0 |
|---|---:|---:|
| Hours 1–12 | 1.72 | 1.52 |
| Hours 1–24 | 2.21 | 2.08 |
| Hours 25–48 | 3.43 | 3.43 |
| Hours 49–72 | 3.60 | 3.60 |
| Tomorrow low / high | 3.25 / 3.03 | 2.67 / 3.02 |
| Second calendar day low / high | 3.91 / 3.54 | 3.54 / 3.54 |
| Third calendar day low / high | 3.90 / 3.60 | 3.67 / 3.60 |

For a separate retrospective check of the recipes, both were refit with all training labels before January 1, 2025, then evaluated at 973 six-hourly origins from January through September 2025. Hour 1–12 MAE went from 1.74 to 1.58 °C. Third-calendar-day low MAE went from 3.64 to 3.30 °C and high MAE was 4.15 °C for both. That check used earlier fitted weights. Forecast windows overlap. The mean error can hide misses larger than 6 °C on individual occasions.

## Reproduce on a development computer

The bundled CSV and original weights are sufficient. Install NumPy on the development computer (tested with 2.3.5). From the root run:

```sh
python upgrade/train_upgrade.py
python upgrade/season_check.py
python upgrade/verify_runtime.py
```

The training script chooses ridge penalties from four expanding-window validation blocks ending before October 2026, exports the model, and compares its portable outputs with the fitted arrays on every original test origin. The earlier-season script refits both recipes for its historical check. The runtime checks cover every issuance hour, calendar dates, public daily ranges, stale or incomplete history, the vector API and streamed CSV replay.

Results for this release are in upgrade/evaluation.json, upgrade/season_check.json and upgrade/benchmark.json. The root metrics.json, model.json.gz, train.py, verify.py and README-baseline.md describe the original model. Its runtime is baseline_forecast.py. Root forecast.py accepts an explicit legacy JSON gzip model path for callers replaying that format.

## From Sensor Readings to the Website

1. **Train the model on a development computer.** We used historical hourly weather observations from Environment and Climate Change Canada’s Montréal airport station. The model learns how recent changes in temperature, relative humidity, and station pressure, together with the time of day and season, relate to what happens over the following hours and days. The fitted coefficients are saved in `pi/weights.bin.gz`.

2. **Read the station’s own sensor history.** Once the weather station is running, the forecast uses its outdoor sensor readings from the existing database. Each forecast uses eight hourly readings covering the latest hour and 1, 3, 6, 12, 24, 48, and 72 hours before it. If a required reading is missing or the latest reading is stale, the website should show that the forecast is unavailable. During startup, it can show “Collecting data” while the station builds up enough history.

3. **Calculate the forecast on the Raspberry Pi.** The Pi applies the saved coefficients locally using Python’s standard library. It returns hourly estimates for the next 12 hours and a summary for each of the next three full calendar days. The sky descriptions come from humidity and pressure rules. Forecasting runs offline, with training done separately on the development computer.

4. **Serve the forecast through Flask.** Copy the `pi/` folder to the Raspberry Pi and run `python3 forecast.py example_input.csv` from that folder to check the sample output. Then connect the existing Flask app to the forecasting module and sensor database. Load the model once per Flask worker, refresh the forecast when a new hourly reading is available, and serve the cached `next_12_hours` and `next_3_days` data to the website.

The package includes the trained model and a working command-line example. The remaining integration work is to connect the Flask route and test it with the actual outdoor sensor. Caching keeps page loads from triggering a new forecast. Battery impact still needs to be measured on the assembled station.

## Deploying v3.0 on the Raspberry Pi

Copy `weather_model_v3.zip` to the Pi and extract it in the Flask project, next to the app’s entry file. The ZIP already contains a folder named `weather_model_v3/`. Keep that folder intact so its `forecast.py` can sit alongside the older version without overwriting it.

To use v3.0 in Flask, import the forecasting functions from the new folder:

```python
from weather_model_v3.forecast import load_model, forecast
```

Load the model once when the app starts. Use the station’s existing hourly temperature, humidity, and pressure readings to generate a forecast, then cache the result until the next hourly reading arrives. The Pi runs the trained model offline.

Version 3.0 improves temperature estimates for the next 12 hours and predicts each day’s low directly. In our Montréal airport backtest, the average absolute temperature error over the first 12 hours dropped from 1.72°C to 1.52°C. The standalone forecast script used about 10–11 MB of RAM on our Linux test computer. RAM use and battery impact on the assembled Pi still need to be measured.