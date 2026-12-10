import csv
import io
import time
import zipfile
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CUTOFF = date(2026, 12, 10)
TEMPLATE = ROOT / "2023-01.csv"
CACHE = ROOT / "eccc_download_cache"
OUTPUT = ROOT / "CART484-Montreal-hourly-1949-2026.zip"

# ECCC 下载站号和 CSV 里的 Climate ID 是两种编号。
OLD = ("5415", "7025250")
NEW = ("51157", "7025251")
TIME = "Date/Time (LST)"
MEASUREMENTS = (
    "Temp (°C)", "Dew Point Temp (°C)", "Rel Hum (%)",
    "Stn Press (kPa)", "Wind Spd (km/h)", "Visibility (km)",
    "Precip. Amount (mm)", "Weather",
)


def has_observation(row):
    return any(
        (row.get(field) or "").strip() not in {"", "NA", "N/A", "M"}
        for field in MEASUREMENTS
    )


def parse_csv(data):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return csv.DictReader(io.StringIO(data.decode(encoding)))
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别 CSV 编码")


def get_month(year, month, station):
    station_id, climate_id = station
    key = f"{year:04}-{month:02}"
    cached = CACHE / f"{station_id}_{key}.csv"
    current_month = (year, month) == (CUTOFF.year, CUTOFF.month)

    def checked_rows(data):
        reader = parse_csv(data)
        required = {TIME, "Climate ID", "Temp (°C)", "Stn Press (kPa)"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("返回内容缺少逐小时 CSV 表头")

        rows = {}
        for row in reader:
            stamp = row[TIME]
            if not stamp.startswith(key + "-") or row["Climate ID"] != climate_id:
                raise ValueError(f"站号或日期与请求不符：{stamp} / {row['Climate ID']}")
            if stamp[:10] > CUTOFF.isoformat() or not has_observation(row):
                continue
            if stamp in rows:
                raise ValueError(f"同一站点出现重复时刻：{stamp}")
            rows[stamp] = row
        return rows

    if cached.exists() and not current_month:
        return checked_rows(cached.read_bytes())

    params = urlencode({
        "format": "csv", "stationID": station_id, "Year": year,
        "Month": month, "Day": 1, "timeframe": 1, "submit": "Download Data",
    })
    url = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html?" + params
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "CART484-weather-data/1.0"})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            rows = checked_rows(data)
            temporary = cached.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(cached)
            time.sleep(0.5)
            return rows
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"{key}，下载站号 {station_id}：{error}") from error
            time.sleep(2 ** (attempt + 1))


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    return stream.getvalue().encode("utf-8-sig")


def main():
    fields = parse_csv(TEMPLATE.read_bytes()).fieldnames
    if not fields or not {TIME, "Climate ID", "Stn Press (kPa)"}.issubset(fields):
        raise ValueError("请把原始 2023-01.csv 放在脚本旁边作为模板。")

    CACHE.mkdir(exist_ok=True)
    temporary_zip = OUTPUT.with_suffix(".partial.zip")
    manifest = []
    total = 0

    with zipfile.ZipFile(temporary_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for year in range(1949, CUTOFF.year + 1):
            for month in range(1, 13):
                if (year, month) > (CUTOFF.year, CUTOFF.month):
                    break
                key = f"{year:04}-{month:02}"
                # 交接年份查询两个站；同一小时优先保留新站有效记录。
                stations = [OLD] if year < 2013 else [NEW]
                if year == 2013:
                    stations = [OLD, NEW]

                rows = {}
                for station in stations:
                    rows.update(get_month(year, month, station))
                times = sorted(rows)
                if times:
                    archive.writestr(
                        f"raw/{key}.csv",
                        csv_bytes(fields, (rows[t] for t in times)),
                    )
                total += len(times)
                manifest.append({
                    "month": key,
                    "observed_hours": len(times),
                    "first_observation_lst": times[0] if times else "",
                    "last_observation_lst": times[-1] if times else "",
                })
                print(f"{key}  {len(times)} 个有观测的小时", flush=True)

        if not total:
            raise RuntimeError("没有下载到有效观测，未生成最终 ZIP。")
        archive.writestr("coverage.csv", csv_bytes(list(manifest[0]), manifest))

    with zipfile.ZipFile(temporary_zip) as archive:
        damaged = archive.testzip()
        if damaged:
            raise RuntimeError(f"ZIP 校验失败：{damaged}")
    temporary_zip.replace(OUTPUT)
    first = next(m for m in manifest if m["observed_hours"])
    last = next(m for m in reversed(manifest) if m["observed_hours"])
    print(f"\n完成：{OUTPUT}")
    print(f"{total:,} 个观测小时")
    print(f"实际覆盖：{first['first_observation_lst']} 至 {last['last_observation_lst']} LST")


if __name__ == "__main__":
    main()