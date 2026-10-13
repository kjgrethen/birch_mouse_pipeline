"""EXIF / Reconyx maker-note extraction with ExifTool (one ExifTool call per folder)."""
import gzip
import json
import os
import re
import subprocess
import tempfile

import pandas as pd

# ExifTool tag name -> output column. Reconyx HyperFire / HyperFire 2 / UltraFire
# maker notes are decoded by ExifTool; generic EXIF tags as fallback.
TAGS = {
    "DateTimeOriginal": "exif_datetime",       # taken from EXIF, NOT the maker note (see _strip_group)
    "OffsetTimeOriginal": "exif_utc_offset",
    "TimeZoneOffset": "exif_timezone_offset",  # Reconyx always writes 0 here - not a real timezone
    "FileNumber": "reconyx_file_number",
    "DirectoryNumber": "reconyx_directory_number",
    "Flash": "flash",
    "Make": "make",
    "Model": "model",
    "SerialNumber": "serial_number",
    "UserLabel": "user_label",
    "FirmwareVersion": "firmware",
    "TriggerMode": "trigger_mode",
    "Sequence": "sequence_raw",
    "EventNumber": "event_number",
    "AmbientTemperature": "temperature_raw",
    "AmbientTemperatureFahrenheit": "temperature_f_raw",
    "MoonPhase": "moon_phase",
    "AmbientLight": "ambient_light",
    "AmbientInfrared": "ambient_infrared",
    "BatteryVoltage": "battery_voltage_raw",
    "BatteryVoltageAvg": "battery_voltage_avg_raw",
    "BatteryType": "battery_type",
    "InfraredIlluminator": "ir_illuminator",
    "MotionSensitivity": "motion_sensitivity",
    "ImageWidth": "image_width",
    "ImageHeight": "image_height",
    "GPSLatitude": "gps_latitude",
    "GPSLongitude": "gps_longitude",
}

_num = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _first_number(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = _num.search(str(v))
    return float(m.group()) if m else None


def _parse_sequence(v):
    """'1 of 5' / '1 5' / '1/5' -> (1, 5)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None, None
    nums = re.findall(r"\d+", str(v))
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    if len(nums) == 1:
        return int(nums[0]), None
    return None, None


def run_exiftool(exiftool, paths, timeout=None):
    """Return list of ExifTool JSON dicts (one per readable file)."""
    if not paths:
        return []
    fd, argfile = tempfile.mkstemp(suffix=".args", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for p in paths:
                f.write(p + "\n")
        cmd = [exiftool, "-charset", "filename=utf8", "-j", "-G0:1", "-struct", "-q", "-q",
               "-api", "largefilesupport=1", "-@", argfile]
        res = subprocess.run(cmd, capture_output=True, timeout=timeout,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = res.stdout.decode("utf-8", errors="replace").strip()
        return json.loads(out) if out else []
    finally:
        os.remove(argfile)


# Tags for which the EXIF value wins over the Reconyx maker note. On the HyperFire 2
# sample (kamera41) ExifTool decodes the maker-note DateTimeOriginal with day and month
# swapped (2020:03:07 instead of 2020:07:03, which the EXIF tag and the image overlay show).
EXIF_FIRST = {"DateTimeOriginal", "Flash"}


def _strip_group(d):
    """Keys come as 'Group:Sub:Tag'. Prefer MakerNotes > EXIF > others, except EXIF_FIRST tags."""
    flat = {}
    prio = {}
    for k, v in d.items():
        if k == "SourceFile":
            continue
        group, _, tag = k.rpartition(":")
        mk, ex = group.startswith("MakerNotes"), group.startswith("EXIF")
        if tag in EXIF_FIRST:
            p = 0 if ex else 1 if mk else 2
        else:
            p = 0 if mk else 1 if ex else 2
        if tag not in flat or p < prio[tag]:
            flat[tag] = v
            prio[tag] = p
    return flat


def exif_table(exiftool, paths, full_json_out=None):
    """Return a DataFrame (one row per path) with the selected metadata columns."""
    raw = run_exiftool(exiftool, paths)
    if full_json_out is not None:
        with gzip.open(full_json_out, "wt", encoding="utf-8") as f:
            json.dump(raw, f)
    by_path = {}
    for d in raw:
        src = d.get("SourceFile", "")
        by_path[os.path.normcase(os.path.normpath(src))] = _strip_group(d)
    rows = []
    for p in paths:
        flat = by_path.get(os.path.normcase(os.path.normpath(p)))
        row = {"path": p, "exif_ok": flat is not None}
        flat = flat or {}
        for tag, col in TAGS.items():
            v = flat.get(tag)
            row[col] = v if not isinstance(v, (dict, list)) else json.dumps(v)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # raw tag values as text (types differ between camera models / firmware)
    for col in TAGS.values():
        if col not in ("image_width", "image_height"):
            df[col] = df[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    df["gps_latitude"] = df["gps_latitude"].map(_first_number)
    df["gps_longitude"] = df["gps_longitude"].map(_first_number)
    # --- derived / cleaned columns
    seq =df["sequence_raw"].map(_parse_sequence)
    df["seq_index"] = [s[0] for s in seq]
    df["seq_len"] = [s[1] for s in seq]
    df["event_number"] = df["event_number"].map(_first_number)

    def temp_c(row):
        t = row["temperature_raw"]
        if t is not None and not (isinstance(t, float) and pd.isna(t)):
            val = _first_number(t)
            if val is not None and re.search(r"F\s*$", str(t)):
                return round((val - 32) * 5 / 9, 1)
            return val
        tf = _first_number(row["temperature_f_raw"])
        return round((tf - 32) * 5 / 9, 1) if tf is not None else None

    df["temperature_c"] = df.apply(temp_c, axis=1)
    def volts(v):  # HyperFire 2 reports millivolts (8055), HyperFire 1 volts
        x = _first_number(v)
        return None if x is None else (round(x / 1000, 3) if x > 100 else x)
    df["battery_voltage"] = df["battery_voltage_raw"].map(volts)
    df["battery_voltage_avg"] = df["battery_voltage_avg_raw"].map(volts)
    for c in ("reconyx_file_number", "reconyx_directory_number", "ambient_light", "ambient_infrared",
              "motion_sensitivity"):
        df[c] = df[c].map(_first_number)
    df["camera_datetime"] = pd.to_datetime(df["exif_datetime"].astype("string").str.slice(0, 19),
                                           format="%Y:%m:%d %H:%M:%S", errors="coerce")
    df["day_of_week"] = df["camera_datetime"].dt.day_name()  # maker-note DayOfWeek is unreliable
    for c in ("image_width", "image_height"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop(columns=["temperature_raw", "temperature_f_raw", "battery_voltage_raw",
                          "battery_voltage_avg_raw"])
    return df
