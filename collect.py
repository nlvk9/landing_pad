"""
collect.py — Live data collection from ESP32 /data endpoint.

Usage:
    python collect.py --duration 60 --output data/raw/session_01.csv
    python collect.py --duration 120 --output data/raw/session_02.csv --hz 10
"""

import argparse
import csv
import time
import sys
import requests
from pathlib import Path
from config import ESP32_DATA_URL, ESP32_POLL_HZ, FEATURE_COLS


COLUMNS = ["timestamp"] + FEATURE_COLS


def poll_esp32(url: str, timeout: float = 2.0) -> dict | None:
    """Fetch one JSON sample from the ESP32 /data endpoint."""
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] Cannot connect to ESP32 at {url}", file=sys.stderr)
        return None
    except requests.exceptions.Timeout:
        print("\n[WARN] Request timed out", file=sys.stderr)
        return None
    except Exception as e:
        print(f"\n[WARN] Unexpected error: {e}", file=sys.stderr)
        return None


def collect(url: str, output: Path, duration: float, hz: float):
    interval = 1.0 / hz
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[collect] ESP32 URL : {url}")
    print(f"[collect] Output    : {output}")
    print(f"[collect] Duration  : {duration}s @ {hz} Hz")
    print(f"[collect] Columns   : {COLUMNS}")
    print("[collect] Press Ctrl+C to stop early.\n")

    # Test connection before starting
    sample = poll_esp32(url)
    if sample is None:
        print("[ERROR] Could not reach ESP32. Check IP in config.py and WiFi connection.")
        sys.exit(1)

    start = time.time()
    count = 0

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()

        try:
            while True:
                elapsed = time.time() - start
                if elapsed >= duration:
                    break

                t0 = time.time()
                sample = poll_esp32(url)

                if sample is not None:
                    row = {"timestamp": time.time()}
                    for col in FEATURE_COLS:
                        row[col] = sample.get(col, 0)
                    writer.writerow(row)
                    f.flush()
                    count += 1

                    # Progress display
                    remaining = int(duration - elapsed)
                    print(
                        f"\r[{elapsed:6.1f}s / {duration:.0f}s] "
                        f"Samples: {count:5d} | "
                        f"offX={row['offsetX']:+5.0f} "
                        f"offY={row['offsetY']:+5.0f} "
                        f"dist={row['distance']:5.0f}mm "
                        f"vel={row['velocity']:+6.3f}m/s",
                        end="", flush=True
                    )

                # Sleep to maintain target Hz
                sleep_t = interval - (time.time() - t0)
                if sleep_t > 0:
                    time.sleep(sleep_t)

        except KeyboardInterrupt:
            print("\n[collect] Interrupted by user.")

    print(f"\n[collect] Done. Collected {count} samples → {output}")


def main():
    parser = argparse.ArgumentParser(description="Collect ESP32 sensor data to CSV")
    parser.add_argument("--output",   type=Path, required=True,
                        help="Output CSV path, e.g. data/raw/session_01.csv")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Collection duration in seconds (default: 60)")
    parser.add_argument("--hz",       type=float, default=ESP32_POLL_HZ,
                        help=f"Polling rate in Hz (default: {ESP32_POLL_HZ})")
    parser.add_argument("--url",      type=str,   default=ESP32_DATA_URL,
                        help="Override ESP32 /data URL")
    args = parser.parse_args()

    collect(args.url, args.output, args.duration, args.hz)


if __name__ == "__main__":
    main()
