import requests
import pandas as pd
import json
import os
import sys
import re
import time

# Ensure stdout uses UTF-8 to prevent console encoding crashes on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Target save paths for compiled CSV in both workspaces
save_paths = [
    r"C:\Users\Dzikri\Documents\Big Data\dataset\scraped_pertamina_avtur.csv",
    r"C:\Users\Dzikri\Documents\Dynamic Pricing\dataset\scraped_pertamina_avtur.csv"
]

# API Endpoints
url_periods = "https://onesolution.pertamina.com/Price/GetJsonAviationPeriod"
url_prices = "https://onesolution.pertamina.com/Price/GetJsonAviation"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

months_map = {
    "Januari": 1, "Februari": 2, "Maret": 3, "April": 4, "Mei": 5, "Juni": 6,
    "Juli": 7, "Agustus": 8, "September": 9, "Oktober": 10, "November": 11, "Desember": 12
}

def parse_period_dates(period_str):
    # Standardize spaces around dashes
    clean_str = re.sub(r'\s*-\s*', '-', period_str).strip()
    parts = clean_str.split()
    if len(parts) != 3:
        return None
        
    day_range, month_name, year_str = parts
    days = day_range.split('-')
    if len(days) != 2:
        return None
        
    start_day, end_day = int(days[0]), int(days[1])
    month = months_map.get(month_name)
    if not month:
        return None
    year = int(year_str)
    
    # Return numerical tuples for comparison: (year, month)
    return year, month, start_day, end_day

def run_scraper():
    print("Mengambil daftar periode harga dari Pertamina...")
    try:
        response = requests.get(url_periods, headers=headers)
        if response.status_code != 200:
            print(f"Gagal mengambil daftar periode. Status: {response.status_code}")
            return
        
        periods_data = response.json()
        print(f"Ditemukan {len(periods_data)} total periode di database Pertamina.")
    except Exception as e:
        print("Error fetching periods:", e)
        return

    # Filter periode target: Desember 2022 hingga Juni 2024
    target_periods = []
    for item in periods_data:
        p_str = item.get("period", "")
        parsed = parse_period_dates(p_str)
        if parsed:
            year, month, start_day, end_day = parsed
            # Filter condition: 
            # Dec 2022 (year == 2022 and month == 12)
            # All of 2023 (year == 2023)
            # Jan to Jun 2024 (year == 2024 and month <= 6)
            is_dec_2022 = (year == 2022 and month == 12)
            is_year_2023 = (year == 2023)
            is_valid_2024 = (year == 2024 and month <= 6)
            
            if is_dec_2022 or is_year_2023 or is_valid_2024:
                target_periods.append({
                    "period_name": p_str,
                    "year": year,
                    "month": month,
                    "start_day": start_day,
                    "end_day": end_day
                })

    print(f"Terfilter {len(target_periods)} periode target (Desember 2022 - Juni 2024).")
    
    all_rows = []
    
    # Urutkan periode dari terlama ke terbaru untuk kerapian data
    target_periods.sort(key=lambda x: (x["year"], x["month"], x["start_day"]))
    
    for idx, p in enumerate(target_periods, 1):
        p_name = p["period_name"]
        print(f"[{idx}/{len(target_periods)}] Mengambil data untuk periode: '{p_name}'...")
        
        # Request harga detail per periode
        req_url = f"{url_prices}?period={p_name}"
        try:
            res = requests.get(req_url, headers=headers)
            if res.status_code == 200:
                price_list = res.json()
                for rec in price_list:
                    # Ambil data relevan
                    all_rows.append({
                        "period": p_name,
                        "year": p["year"],
                        "month": p["month"],
                        "start_day": p["start_day"],
                        "end_day": p["end_day"],
                        "iata_code": rec.get("iata_code"),
                        "airport_name": rec.get("name"),
                        "city": rec.get("city"),
                        "product_type": rec.get("product_type"),
                        "int_price_usd_cents_per_liter": rec.get("int_price"),
                        "dom_price_idr_per_liter": rec.get("dom_price_idr"),
                        "dom_price_usd_cents_per_liter": rec.get("dom_price_usd")
                    })
            else:
                print(f"  Gagal mengambil data untuk '{p_name}'. Status: {res.status_code}")
        except Exception as e:
            print(f"  Error pada periode '{p_name}': {e}")
        
        # Jeda singkat agar tidak overload server Pertamina
        time.sleep(0.2)

    if not all_rows:
        print("Tidak ada data yang berhasil dikumpulkan.")
        return

    df = pd.DataFrame(all_rows)
    print(f"\nProses selesai! Total baris dikumpulkan: {len(df)}")
    
    # Tampilkan pratinjau data
    print("\nPratinjau data avtur Pertamina hasil scraping:")
    print(df[["period", "iata_code", "airport_name", "dom_price_idr_per_liter"]].head(10))
    
    # Simpan ke CSV di kedua workspace
    for path in save_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"  -> File berhasil disimpan di: {path}")

if __name__ == "__main__":
    run_scraper()
