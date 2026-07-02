import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
import sys

# Ensure stdout uses UTF-8 to prevent console encoding crashes on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Define target workspaces to save the scraped CSV
save_paths = [
    r"C:\Users\Dzikri\Documents\Big Data\dataset\scraped_jet_fuel.csv",
    r"C:\Users\Dzikri\Documents\Dynamic Pricing\dataset\scraped_jet_fuel.csv"
]

# URL for 60 months of historical monthly jet fuel data
url = "https://www.indexmundi.com/commodities/?commodity=jet-fuel&months=60"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def scrape_data():
    print(f"Mengirim request ke: {url}...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        print(f"Gagal mengambil data. Status code: {response.status_code}")
        return
        
    print("Menganalisis halaman HTML...")
    soup = BeautifulSoup(response.content, "html.parser")
    
    # Cari tabel di halaman
    tables = soup.find_all("table")
    if not tables:
        print("Tabel data tidak ditemukan di halaman.")
        return
        
    # Menggunakan tabel pertama yang berisi rincian harga bulanan
    target_table = tables[0]
    rows = target_table.find_all("tr")
    
    data_list = []
    
    # Skip row pertama karena merupakan header tabel ('Month', 'Price', 'Change')
    for row in rows[1:]:
        cells = row.find_all(["td", "th"])
        if len(cells) >= 2:
            month_str = cells[0].get_text(strip=True) # Contoh: 'Dec 2022'
            price_str = cells[1].get_text(strip=True) # Contoh: '2.87'
            
            try:
                # Bersihkan dan konversi nilai harga ke float
                price_val = float(price_str.replace(",", ""))
                
                # Konversi format Bulan ke Datetime agar mudah diolah
                dt = pd.to_datetime(month_str, format="%b %Y")
                date_formatted = dt.strftime("%Y-%m-%d")
                
                data_list.append({
                    "date": date_formatted,
                    "month_text": month_str,
                    "jet_fuel_price_usd_per_gallon": price_val
                })
            except Exception as e:
                print(f"Gagal memproses baris {month_str}: {e}")
                
    # Buat DataFrame
    df = pd.DataFrame(data_list)
    
    # Urutkan berdasarkan tanggal tertua ke terbaru
    df = df.sort_values("date").reset_index(drop=True)
    
    # Filter periode Desember 2022 hingga Juni 2024 (sesuai target dataset)
    filtered_df = df[(df["date"] >= "2022-12-01") & (df["date"] <= "2024-06-30")]
    
    print(f"\nBerhasil mengikis (scrape) {len(filtered_df)} baris data periode target.")
    print("Pratinjau data hasil scraping:")
    print(filtered_df.head())
    print(filtered_df.tail())
    
    # Simpan ke masing-masing folder dataset
    for path in save_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        filtered_df.to_csv(path, index=False)
        print(f"  -> File berhasil disimpan di: {path}")

if __name__ == "__main__":
    scrape_data()
