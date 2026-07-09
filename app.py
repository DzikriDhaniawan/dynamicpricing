"""
Flight Price Analytics Dashboard
Dashboard interaktif untuk menganalisis harga tiket pesawat dari Jakarta (CGK)
ke berbagai bandara domestik di Indonesia.

Sumber data (default dicari di folder ./dataset/, atau upload manual via sidebar):
  - tiketcom_bestprice.csv                  (delimiter '|')
  - distance_between_indonesian_airports.csv (delimiter '|')
  - scraped_pertamina_avtur.csv             (delimiter ',')

Jalankan dengan:
    streamlit run app.py
"""

import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Flight Price Analytics — Jakarta",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "dataset"
PRICES_FILENAME = "tiketcom_bestprice.csv"
DISTANCES_FILENAME = "distance_between_indonesian_airports.csv"
AVTUR_FILENAME = "scraped_pertamina_avtur.csv"

DAY_LABELS = {0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis", 4: "Jumat", 5: "Sabtu", 6: "Minggu"}
DAY_ORDER = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

# --------------------------------------------------------------------------------------
# HELPER: MEMUAT DATA (dari folder lokal ATAU upload manual)
# --------------------------------------------------------------------------------------

def _read_csv_flex(source, **kwargs):
    if hasattr(source, "read"):
        return pd.read_csv(source, **kwargs)
    return pd.read_csv(source, **kwargs)


@st.cache_data(show_spinner=False)
def load_raw_data(prices_src, distances_src, avtur_src):
    df_prices = _read_csv_flex(prices_src, sep="|")
    df_distances = _read_csv_flex(distances_src, sep="|")
    df_pertamina = _read_csv_flex(avtur_src)
    return df_prices, df_distances, df_pertamina


@st.cache_data(show_spinner=False)
def process_data(df_prices_raw: pd.DataFrame, df_distances_raw: pd.DataFrame, df_pertamina_raw: pd.DataFrame):
    """Replikasi alur cleaning + join + feature engineering dari notebook (versi pandas)."""
    df_prices = df_prices_raw.copy()
    df_distances = df_distances_raw.copy()
    df_pertamina = df_pertamina_raw.copy()

    # --- 2a. Koreksi tipe data ---
    df_prices["extract_timestamp"] = pd.to_datetime(df_prices["extract_timestamp"], errors="coerce")
    df_prices["depart_date"] = pd.to_datetime(df_prices["depart_date"], errors="coerce")
    df_prices["best_price"] = pd.to_numeric(df_prices["best_price"], errors="coerce")

    if "distance_km" in df_distances.columns:
        df_distances["distance_km"] = pd.to_numeric(df_distances["distance_km"], errors="coerce")
    if "flight_time_hour" in df_distances.columns:
        df_distances["flight_time_hour"] = pd.to_numeric(df_distances["flight_time_hour"], errors="coerce")

    # --- 2b. Buang null & duplikat ---
    before = len(df_prices)
    df_prices = df_prices.dropna(subset=["best_price", "depart_date", "extract_timestamp"]).drop_duplicates()
    after = len(df_prices)

    # --- 2c. Join dengan avtur (per bandara tujuan & periode tanggal) ---
    df_pertamina_avtur = df_pertamina[df_pertamina["product_type"] == "Avtur"].copy()
    df_pertamina_avtur["dom_price_idr_per_liter"] = pd.to_numeric(
        df_pertamina_avtur["dom_price_idr_per_liter"], errors="coerce"
    )

    df_prices["dep_year"] = df_prices["depart_date"].dt.year
    df_prices["dep_month"] = df_prices["depart_date"].dt.month
    df_prices["dep_day"] = df_prices["depart_date"].dt.day

    df_joined_avtur = df_prices.merge(
        df_pertamina_avtur,
        left_on=["destination", "dep_year", "dep_month"],
        right_on=["iata_code", "year", "month"],
        how="inner",
    )
    df_joined_avtur = df_joined_avtur[
        (df_joined_avtur["dep_day"] >= df_joined_avtur["start_day"])
        & (df_joined_avtur["dep_day"] <= df_joined_avtur["end_day"])
    ]

    # --- Join dengan jarak bandara ---
    df_joined = df_joined_avtur.merge(
        df_distances, left_on="destination", right_on="airport_to", how="inner"
    )
    drop_cols = [
        "airport_to", "iata_code", "year", "month", "start_day", "end_day",
        "dep_year", "dep_month", "dep_day", "product_type",
    ]
    df_joined = df_joined.drop(columns=[c for c in drop_cols if c in df_joined.columns])

    # --- Tahap 4: Feature engineering ---
    df_joined["lead_days"] = (
        df_joined["depart_date"] - df_joined["extract_timestamp"].dt.normalize()
    ).dt.days
    df_joined = df_joined[df_joined["lead_days"] >= 0].copy()

    df_joined["depart_month"] = df_joined["depart_date"].dt.month
    df_joined["depart_dow"] = df_joined["depart_date"].dt.dayofweek  # Senin=0 ... Minggu=6
    df_joined["depart_day_name"] = df_joined["depart_dow"].map(DAY_LABELS)
    df_joined["depart_day_of_month"] = df_joined["depart_date"].dt.day
    df_joined["is_weekend"] = df_joined["depart_dow"].isin([5, 6]).astype(int)

    meta = {"rows_before_cleaning": before, "rows_after_cleaning": after, "rows_joined": len(df_joined)}
    return df_joined, meta


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    """Latih Linear Regression & Random Forest (padanan sklearn dari pipeline PySpark di notebook)."""
    numeric_features = [
        "lead_days", "distance_km", "flight_time_hour", "dom_price_idr_per_liter",
        "depart_month", "depart_dow", "depart_day_of_month", "is_weekend",
    ]
    categorical_features = ["destination"]
    features = numeric_features + categorical_features

    data = df.dropna(subset=features + ["best_price"]).copy()
    X = data[features]
    y = data["best_price"]

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, data.index, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    }

    results = []
    predictions_store = {}
    for name, model in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results.append({
            "Model": name,
            "RMSE": mean_squared_error(y_test, preds) ** 0.5,
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds),
        })
        predictions_store[name] = pipe

    results_df = pd.DataFrame(results)
    best_name = results_df.sort_values("RMSE").iloc[0]["Model"]
    best_pipe = predictions_store[best_name]
    best_preds = best_pipe.predict(X_test)

    test_result = data.loc[idx_test, ["destination", "depart_date", "best_price"]].copy()
    test_result["prediction"] = best_preds
    test_result["abs_error"] = (test_result["prediction"] - test_result["best_price"]).abs()
    test_result["sq_error"] = (test_result["prediction"] - test_result["best_price"]) ** 2

    return results_df, best_name, test_result, best_pipe


# --------------------------------------------------------------------------------------
# SIDEBAR — SUMBER DATA
# --------------------------------------------------------------------------------------
st.sidebar.title("Flight Price Analytics")
st.sidebar.caption("Jakarta (CGK) → Bandara domestik Indonesia")
st.sidebar.divider()

st.sidebar.subheader("Sumber Data")
local_paths_exist = all(
    os.path.exists(os.path.join(DATA_DIR, f))
    for f in [PRICES_FILENAME, DISTANCES_FILENAME, AVTUR_FILENAME]
)

use_upload = st.sidebar.toggle(
    "Upload file manual",
    value=not local_paths_exist,
    help=f"Nonaktifkan untuk memakai file dari folder ./{DATA_DIR}/ (jika tersedia).",
)

df_prices_raw = df_distances_raw = df_pertamina_raw = None
load_error = None

if use_upload:
    st.sidebar.markdown("Unggah 3 file CSV berikut:")
    f_prices = st.sidebar.file_uploader("1. tiketcom_bestprice.csv (sep `|`)", type=["csv"])
    f_distances = st.sidebar.file_uploader("2. distance_between_indonesian_airports.csv (sep `|`)", type=["csv"])
    f_avtur = st.sidebar.file_uploader("3. scraped_pertamina_avtur.csv", type=["csv"])
    if f_prices and f_distances and f_avtur:
        try:
            df_prices_raw, df_distances_raw, df_pertamina_raw = load_raw_data(f_prices, f_distances, f_avtur)
        except Exception as e:
            load_error = str(e)
else:
    try:
        df_prices_raw, df_distances_raw, df_pertamina_raw = load_raw_data(
            os.path.join(DATA_DIR, PRICES_FILENAME),
            os.path.join(DATA_DIR, DISTANCES_FILENAME),
            os.path.join(DATA_DIR, AVTUR_FILENAME),
        )
    except Exception as e:
        load_error = str(e)

if load_error:
    st.sidebar.error(f"Gagal memuat data: {load_error}")

if df_prices_raw is None or df_distances_raw is None or df_pertamina_raw is None:
    st.title("Flight Price Analytics Dashboard")
    st.info(
        "Silakan unggah 3 file dataset di sidebar (atau letakkan di folder "
        f"`./{DATA_DIR}/` dengan nama file: `{PRICES_FILENAME}`, `{DISTANCES_FILENAME}`, "
        f"`{AVTUR_FILENAME}`) untuk mulai menjelajahi dashboard."
    )
    st.stop()

with st.spinner("Memproses & menggabungkan data..."):
    df, meta = process_data(df_prices_raw, df_distances_raw, df_pertamina_raw)

if df.empty:
    st.error("Hasil join data kosong. Periksa kembali format / isi file CSV yang diunggah.")
    st.stop()

# --------------------------------------------------------------------------------------
# SIDEBAR — FILTER GLOBAL
# --------------------------------------------------------------------------------------
st.sidebar.divider()
st.sidebar.subheader("Filter Global")

all_destinations = sorted(df["destination"].dropna().unique().tolist())
selected_destinations = st.sidebar.multiselect(
    "Bandara tujuan", options=all_destinations, default=all_destinations,
    help="Kosongkan filter ini dengan memilih ulang untuk menampilkan semua rute.",
)
if not selected_destinations:
    selected_destinations = all_destinations

min_date, max_date = df["depart_date"].min().date(), df["depart_date"].max().date()
date_range = st.sidebar.date_input(
    "Rentang tanggal keberangkatan", value=(min_date, max_date), min_value=min_date, max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

lead_min, lead_max = int(df["lead_days"].min()), int(df["lead_days"].max())
lead_range = st.sidebar.slider("Lead time (hari sebelum keberangkatan)", lead_min, lead_max, (lead_min, lead_max))

df_f = df[
    df["destination"].isin(selected_destinations)
    & (df["depart_date"].dt.date >= start_date)
    & (df["depart_date"].dt.date <= end_date)
    & (df["lead_days"].between(*lead_range))
].copy()

st.sidebar.caption(f"{len(df_f):,} baris data setelah filter (dari {len(df):,} total).")

# --------------------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------------------
st.title("Flight Price Analytics Dashboard")
st.caption("Analisis interaktif harga tiket pesawat terbaik dari Jakarta ke bandara domestik Indonesia.")

if df_f.empty:
    st.warning("Tidak ada data yang cocok dengan filter saat ini. Silakan ubah filter di sidebar.")
    st.stop()

tabs = st.tabs([
    "Overview",
    "Tren Waktu",
    "Cek per Rute / Lokasi",
    "Korelasi",
    "Performa Model",
    "Prediksi Harga",
])

# ========================================================================================
# TAB 1 — OVERVIEW
# ========================================================================================
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rata-rata Harga", f"Rp {df_f['best_price'].mean():,.0f}")
    c2.metric("Harga Termurah", f"Rp {df_f['best_price'].min():,.0f}")
    c3.metric("Harga Termahal", f"Rp {df_f['best_price'].max():,.0f}")
    c4.metric("Jumlah Rute", f"{df_f['destination'].nunique()}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df_f, x="best_price", nbins=50, title="Distribusi Harga Tiket",
            labels={"best_price": "Harga (IDR)"}, color_discrete_sequence=["#2196F3"],
        )
        fig.update_layout(bargap=0.02)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.box(
            df_f, y="best_price", title="Boxplot Harga Tiket (Keseluruhan)",
            labels={"best_price": "Harga (IDR)"}, color_discrete_sequence=["#2196F3"],
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribusi Harga per Rute (diurutkan berdasarkan median)")
    order = df_f.groupby("destination")["best_price"].median().sort_values().index.tolist()
    fig = px.box(
        df_f, x="destination", y="best_price", category_orders={"destination": order},
        color="destination", title=None, labels={"best_price": "Harga (IDR)", "destination": "Bandara Tujuan"},
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Statistik deskriptif lengkap"):
        st.dataframe(
            df_f[["best_price", "distance_km", "flight_time_hour", "dom_price_idr_per_liter"]].describe().T,
            use_container_width=True,
        )

# ========================================================================================
# TAB 2 — TREN WAKTU
# ========================================================================================
with tabs[1]:
    st.subheader("Rata-rata Harga vs. Lead Time")
    lead_price = df_f.groupby("lead_days")["best_price"].mean().reset_index()
    fig = px.area(
        lead_price, x="lead_days", y="best_price",
        labels={"lead_days": "Lead Time (hari)", "best_price": "Rata-rata Harga (IDR)"},
        color_discrete_sequence=["#FF5722"],
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Gunakan grafik ini untuk melihat berapa hari sebelum keberangkatan harga cenderung paling murah.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Rata-rata Harga per Hari")
        weekly = df_f.groupby("depart_day_name")["best_price"].mean().reindex(DAY_ORDER).reset_index()
        colors = ["#E91E63" if d in ["Sabtu", "Minggu"] else "#2196F3" for d in weekly["depart_day_name"]]
        fig = go.Figure(go.Bar(x=weekly["depart_day_name"], y=weekly["best_price"], marker_color=colors))
        fig.update_layout(xaxis_title="Hari Keberangkatan", yaxis_title="Rata-rata Harga (IDR)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Rata-rata Harga & Volume per Bulan")
        monthly = df_f.groupby("depart_month").agg(avg_price=("best_price", "mean"), jumlah=("best_price", "size")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=monthly["depart_month"], y=monthly["avg_price"], name="Rata-rata Harga", marker_color="#4CAF50")
        fig.add_trace(go.Scatter(x=monthly["depart_month"], y=monthly["jumlah"], name="Jumlah Data",
                                  yaxis="y2", mode="lines+markers", marker_color="#FF9800"))
        fig.update_layout(
            xaxis_title="Bulan", yaxis=dict(title="Rata-rata Harga (IDR)"),
            yaxis2=dict(title="Jumlah Data", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Bandingkan Beberapa Rute per Hari Keberangkatan")
    compare_routes = st.multiselect(
        "Pilih rute untuk dibandingkan", options=all_destinations,
        default=all_destinations[: min(3, len(all_destinations))], key="compare_routes",
    )
    if compare_routes:
        cmp_df = df_f[df_f["destination"].isin(compare_routes)]
        weekly_cmp = cmp_df.groupby(["destination", "depart_day_name"])["best_price"].mean().reset_index()
        fig = px.bar(
            weekly_cmp, x="depart_day_name", y="best_price", color="destination", barmode="group",
            category_orders={"depart_day_name": DAY_ORDER},
            labels={"depart_day_name": "Hari", "best_price": "Rata-rata Harga (IDR)", "destination": "Tujuan"},
        )
        st.plotly_chart(fig, use_container_width=True)

# ========================================================================================
# TAB 3 — CEK PER RUTE / LOKASI (fokus interaktif)
# ========================================================================================
with tabs[2]:
    st.subheader("Peta Rute: Jarak vs. Rata-rata Harga")
    route_summary = df_f.groupby("destination").agg(
        avg_price=("best_price", "mean"),
        std_price=("best_price", "std"),
        min_price=("best_price", "min"),
        max_price=("best_price", "max"),
        distance_km=("distance_km", "first"),
        flight_time_hour=("flight_time_hour", "first"),
        jumlah_data=("best_price", "size"),
    ).reset_index().fillna(0)

    fig = px.scatter(
        route_summary, x="distance_km", y="avg_price", size="std_price", color="flight_time_hour",
        hover_name="destination", size_max=40, color_continuous_scale="Plasma",
        labels={"distance_km": "Jarak (km)", "avg_price": "Rata-rata Harga (IDR)", "flight_time_hour": "Waktu Tempuh (jam)"},
        title="Ukuran bubble = volatilitas harga · Warna = waktu tempuh",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Deep-dive per Bandara Tujuan")
    selected_airport = st.selectbox("Pilih bandara tujuan", options=all_destinations, key="deep_dive_airport")

    route_df = df_f[df_f["destination"] == selected_airport].copy()
    if route_df.empty:
        st.warning("Tidak ada data untuk rute ini sesuai filter yang aktif.")
    else:
        stats = route_summary[route_summary["destination"] == selected_airport].iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rata-rata Harga", f"Rp {stats['avg_price']:,.0f}")
        c2.metric("Termurah", f"Rp {stats['min_price']:,.0f}")
        c3.metric("Termahal", f"Rp {stats['max_price']:,.0f}")
        c4.metric("Jarak", f"{stats['distance_km']:,.0f} km")
        c5.metric("Waktu Tempuh", f"{stats['flight_time_hour']:.1f} jam")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Tren Harga Harian — {selected_airport}**")
            trend = route_df.groupby("depart_date")["best_price"].mean().reset_index()
            fig = px.line(trend, x="depart_date", y="best_price",
                           labels={"depart_date": "Tanggal Keberangkatan", "best_price": "Rata-rata Harga (IDR)"})
            fig.update_traces(line_color="#1E88E5")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown(f"**Harga per Hari Keberangkatan — {selected_airport}**")
            dow = route_df.groupby("depart_day_name")["best_price"].mean().reindex(DAY_ORDER).reset_index()
            cheapest_day = dow.loc[dow["best_price"].idxmin(), "depart_day_name"]
            fig = go.Figure(go.Bar(
                x=dow["depart_day_name"], y=dow["best_price"],
                marker_color=["#4CAF50" if d == cheapest_day else "#90A4AE" for d in dow["depart_day_name"]],
            ))
            fig.update_layout(xaxis_title="Hari", yaxis_title="Rata-rata Harga (IDR)")
            st.plotly_chart(fig, use_container_width=True)
            st.success(f"Hari termurah rata-rata untuk terbang ke **{selected_airport}** adalah **{cheapest_day}**.")

        st.markdown(f"**Hubungan Lead Time vs Harga — {selected_airport}**")
        lead_route = route_df.groupby("lead_days")["best_price"].mean().reset_index()
        fig = px.area(lead_route, x="lead_days", y="best_price", color_discrete_sequence=["#FF5722"],
                       labels={"lead_days": "Lead Time (hari)", "best_price": "Rata-rata Harga (IDR)"})
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📋 Data mentah untuk rute ini"):
            st.dataframe(
                route_df[["depart_date", "extract_timestamp", "best_price", "lead_days", "depart_day_name"]]
                .sort_values("depart_date"),
                use_container_width=True,
            )

    st.divider()
    st.subheader("Tabel Ringkasan Semua Rute")
    st.dataframe(
        route_summary.sort_values("avg_price").style.format({
            "avg_price": "Rp {:,.0f}", "std_price": "Rp {:,.0f}", "min_price": "Rp {:,.0f}",
            "max_price": "Rp {:,.0f}", "distance_km": "{:,.0f} km", "flight_time_hour": "{:.1f} jam",
        }),
        use_container_width=True,
    )

# ========================================================================================
# TAB 4 — KORELASI
# ========================================================================================
with tabs[3]:
    st.subheader("Matriks Korelasi Pearson")
    corr_cols = ["best_price", "distance_km", "flight_time_hour", "dom_price_idr_per_liter", "lead_days"]
    corr_cols = [c for c in corr_cols if c in df_f.columns]
    corr = df_f[corr_cols].corr(method="pearson")
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Nilai mendekati +1/-1 menunjukkan korelasi kuat. `distance_km` dan `flight_time_hour` "
        "biasanya berkorelasi paling kuat dengan `best_price`."
    )

# ========================================================================================
# TAB 5 — PERFORMA MODEL
# ========================================================================================
with tabs[4]:
    st.subheader("Perbandingan Model Prediksi Harga")
    st.caption("Model dilatih ulang di sini menggunakan scikit-learn (padanan dari pipeline PySpark di notebook asli).")

    if st.button("Latih / Latih Ulang Model", type="primary"):
        train_models.clear()

    with st.spinner("Melatih model Linear Regression & Random Forest..."):
        results_df, best_name, test_result, best_pipe = train_models(df)  # dilatih dari data penuh, bukan hasil filter

    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.markdown("**Tabel Perbandingan**")
        st.dataframe(
            results_df.style.format({"RMSE": "{:,.0f}", "MAE": "{:,.0f}", "R2": "{:.4f}"}),
            use_container_width=True,
        )
        st.success(f"Model terbaik: **{best_name}**")
    with col2:
        fig = go.Figure()
        for metric in ["RMSE", "MAE"]:
            fig.add_bar(name=metric, x=results_df["Model"], y=results_df[metric])
        fig.update_layout(barmode="group", yaxis_title="Nilai Error (IDR)", title="RMSE & MAE per Model")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Actual vs. Predicted ({best_name})**")
        fig = px.scatter(
            test_result, x="best_price", y="prediction", opacity=0.4,
            labels={"best_price": "Harga Aktual (IDR)", "prediction": "Harga Prediksi (IDR)"},
        )
        max_val = max(test_result["best_price"].max(), test_result["prediction"].max())
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines",
                                  line=dict(color="red", dash="dash"), name="Prediksi Sempurna"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Error (RMSE) per Bandara Tujuan**")
        err_by_dest = test_result.groupby("destination").agg(
            RMSE=("sq_error", lambda x: x.mean() ** 0.5),
            MAE=("abs_error", "mean"),
        ).reset_index().sort_values("RMSE", ascending=True)
        fig = px.bar(
            err_by_dest, x=["RMSE", "MAE"], y="destination", orientation="h", barmode="group",
            labels={"value": "Nilai Error (IDR)", "destination": "Bandara Tujuan", "variable": "Metrik"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("📉 Actual vs Predicted dari Waktu ke Waktu (per Rute)")
    model_route = st.selectbox(
        "Pilih bandara tujuan", options=sorted(test_result["destination"].unique().tolist()), key="model_route",
    )
    route_pred = test_result[test_result["destination"] == model_route].groupby("depart_date").agg(
        Aktual=("best_price", "mean"), Prediksi=("prediction", "mean")
    ).reset_index().sort_values("depart_date")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=route_pred["depart_date"], y=route_pred["Aktual"], name="Harga Aktual",
                              mode="lines+markers", line=dict(color="#E53935")))
    fig.add_trace(go.Scatter(x=route_pred["depart_date"], y=route_pred["Prediksi"], name="Harga Prediksi",
                              mode="lines+markers", line=dict(color="#1E88E5", dash="dash")))
    fig.update_layout(xaxis_title="Tanggal Keberangkatan", yaxis_title="Harga (IDR)")
    st.plotly_chart(fig, use_container_width=True)

# ========================================================================================
# TAB 6 — PREDIKSI HARGA
# ========================================================================================
with tabs[5]:
    st.subheader("Prediksi Harga Tiket Pesawat")
    st.caption("Gunakan model Machine Learning terbaik untuk memprediksi harga tiket pesawat termurah (best price) berdasarkan input Anda.")

    # Train model to get best_pipe
    with st.spinner("Menyiapkan model..."):
        _, best_model_name, _, best_pipe = train_models(df)

    st.success(f"Model aktif: **{best_model_name}**")

    # Form input
    col1, col2 = st.columns(2)
    # Build IATA -> City name mapping dictionary
    iata_to_city = df_pertamina_raw.dropna(subset=["iata_code", "city"]).groupby("iata_code")["city"].first().to_dict()

    # Form input
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Detail Penerbangan")
        origin_city = st.text_input("Kota Keberangkatan", value="Jakarta (CGK)", disabled=True)
        
        # Format options as City (IATA)
        dest_options = []
        for code in all_destinations:
            city_name = iata_to_city.get(code, code)
            if city_name == code:
                dest_options.append(code)
            else:
                dest_options.append(f"{city_name} ({code})")
                
        selected_option = st.selectbox("Kota/Bandara Tujuan", options=dest_options, key="pred_dest")
        
        # Extract IATA code from the selected option
        import re
        match = re.search(r'\((.*?)\)', selected_option)
        selected_dest = match.group(1) if match else selected_option
        
        # Date inputs
        depart_date = st.date_input("Tanggal Keberangkatan", value=pd.Timestamp.today().date() + pd.Timedelta(days=7), key="pred_dep")
        purchase_date = pd.Timestamp.today().date()

    # Get distance and flight time
    dist_row = df_distances_raw[df_distances_raw["airport_to"] == selected_dest]
    if not dist_row.empty:
        dist_km = float(dist_row.iloc[0]["distance_km"])
        flight_time = float(dist_row.iloc[0]["flight_time_hour"])
    else:
        dist_km = 0.0
        flight_time = 0.0

    # Get avtur price
    df_pertamina_avtur = df_pertamina_raw[df_pertamina_raw["product_type"] == "Avtur"].copy()
    df_pertamina_avtur["dom_price_idr_per_liter"] = pd.to_numeric(df_pertamina_avtur["dom_price_idr_per_liter"], errors="coerce")
    
    dep_year = depart_date.year
    dep_month = depart_date.month
    dep_day = depart_date.day

    avtur_row = df_pertamina_avtur[
        (df_pertamina_avtur["iata_code"] == selected_dest) &
        (df_pertamina_avtur["year"] == dep_year) &
        (df_pertamina_avtur["month"] == dep_month) &
        (df_pertamina_avtur["start_day"] <= dep_day) &
        (df_pertamina_avtur["end_day"] >= dep_day)
    ]
    if not avtur_row.empty:
        avtur_price = float(avtur_row.iloc[0]["dom_price_idr_per_liter"])
    else:
        # Fallback to average avtur price for this destination
        avg_row = df_pertamina_avtur[df_pertamina_avtur["iata_code"] == selected_dest]
        if not avg_row.empty:
            avtur_price = float(avg_row["dom_price_idr_per_liter"].mean())
        else:
            avtur_price = float(df_pertamina_avtur["dom_price_idr_per_liter"].mean())

    # Perform feature extraction
    lead_days = (depart_date - purchase_date).days
    depart_month = depart_date.month
    depart_dow = depart_date.weekday() # 0 = Senin, 6 = Minggu
    depart_day_of_month = depart_date.day
    is_weekend = 1 if depart_dow in [5, 6] else 0

    with col2:
        st.markdown("### Parameter Fitur yang Diekstraksi")
        st.write(f"- **Jarak Rute:** {dist_km:,.1f} km")
        st.write(f"- **Waktu Tempuh:** {flight_time:.1f} jam")
        st.write(f"- **Lead Time (Pemesanan):** {lead_days} hari")
        st.write(f"- **Harga Avtur di Tujuan:** Rp {avtur_price:,.0f} / liter")
        st.write(f"- **Hari Keberangkatan:** {DAY_LABELS[depart_dow]} (Weekend: {'Ya' if is_weekend else 'Tidak'})")
        
        # Validation
        if lead_days < 0:
            st.error("Tanggal keberangkatan tidak boleh sebelum tanggal pembelian tiket!")
        else:
            # Predict button
            if st.button("Prediksi Harga Tiket", type="primary", use_container_width=True):
                # Prepare input DataFrame matching training columns
                input_df = pd.DataFrame([{
                    "lead_days": lead_days,
                    "distance_km": dist_km,
                    "flight_time_hour": flight_time,
                    "dom_price_idr_per_liter": avtur_price,
                    "depart_month": depart_month,
                    "depart_dow": depart_dow,
                    "depart_day_of_month": depart_day_of_month,
                    "is_weekend": is_weekend,
                    "destination": selected_dest
                }])
                
                predicted_price = best_pipe.predict(input_df)[0]
                
                st.divider()
                st.markdown("#### Hasil Prediksi Harga Tiket Termurah:")
                st.subheader(f"Rp {predicted_price:,.0f}")
                st.caption(f"Hasil di atas merupakan estimasi harga terbaik (termurah) menggunakan model {best_model_name}.")

# --------------------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------------------
st.divider()
st.caption(
    f"Data setelah cleaning: {meta['rows_after_cleaning']:,} baris "
    f"(dibuang {meta['rows_before_cleaning'] - meta['rows_after_cleaning']:,} baris null/duplikat) · "
    f"Baris setelah join akhir: {meta['rows_joined']:,}"
)
