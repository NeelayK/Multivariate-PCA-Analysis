import sqlite3
import warnings
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")
DB_PATH = "main_dataset.db"
FEATURE_COLS = ["NO2", "Forest_frac", "NDVI", "POP", "NTL",
                "Urban_frac", "AOD", "NDBI", "Rainfall"]

FEATURE_LABELS = {
    "NO2":         "NO₂ (Nitrogen Dioxide)",
    "LST":         "LST (Land Surface Temp, °C)",
    "AOD":         "AOD (Aerosol Optical Depth)",
    "NDVI":        "NDVI (Vegetation Index)",
    "NDBI":        "NDBI (Built-up Index)",
    "POP":         "Population Density",
    "NTL":         "Night-time Light",
    "Urban_frac":  "Urban Fraction",
    "Forest_frac": "Forest Fraction",
    "Rainfall":    "Rainfall (mm)",
}


def load_raw_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT
            d.state_name,
            t.year,
            f.NO2, f.LST, f.AOD, f.NDVI,
            f.POP, f.NTL, f.Urban_frac, f.Forest_frac, f.NDBI, f.Rainfall
        FROM fact_env f
        JOIN dim_state d ON f.state_id = d.state_id
        JOIN dim_time  t ON f.time_id  = t.time_id
        ORDER BY d.state_name, t.year
        """,
        conn,
    )
    conn.close()
    df["state_name"] = df["state_name"].str.title()
    return df


def _smart_cluster_labels(df: pd.DataFrame) -> dict:
    summary = df.groupby("Cluster")[["NO2", "NDVI", "Urban_frac"]].mean()
    hp = summary["NO2"].idxmax()
    gn = summary["NDVI"].idxmax()
    dv = [c for c in summary.index if c not in (hp, gn)][0]
    return {hp: "🔴 High-Pollution", gn: "🟢 Green / Low-Risk", dv: "🟡 Developing / Mid-Impact"}


def build_dataset() -> tuple[pd.DataFrame, PCA, StandardScaler]:
    df = load_raw_data()
    df = df.dropna(subset=FEATURE_COLS).copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLS])

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X_scaled)
    df["PC1"] = pcs[:, 0]
    df["PC2"] = pcs[:, 1]
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(df[["PC1", "PC2"]])
    cluster_map = _smart_cluster_labels(df)
    df["Regime"] = df["Cluster"].map(cluster_map)
    def minmax(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else s * 0

    health_positive = (
        0.30 * minmax(df["NDVI"])
        + 0.25 * minmax(df["Forest_frac"])
        + 0.15 * minmax(df["Rainfall"])
    )
    health_negative = (
        0.15 * minmax(df["NO2"])
        + 0.10 * minmax(df["AOD"])
        + 0.05 * minmax(df["Urban_frac"])
    )
    df["Health_Score"] = ((health_positive - health_negative) + 0.30) * 100
    df["Health_Score"] = df["Health_Score"].clip(0, 100)

    df = df.sort_values(["state_name", "year"])
    df["NO2_YoY_pct"] = df.groupby("state_name")["NO2"].pct_change() * 100

    return df, pca, scaler

df_global, pca_model, scaler_model = build_dataset()
ALL_YEARS  = sorted(df_global["year"].unique().tolist())
ALL_STATES = sorted(df_global["state_name"].unique().tolist())
MIN_YEAR, MAX_YEAR = ALL_YEARS[0], ALL_YEARS[-1]

def plot_pca_loadings() -> go.Figure:
    loadings = pd.DataFrame(
        pca_model.components_.T,
        columns=["PC1 (Urban-Pollution)", "PC2 (Infrastructure Density)"],
        index=FEATURE_COLS,
    )
    fig = px.imshow(
        loadings,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="PCA Variable Loadings — What each component 'sees'",
        labels={"color": "Loading"},
    )
    fig.update_layout(title_font_size=16)
    return fig


def plot_explained_variance() -> go.Figure:
    scaler_tmp = StandardScaler()
    X = scaler_tmp.fit_transform(df_global[FEATURE_COLS])
    pca_full = PCA(random_state=42).fit(X)

    explained = pca_full.explained_variance_ratio_ * 100
    cumulative = np.cumsum(explained)
    n = len(explained)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=[f"PC{i+1}" for i in range(n)], y=explained,
               name="Individual", marker_color="#4C78A8"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=[f"PC{i+1}" for i in range(n)], y=cumulative,
                   name="Cumulative %", mode="lines+markers",
                   line=dict(color="#F58518", width=2)),
        secondary_y=True,
    )
    fig.update_layout(
        title="Explained Variance per Principal Component",
        xaxis_title="Principal Component",
        legend=dict(x=0.6, y=0.4),
    )
    fig.update_yaxes(title_text="% Variance Explained", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", secondary_y=True, range=[0, 105])
    return fig


def plot_cluster_scatter(selected_year: int) -> go.Figure:
    df_yr = df_global[df_global["year"] == int(selected_year)].copy()
    fig = px.scatter(
        df_yr, x="PC1", y="PC2",
        color="Regime",
        hover_name="state_name",
        hover_data={
            "NO2": ":.2e", "Urban_frac": ":.3f",
            "Forest_frac": ":.3f", "Health_Score": ":.1f",
        },
        title=f"State Environmental Clusters — {selected_year}",
        labels={"PC1": "PC1: Urban-Pollution Axis",
                "PC2": "PC2: Infrastructure Density"},
        size=[14] * len(df_yr),
        color_discrete_map={
            "🔴 High-Pollution":      "#E45756",
            "🟢 Green / Low-Risk":    "#54A24B",
            "🟡 Developing / Mid-Impact": "#F58518",
        },
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.4)
    for _, row in df_yr.iterrows():
        fig.add_annotation(
            x=row["PC1"], y=row["PC2"],
            text=row["state_name"], showarrow=False,
            font=dict(size=8), yshift=10,
        )
    fig.update_layout(title_font_size=16, legend_title_text="Regime")
    return fig


def plot_state_trajectories(selected_states: list) -> go.Figure:
    """
    Draw each state's path through PCA space from 2019 → 2024.
    Drifting right/up means becoming more urban/polluted; left/down means greening.
    """
    if not selected_states:
        return go.Figure().update_layout(
            title="Select at least one state to begin.", template="plotly_white"
        )
    df_sel = (
        df_global[df_global["state_name"].isin(selected_states)]
        .sort_values(["state_name", "year"])
    )
    fig = px.line(
        df_sel, x="PC1", y="PC2",
        color="state_name", text="year",
        markers=True,
        title=f"Environmental Drift in PCA Space — {MIN_YEAR} to {MAX_YEAR}",
        labels={"PC1": "PC1: Urban-Pollution", "PC2": "PC2: Infrastructure Density"},
    )
    fig.update_traces(textposition="top right", textfont_size=9)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig.update_layout(title_font_size=16)
    return fig


def plot_time_series(selected_states: list, variable: str) -> go.Figure:
    """Line chart of the chosen variable over all years for the selected states."""
    if not selected_states or not variable:
        return go.Figure().update_layout(title="Select states and a variable.")

    df_sel = df_global[df_global["state_name"].isin(selected_states)].copy()
    df_sel = df_sel.sort_values("year")

    fig = px.line(
        df_sel, x="year", y=variable,
        color="state_name", markers=True,
        title=f"{FEATURE_LABELS.get(variable, variable)} — Year-over-Year Trend",
        labels={"year": "Year", variable: FEATURE_LABELS.get(variable, variable)},
    )
    fig.update_layout(title_font_size=16, xaxis=dict(dtick=1))
    return fig


def plot_no2_yoy_change(selected_year: int) -> go.Figure:
    df_yr = df_global[df_global["year"] == int(selected_year)].dropna(subset=["NO2_YoY_pct"])
    df_yr = df_yr.sort_values("NO2_YoY_pct")

    fig = px.bar(
        df_yr, x="NO2_YoY_pct", y="state_name",
        orientation="h",
        color="NO2_YoY_pct",
        color_continuous_scale="RdYlGn_r",
        title=f"NO₂ Year-over-Year Change (%) — {int(selected_year)-1}→{int(selected_year)}",
        labels={"NO2_YoY_pct": "YoY Change (%)", "state_name": "State"},
    )
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(title_font_size=16, height=700, showlegend=False)
    return fig


def plot_variable_distribution(variable: str) -> go.Figure:
    order = (
        df_global.groupby("state_name")[variable]
        .median()
        .sort_values()
        .index.tolist()
    )
    fig = px.box(
        df_global, x="state_name", y=variable,
        category_orders={"state_name": order},
        title=f"Distribution of {FEATURE_LABELS.get(variable, variable)} by State (2019–2024)",
        labels={"state_name": "State", variable: FEATURE_LABELS.get(variable, variable)},
        color="state_name",
    )
    fig.update_xaxes(tickangle=45)
    fig.update_layout(
        title_font_size=16, height=550,
        showlegend=False, xaxis_title="",
    )
    return fig


def plot_correlation_matrix() -> go.Figure:
    cols = FEATURE_COLS + ["LST"]
    corr = df_global[cols].corr()

    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Pearson Correlation Matrix — All Environmental Variables",
        labels={"color": "r"},
    )
    fig.update_layout(title_font_size=16, width=700, height=600)
    return fig


def plot_scatter_matrix(selected_vars: list) -> go.Figure:
    if len(selected_vars) < 2:
        return go.Figure().update_layout(title="Please select at least 2 variables.")

    fig = px.scatter_matrix(
        df_global, dimensions=selected_vars,
        color="Regime",
        hover_name="state_name",
        title="Scatter Matrix — Coloured by Environmental Regime",
        color_discrete_map={
            "🔴 High-Pollution":          "#E45756",
            "🟢 Green / Low-Risk":        "#54A24B",
            "🟡 Developing / Mid-Impact": "#F58518",
        },
    )
    fig.update_traces(diagonal_visible=False, marker_size=4)
    fig.update_layout(title_font_size=16, height=650)
    return fig

def plot_health_score_ranking(selected_year: int) -> go.Figure:
    df_yr = df_global[df_global["year"] == int(selected_year)].sort_values("Health_Score")
    fig = px.bar(
        df_yr, x="Health_Score", y="state_name",
        orientation="h",
        color="Health_Score",
        color_continuous_scale="RdYlGn",
        range_color=[0, 100],
        title=f"Environmental Health Score Ranking — {selected_year}",
        labels={"Health_Score": "Health Score (0–100)", "state_name": "State"},
        hover_data={"NDVI": ":.3f", "NO2": ":.2e", "Forest_frac": ":.3f"},
    )
    fig.add_vline(x=df_yr["Health_Score"].mean(), line_dash="dash",
                  line_color="navy", annotation_text="Mean",
                  annotation_position="top right")
    fig.update_layout(title_font_size=16, height=750, showlegend=False)
    return fig


def plot_health_score_trends(selected_states: list) -> go.Figure:
    if not selected_states:
        return go.Figure().update_layout(title="Select at least one state.")

    df_sel = df_global[df_global["state_name"].isin(selected_states)].sort_values("year")
    fig = px.line(
        df_sel, x="year", y="Health_Score",
        color="state_name", markers=True,
        title="Environmental Health Score — Trend Over Time",
        labels={"year": "Year", "Health_Score": "Health Score (0–100)"},
    )
    fig.add_hline(y=df_global["Health_Score"].mean(), line_dash="dot",
                  line_color="gray", annotation_text="All-India Mean",
                  annotation_position="bottom right")
    fig.update_layout(title_font_size=16, xaxis=dict(dtick=1))
    return fig


def plot_health_vs_gdp_proxy() -> go.Figure:

    df_latest = df_global[df_global["year"] == MAX_YEAR].copy()
    fig = px.scatter(
        df_latest, x="NTL", y="Health_Score",
        size="POP", color="Regime",
        hover_name="state_name",
        hover_data={"NO2": ":.2e", "NDVI": ":.3f", "POP": ":.2f"},
        title=f"Health Score vs Economic Activity (NTL proxy) — {MAX_YEAR}",
        labels={
            "NTL": "Night-time Light (Economic Activity Proxy)",
            "Health_Score": "Environmental Health Score (0–100)",
        },
        size_max=50,
        color_discrete_map={
            "🔴 High-Pollution":          "#E45756",
            "🟢 Green / Low-Risk":        "#54A24B",
            "🟡 Developing / Mid-Impact": "#F58518",
        },
    )
    fig.update_layout(title_font_size=16)
    return fig


def _fit_random_forest() -> tuple[pd.DataFrame, float]:

    rf_features = ["NO2", "Forest_frac", "NDVI", "POP", "NTL",
                   "Urban_frac", "AOD", "NDBI", "Rainfall"]
    X = df_global[rf_features]
    y = df_global["LST"]

    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    cv_r2 = cross_val_score(rf, X, y, cv=5, scoring="r2").mean()

    importances = pd.DataFrame({
        "Feature":    rf_features,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=True)

    return importances, round(cv_r2, 3)


def _fit_isolation_forest() -> pd.DataFrame:

    iso = IsolationForest(contamination=0.05, random_state=42)
    df_out = df_global.copy()
    df_out["Is_Anomaly"] = iso.fit_predict(df_out[["PC1", "PC2"]])
    df_out["Anomaly_Label"] = df_out["Is_Anomaly"].map({-1: "Anomaly", 1: "Normal"})
    return df_out


def plot_feature_importance() -> go.Figure:
    importances, cv_r2 = _fit_random_forest()
    fig = px.bar(
        importances, x="Importance", y="Feature",
        orientation="h",
        color="Importance", color_continuous_scale="Reds",
        title=f"What Drives Land Surface Temperature? (RF, CV R²={cv_r2})",
        labels={"Importance": "Relative Importance", "Feature": "Variable"},
    )
    fig.update_layout(title_font_size=16, showlegend=False)
    return fig


def plot_anomaly_detection() -> go.Figure:
    df_anom = _fit_isolation_forest()
    anomalies = df_anom[df_anom["Anomaly_Label"] == "Anomaly"]

    fig = px.scatter(
        df_anom, x="PC1", y="PC2",
        color="Anomaly_Label",
        hover_name="state_name",
        hover_data={"year": True, "NO2": ":.2e", "LST": ":.2f"},
        color_discrete_map={"Anomaly": "#E45756", "Normal": "#CCCCCC"},
        size=[12 if x == "Anomaly" else 6 for x in df_anom["Anomaly_Label"]],
        size_max=14,
        title="Multivariate Anomaly Detection — Isolation Forest (5% contamination)",
    )
    for _, row in anomalies.iterrows():
        fig.add_annotation(
            x=row["PC1"], y=row["PC2"],
            text=f"{row['state_name']} '{str(row['year'])[-2:]}",
            showarrow=True, arrowhead=2, arrowcolor="#E45756",
            ax=25, ay=-30, font=dict(size=9, color="#E45756"),
        )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.4)
    fig.update_layout(title_font_size=16, legend_title_text="Status")
    return fig


def plot_lst_vs_predictor(predictor: str) -> go.Figure:
    fig = px.scatter(
        df_global, x=predictor, y="LST",
        color="Regime", hover_name="state_name",
        hover_data={"year": True},
        trendline="ols",
        title=f"LST vs {FEATURE_LABELS.get(predictor, predictor)} — All States & Years",
        labels={
            predictor: FEATURE_LABELS.get(predictor, predictor),
            "LST": "Land Surface Temp (°C)",
        },
        color_discrete_map={
            "🔴 High-Pollution":          "#E45756",
            "🟢 Green / Low-Risk":        "#54A24B",
            "🟡 Developing / Mid-Impact": "#F58518",
        },
    )
    fig.update_layout(title_font_size=16)
    return fig


def compute_regime_transitions() -> pd.DataFrame:
    df_sorted = df_global.sort_values(["state_name", "year"]).copy()
    df_sorted["Prev_Regime"] = df_sorted.groupby("state_name")["Regime"].shift(1)
    df_sorted["Transitioned"] = df_sorted["Regime"] != df_sorted["Prev_Regime"]
    return df_sorted.dropna(subset=["Prev_Regime"])


def plot_regime_transitions() -> go.Figure:
    df_trans = compute_regime_transitions()
    changed = df_trans[df_trans["Transitioned"]].copy()
    changed["Transition"] = changed["Prev_Regime"] + " → " + changed["Regime"]

    summary = (
        changed.groupby(["year", "Transition"])
        .size()
        .reset_index(name="Count")
    )
    fig = px.bar(
        summary, x="year", y="Count", color="Transition",
        barmode="group",
        title="Regime Transitions Per Year — How Many States Changed Category?",
        labels={"year": "Year", "Count": "Number of States", "Transition": "Transition"},
    )
    fig.update_layout(title_font_size=16, xaxis=dict(dtick=1))
    return fig


def plot_regime_stability() -> go.Figure:
    df_sorted = df_global.sort_values(["state_name", "year"])
    fig = px.density_heatmap(
        df_sorted, x="year", y="state_name",
        z="Health_Score",
        color_continuous_scale="RdYlGn",
        title="Health Score Heatmap — All States × All Years",
        labels={"year": "Year", "state_name": "State", "Health_Score": "Health Score"},
    )
    fig.update_layout(title_font_size=16, height=750)
    return fig


DEFAULT_STATES = ["Delhi", "Kerala", "Punjab", "Bihar", "Maharashtra"]
_SCATTER_VARS  = ["NO2", "NDVI", "LST", "AOD", "Urban_frac", "Forest_frac", "Rainfall", "NTL"]

with gr.Blocks(theme=gr.themes.Soft(), title="India Environmental Dashboard") as app:

    gr.Markdown("# 🌍 India Environmental Regimes: Multi-Sensor Satellite Analytics")
    gr.Markdown(
        "Covers **34 Indian states × 6 years (2019–2024)** using satellite-derived data: "
        "NO₂, LST, NDVI, AOD, Night-time Light, Rainfall, and land-use fractions. "
        "Explore PCA clusters, time trends, health scores, anomalies, and regime shifts."
    )
    with gr.Tab("🔵 PCA & Cluster Analysis"):
        gr.Markdown("### Where do states fall in the pollution-vs-greenery space for each year?")
        year_slider_clust = gr.Slider(
            minimum=MIN_YEAR, maximum=MAX_YEAR, step=1,
            value=MAX_YEAR, label="Select Year",
        )
        cluster_plot = gr.Plot()
        year_slider_clust.change(plot_cluster_scatter, year_slider_clust, cluster_plot)

    with gr.Tab("🛤️ State Trajectories (Drift)"):
        gr.Markdown("### Track how states have moved through PCA space over time.")
        state_dd_traj = gr.Dropdown(
            choices=ALL_STATES, value=DEFAULT_STATES,
            multiselect=True, label="Select States",
        )
        traj_plot = gr.Plot()
        state_dd_traj.change(plot_state_trajectories, state_dd_traj, traj_plot)

    with gr.Tab("📐 PCA Core Analytics"):
        gr.Markdown("### Understand what each principal component represents.")
        with gr.Row():
            loadings_plot   = gr.Plot()
            var_explained   = gr.Plot()
    with gr.Tab("📈 Time Series Trends"):
        gr.Markdown("### How has any variable changed for specific states over the years?")
        with gr.Row():
            state_dd_ts = gr.Dropdown(
                choices=ALL_STATES, value=DEFAULT_STATES,
                multiselect=True, label="States",
            )
            var_dd_ts = gr.Dropdown(
                choices=list(FEATURE_LABELS.keys()), value="NO2", label="Variable",
            )
        ts_plot = gr.Plot()
        with gr.Row():
            gr.Markdown("#### Year-over-Year NO₂ Change (all states)")
        year_slider_yoy = gr.Slider(
            minimum=MIN_YEAR + 1, maximum=MAX_YEAR, step=1,
            value=MIN_YEAR + 1, label="Select Year for YoY NO₂ Change",
        )
        yoy_plot = gr.Plot()
        state_dd_ts.change(plot_time_series, [state_dd_ts, var_dd_ts], ts_plot)
        var_dd_ts.change(plot_time_series,   [state_dd_ts, var_dd_ts], ts_plot)
        year_slider_yoy.change(plot_no2_yoy_change, year_slider_yoy, yoy_plot)

    with gr.Tab("📦 Variable Distribution"):
        gr.Markdown("### Box plots showing each state's spread across all years.")
        var_dd_box = gr.Dropdown(
            choices=list(FEATURE_LABELS.keys()), value="LST", label="Variable",
        )
        box_plot = gr.Plot()
        var_dd_box.change(plot_variable_distribution, var_dd_box, box_plot)

    with gr.Tab("🔗 Correlation Analysis"):
        gr.Markdown("### Which variables move together and which trade off?")
        corr_plot = gr.Plot()
        gr.Markdown("#### Scatter Matrix — pick 2–5 variables to compare directly")
        scatter_var_dd = gr.Dropdown(
            choices=_SCATTER_VARS,
            value=["NO2", "NDVI", "LST", "Urban_frac"],
            multiselect=True, label="Variables for Scatter Matrix",
        )
        scatter_matrix_plot = gr.Plot()
        scatter_var_dd.change(plot_scatter_matrix, scatter_var_dd, scatter_matrix_plot)

    with gr.Tab("🏥 Health Score"):
        gr.Markdown(
            "### Composite index (0–100) built from NDVI, Forest cover, Rainfall "
            "(positive) and NO₂, AOD, Urban fraction (negative)."
        )
        year_slider_hs = gr.Slider(
            minimum=MIN_YEAR, maximum=MAX_YEAR, step=1,
            value=MAX_YEAR, label="Ranking Year",
        )
        hs_rank_plot = gr.Plot()
        year_slider_hs.change(plot_health_score_ranking, year_slider_hs, hs_rank_plot)
        gr.Markdown("#### Health Score Trends for Selected States")
        state_dd_hs = gr.Dropdown(
            choices=ALL_STATES, value=DEFAULT_STATES,
            multiselect=True, label="States",
        )
        hs_trend_plot = gr.Plot()
        hs_bubble_plot = gr.Plot()
        state_dd_hs.change(plot_health_score_trends, state_dd_hs, hs_trend_plot)

    with gr.Tab("🤖 ML Insights"):
        gr.Markdown(
            "### Random Forest identifies what drives temperature. "
            "Isolation Forest flags statistical outliers in PCA space."
        )
        with gr.Row():
            fi_plot   = gr.Plot()
            anom_plot = gr.Plot()
        gr.Markdown("#### Direct scatterplot: any variable vs Land Surface Temperature")
        pred_dd = gr.Dropdown(
            choices=[c for c in FEATURE_COLS if c != "LST"],
            value="NDVI", label="Predictor Variable",
        )
        lst_scatter = gr.Plot()
        pred_dd.change(plot_lst_vs_predictor, pred_dd, lst_scatter)

    with gr.Tab("🔄 Regime Transitions"):
        gr.Markdown(
            "### How many states switched environmental regime between consecutive years? "
            "And which states are most stable vs. most volatile?"
        )
        transition_plot = gr.Plot()
        stability_plot  = gr.Plot()

    app.load(fn=plot_cluster_scatter,     inputs=year_slider_clust,       outputs=cluster_plot)
    app.load(fn=plot_state_trajectories,  inputs=state_dd_traj,           outputs=traj_plot)
    app.load(fn=plot_pca_loadings,        inputs=None,                    outputs=loadings_plot)
    app.load(fn=plot_explained_variance,  inputs=None,                    outputs=var_explained)
    app.load(fn=plot_time_series,         inputs=[state_dd_ts, var_dd_ts],outputs=ts_plot)
    app.load(fn=plot_no2_yoy_change,      inputs=year_slider_yoy,         outputs=yoy_plot)
    app.load(fn=plot_variable_distribution, inputs=var_dd_box,            outputs=box_plot)
    app.load(fn=plot_correlation_matrix,  inputs=None,                    outputs=corr_plot)
    app.load(fn=plot_scatter_matrix,      inputs=scatter_var_dd,          outputs=scatter_matrix_plot)
    app.load(fn=plot_health_score_ranking,inputs=year_slider_hs,          outputs=hs_rank_plot)
    app.load(fn=plot_health_score_trends, inputs=state_dd_hs,             outputs=hs_trend_plot)
    app.load(fn=plot_health_vs_gdp_proxy, inputs=None,                    outputs=hs_bubble_plot)
    app.load(fn=plot_feature_importance,  inputs=None,                    outputs=fi_plot)
    app.load(fn=plot_anomaly_detection,   inputs=None,                    outputs=anom_plot)
    app.load(fn=plot_lst_vs_predictor,    inputs=pred_dd,                 outputs=lst_scatter)
    app.load(fn=plot_regime_transitions,  inputs=None,                    outputs=transition_plot)
    app.load(fn=plot_regime_stability,    inputs=None,                    outputs=stability_plot)


if __name__ == "__main__":
    app.launch()