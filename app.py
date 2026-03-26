
import io
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AOP Planner Dashboard", layout="wide")

DEFAULT_FILE = Path(__file__).parent / "DAAOP.csv"
MONTH_FORMAT = "%b-%Y"


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        raw = pd.read_csv(DEFAULT_FILE)

    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[raw["Program Name"].notna()].copy()
    raw = raw[raw["Program Name"].astype(str).str.strip().ne("")].copy()

    id_cols = [
        "Sr. No.","Institute","Sales Vertical","Vertical Abv","Category","Cluster Code","Type",
        "Program Name","SFDC Code","SSD (T)","SED (T)","AO (T)","Fees","Inside sales Target",
        "#","Inside Sales SM","Inside Sales TL",
    ]
    summary_cols = [
        "TT Target","AOP Target","AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27",
    ]

    def is_month_col(col: str) -> bool:
        base = re.sub(r"\.(1|2)$", "", str(col))
        dt = pd.to_datetime(base, errors="coerce")
        return not pd.isna(dt)

    keep_cols = [c for c in raw.columns if c in id_cols + summary_cols or is_month_col(c)]
    raw = raw[keep_cols].copy()

    def classify_month_col(col: str) -> tuple[str, str]:
        col = str(col)
        if col.endswith(".1"):
            return col[:-2], "apps"
        if col.endswith(".2"):
            return col[:-2], "gsv"
        return col, "enrol"

    date_cols_enrol, date_cols_apps, date_cols_gsv = [], [], []
    for c in raw.columns:
        if is_month_col(c):
            _, block = classify_month_col(c)
            if block == "enrol":
                date_cols_enrol.append(c)
            elif block == "apps":
                date_cols_apps.append(c)
            else:
                date_cols_gsv.append(c)

    numeric_cols = [
        "Fees","Inside sales Target","TT Target","AOP Target","AOP GSV","A2E %",
        "TT App Target","AOP Apps","Total GSV Till March 27",
    ] + date_cols_enrol + date_cols_apps + date_cols_gsv

    for c in numeric_cols:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

    for c in ["SSD (T)", "SED (T)", "AO (T)"]:
        if c in raw.columns:
            raw[c] = pd.to_datetime(raw[c], errors="coerce")

    def derive_base_program(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        if code and code.lower() != "nan":
            base = re.sub(r"([_-])\d{1,3}$", "", code)
            return base if base != code else code
        if program and program.lower() != "nan":
            tokens = program.split()
            if tokens and re.fullmatch(r"\d{1,3}(st|nd|rd|th)?", tokens[-1].lower()):
                return " ".join(tokens[:-1]).strip()
            return program
        return "Unknown"

    def derive_batch_number(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        m = re.search(r"([_-])(\d{1,3})$", code)
        if m:
            return m.group(2)
        tokens = program.split()
        if tokens:
            m2 = re.fullmatch(r"(\d{1,3})(st|nd|rd|th)?", tokens[-1].lower())
            if m2:
                return m2.group(1)
        return ""

    raw["Base Program"] = raw.apply(derive_base_program, axis=1)
    raw["Batch No"] = raw.apply(derive_batch_number, axis=1)

    batch_counts = raw.groupby("Base Program", as_index=False).agg(
        No_of_Batches=("SFDC Code", lambda s: pd.Series(s.astype(str).str.strip()).replace("nan", np.nan).nunique())
    )
    raw = raw.merge(batch_counts, on="Base Program", how="left")

    raw["Sales Window Days"] = (raw["SED (T)"] - raw["SSD (T)"]).dt.days + 1
    raw["Sales Window Days"] = raw["Sales Window Days"].where(raw["Sales Window Days"] > 0)
    raw["SSD to AO Gap"] = (raw["AO (T)"] - raw["SSD (T)"]).dt.days
    raw["SED to AO Gap"] = (raw["AO (T)"] - raw["SED (T)"]).dt.days
    raw["Likely Enrollments per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Target"] / raw["Sales Window Days"], np.nan)
    raw["Likely Applications per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Apps"] / raw["Sales Window Days"], np.nan)
    raw["Likely GSV per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP GSV"] / raw["Sales Window Days"], np.nan)
    raw["Target Intensity"] = np.select(
        [
            raw["Likely Enrollments per Day"] >= 2,
            raw["Likely Enrollments per Day"] >= 1,
            raw["Likely Enrollments per Day"] >= 0.5,
        ],
        ["Very High", "High", "Medium"],
        default="Low",
    )
    raw["SSD Month"] = raw["SSD (T)"].dt.to_period("M").astype(str)
    raw["SED Month"] = raw["SED (T)"].dt.to_period("M").astype(str)

    def melt_block(cols: List[str], value_name: str) -> pd.DataFrame:
        idv = [c for c in id_cols + summary_cols + ["Base Program", "Batch No", "No_of_Batches"] if c in raw.columns]
        df2 = raw[idv + cols].copy()
        long_df = df2.melt(id_vars=idv, value_vars=cols, var_name="MonthRaw", value_name=value_name)
        long_df["MonthBase"] = long_df["MonthRaw"].astype(str).str.replace(r"\.(1|2)$", "", regex=True)
        long_df["Month"] = pd.to_datetime(long_df["MonthBase"], errors="coerce")
        long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce").fillna(0)
        return long_df.drop(columns=["MonthRaw", "MonthBase"])

    enrol_long = melt_block(date_cols_enrol, "Enrollments")
    apps_long = melt_block(date_cols_apps, "Applications")
    gsv_long = melt_block(date_cols_gsv, "GSV_Cr")

    join_keys = ["Program Name", "SFDC Code", "Base Program", "Batch No", "No_of_Batches", "Month"]
    combined = enrol_long.merge(apps_long[join_keys + ["Applications"]], on=join_keys, how="left").merge(
        gsv_long[join_keys + ["GSV_Cr"]], on=join_keys, how="left"
    )
    combined["Applications"] = combined["Applications"].fillna(0)
    combined["GSV_Cr"] = combined["GSV_Cr"].fillna(0)
    combined = combined[combined["Month"].notna()].copy()
    combined["MonthLabel"] = combined["Month"].dt.strftime(MONTH_FORMAT)

    return {"raw": raw, "combined": combined, "source_name": source_name}


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters / Drawer")
    institute = st.sidebar.multiselect("Institute", sorted(df["Institute"].dropna().astype(str).unique().tolist()))
    category = st.sidebar.multiselect("Category", sorted(df["Category"].dropna().astype(str).unique().tolist()))
    vertical = st.sidebar.multiselect("Sales Vertical", sorted(df["Sales Vertical"].dropna().astype(str).unique().tolist()))
    sm = st.sidebar.multiselect("Inside Sales SM", sorted(df["Inside Sales SM"].dropna().astype(str).unique().tolist()))
    tl = st.sidebar.multiselect("Inside Sales TL", sorted(df["Inside Sales TL"].dropna().astype(str).unique().tolist()))
    base_program = st.sidebar.multiselect("Base Program", sorted(df["Base Program"].dropna().astype(str).unique().tolist()))

    min_month = df["Month"].min()
    max_month = df["Month"].max()
    month_range = st.sidebar.slider(
        "Month Range",
        min_value=min_month.to_pydatetime(),
        max_value=max_month.to_pydatetime(),
        value=(min_month.to_pydatetime(), max_month.to_pydatetime()),
        format="MMM YYYY",
    )

    filtered = df.copy()
    if institute:
        filtered = filtered[filtered["Institute"].isin(institute)]
    if category:
        filtered = filtered[filtered["Category"].isin(category)]
    if vertical:
        filtered = filtered[filtered["Sales Vertical"].isin(vertical)]
    if sm:
        filtered = filtered[filtered["Inside Sales SM"].isin(sm)]
    if tl:
        filtered = filtered[filtered["Inside Sales TL"].isin(tl)]
    if base_program:
        filtered = filtered[filtered["Base Program"].isin(base_program)]

    start_month, end_month = pd.to_datetime(month_range[0]), pd.to_datetime(month_range[1])
    filtered = filtered[(filtered["Month"] >= start_month) & (filtered["Month"] <= end_month)]

    st.sidebar.caption(f"Filtered rows: {len(filtered):,}")
    st.sidebar.caption(f"Base programs: {filtered['Base Program'].astype(str).nunique():,}")
    st.sidebar.caption(f"Batches: {filtered['SFDC Code'].astype(str).nunique():,}")
    return filtered


def format_int(x):
    return f"{x:,.0f}"

def format_cr(x):
    return f"₹ {x:,.2f} Cr"

def safe_first(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan

def safe_timeline(df: pd.DataFrame, start_col: str, end_col: str, y_col: str, color_col: str, title: str, hover_cols=None):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    needed = [start_col, end_col, y_col, color_col]
    if hover_cols:
        needed.extend([c for c in hover_cols if c in plot_df.columns])
    needed = [c for c in needed if c in plot_df.columns]
    plot_df = plot_df[needed].copy()
    plot_df[start_col] = pd.to_datetime(plot_df[start_col], errors="coerce")
    plot_df[end_col] = pd.to_datetime(plot_df[end_col], errors="coerce")
    plot_df = plot_df[plot_df[start_col].notna() & plot_df[end_col].notna()].copy()
    plot_df = plot_df[plot_df[end_col] >= plot_df[start_col]].copy()
    if plot_df.empty:
        return None
    plot_df[y_col] = plot_df[y_col].astype(str)

    colors = {
        "Very High": "#d62728",
        "High": "#ff7f0e",
        "Medium": "#1f77b4",
        "Low": "#2ca02c",
    }

    fig = go.Figure()
    shown = set()
    for _, row in plot_df.iterrows():
        val = str(row[color_col])
        row_color = colors.get(val, "#636efa")
        hover_text = ""
        for c in (hover_cols or []):
            if c in plot_df.columns:
                hover_text += f"{c}: {row[c]}<br>"
        fig.add_trace(
            go.Scatter(
                x=[row[start_col], row[end_col]],
                y=[row[y_col], row[y_col]],
                mode="lines",
                line=dict(width=14, color=row_color),
                hovertemplate=hover_text + "<extra></extra>",
                name=val,
                showlegend=val not in shown,
            )
        )
        shown.add(val)
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="", height=max(450, min(1200, 28 * len(plot_df))))
    fig.update_yaxes(autorange="reversed")
    return fig

def build_month_status_table(df: pd.DataFrame, month_start: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    month_start = pd.Timestamp(month_start).normalize().replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(1)
    scope = df.copy()
    scope["SSD (T)"] = pd.to_datetime(scope["SSD (T)"], errors="coerce")
    scope["SED (T)"] = pd.to_datetime(scope["SED (T)"], errors="coerce")
    scope = scope[scope["SSD (T)"].notna() & scope["SED (T)"].notna()].copy()
    if scope.empty:
        return pd.DataFrame()

    scope["Status in Selected Month"] = np.select(
        [
            scope["SSD (T)"].between(month_start, month_end),
            (scope["SSD (T)"] < month_start) & (scope["SED (T)"] >= month_start),
        ],
        ["New Start", "Already Running"],
        default="Outside Selected Month",
    )
    scope = scope[scope["Status in Selected Month"] != "Outside Selected Month"].copy()
    return scope


def build_summary(filtered: pd.DataFrame, raw: pd.DataFrame, view_mode: str, family_choice=None):
    if view_mode == "Overall":
        summary = filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = "Program Summary"
    elif view_mode == "Unique Program":
        summary = filtered.groupby(
            ["Base Program","No_of_Batches","Institute","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw.groupby(["Base Program","No_of_Batches"], as_index=False).agg(
            Fees=("Fees", "mean"),
            **{
                "Inside sales Target": ("Inside sales Target", "sum"),
                "TT Target": ("TT Target", "sum"),
                "AOP Target": ("AOP Target", "sum"),
                "AOP GSV": ("AOP GSV", "sum"),
                "TT App Target": ("TT App Target", "sum"),
                "AOP Apps": ("AOP Apps", "sum"),
                "Total GSV Till March 27": ("Total GSV Till March 27", "sum"),
                "SSD (T)": ("SSD (T)", "min"),
                "SED (T)": ("SED (T)", "max"),
                "AO (T)": ("AO (T)", "max"),
                "Program Name": ("Program Name", safe_first),
            },
        )
        summary = summary.merge(meta, on=["Base Program","No_of_Batches"], how="left")
        summary["A2E %"] = np.where(summary["Applications"] > 0, summary["Enrollments"] / summary["Applications"], np.nan)
        label = "Unique Program Summary"
    else:
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        chosen_family = family_choice or (family_options[0] if family_options else None)
        family_filtered = filtered[filtered["Base Program"].astype(str) == str(chosen_family)].copy()
        summary = family_filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = f"Program Family Summary: {chosen_family}"
    return summary.sort_values(["GSV_Cr","Enrollments"], ascending=[False, False]), label


st.title("AOP Planner Dashboard")
uploaded = st.file_uploader("Upload AOP file", type=["csv", "xlsx"])
book = load_data(uploaded.getvalue(), uploaded.name) if uploaded is not None else load_data()
combined = book["combined"].copy()
raw = book["raw"].copy()
source_name = book["source_name"]
filtered = apply_filters(combined)
filtered_raw = raw[raw["SFDC Code"].isin(filtered["SFDC Code"].dropna().unique())].copy()

st.sidebar.markdown("---")
st.sidebar.caption(f"Source: {source_name}")

tab1, tab2, tab3 = st.tabs(["Summary", "Inside Sales SM", "Prog. Dates Analysis"])

with tab1:
    st.subheader("Summary")
    view_mode = st.radio("Program View", ["Overall", "Unique Program", "Program Family"], horizontal=True)
    family_choice = None
    if view_mode == "Program Family":
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        if family_options:
            family_choice = st.selectbox("Choose Base Program Family", family_options)
        else:
            st.warning("No program family available under selected filters.")

    display_scope = filtered.copy()
    if view_mode == "Program Family" and family_choice:
        display_scope = display_scope[display_scope["Base Program"].astype(str) == family_choice].copy()

    program_count = display_scope["SFDC Code"].astype(str).nunique() if view_mode != "Unique Program" else display_scope["Base Program"].astype(str).nunique()
    unique_count = display_scope["Base Program"].astype(str).nunique()
    batch_count = display_scope["SFDC Code"].astype(str).nunique()
    total_batch_families = display_scope[["Base Program","No_of_Batches"]].drop_duplicates()["No_of_Batches"].sum()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Programs", format_int(program_count))
    k2.metric("Base Programs", format_int(unique_count))
    k3.metric("Batches", format_int(batch_count))
    k4.metric("Enrollments", format_int(display_scope["Enrollments"].sum()))
    k5.metric("Applications", format_int(display_scope["Applications"].sum()))
    conv = (display_scope["Enrollments"].sum() / display_scope["Applications"].sum()) if display_scope["Applications"].sum() else np.nan
    k6.metric("Actual A2E", "-" if pd.isna(conv) else f"{conv:.1%}")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("GSV", format_cr(display_scope["GSV_Cr"].sum()))
    with g2:
        avg_fee = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())]["Fees"].mean()
        st.metric("Avg Fees", "-" if pd.isna(avg_fee) else f"₹ {avg_fee:,.0f}")
    with g3:
        st.metric("Total Batch Count", format_int(total_batch_families))

    monthly = display_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
    monthly["MonthLabel"] = monthly["Month"].dt.strftime(MONTH_FORMAT)
    st.plotly_chart(px.bar(monthly, x="MonthLabel", y="Enrollments", title="Monthly Enrollment Target"), use_container_width=True)
    st.plotly_chart(px.line(monthly, x="MonthLabel", y="Applications", markers=True, title="Monthly Application Requirement"), use_container_width=True)
    st.plotly_chart(px.area(monthly, x="MonthLabel", y="GSV_Cr", title="Monthly GSV (Cr)"), use_container_width=True)

    # --- Derived Metrics (ARPU & Efficiency) ---
    st.markdown("### Derived Metrics (ARPU & Efficiency)")

    total_enr = display_scope["Enrollments"].sum()
    total_apps = display_scope["Applications"].sum()
    total_gsv = display_scope["GSV_Cr"].sum()

    arpu = (total_gsv * 10000000 / total_enr) if total_enr > 0 else 0
    app_per_enr = (total_apps / total_enr) if total_enr > 0 else 0
    gsv_per_app = (total_gsv / total_apps) if total_apps > 0 else 0

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("ARPU (₹)", f"{arpu:,.0f}")
    d2.metric("Applications per Enrollment", f"{app_per_enr:.2f}")
    d3.metric("GSV per Application (Cr)", f"{gsv_per_app:.2f}")
    d4.metric("Conversion Efficiency (A2E)", "-" if total_apps==0 else f"{(total_enr/total_apps):.1%}")

    # ARPU by segment
    st.markdown("### ARPU by dimension")
    arpu_df = display_scope.groupby("Base Program", as_index=False).agg(
        Enrollments=("Enrollments","sum"),
        GSV_Cr=("GSV_Cr","sum")
    )
    arpu_df["ARPU"] = (arpu_df["GSV_Cr"]*10000000 / arpu_df["Enrollments"].replace(0,1))

    arpu_df = arpu_df.sort_values("ARPU", ascending=False).head(15)
    fig = px.bar(arpu_df, x="Base Program", y="ARPU", title="Top Programs by ARPU")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Additional analytics")
    a_left, a_mid, a_right = st.columns(3)

    with a_left:
        sm_mix = (
            display_scope.groupby("Inside Sales SM", as_index=False)[["Enrollments", "Applications", "GSV_Cr"]]
            .sum()
            .sort_values("GSV_Cr", ascending=False)
            .head(12)
        )
        if not sm_mix.empty:
            fig = px.bar(
                sm_mix,
                x="Inside Sales SM",
                y="GSV_Cr",
                title="Top SM contribution by GSV"
            )
            st.plotly_chart(fig, use_container_width=True)

    with a_mid:
        cat_mix = (
            display_scope.groupby("Category", as_index=False)[["Enrollments", "Applications", "GSV_Cr"]]
            .sum()
            .sort_values("GSV_Cr", ascending=False)
        )
        if not cat_mix.empty:
            fig = px.pie(
                cat_mix,
                names="Category",
                values="GSV_Cr",
                title="Category share by GSV"
            )
            st.plotly_chart(fig, use_container_width=True)

    with a_right:
        intensity_scope = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())].copy()
        intensity_scope = intensity_scope.dropna(subset=["Likely Enrollments per Day"])
        intensity_scope = intensity_scope.sort_values(
            ["Likely Enrollments per Day", "AOP GSV"],
            ascending=[False, False]
        ).head(12)
        if not intensity_scope.empty:
            fig = px.bar(
                intensity_scope,
                x="SFDC Code",
                y="Likely Enrollments per Day",
                color="Target Intensity",
                title="Top batches by enrollments/day"
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Risk and concentration view")
    r1, r2 = st.columns(2)

    with r1:
        institute_risk = (
            display_scope.groupby("Institute", as_index=False)[["Enrollments", "Applications", "GSV_Cr"]]
            .sum()
            .sort_values(["Enrollments", "GSV_Cr"], ascending=[False, False])
            .head(15)
        )
        if not institute_risk.empty:
            fig = px.scatter(
                institute_risk,
                x="Enrollments",
                y="GSV_Cr",
                size="Applications",
                color="Institute",
                hover_name="Institute",
                title="Institute scale vs value"
            )
            st.plotly_chart(fig, use_container_width=True)

    with r2:
        base_prog_risk = (
            display_scope.groupby("Base Program", as_index=False)[["Enrollments", "Applications", "GSV_Cr"]]
            .sum()
            .sort_values("GSV_Cr", ascending=False)
            .head(15)
        )
        if not base_prog_risk.empty:
            fig = px.bar(
                base_prog_risk,
                x="Base Program",
                y="Applications",
                color="GSV_Cr",
                title="Top base programs by application load"
            )
            st.plotly_chart(fig, use_container_width=True)

    summary, summary_label = build_summary(filtered, raw, view_mode, family_choice)
    st.subheader(summary_label)
    st.dataframe(summary, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Inside Sales SM")
    sm_summary = filtered.groupby("Inside Sales SM", as_index=False).agg(
        Programs=("Base Program", "nunique"),
        Batches=("SFDC Code", "nunique"),
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    )
    sm_summary["A2E"] = np.where(sm_summary["Applications"] > 0, sm_summary["Enrollments"] / sm_summary["Applications"], np.nan)
    sm_summary["ARPU"] = np.where(sm_summary["Enrollments"] > 0, (sm_summary["GSV_Cr"] * 10000000) / sm_summary["Enrollments"], np.nan)
    sm_summary["GSV per Batch"] = np.where(sm_summary["Batches"] > 0, sm_summary["GSV_Cr"] / sm_summary["Batches"], np.nan)
    sm_summary["Enrollments per Batch"] = np.where(sm_summary["Batches"] > 0, sm_summary["Enrollments"] / sm_summary["Batches"], np.nan)
    sm_summary = sm_summary.sort_values("GSV_Cr", ascending=False)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SMs in Scope", format_int(sm_summary["Inside Sales SM"].nunique()))
    k2.metric("Total Batches", format_int(sm_summary["Batches"].sum()))
    k3.metric("Avg ARPU (₹)", "-" if sm_summary["ARPU"].dropna().empty else f"{sm_summary['ARPU'].mean():,.0f}")
    k4.metric("Avg A2E", "-" if sm_summary["A2E"].dropna().empty else f"{sm_summary['A2E'].mean():.1%}")

    st.markdown("### SM contribution and efficiency")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            sm_summary.head(15),
            x="Inside Sales SM",
            y="GSV_Cr",
            title="Top SMs by GSV"
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(
            sm_summary.sort_values("A2E", ascending=False).head(15),
            x="Inside Sales SM",
            y="A2E",
            title="Top SMs by A2E"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### SM revenue quality")
    q1, q2 = st.columns(2)
    with q1:
        fig = px.bar(
            sm_summary.sort_values("ARPU", ascending=False).head(15),
            x="Inside Sales SM",
            y="ARPU",
            title="Top SMs by ARPU"
        )
        st.plotly_chart(fig, use_container_width=True)
    with q2:
        fig = px.scatter(
            sm_summary,
            x="Applications",
            y="GSV_Cr",
            size="Enrollments",
            color="Inside Sales SM",
            hover_name="Inside Sales SM",
            title="SM scale vs value"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### SM workload distribution")
    w1, w2 = st.columns(2)
    with w1:
        fig = px.bar(
            sm_summary.sort_values("GSV per Batch", ascending=False).head(15),
            x="Inside Sales SM",
            y="GSV per Batch",
            title="GSV per Batch by SM"
        )
        st.plotly_chart(fig, use_container_width=True)
    with w2:
        fig = px.bar(
            sm_summary.sort_values("Enrollments per Batch", ascending=False).head(15),
            x="Inside Sales SM",
            y="Enrollments per Batch",
            title="Enrollments per Batch by SM"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Monthly trend by SM")
    sm_month = filtered.groupby(["MonthLabel", "Inside Sales SM"], as_index=False).agg(
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    )
    trend_metric = st.selectbox("Choose monthly trend metric", ["Enrollments", "Applications", "GSV_Cr"], key="sm_trend_metric")
    top_sms = sm_summary["Inside Sales SM"].dropna().astype(str).head(8).tolist()
    sm_month_plot = sm_month[sm_month["Inside Sales SM"].astype(str).isin(top_sms)].copy()
    if not sm_month_plot.empty:
        fig = px.line(
            sm_month_plot,
            x="MonthLabel",
            y=trend_metric,
            color="Inside Sales SM",
            markers=True,
            title=f"Monthly {trend_metric} trend by SM"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Detailed SM table")
    st.dataframe(sm_summary, use_container_width=True, hide_index=True)

    st.markdown("### Deep dive by SM")
    sm_options = sm_summary["Inside Sales SM"].dropna().astype(str).tolist()
    if sm_options:
        chosen_sm = st.selectbox("Choose SM", sm_options, key="chosen_sm_detail")
        sm_detail_scope = filtered[filtered["Inside Sales SM"].astype(str) == chosen_sm].copy()

        d1, d2 = st.columns(2)
        with d1:
            base_programs = sm_detail_scope.groupby("Base Program", as_index=False).agg(
                Enrollments=("Enrollments", "sum"),
                Applications=("Applications", "sum"),
                GSV_Cr=("GSV_Cr", "sum"),
                Batches=("SFDC Code", "nunique"),
            ).sort_values("GSV_Cr", ascending=False).head(15)
            if not base_programs.empty:
                fig = px.bar(
                    base_programs,
                    x="Base Program",
                    y="GSV_Cr",
                    title=f"Top programs for {chosen_sm}"
                )
                st.plotly_chart(fig, use_container_width=True)
        with d2:
            institute_mix = sm_detail_scope.groupby("Institute", as_index=False).agg(
                Enrollments=("Enrollments", "sum"),
                GSV_Cr=("GSV_Cr", "sum"),
            ).sort_values("GSV_Cr", ascending=False)
            if not institute_mix.empty:
                fig = px.pie(
                    institute_mix,
                    names="Institute",
                    values="GSV_Cr",
                    title=f"Institute mix for {chosen_sm}"
                )
                st.plotly_chart(fig, use_container_width=True)

        st.dataframe(sm_detail_scope.sort_values(["Month", "GSV_Cr"], ascending=[True, False]), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Prog. Dates Analysis")

    st.markdown("**Color coding used in timeline**")
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.markdown(":green[Low] = less than 0.5 likely enrollments/day")
    cc2.markdown(":blue[Medium] = 0.5 to below 1 likely enrollments/day")
    cc3.markdown(":orange[High] = 1 to below 2 likely enrollments/day")
    cc4.markdown(":red[Very High] = 2 or more likely enrollments/day")

    prog_dates = filtered_raw.copy()
    prog_dates = prog_dates[prog_dates["SSD (T)"].notna() | prog_dates["SED (T)"].notna() | prog_dates["AO (T)"].notna()].copy()

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Programs in Scope", format_int(prog_dates["Base Program"].nunique()))
    a2.metric("Batches in Scope", format_int(prog_dates["SFDC Code"].nunique()))
    a3.metric("Avg Sales Window", "-" if prog_dates["Sales Window Days"].dropna().empty else f"{prog_dates['Sales Window Days'].mean():.1f} days")
    a4.metric("Avg Enroll / Day", "-" if prog_dates["Likely Enrollments per Day"].dropna().empty else f"{prog_dates['Likely Enrollments per Day'].mean():.2f}")

    st.markdown("### Timeline visibility")
    timeline_choice = st.radio("Timeline grouping", ["Program", "Institute", "Inside Sales SM"], horizontal=True)

    gantt_view = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    if timeline_choice == "Program":
        gantt_view["Timeline Label"] = gantt_view["SFDC Code"].astype(str)
    elif timeline_choice == "Institute":
        gantt_view["Timeline Label"] = gantt_view["Institute"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)
    else:
        gantt_view["Timeline Label"] = gantt_view["Inside Sales SM"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)

    fig = safe_timeline(
        gantt_view,
        start_col="SSD (T)",
        end_col="SED (T)",
        y_col="Timeline Label",
        color_col="Target Intensity",
        title="Sales Window Timeline (SSD to SED)",
        hover_cols=["Institute","Base Program","Inside Sales SM","Inside Sales TL","AOP Target","AOP Apps","Sales Window Days","Likely Enrollments per Day"]
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No valid SSD and SED dates available for timeline.")

    st.markdown("### New start vs already running by month")
    month_source = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    available_months = []
    if not month_source.empty:
        month_min = month_source["SSD (T)"].min().to_period("M")
        month_max = month_source["SED (T)"].max().to_period("M")
        available_months = [str(p) for p in pd.period_range(month_min, month_max, freq="M")]

    sel1, sel2 = st.columns([1,2])
    with sel1:
        selected_month = st.selectbox("Select month to check starting vs running batches", available_months)
    month_status_scope = pd.DataFrame()
    if selected_month:
        selected_month_start = pd.Period(selected_month, freq="M").to_timestamp()
        month_status_scope = build_month_status_table(month_source, selected_month_start)

    if not month_status_scope.empty:
        m1, m2, m3, m4 = st.columns(4)
        new_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "New Start"]["SFDC Code"].nunique()
        running_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "Already Running"]["SFDC Code"].nunique()
        m1.metric("New batch starts", format_int(new_cnt))
        m2.metric("Already running", format_int(running_cnt))
        m3.metric("Total active in month", format_int(month_status_scope["SFDC Code"].nunique()))
        m4.metric("AOP target in active month scope", format_int(month_status_scope["AOP Target"].sum()))

        status_summary = month_status_scope.groupby("Status in Selected Month", as_index=False).agg(
            Batches=("SFDC Code","nunique"),
            AOP_Target=("AOP Target","sum"),
            AOP_GSV=("AOP GSV","sum"),
        )
        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(
                px.bar(status_summary, x="Status in Selected Month", y="Batches", title=f"Batch count in {selected_month}"),
                use_container_width=True
            )
        with v2:
            st.plotly_chart(
                px.bar(status_summary, x="Status in Selected Month", y="AOP_Target", title=f"AOP target load in {selected_month}"),
                use_container_width=True
            )

        timeline_month = month_status_scope.copy()
        timeline_month["Month Status Label"] = timeline_month["SFDC Code"].astype(str) + " | " + timeline_month["Status in Selected Month"].astype(str)
        fig_month = safe_timeline(
            timeline_month,
            start_col="SSD (T)",
            end_col="SED (T)",
            y_col="Month Status Label",
            color_col="Status in Selected Month",
            title=f"Batch activity view for {selected_month}",
            hover_cols=["Program Name","Institute","Inside Sales SM","AOP Target","Sales Window Days","Likely Enrollments per Day"]
        )
        if fig_month is not None:
            status_colors = {"New Start": "#1f77b4", "Already Running": "#2ca02c"}
            for i, tr in enumerate(fig_month.data):
                if tr.name in status_colors:
                    fig_month.data[i].line.color = status_colors[tr.name]
            st.plotly_chart(fig_month, use_container_width=True)

        st.markdown(f"**Detailed active batch view for {selected_month}**")
        st.dataframe(
            month_status_scope[[
                "Status in Selected Month","Program Name","Institute","Inside Sales SM","Inside Sales TL","SFDC Code",
                "SSD (T)","SED (T)","AO (T)","AOP Target","AOP Apps","AOP GSV","Likely Enrollments per Day"
            ]].sort_values(["Status in Selected Month","SSD (T)","Program Name"]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No valid program dates found for the selected month.")

    st.markdown("### SSD / SED month visibility")
    month_scope = prog_dates.copy()
    ssd_options = sorted([m for m in month_scope["SSD Month"].dropna().unique().tolist() if m != "NaT"])
    sed_options = sorted([m for m in month_scope["SED Month"].dropna().unique().tolist() if m != "NaT"])

    ms1, ms2, ms3 = st.columns(3)
    with ms1:
        selected_ssd = st.multiselect("Select SSD month", ssd_options)
    with ms2:
        selected_sed = st.multiselect("Select SED month", sed_options)
    with ms3:
        outcome_view = st.selectbox("Outcome view", ["Program Name", "Institute", "Inside Sales SM"])

    month_filtered = month_scope.copy()
    if selected_ssd:
        month_filtered = month_filtered[month_filtered["SSD Month"].isin(selected_ssd)]
    if selected_sed:
        month_filtered = month_filtered[month_filtered["SED Month"].isin(selected_sed)]

    outcome_map = {"Program Name": "Program Name", "Institute": "Institute", "Inside Sales SM": "Inside Sales SM"}
    outcome_col = outcome_map[outcome_view]

    mf1, mf2, mf3, mf4 = st.columns(4)
    mf1.metric("Matched Batches", format_int(month_filtered["SFDC Code"].nunique()))
    mf2.metric("Matched Base Programs", format_int(month_filtered["Base Program"].nunique()))
    mf3.metric("Matched AOP Target", format_int(month_filtered["AOP Target"].sum()))
    mf4.metric("Matched AOP GSV", format_cr(month_filtered["AOP GSV"].sum()))

    visibility = month_filtered.groupby(outcome_col, as_index=False).agg(
        Batches=("SFDC Code", "nunique"),
        Base_Programs=("Base Program", "nunique"),
        AOP_Target=("AOP Target", "sum"),
        AOP_Apps=("AOP Apps", "sum"),
        AOP_GSV=("AOP GSV", "sum"),
        Avg_Sales_Window=("Sales Window Days", "mean"),
        Avg_Enroll_per_Day=("Likely Enrollments per Day", "mean"),
    ).sort_values(["AOP_GSV", "AOP_Target"], ascending=[False, False])

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(px.bar(visibility.head(20), x=outcome_col, y="AOP_GSV", title=f"{outcome_view} wise GSV for selected SSD/SED months"), use_container_width=True)
    with v2:
        st.plotly_chart(px.bar(visibility.head(20), x=outcome_col, y="AOP_Target", title=f"{outcome_view} wise AOP Target for selected SSD/SED months"), use_container_width=True)
    st.dataframe(visibility, use_container_width=True, hide_index=True)

    st.markdown("### Detailed program view")
    prog_options = sorted(prog_dates["Base Program"].dropna().astype(str).unique().tolist())
    if prog_options:
        prog_focus = st.selectbox("Choose Base Program for detailed date view", prog_options)
        prog_focus_scope = prog_dates[
            (prog_dates["Base Program"].astype(str) == prog_focus) &
            (prog_dates["SSD (T)"].notna()) &
            (prog_dates["SED (T)"].notna())
        ].copy().sort_values("SSD (T)")

        fig2 = safe_timeline(
            prog_focus_scope,
            start_col="SSD (T)",
            end_col="SED (T)",
            y_col="SFDC Code",
            color_col="Target Intensity",
            title=f"Batch Timeline - {prog_focus}",
            hover_cols=["Institute","Inside Sales SM","AOP Target","Likely Enrollments per Day","AO (T)"]
        )
        if fig2 is not None:
            left, right = st.columns(2)
            with left:
                st.plotly_chart(fig2, use_container_width=True)
            with right:
                st.plotly_chart(
                    px.bar(prog_focus_scope, x="SFDC Code", y="Likely Enrollments per Day", color="Target Intensity", title=f"Likely Enrollments per Day - {prog_focus}"),
                    use_container_width=True
                )
        else:
            st.info("No valid timeline rows available for the selected base program.")

        st.dataframe(
            prog_focus_scope[[
                "Institute","Program Name","SFDC Code","Inside Sales SM","Inside Sales TL",
                "SSD (T)","SED (T)","AO (T)","SSD Month","SED Month","Sales Window Days","AOP Target","AOP Apps","AOP GSV",
                "Likely Enrollments per Day","Likely Applications per Day","Likely GSV per Day","Target Intensity"
            ]],
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "Download program dates analysis",
        data=prog_dates.to_csv(index=False).encode("utf-8"),
        file_name="program_dates_analysis.csv",
        mime="text/csv"
    )

st.markdown("---")
st.markdown("Updated: added month-wise visibility for how many batches are new starts vs already running in the selected month.")
