"""Extremes page: storms (days with gusts of 100 km/h or more) and the strongest gusts recorded."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from meteo.i18n import fmt_date, plural
from meteo.wind import (
    MIN_COVERAGE,
    MIN_YEARS,
    MS_TO_KMH,
    STORM_KMH,
    gust_records,
    storm_series,
    storm_trends,
    storm_years,
)
from ui import (
    END,
    HEAT,
    START,
    chart,
    date_text,
    is_dark,
    is_narrow,
    listing,
    num,
    number,
    pct,
    pvalue,
    rejected_values,
    signed,
    styled,
    t,
    table,
)


@st.cache_data(show_spinner=False)
def _years():
    return storm_years(table("city_daily"), END)


@st.cache_data(show_spinner=False)
def _records():
    return gust_records(table("city_daily"))


def trend_columns(top: float) -> dict:
    """Columns of the storm-day trend table; the long text columns get room and the small numbers stay small (#146)."""
    return {"city": st.column_config.TextColumn(t("common.city"), width="medium"),
            "mean_days": st.column_config.NumberColumn(t("wind.col_days"), width="medium"),
            "line": st.column_config.LineChartColumn(t("wind.col_line"), y_min=0, y_max=top, width="small",
                                                     help=t("wind.col_line_help")),
            "trend": st.column_config.TextColumn(t("wind.col_trend"), width="medium"),
            "test": st.column_config.TextColumn("Mann-Kendall", width="medium", help=t("wind.col_test_help")),
            "first_year": st.column_config.NumberColumn(t("wind.col_from"), format="%d", width="small"),
            "n_years": st.column_config.NumberColumn(t("wind.col_years"), format="%d", width="small")}


def heat_layout(narrow: bool) -> dict:
    """Settings of the storm-day heatmap: on a phone the 8 decade columns are about 17 px wide, so the left margin
    shrinks, the cells show whole numbers in a small font, the colour bar lies under the chart and the decade labels
    lose their century (#169)."""
    if narrow:
        return dict(left=70, decimals=0, font=10, short_labels=True,
                    colorbar=dict(orientation="h", thickness=8, len=0.9, x=0.5, xanchor="center", y=-0.05,
                                  yanchor="top", title=dict(text=t("extremes.unit_short"), side="top")),
                    margin=dict(l=70, t=40, b=60))
    return dict(left=120, decimals=1, font=11, short_labels=False,
                colorbar=dict(title=dict(text=t("extremes.unit_short"), side="top"), thickness=12),
                margin=dict(l=120, t=40))


def wind_panel() -> None:
    st.subheader(t("wind.title"))
    y = _years()
    valid = y[y["valid"] & y["year"].between(START, END)].copy()
    if valid.empty:
        st.info(t("wind.none"))
        return
    valid["decade"] = valid["year"] // 10 * 10
    # A decade is shown when 80% of its years have gusts measured on most days: 8 of 10, 5 of the 6 years of the
    # current decade (a fixed 8 left 2020-25 out, while the heatmap above shows it, #82)
    pv = valid.groupby(["city", "decade"]).agg(days=("storm_days", "mean"), n=("year", "count")).reset_index()
    span = np.minimum(pv["decade"] + 9, END) - np.maximum(pv["decade"], START) + 1
    pv = pv[pv["n"] >= np.ceil(0.8 * span)].pivot(index="city", columns="decade", values="days")
    layout = heat_layout(is_narrow())
    pv.columns = [f"{str(max(c, START))[2:] if layout['short_labels'] else max(c, START)}-{str(min(c + 9, END))[2:]}"
                  for c in pv.columns]
    pv = pv.loc[pv.mean(axis=1).sort_values().index]
    fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=HEAT, xgap=2, ygap=2,
                               colorbar=layout["colorbar"],
                               meta={"row": t("common.city")}, hovertemplate=t("wind.heat_hover")))
    vals = pv.to_numpy(dtype=float)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    frac = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)
    light = (frac < 0.55) if is_dark() else (frac >= 0.55)
    xs, ys = np.meshgrid(list(pv.columns), list(pv.index))
    shown = ~np.isnan(vals)
    fig.add_scatter(x=xs[shown], y=ys[shown], mode="text", text=[num(v, layout["decimals"]) for v in vals[shown]], hoverinfo="skip",
                    textfont=dict(size=layout["font"], color=np.where(light[shown], "#f8f7f4", "#141413").tolist()),
                    showlegend=False)
    fig.update_layout(xaxis=dict(side="top", showline=False, type="category", showgrid=False),
                      yaxis=dict(showline=False, type="category", showgrid=False))
    missing = sorted(set(table("ref_station")["city"]) - set(pv.index))
    chart(fig, 620, t("wind.heat_title", kmh=num(STORM_KMH, 0)),
          t("wind.heat_sub") + (t("wind.heat_missing", cities=listing(missing)) if missing else ""),
          margin=layout["margin"])

    tr = storm_trends(y[y["year"].between(START, END)])
    st.markdown(t("wind.trend_title"))
    tr = tr.sort_values("mean_days", ascending=False)
    trend_key = "wind.trend_short" if is_narrow() else "wind.trend_value"      # the long text is clipped on a phone (#158)
    tr["trend"] = [t(trend_key, slope=signed(s, 2)) if np.isfinite(s) else t("common.too_few_years")
                   for s in tr["slope"]]
    tr["test"] = [f"{pvalue(p)} · {t('common.significant') if sig else t('common.not_significant')}"
                  if np.isfinite(p) else "" for p, sig in zip(tr["mk_p_value"], tr["significant"], strict=True)]
    series = storm_series(y[y["year"].between(START, END)])
    tr["line"] = tr["city"].map(series)
    columns = ["city", "mean_days", "line", "trend", "test", "first_year", "n_years"]
    if is_narrow():
        columns.remove("line")                    # the table stays readable on a phone
    view = tr[columns]
    top = max((max(v) for v in series.values()), default=1.0)
    st.dataframe(styled(view, {"mean_days": number(1)}), hide_index=True, height=400,
                 column_config=trend_columns(top), placeholder="–")
    n_up = int(((tr["slope"] > 0) & tr["significant"]).sum())
    n_down = int(((tr["slope"] < 0) & tr["significant"]).sum())
    st.caption(t("wind.trend_caption", up=n_up, down=n_down, coverage=pct(MIN_COVERAGE), years=MIN_YEARS))
    st.markdown(t("wind.records_title"))
    rec = _records()
    st.dataframe(styled(rec, {"date": date_text(), "gust_kmh": number(0, "km/h")}), hide_index=True, height=400,
                 column_config={"city": t("common.city"), "date": t("common.date"), "gust_kmh": t("wind.col_gust")}, placeholder="–")
    left_out = rejected_values()
    left_out = left_out[(left_out["variable"] == "fxi") & left_out["city"].notna()]
    if len(left_out):
        items = [t("wind.left_out_item", city=v["city"], kmh=num(v["value"] * MS_TO_KMH, 0),
                   date=fmt_date(v["date"], "short")) for _, v in left_out.iterrows()]
        st.caption(plural("wind.records_left_out", len(items), items=listing(items), page=t("app.nav_quality")))
