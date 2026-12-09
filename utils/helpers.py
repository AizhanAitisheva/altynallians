"""Streamlit helpers: кэш, общий контекст страниц."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

import config
from analytics.pipeline import run_pipeline
from analytics.snapshot import RunData, Snapshot, compute_snapshot, has_data, load_run
from database.db import read_df


@dataclass
class PageContext:
    data: RunData
    snap: Snapshot
    start: date
    end: date
    sources: list
    categories: list
    departments: list
    is_demo: bool
    period_label: str = ""
    updated: str = ""

    @property
    def department(self) -> str | None:
        return self.departments[0] if self.departments else None


def ensure_data() -> None:
    """Первый запуск или новая версия модели → пересчитать."""
    need = not has_data()
    if not need:
        v = read_df("SELECT model_version FROM analysis_runs ORDER BY started_at DESC LIMIT 1")["model_version"].iloc[0]
        need = v != config.MODEL_VERSION
    if need:
        with st.spinner("Готовим данные и считаем индекс… (около 20 секунд при первом запуске)"):
            run_pipeline()


@st.cache_resource(show_spinner=False)
def cached_run(run_id: str) -> RunData:
    return load_run(run_id=run_id)


@st.cache_resource(show_spinner=False)
def indicator_cache(run_id: str) -> dict:
    return {}


def latest_run_id() -> str:
    return read_df("SELECT run_id FROM analysis_runs ORDER BY started_at DESC LIMIT 1")["run_id"].iloc[0]


@st.cache_data(show_spinner="Пересчитываем…", max_entries=64)
def cached_snapshot(run_id: str, start: date, end: date, sources: tuple, categories: tuple,
                    departments: tuple) -> Snapshot:
    return compute_snapshot(cached_run(run_id), start, end, list(sources), list(categories), list(departments),
                            indicator_cache=indicator_cache(run_id))


def refresh() -> dict:
    result = run_pipeline()
    st.cache_data.clear()
    st.cache_resource.clear()
    return result


def dept_name(dep_id: str) -> str:
    return config.DEPARTMENTS.get(dep_id, {}).get("name", dep_id)


def event_departments(data: RunData, event_id: str) -> pd.DataFrame:
    d = data.dept_impacts[data.dept_impacts["event_id"] == event_id].sort_values("coefficient", ascending=False)
    return d.assign(department=d["department_id"].map(dept_name))


def in_period(df: pd.DataFrame, ctx: PageContext, col: str = "published_at") -> pd.DataFrame:
    return df[(df[col] >= pd.Timestamp(ctx.start)) & (df[col] <= pd.Timestamp(ctx.end))]
