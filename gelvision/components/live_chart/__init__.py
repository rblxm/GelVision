import os
from pathlib import Path
import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent / "frontend"
_live_chart_component = components.declare_component(
    "live_kinetic_chart",
    path=str(_COMPONENT_DIR)
)

def live_kinetic_chart(
    baseline_sec: float,
    x_end: float,
    y_low: float,
    y_high: float,
    new_times: list,
    new_deltas: list,
    new_threshs: list,
    reset: bool = False,
    key: str = None
):
    """
    Zero-flash, hardware-accelerated in-place streaming live chart.
    Appends new data batches directly via Plotly.extendTraces without tearing down the DOM.
    """
    return _live_chart_component(
        baseline_sec=baseline_sec,
        x_end=x_end,
        y_low=y_low,
        y_high=y_high,
        new_times=new_times,
        new_deltas=new_deltas,
        new_threshs=new_threshs,
        reset=reset,
        key=key,
        default=None
    )
