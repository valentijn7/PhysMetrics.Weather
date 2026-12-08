#!/usr/bin/env python
"""Physics Evaluation Runner for WeatherBench 2 Zarr Datasets.

Streams Model predictions and reference ground-truth data from WeatherBench 2 Zarr
buckets, computes all physics metrics at specified forecast horizons, and saves a
single long-format CSV.

Output Long-Format CSV Columns:
    date | lead_time_hours | metric_name | model_value | ref_value | n_levels
    | sp_method | ensemble_member

Ensemble / Probabilistic Model Support:
    Automatically detects extra ensemble dimensions ('ens', 'realization', 'member',
    'ensemble', 'number') in input datasets. Evaluates metrics for each ensemble
    member individually and labels output rows with the corresponding `ensemble_member`
    identifier (defaulting to 0 for deterministic models).

Usage:
    physmetrics-run --year 2020
    physmetrics-run --dates 2020-01-01 2020-01-02 --workers 4
    physmetrics-run --prediction-zarr <path_to_zarr> --output-dir ./results
"""

from __future__ import annotations

import argparse
import calendar
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import dask
import dask.array
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

# Import physics metrics companion library
from physmetrics_weather.physics_metrics import (
    MSL_NAMES,
    PHI_NAMES,
    Q_NAMES,
    SP_NAMES,
    T2M_NAMES,
    T_NAMES,
    U_NAMES,
    V_NAMES,
    ZSFC_NAMES,
    _detect_ensemble_dim,
    _detect_level_dim,
    _detect_pred_td_dim,
    _find_effective_resolution,
    _find_var,
    _compute_tcwv,
    _orient_latitude,
    compute_dry_air_mass,
    compute_total_energy,
    compute_water_mass,
    compute_drift_percentages,
    compute_drift_slope,
    compute_geostrophic_imbalance,
    compute_hydrostatic_imbalance,
    compute_ke_spectrum,
    compute_lapse_rate_wasserstein,
    compute_q_spectrum,
    compute_scalar_spectrum,
    compute_spectral_scores,
    derive_surface_pressure,
    get_grid_cell_area,
)

warnings.filterwarnings("ignore", category=FutureWarning, message=".*prediction_timedelta.*")


# ============================================================================
# Configuration & Constants
# ============================================================================

DEFAULT_MODEL_ZARR: str = "gs://weatherbench2/datasets/pangu/2018-2022_0012_0p25.zarr"
REF_ZARR: str = (
    "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
)

IFS_T0_ZARR: str = "gs://weatherbench2/datasets/hres_t0/2016-2022-6h-1440x721.zarr"
IFS_T0_LOWRES_ZARR: str = (
    "gs://weatherbench2/datasets/hres_t0/2016-2022-6h-512x256_equiangular_conservative.zarr"
)

DEFAULT_OUTPUT_DIR: Path = Path.cwd() / "results"

LEAD_TIMES: List[Tuple[str, np.timedelta64]] = [
    ("12h", np.timedelta64(12, "h")),
    ("5d", np.timedelta64(120, "h")),
    ("10d", np.timedelta64(240, "h")),
]

DRIFT_WINDOW_END: Dict[int, np.timedelta64] = {
    12: np.timedelta64(24, "h"),
    120: np.timedelta64(120, "h"),
    240: np.timedelta64(240, "h"),
}


SERIES = ("dry_mass_Eg", "water_mass_kg", "total_energy_J",
          "hydrostatic_rmse", "geostrophic_rmse")
DRIFT = dict(zip(("dry_mass_drift_pct_per_day", "water_mass_drift_pct_per_day",
                  "total_energy_drift_pct_per_day"), SERIES[:3]))
SPECTRAL = {"spectrum", "effective_resolution_km", "small_scale_ratio",
            "spectral_divergence", "spectral_residual"}
LAPSE = {"lapse_rate_w1_nh_mid", "lapse_rate_w1_sh_mid",
         "lapse_rate_w1_tropics", "lapse_rate_distribution"}
METRICS = set(SERIES) | DRIFT.keys() | SPECTRAL | LAPSE
NEEDED_VARS = set().union(T_NAMES, PHI_NAMES, U_NAMES, V_NAMES, Q_NAMES, MSL_NAMES,
                          SP_NAMES, T2M_NAMES, ZSFC_NAMES)

DEFAULT_WORKERS: int = 4
DEFAULT_PRELOAD_GB: float = 4.0


SURFACE_PRESSURE_SOURCES = ("auto", "msl")


@dataclass(frozen=True)
class InputSelection:
    """Pressure levels and surface-pressure source used by forecast and reference alike.

    Attributes:
        surface_pressure: "auto" uses a dataset's surface pressure when it has one and
            otherwise rebuilds it from mean sea-level pressure (standard atmosphere);
            "msl" always rebuilds it from mean sea-level pressure, so that models with
            and without surface pressure are evaluated under one policy.
        levels: Pressure levels (hPa) to keep, or None for every level. Column integrals
            depend on the levels, so models are only comparable on the same set.
    """

    surface_pressure: str = "auto"
    levels: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if self.surface_pressure not in SURFACE_PRESSURE_SOURCES:
            raise ValueError(
                f"surface_pressure must be one of {SURFACE_PRESSURE_SOURCES}, "
                f"not {self.surface_pressure!r}"
            )
        if self.levels is not None:
            levels = tuple(int(level) for level in self.levels)
            if not levels or len(set(levels)) != len(levels) or min(levels) <= 0:
                raise ValueError(f"Expected distinct positive pressure levels, got {self.levels}")
            object.__setattr__(self, "levels", tuple(sorted(levels)))

    def apply(self, ds: Optional[xr.Dataset], role: str) -> Optional[xr.Dataset]:
        """Select the levels and drop surface pressure if it must be rebuilt.

        Args:
            ds: Forecast or reference dataset, or None when it is not evaluated.
            role: "forecast" or "reference", for the error messages.

        Returns:
            The selected dataset (lazy), or None.

        Raises:
            ValueError: If a requested level is absent, or "msl" is requested
                and the dataset has no mean sea-level pressure.
        """
        if ds is None:
            return None
        if self.levels is not None:
            dim = _detect_level_dim(ds)
            present = {int(level) for level in ds[dim].values}
            missing = sorted(set(self.levels) - present)
            if missing:
                raise ValueError(f"The {role} lacks pressure levels (hPa): {missing}")
            ds = ds.sel({dim: ds[dim][ds[dim].astype(int).isin(list(self.levels))]})
        if self.surface_pressure == "msl":
            if _find_var(ds, MSL_NAMES) is None:
                raise ValueError(
                    f"The {role} has no mean sea-level pressure to rebuild surface pressure from"
                )
            ds = ds.drop_vars([name for name in SP_NAMES if name in ds.data_vars])
        return ds


@dataclass
class EvaluationConfig:
    """Configuration container for physics evaluation pipeline execution.

    Attributes:
        dates: List of ISO date strings to evaluate.
        output_csv: Path to output CSV file destination.
        mode: Evaluation mode ('joint', 'ref', 'model').
        workers: Parallel worker process count.
        verbose: Enable detailed progress logging.
        prediction_zarr: URL/Path to prediction dataset, or a list of stores that hold
            different initialisation dates with the same variables and coordinates.
        ref_zarr: URL/Path to reference dataset.
        model_name: Name identifier for evaluated model.
        lead_times: List of (label, timedelta) lead times.
        static_zarr: Optional path to static fields Zarr.
        extended_spectra: Compute extra Q and 850hPa KE spectra.
        inputs: Pressure levels and surface-pressure source (InputSelection).
        spectra: List of (variable_type, level_hpa) tuples for spectra evaluation.
        preload_gb: Memory (GB) the run may fill with input data that lead times share.
    """

    dates: List[str]
    output_csv: Path
    mode: str = "joint"
    workers: int = DEFAULT_WORKERS
    verbose: bool = True
    prediction_zarr: Union[str, List[str]] = DEFAULT_MODEL_ZARR
    ref_zarr: str = REF_ZARR
    model_name: str = "model"
    lead_times: Optional[List[Tuple[str, np.timedelta64]]] = None
    static_zarr: Optional[str] = None
    extended_spectra: bool = False
    inputs: InputSelection = field(default_factory=InputSelection)
    spectra: Optional[List[Tuple[str, float]]] = None

    metrics: Optional[List[str]] = None
    preload_gb: float = DEFAULT_PRELOAD_GB

    def __post_init__(self) -> None:
        if isinstance(self.prediction_zarr, (list, tuple)):
            stores = [str(store) for store in self.prediction_zarr]
            if not stores:
                raise ValueError("Give at least one prediction store")
            # a list of one store runs exactly as that store alone
            self.prediction_zarr = stores[0] if len(stores) == 1 else stores
        if self.metrics is not None:
            if not self.metrics or set(self.metrics) - METRICS:
                raise ValueError(f"Choose one or more metrics from {sorted(METRICS)}")
        if self.lead_times is None:
            self.lead_times = LEAD_TIMES
        if self.spectra is None:
            if self.extended_spectra:
                self.spectra = [("KE", 500.0), ("Q", 500.0), ("KE", 850.0)]
            else:
                self.spectra = [("KE", 500.0)]


# ============================================================================
# Zarr I/O & Dataset Loading
# ============================================================================


def open_zarr_anonymous(url: str) -> xr.Dataset:
    """Open a public GCS Zarr store without authentication.

    Args:
        url: Storage URL or local file path to Zarr store.

    Returns:
        Cleaned xarray Dataset with normalized variable names.
    """
    # cloud storage needs anonymous access, local files must not get this option
    if str(url).startswith(("gs://", "gcs://")):
        ds = xr.open_zarr(url, storage_options = {"token": "anon"})
    else:
        ds = xr.open_zarr(url)
    rename = {}
    for v in ds.data_vars:
        if v != v.strip():
            rename[v] = v.strip()
    for d in ds.dims:
        if d != d.strip():
            rename[d] = d.strip()

    if "lat" in ds.dims and "latitude" not in ds.dims:
        rename["lat"] = "latitude"
    if "lon" in ds.dims and "longitude" not in ds.dims:
        rename["lon"] = "longitude"

    if rename:
        ds = ds.rename(rename)
    return ds


def load_static_fields(ds_ref: xr.Dataset) -> xr.Dataset:
    """Extract static fields (surface geopotential, land-sea mask) at time=0.

    Args:
        ds_ref: Input reference ground-truth xarray Dataset.

    Returns:
        xarray Dataset containing static 2D surface fields.

    Raises:
        ValueError: If no static surface geopotential variable is found.
    """
    static_vars = {}

    def _extract_static(ds: xr.Dataset, name: str) -> xr.DataArray:
        var = ds[name]
        if "time" in var.dims:
            var = var.isel(time=0, drop=True)
        return var

    for name in ("geopotential_at_surface", "z_sfc", "orography"):
        if name in ds_ref.data_vars:
            static_vars[name] = _extract_static(ds_ref, name)
            break

    for name in ("land_sea_mask", "lsm"):
        if name in ds_ref.data_vars:
            static_vars[name] = _extract_static(ds_ref, name)
            break

    if not static_vars:
        raise ValueError(
            f"No static fields found in reference dataset. Available: {list(ds_ref.data_vars)[:20]}"
        )

    return xr.Dataset(static_vars)


def _get_ps(
    ds: xr.Dataset,
    ds_static: xr.Dataset,
    level_dim: str = "level",
) -> xr.DataArray:
    """Extract or derive surface pressure DataArray from dataset.

    Args:
        ds: Input weather forecast or reference Dataset.
        ds_static: Dataset containing surface geopotential (orography).
        level_dim: Pressure level dimension name.

    Returns:
        xr.DataArray containing surface pressure in Pascals.

    Raises:
        ValueError: If surface pressure cannot be derived.
    """
    sp_name = _find_var(ds, SP_NAMES)
    if sp_name is not None:
        sp = ds[sp_name]
        sp.attrs["derivation_method"] = "direct_sp"
        return sp

    if _find_var(ds, MSL_NAMES) is not None and _find_var(ds_static, ZSFC_NAMES) is not None:
        sp = derive_surface_pressure(ds, ds_static)
        sp.attrs["derivation_method"] = "hypsometric_msl_standard_atm"
        return sp

    raise ValueError(
        f"Cannot derive surface pressure: no SP variable and hypsometric MSL derivation failed. "
        f"Available: {list(ds.data_vars)}"
    )


# ============================================================================
# Grid Alignment & Date Handling
# ============================================================================


def _grids_match(
    ds_a: xr.Dataset,
    ds_b: xr.Dataset,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
    atol: float = 1e-3,
) -> bool:
    """Check if two datasets share identical latitude and longitude grids.

    Args:
        ds_a: First xarray Dataset to compare.
        ds_b: Second xarray Dataset to compare.
        lat_name: Latitude dimension name.
        lon_name: Longitude dimension name.
        atol: Absolute tolerance for coordinate comparison.

    Returns:
        True if spatial coordinates match within tolerance, else False.
    """
    if ds_a.sizes.get(lat_name, 0) != ds_b.sizes.get(lat_name, 0):
        return False
    if ds_a.sizes.get(lon_name, 0) != ds_b.sizes.get(lon_name, 0):
        return False

    lat_a = np.sort(ds_a[lat_name].values)
    lat_b = np.sort(ds_b[lat_name].values)
    if not np.allclose(lat_a, lat_b, atol=atol):
        return False

    lon_a = np.sort(ds_a[lon_name].values)
    lon_b = np.sort(ds_b[lon_name].values)
    if not np.allclose(lon_a, lon_b, atol=atol):
        return False

    return True


def _align_ref_to_model(
    ds_ref: xr.Dataset,
    ds_model: xr.Dataset,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
) -> xr.Dataset:
    """Align reference grid to match model grid for spectral evaluation.

    Args:
        ds_ref: Reference ground-truth Dataset.
        ds_model: Model prediction Dataset.
        lat_name: Latitude coordinate name.
        lon_name: Longitude coordinate name.

    Returns:
        Spatially reindexed and coordinate-aligned reference Dataset.

    Raises:
        ValueError: If the longitude counts differ, or the reference latitudes (after
            dropping at most one pole row) are neither the model latitudes nor
            those reversed.
    """
    n_ref = ds_ref.sizes.get(lat_name, 0)
    n_model = ds_model.sizes.get(lat_name, 0)
    n_lon_ref = ds_ref.sizes.get(lon_name, 0)
    n_lon_model = ds_model.sizes.get(lon_name, 0)

    if n_lon_ref != n_lon_model:
        raise ValueError(
            f"Longitude grid mismatch: Reference has {n_lon_ref}, Model has {n_lon_model}."
        )

    if n_ref == n_model:
        candidates = [ds_ref]
    elif n_ref == n_model + 1:
        # the reference has one more pole row; drop the one the model lacks
        candidates = [ds_ref.isel({lat_name: slice(0, -1)}),
                      ds_ref.isel({lat_name: slice(1, None)})]
    else:
        raise ValueError(
            f"Latitude grid mismatch: Reference has {n_ref} rows, Model has {n_model}. "
            f"Only exact match or 1-row pole difference supported."
        )

    # reorder, never relabel: each reference value keeps its own latitude
    errors = []
    for candidate in candidates:
        try:
            result = _orient_latitude(candidate, ds_model[lat_name].values, lat_name)
            break
        except ValueError as exc:
            errors.append(str(exc))
    else:
        raise ValueError(" / ".join(errors))

    if lat_name in result.dims and lon_name in result.dims:
        dims_list = list(result.dims)
        idx_lon = dims_list.index(lon_name)
        idx_lat = dims_list.index(lat_name)
        if idx_lon < idx_lat:
            dims_list[idx_lon], dims_list[idx_lat] = dims_list[idx_lat], dims_list[idx_lon]
            result = result.transpose(*dims_list)

    return result


def _resolve_dates(args: argparse.Namespace) -> List[str]:
    """Parse ISO date strings from command line arguments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        List of formatted ISO 8601 date strings.
    """
    if args.dates:
        return [d if "T" in d else f"{d}T00:00:00" for d in args.dates]
    if args.month:
        year, month = args.month.split("-")
        n_days = calendar.monthrange(int(year), int(month))[1]
        return [f"{year}-{month}-{d:02d}T00:00:00" for d in range(1, n_days + 1)]

    year = args.year
    dates = []
    for m in range(1, 13):
        n_days = calendar.monthrange(year, m)[1]
        for d in range(1, n_days + 1):
            dates.append(f"{year}-{m:02d}-{d:02d}T00:00:00")
    return dates


def summary_csv_name(model: str, dates: List[str]) -> str:
    """Name the summary CSV after the year of the first evaluated date.

    The year comes from the dates actually evaluated, not from --year,
    whose default (2020) would otherwise label runs given --dates or
    --month. This is the same rule as the time-series CSV.

    Args:
        model: Model label used in the output names.
        dates: Evaluated ISO 8601 date strings, in order.

    Returns:
        File name ``physics_evaluation_<model>_<year>.csv``.
    """
    year = dates[0][:4] if dates else "unknown"
    return f"physics_evaluation_{model}_{year}.csv"


def _parse_lead_times(spec: str) -> List[Tuple[str, np.timedelta64]]:
    """Parse comma-separated lead-time string into list of tuples.

    Args:
        spec: Comma-separated string of lead times (e.g. '12h,5d,10d').

    Returns:
        List of (label, timedelta64) tuples.

    Raises:
        ValueError: If a lead time token cannot be parsed.
    """
    result = []
    for token in spec.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token.endswith("d"):
            days = int(token[:-1])
            td = np.timedelta64(days * 24, "h")
            result.append((token, td))
        elif token.endswith("h"):
            hours = int(token[:-1])
            td = np.timedelta64(hours, "h")
            label = f"{hours // 24}d" if (hours % 24 == 0 and hours >= 48) else f"{hours}h"
            result.append((label, td))
        else:
            raise ValueError(f"Cannot parse lead-time token: {token!r}")
    return result


def _parse_spectra_spec(spec: str) -> List[Tuple[str, float]]:
    """Parse comma-separated spectra specification string (e.g. 'KE:500,Q:500,T:850').

    Args:
        spec: Comma-separated string of 'VAR:LEVEL' tokens.

    Returns:
        List of (variable_type, pressure_level_hpa) tuples.
    """
    result = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            var_name, lvl_str = token.split(":", 1)
            result.append((var_name.strip().upper(), float(lvl_str.strip())))
        else:
            result.append((token.upper(), 500.0))
    return result


# ============================================================================
# Single Slice Evaluation Workhorse
# ============================================================================


def _budget_values(ds, ps, area, surface, level_dim, names):
    values = {}
    q = _find_var(ds, Q_NAMES)
    if q is None:
        raise ValueError("Missing specific humidity for budget calculation")
    if names.intersection(SERIES[:2]):
        water = _compute_tcwv(ds, ps, q_name=q, level_dim=level_dim)
        for name, function in zip(SERIES[:2], (compute_dry_air_mass, compute_water_mass)):
            if name in names:
                values[name] = function(ds, ps, area, level_dim=level_dim, tcwv=water)
    if "total_energy_J" in names:
        try:
            values["total_energy_J"] = compute_total_energy(
                ds, ps, area, surface, q_name=q, level_dim=level_dim
            )
        except (ValueError, KeyError, AttributeError):
            if not values:
                raise
            values["total_energy_J"] = xr.full_like(next(iter(values.values())), np.nan)
    return values


def _set_scheduler(threads: int) -> None:
    """Use dask threads only for cores that no worker process occupies."""
    if threads > 1:
        dask.config.set(scheduler="threads", num_workers=threads)
    else:
        dask.config.set(scheduler="synchronous")


def _open(source: Union[str, xr.Dataset]) -> xr.Dataset:
    """Open a Zarr path, or reuse a dataset that a task has already opened."""
    return source if isinstance(source, xr.Dataset) else open_zarr_anonymous(source)


def _nearest_lead(
    ds_init: xr.Dataset, pred_td_dim: str, lead_td: np.timedelta64,
    cache: Optional[Dict[str, Any]] = None,
) -> np.timedelta64:
    """Return the forecast lead nearest to the requested one, skipping missing leads.

    The available leads do not depend on the requested one, so a task finds them once.
    """
    leads = None if cache is None else cache.get("leads")
    if leads is None:
        leads = ds_init[pred_td_dim]
        check_var = _find_var(ds_init, PHI_NAMES) or _find_var(ds_init, U_NAMES) or _find_var(ds_init, T_NAMES)
        if check_var:
            t_check = ds_init[check_var]
            t_check = t_check.isel({d: 0 for d in t_check.dims if d != pred_td_dim}).compute()
            valid_tds = t_check.dropna(dim=pred_td_dim)[pred_td_dim]
            if len(valid_tds) > 0:
                leads = valid_tds
        if cache is not None:
            cache["leads"] = leads
    return leads.sel({pred_td_dim: lead_td}, method="nearest").values


def _compute_window(
    ds: xr.Dataset, dim: str, cache: Optional[Dict[str, Any]], key: str
) -> xr.Dataset:
    """Compute a window of time series once per task and reuse it for windows inside it."""
    steps = ds[dim].values
    known = None if cache is None else cache.get(key)
    if known is not None and np.isin(steps, known[dim].values).all():
        return known.sel({dim: steps})
    ds = ds.compute()
    if cache is not None and (known is None or np.isin(known[dim].values, steps).all()):
        cache[key] = ds
    return ds


def _evaluate_one(
    model_zarr_path: Union[str, xr.Dataset],
    ref_zarr_path: Union[str, xr.Dataset],
    date_str: str,
    lead_label: str,
    lead_td: np.timedelta64,
    counter: int,
    total: int,
    mode: str,
    verbose: bool,
    static_zarr_path: Optional[Union[str, xr.Dataset]] = None,
    model_name: str = "model",
    extended_spectra: bool = False,
    inputs: Optional[InputSelection] = None,
    spectra: Optional[List[Tuple[str, float]]] = None,
    metrics: Optional[List[str]] = None,
    threads: int = 1,
    cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch, preprocess, and evaluate physics metrics for one date and lead time slice.

    Args:
        model_zarr_path: URL or file path to model prediction Zarr, or an opened Dataset.
        ref_zarr_path: URL or file path to reference ground-truth Zarr, or an opened Dataset.
        date_str: ISO date string for initialization time.
        lead_label: Human-readable lead time string (e.g. '12h', '5d').
        lead_td: Forecast lead time as numpy timedelta64.
        counter: Current evaluation index counter.
        total: Total number of evaluations in pipeline batch.
        mode: Evaluation mode ('joint', 'ref', 'model').
        verbose: Enable progress logging.
        static_zarr_path: Optional path to static Zarr dataset.
        model_name: Identifier name for evaluated weather model.
        extended_spectra: Enable extra spectral calculations.
        inputs: Pressure levels and surface-pressure source; None keeps everything.
        threads: Dask threads for this evaluation.
        cache: Results that earlier lead times of the same task computed (see _evaluate_block).

    Returns:
        Tuple of (summary_rows, ts_rows, spectrum_rows, lr_dist_rows).
    """
    _set_scheduler(threads)

    def _log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    _log(f"  [{counter}/{total}] init={date_str} lead={lead_label} — Connecting to dataset...")

    ds_model_full = None
    if mode in ("joint", "prediction", "model"):
        ds_model_full = _open(model_zarr_path)

    ds_ref_full = _open(ref_zarr_path)

    if ds_model_full is not None and "init_time" in ds_model_full.dims:
        ds_model_full = ds_model_full.rename({"init_time": "time"})
    if "valid_time" in ds_ref_full.dims:
        ds_ref_full = ds_ref_full.rename({"valid_time": "time"})
    inputs = inputs or InputSelection()
    ds_model_full = inputs.apply(ds_model_full, "forecast")
    ds_ref_full = inputs.apply(ds_ref_full, "reference")
    area = get_grid_cell_area(ds_ref_full.isel(time=0, drop=True))
    ref_grid = area.attrs.get("geometry", "regular_lat_lon")
    model_grid = ref_grid
    if ds_model_full is not None:
        if ds_model_full.latitude.dims == ds_model_full.longitude.dims:
            model_grid = "gaussian_rings"
        else:
            model_grid = "regular_lat_lon"
    native = "gaussian_rings" in (model_grid, ref_grid)
    if native and ds_model_full is not None:
        for coord in ("latitude", "longitude"):
            if not ds_model_full[coord].variable.equals(ds_ref_full[coord].variable):
                raise ValueError(f"Forecast/reference point grid mismatch: {coord}")
        dim = ds_ref_full.latitude.dims[0]
        if not ds_model_full.get_index(dim).equals(ds_ref_full.get_index(dim)):
            raise ValueError("Forecast/reference point indexes differ")
    _log(f"Grid: forecast={model_grid}, reference={ref_grid}")
    selected = set(METRICS if metrics is None else metrics)
    if native and selected & SPECTRAL:
        omitted = ", ".join(sorted(selected & SPECTRAL))
        warnings.warn(f"Omitted {omitted}: Gaussian spectral transform unavailable.")
        selected -= SPECTRAL
        if not selected:
            raise ValueError("All requested metrics require a Gaussian spectral transform")
    needed = selected | {source for rate, source in DRIFT.items() if rate in selected}
    budgets = needed.intersection(SERIES[:3])
    needs_static = "total_energy_J" in needed or (
        budgets and any(ds is not None and _find_var(ds, SP_NAMES) is None
                        and _find_var(ds, MSL_NAMES) is not None
                        for ds in (ds_model_full, ds_ref_full))
    )
    ds_static = xr.Dataset()
    if needs_static:
        source = _open(static_zarr_path) if static_zarr_path else ds_ref_full
        ds_static = load_static_fields(source)
    if needs_static and native and ds_model_full is not None:
        for coord in ("latitude", "longitude"):
            if not ds_ref_full[coord].variable.equals(ds_static[coord].variable):
                raise ValueError(f"Static point grid mismatch: {coord}")
        if not ds_ref_full.get_index(dim).equals(ds_static.get_index(dim)):
            raise ValueError("Static point indexes differ")

    for var_name in list(ds_static.data_vars):
        v = ds_static[var_name]
        if "latitude" in v.dims and "longitude" in v.dims:
            if list(v.dims).index("longitude") < list(v.dims).index("latitude"):
                ds_static[var_name] = v.transpose("latitude", "longitude")

    z_sfc_name = _find_var(ds_static, ZSFC_NAMES)
    if needs_static and z_sfc_name is None:
        raise ValueError(f"No surface geopotential in static dataset. Tried {ZSFC_NAMES}.")
    z_sfc = ds_static[z_sfc_name] if z_sfc_name else None
    lead_hours = int(lead_td / np.timedelta64(1, "h"))
    init_time = np.datetime64(date_str, "ns")
    valid_time = init_time + lead_td

    summary_rows: List[Dict[str, Any]] = []
    ts_rows: List[Dict[str, Any]] = []
    spectrum_rows: List[Dict[str, Any]] = []
    lr_dist_rows: List[Dict[str, Any]] = []

    _n_levels: Optional[int] = None
    _sp_method: str = "none"

    def _append_summary(
        metric_name: str,
        model_val: Any,
        ref_val: Any = None,
        ens_member: Any = 0,
    ) -> None:
        if metrics is not None and metric_name not in selected and metric_name not in {"ERROR", "ALL_METRICS_FAILED"}:
            return
        summary_rows.append(
            {
                "date": date_str,
                "lead_time_hours": lead_hours,
                "metric_name": metric_name,
                "model_value": model_val,
                "ref_value": ref_val,
                "n_levels": _n_levels,
                "sp_method": _sp_method,
                "ensemble_member": ens_member,
            }
        )

    try:
        _use_ref_sp = False
        ds_model_t = None
        ps_model = None
        area_model = area
        _lead_td_mismatch = False
        ens_dim = None
        ens_members: List[Any] = [0]

        if ds_model_full is not None:
            ds_model_t = ds_model_full.sel(time=init_time)
            pred_td_dim = _detect_pred_td_dim(ds_model_t)
            if pred_td_dim is not None and pred_td_dim in ds_model_t.dims:
                actual_td = _nearest_lead(ds_model_t, pred_td_dim, lead_td, cache)
                ds_model_t = ds_model_t.sel({pred_td_dim: actual_td})

                if actual_td is not None:
                    actual_td_val = actual_td.values if hasattr(actual_td, "values") else actual_td
                    if isinstance(actual_td_val, np.timedelta64) and actual_td_val != lead_td:
                        _log(
                            f"    [{counter}] Requested lead={lead_td}, "
                            f"nearest available={actual_td_val}. Adapting evaluation."
                        )

                        lead_td = actual_td_val
                        lead_hours = int(lead_td / np.timedelta64(1, "h"))
                        valid_time = init_time + lead_td
                        _lead_td_mismatch = True

            ens_dim = _detect_ensemble_dim(ds_model_t)
            if ens_dim is not None and ens_dim in ds_model_t.dims:
                ens_members = list(ds_model_t[ens_dim].values)
                _log(
                    f"    [{counter}] Detected ensemble dimension '{ens_dim}' "
                    f"with {len(ens_members)} members."
                )

            drop_vars = [v for v in ds_model_t.data_vars if v.strip() not in NEEDED_VARS]
            if drop_vars:
                ds_model_t = ds_model_t.drop_vars(drop_vars)

            if "time" in ds_model_t.dims:
                ds_model_t = ds_model_t.isel(time=0)

            if "latitude" in ds_model_t.dims and "longitude" in ds_model_t.dims:
                dims_list = list(ds_model_t.dims)
                idx_lon = dims_list.index("longitude")
                idx_lat = dims_list.index("latitude")
                if idx_lon < idx_lat:
                    dims_list[idx_lon], dims_list[idx_lat] = dims_list[idx_lat], dims_list[idx_lon]
                    ds_model_t = ds_model_t.transpose(*dims_list)

            if metrics is None:
                ds_model_t = ds_model_t.load()
            model_grid_matches_ref = native or _grids_match(ds_model_t, ds_ref_full)

            ds_static_model = ds_static
            z_sfc_model = z_sfc
            if needs_static and not model_grid_matches_ref:
                interp_coords = {
                    "latitude": ds_model_t["latitude"].values,
                    "longitude": ds_model_t["longitude"].values,
                }
                ds_static_model = ds_static.interp(interp_coords, method="nearest")
                z_sfc_name = _find_var(ds_static_model, ZSFC_NAMES)
                if z_sfc_name is not None:
                    z_sfc_model = ds_static_model[z_sfc_name]

            has_q = _find_var(ds_model_t, Q_NAMES) is not None
            model_level_dim = _detect_level_dim(ds_model_t)
            _has_sp = _find_var(ds_model_t, SP_NAMES) is not None
            _has_msl = _find_var(ds_model_t, MSL_NAMES) is not None
            _model_can_derive_sp = _has_sp or _has_msl
            _use_ref_sp = not _model_can_derive_sp

            if budgets and has_q and not _use_ref_sp:
                try:
                    ps_model = _get_ps(ds_model_t, ds_static_model, level_dim=model_level_dim)
                except (ValueError, KeyError, AttributeError) as exc:
                    _log(f"    [{counter}] Could not derive surface pressure: {exc}")
                    ps_model = None
            else:
                ps_model = None

            if model_level_dim in ds_model_t.dims:
                _n_levels = ds_model_t.sizes[model_level_dim]
            _sp_method = (
                ps_model.attrs.get("derivation_method", "unknown")
                if ps_model is not None
                else "none"
            )

            if "latitude" in ds_model_t.dims:
                n_model = ds_model_t.sizes["latitude"]
                n_area = area.sizes["latitude"]
                if not (n_model == n_area and model_grid_matches_ref):
                    area_model = get_grid_cell_area(ds_model_t)

        ds_ref_t = ds_ref_full.sel(time=valid_time)
        if "time" in ds_ref_t.dims:
            ds_ref_t = ds_ref_t.isel(time=0)
        if metrics is None:
            ds_ref_t = ds_ref_t.load()

        ref_level_dim = _detect_level_dim(ds_ref_t)
        ps_ref = None
        if budgets and (metrics is None or _use_ref_sp):
            ps_ref = _get_ps(ds_ref_t, ds_static, level_dim=ref_level_dim)

        if ps_ref is not None and _use_ref_sp and has_q and ds_model_t is not None:
            if not model_grid_matches_ref:
                ps_model = ps_ref.interp(
                    latitude=ds_model_t.latitude, longitude=ds_model_t.longitude, method="linear"
                )
            else:
                ps_model = ps_ref
            ps_model.attrs["derivation_method"] = "ref_sp"
            _sp_method = "ref_sp"

    except (KeyError, ValueError, AttributeError, RuntimeError, OSError, IOError) as exc:
        _log(f"    [{counter}] Data loading failed for {date_str} ({lead_label}): {exc}")
        _append_summary("ERROR", None, None, ens_member=0)
        return summary_rows, ts_rows, spectrum_rows, lr_dist_rows

    _mode_valid = mode in ("joint", "prediction", "model")
    if _mode_valid and ds_model_full is not None and needed.intersection(SERIES):
        try:
            td_start = np.timedelta64(12, "h")
            td_end = DRIFT_WINDOW_END.get(lead_hours, lead_td)

            ds_pred_init = ds_model_full.sel(time=init_time)
            pred_td_dim = _detect_pred_td_dim(ds_pred_init) or "prediction_timedelta"
            ds_pred_window = ds_pred_init.sel({pred_td_dim: slice(td_start, td_end)})

            avail_tds = ds_pred_window[pred_td_dim].values
            fit_drift = len(avail_tds) >= 2 and bool(selected.intersection(DRIFT))
            if len(avail_tds) < 2 and selected.intersection(DRIFT):
                warnings.warn(f"{date_str} {lead_label}: insufficient leads for drift rates.")
            if len(avail_tds) < 2 and selected.intersection(SERIES):
                ds_pred_window = ds_pred_init.sel({pred_td_dim: [lead_td]})
                avail_tds = ds_pred_window[pred_td_dim].values
            if fit_drift or selected.intersection(SERIES):
                model_level_dim_d = _detect_level_dim(ds_pred_window)

                if not budgets:
                    ps_pred_window, step_sp_method = None, _sp_method
                elif not _use_ref_sp:
                    try:
                        ps_pred_window = _get_ps(ds_pred_window, ds_static_model, level_dim=model_level_dim_d)
                        step_sp_method = ps_pred_window.attrs.get("derivation_method", "unknown")
                    except (ValueError, KeyError, AttributeError):
                        ps_pred_window = None
                        step_sp_method = "failed"
                else:
                    ps_pred_window = ps_model
                    step_sp_method = "ref_sp"

                shape = {pred_td_dim: ds_pred_window[pred_td_dim]}
                if ens_dim:
                    shape[ens_dim] = ds_pred_window[ens_dim]
                template = xr.DataArray(np.nan).expand_dims(shape)
                fields = {name: template for name in needed.intersection(SERIES)}
                if budgets and has_q and ps_pred_window is not None:
                    try:
                        fields.update(_budget_values(ds_pred_window, ps_pred_window,
                                                     area_model, z_sfc_model,
                                                     model_level_dim_d, budgets))
                    except (ValueError, KeyError, AttributeError):
                        step_sp_method = "failed"
                for name, function in (("hydrostatic_rmse", compute_hydrostatic_imbalance),
                                       ("geostrophic_rmse", compute_geostrophic_imbalance)):
                    if name in needed:
                        try:
                            fields[name] = function(ds_pred_window, area_model, level_dim=model_level_dim_d)
                        except (ValueError, KeyError, AttributeError):
                            pass
                # a series built on the reference surface pressure at this lead's valid
                # time holds for this lead only
                ds_metrics = _compute_window(xr.Dataset(fields), pred_td_dim,
                                             None if _use_ref_sp else cache, "forecast")
                df_metrics = ds_metrics.to_dataframe().reset_index()

                # all members share one reference budget time series
                leads = np.sort(avail_tds)
                hours_ref = leads / np.timedelta64(1, "h")
                ref_water = ref_energy = np.full(leads.shape, np.nan)
                ref_names = {DRIFT[k] for k in selected.intersection(DRIFT)} - {"dry_mass_Eg"}
                if fit_drift and ref_names:
                    try:
                        ref = ds_ref_full.sel(time=init_time + leads).chunk({"time": 1})
                        ps = _get_ps(ref, ds_static, level_dim=ref_level_dim)
                        values = _budget_values(ref, ps, area, z_sfc, ref_level_dim, ref_names)
                        result = _compute_window(xr.Dataset(values).transpose("time"), "time",
                                                 cache, "reference")
                        if "water_mass_kg" in result:
                            ref_water = result.water_mass_kg.values
                        if "total_energy_J" in result:
                            ref_energy = result.total_energy_J.values
                    except (ValueError, KeyError, AttributeError) as exc:
                        _log(f"Reference drift unavailable: {exc}")

                for m in ens_members:
                    if ens_dim and ens_dim in df_metrics.columns:
                        df_m = df_metrics[df_metrics[ens_dim] == m].copy()
                    else:
                        df_m = df_metrics.copy()

                    df_m = df_m.sort_values(pred_td_dim)

                    hours_model = np.array([float(td / np.timedelta64(1, "h")) for td in df_m[pred_td_dim].values])
                    columns = [k for k in SERIES if k in selected]
                    if columns:
                        for _, row in df_m.iterrows():
                            ts_rows.append({
                                "date": date_str,
                                "forecast_hour": float(row[pred_td_dim] / np.timedelta64(1, "h")),
                                **{k: float(row[k]) for k in columns},
                                "sp_method": step_sp_method, "ensemble_member": m,
                            })

                    # the reference values are the same for every member
                    if m == ens_members[0]:
                        ref_hydro, ref_geo = None, None
                        if selected.intersection(SERIES[3:]):
                            ref_ld = _detect_level_dim(ds_ref_t)
                            try:
                                if "hydrostatic_rmse" in selected:
                                    ref_hydro = float(compute_hydrostatic_imbalance(ds_ref_t, area, level_dim=ref_ld))
                            except (ValueError, KeyError, AttributeError):
                                pass
                            try:
                                if "geostrophic_rmse" in selected:
                                    ref_geo = float(compute_geostrophic_imbalance(ds_ref_t, area, level_dim=ref_ld))
                            except (ValueError, KeyError, AttributeError):
                                pass

                    at_lead = df_m.loc[df_m[pred_td_dim] == lead_td]
                    for name, reference in zip(SERIES[3:], (ref_hydro, ref_geo)):
                        if name in selected and not at_lead.empty:
                            _append_summary(name, at_lead[name].item(), reference, ens_member=m)
                    if not fit_drift:
                        continue
                    missing = np.full(hours_model.shape, np.nan)
                    dry_vals, water_vals, energy_vals = (
                        df_m[k].values if k in df_m else missing for k in SERIES[:3]
                    )
                    if not np.array_equal(hours_model, hours_ref):
                        raise ValueError("Forecast/reference drift leads differ")
                    rates = compute_drift_percentages(
                        hours_model, dry_vals, water_vals, energy_vals,
                        hours_ref, ref_water, ref_energy,
                    )
                    # preserve the CLI baseline if early dry masses are missing
                    valid_dry = dry_vals[np.isfinite(dry_vals)]
                    if not np.isfinite(dry_vals[0]) and valid_dry.size:
                        baseline = valid_dry[0]
                        slope = compute_drift_slope(hours_model, dry_vals)
                        if baseline != 0:
                            rates["dry_mass_drift_pct_per_day"] = 100 * slope / baseline
                    # noth slopes must cover the same samples
                    for name, model_values, ref_values in (
                        ("water_mass_drift_pct_per_day", water_vals, ref_water),
                        ("total_energy_drift_pct_per_day", energy_vals, ref_energy),
                    ):
                        if not np.isfinite(model_values).all() or (
                            not np.isfinite(ref_values).all()
                        ):
                            rates[name] = np.nan
                    for name, rate in rates.items():
                        _append_summary(name, rate, ens_member=m)
        except (ValueError, KeyError, AttributeError) as exc:
            _log(f"    [{counter}] Drift metrics failed: {exc}")

    if (
        mode in ("joint", "prediction", "model")
        and ds_model_full is not None and selected.intersection(SPECTRAL | LAPSE)
    ):
        try:
            ds_ref_aligned = ds_ref_t if native else _align_ref_to_model(ds_ref_t, ds_model_t)
        except ValueError as exc:
            _log(f"    [{counter}] Grid alignment failed: {exc}")
            ds_ref_aligned = None

        if ds_ref_aligned is not None:
            spectra_list = spectra or [("KE", 500.0)]
            for m in (ens_members if selected.intersection(LAPSE) else []):
                if ens_dim and ens_dim in ds_model_t.dims:
                    ds_model_m = ds_model_t.sel({ens_dim: m})
                else:
                    ds_model_m = ds_model_t

                # Environmental Lapse Rate Wasserstein Distance
                try:
                    regions = tuple(k.removeprefix("lapse_rate_w1_") for k in sorted(selected)
                                    if k.startswith("lapse_rate_w1_"))
                    lr_results = compute_lapse_rate_wasserstein(
                        ds_model_m, ds_ref_aligned, area_model, regions=regions
                    ) if regions else {}
                    for band_key, w1_val in lr_results.items():
                        _append_summary(band_key, w1_val, None, ens_member=m)

                    # --- Lapse Rate Distribution ---
                    # Calculate Gamma explicitly
                    t_name_p = _find_var(ds_model_m, T_NAMES)
                    phi_name_p = _find_var(ds_model_m, PHI_NAMES)
                    t_name_r = _find_var(ds_ref_aligned, T_NAMES)
                    phi_name_r = _find_var(ds_ref_aligned, PHI_NAMES)

                    ld_p = _detect_level_dim(ds_model_m)
                    ld_r = _detect_level_dim(ds_ref_aligned)

                    def _get_gamma(ds, t_var, phi_var, ld, p_top=500.0, p_bot=850.0):
                        levels = ds[ld].values
                        idx_top = int(np.abs(levels - p_top).argmin())
                        idx_bot = int(np.abs(levels - p_bot).argmin())
                        t_top = ds[t_var].isel({ld: idx_top})
                        t_bot = ds[t_var].isel({ld: idx_bot})
                        phi_top = ds[phi_var].isel({ld: idx_top})
                        phi_bot = ds[phi_var].isel({ld: idx_bot})
                        return -9.80665 * (t_top - t_bot) / (phi_top - phi_bot) * 1000.0

                    if "lapse_rate_distribution" in selected and t_name_p and phi_name_p and t_name_r and phi_name_r:
                        gamma_pred = _get_gamma(ds_model_m, t_name_p, phi_name_p, ld_p)
                        gamma_ref = _get_gamma(ds_ref_aligned, t_name_r, phi_name_r, ld_r)

                        # Define region masks
                        lat_p = ds_model_m.latitude
                        regions = {
                            "tropics": (lat_p >= -30) & (lat_p <= 30),
                            "nh_mid": (lat_p > 30) & (lat_p <= 60),
                            "sh_mid": (lat_p >= -60) & (lat_p < -30)
                        }

                        bins = np.linspace(-15, 15, 61)

                        for band_key, mask in regions.items():
                            g_pred_vals = gamma_pred.where(mask, drop=True).values.ravel()
                            g_ref_vals = gamma_ref.where(mask, drop=True).values.ravel()
                            g_pred_vals = g_pred_vals[~np.isnan(g_pred_vals)]
                            g_ref_vals = g_ref_vals[~np.isnan(g_ref_vals)]

                            if len(g_pred_vals) > 0 and len(g_ref_vals) > 0:
                                hist_pred, _ = np.histogram(g_pred_vals, bins=bins, density=True)
                                hist_ref, _ = np.histogram(g_ref_vals, bins=bins, density=True)

                                for bi, b_val in enumerate(bins[:-1]):
                                    lr_dist_rows.append({
                                        "date": date_str,
                                        "lead_hours": lead_hours,
                                        "region": band_key,
                                        "bin_edge_lower": float(b_val),
                                        "freq_pred": float(hist_pred[bi]),
                                        "freq_ref": float(hist_ref[bi]),
                                        "ensemble_member": m,
                                    })
                except (ValueError, KeyError, AttributeError) as exc:
                    if "Distribution can't be empty" not in str(exc):
                        _log(f"    [{counter}] Lapse rate evaluation failed for member {m}: {exc}")

                    lr_results = {
                        "lapse_rate_wasserstein_nh_mid": np.nan,
                        "lapse_rate_wasserstein_sh_mid": np.nan,
                        "lapse_rate_wasserstein_tropics": np.nan,
                        "lapse_rate_wasserstein_global": np.nan,
                    }
                    for band_key, w1_val in lr_results.items():
                        _append_summary(band_key, w1_val, None, ens_member=m)

            for m in (ens_members if selected.intersection(SPECTRAL) else []):
                ds_model_m = ds_model_t.sel({ens_dim: m}) if ens_dim else ds_model_t
                # Configurable Target Spectra Evaluation
                targets = spectra_list if "spectrum" in selected else spectra_list[:1]
                for s_idx, (var_type, lvl_val) in enumerate(targets):
                    v_key = var_type.upper()
                    var_label = f"{v_key}_{int(lvl_val)}"

                    try:
                        if v_key == "KE":
                            k_p, e_p = compute_ke_spectrum(ds_model_m, level=lvl_val)
                            k_r, e_r = compute_ke_spectrum(ds_ref_aligned, level=lvl_val)
                        elif v_key in ("Q", "SPECIFIC_HUMIDITY"):
                            k_p, e_p = compute_q_spectrum(ds_model_m, level=lvl_val)
                            k_r, e_r = compute_q_spectrum(ds_ref_aligned, level=lvl_val)
                        else:
                            k_p, e_p = compute_scalar_spectrum(
                                ds_model_m, var_name=var_type, level=lvl_val
                            )
                            k_r, e_r = compute_scalar_spectrum(
                                ds_ref_aligned, var_name=var_type, level=lvl_val
                            )

                        n_min = min(len(e_p), len(e_r))
                        k_common = k_p[:n_min]
                        e_pred_c = e_p[:n_min]
                        e_ref_c = e_r[:n_min]

                        # Primary spectrum (first entry) generates summary metrics
                        if s_idx == 0 and selected.intersection({"effective_resolution_km", "small_scale_ratio"}):
                            eff_res_out = _find_effective_resolution(
                                k_common, e_pred_c, e_ref_c
                            )
                            L_eff, ratio = (
                                eff_res_out
                                if isinstance(eff_res_out, tuple)
                                else (eff_res_out, float("nan"))
                            )

                            _append_summary(
                                "effective_resolution_km", L_eff, None, ens_member=m
                            )
                            _append_summary(
                                "small_scale_ratio", ratio, None, ens_member=m
                            )
                        if s_idx == 0 and selected.intersection({"spectral_divergence", "spectral_residual"}):
                            s_div, s_res = compute_spectral_scores(e_pred_c, e_ref_c)
                            _append_summary(
                                "spectral_divergence", s_div, None, ens_member=m
                            )
                            _append_summary(
                                "spectral_residual", s_res, None, ens_member=m
                            )

                        for wi in range(n_min if "spectrum" in selected else 0):
                            spectrum_rows.append({
                                "date": date_str,
                                "lead_hours": lead_hours,
                                "variable": var_label,
                                "wavenumber": int(k_p[wi]),
                                "power_pred": float(e_p[wi]),
                                "power_ref": float(e_r[wi]),
                                "ensemble_member": m,
                            })
                    except (ValueError, KeyError, AttributeError) as exc:
                        _log(
                            f"    [{counter}] Spectrum {var_label} failed "
                            f"for member {m}: {exc}"
                        )

    if not any((summary_rows, ts_rows, spectrum_rows, lr_dist_rows)):
        _append_summary("ALL_METRICS_FAILED", None, None, ens_member=0)

    return summary_rows, ts_rows, spectrum_rows, lr_dist_rows


def _chunk_ids(data: Any, axis: int) -> np.ndarray:
    """Number of the stored chunk that holds each position along an axis."""
    sizes = data.chunks[axis] if isinstance(data, dask.array.Array) else (data.shape[axis],)
    return np.repeat(np.arange(len(sizes)), sizes)


def _whole_chunks(ds: xr.Dataset, dim: str, wanted: np.ndarray) -> xr.Dataset:
    """Select every stored chunk along dim that holds one of the wanted positions.

    Whole chunks cost no extra reads and keep the array layout, and so the rounding, of
    lazily read data. Variables may be chunked differently; each keeps its chunks.
    """
    keep = np.zeros(ds.sizes[dim], dtype=bool)
    for var in ds.data_vars.values():
        if dim in var.dims:
            chunk = _chunk_ids(var.data, var.get_axis_num(dim))
            keep |= np.isin(chunk, chunk[wanted])
    return ds.isel({dim: np.flatnonzero(keep)})


def _preload(
    datasets: List[Tuple[xr.Dataset, str, np.ndarray]], budget: float
) -> List[xr.Dataset]:
    """Read the stored chunks that hold the wanted positions along dim into memory, once.

    Variables that metrics read are loaded one by one while the budget (bytes) lasts; all
    other chunks stay lazy and are read where they are used, as before.
    """
    plans, hot = [], []
    for ds, dim, wanted in datasets:
        plan = {}
        for name in sorted(NEEDED_VARS.intersection(ds.data_vars)):
            data = ds[name].data
            if dim not in ds[name].dims or not isinstance(data, dask.array.Array):
                continue
            axis = ds[name].get_axis_num(dim)
            parts = [data.blocks[(slice(None),) * axis + (b,)] for b in range(data.numblocks[axis])]
            blocks = np.unique(_chunk_ids(data, axis)[wanted])
            size = sum(parts[b].nbytes for b in blocks)
            if blocks.size and size <= budget:
                budget -= size
                plan[name] = (axis, parts)
                hot += [(parts, b) for b in blocks]
        plans.append(plan)
    for (parts, b), part in zip(hot, dask.persist(*(parts[b] for parts, b in hot))):
        parts[b] = part
    return [ds.assign({name: ds[name].copy(data=dask.array.concatenate(parts, axis=axis))
                       for name, (axis, parts) in plan.items()})
            for (ds, _, _), plan in zip(datasets, plans)]


def _select_inputs(
    ds_model: Optional[xr.Dataset],
    ds_ref: xr.Dataset,
    date_str: str,
    lead_times: List[Tuple[str, np.timedelta64]],
    metrics: Optional[List[str]],
    preload_gb: float,
    cache: Dict[str, Any],
) -> Tuple[Optional[xr.Dataset], xr.Dataset]:  # preload_gb: this task's share
    """Keep the forecast steps and reference times of one date and preload the lead times.

    The selection contains everything _evaluate_one reads for these lead times. The data at
    the lead times are read into memory once, while the drift windows stream lazily and are
    computed once per task (see _compute_window).
    """
    init_time = np.datetime64(date_str, "ns")
    selected = set(METRICS if metrics is None else metrics)
    series = bool(selected.intersection(SERIES) or selected.intersection(DRIFT))
    drift = bool(selected.intersection(DRIFT))
    valid_times = {init_time + lead_td for _, lead_td in lead_times}
    ref_times = set(valid_times)
    preload = []
    if ds_model is not None:
        ds_model = _whole_chunks(ds_model, "time", ds_model.get_index("time").get_loc(init_time))
        pred_td_dim = _detect_pred_td_dim(ds_model)
        if pred_td_dim is not None:
            ds_init = ds_model.sel(time=init_time)
            steps = ds_init[pred_td_dim].values
            leads, keep, valid_times = set(), set(), set()
            for _, lead_td in lead_times:
                # same lead and drift window as the per-lead evaluation
                actual = _nearest_lead(ds_init, pred_td_dim, lead_td, cache)
                end = DRIFT_WINDOW_END.get(int(actual / np.timedelta64(1, "h")), actual)
                window = steps[(steps >= np.timedelta64(12, "h")) & (steps <= end)]
                if not series or len(window) < 2:
                    window = steps[:0]
                leads.add(actual)
                keep.update(window)
                valid_times.add(init_time + actual)
                if drift:
                    ref_times.update(init_time + window)
            ref_times.update(valid_times)
            ds_model = _whole_chunks(ds_model, pred_td_dim,
                                     np.flatnonzero(np.isin(steps, list(keep | leads))))
            # the full suite loads whole fields at each lead; series read few levels
            if metrics is None:
                steps = ds_model[pred_td_dim].values
                preload.append((ds_model, pred_td_dim, np.flatnonzero(np.isin(steps, list(leads)))))
    wanted = np.flatnonzero(np.isin(ds_ref.time.values, list(ref_times)))
    if not wanted.size:
        raise KeyError("No reference time matches the forecast")
    ds_ref = _whole_chunks(ds_ref, "time", wanted)
    # every member reads the reference at the valid times
    preload.insert(0, (ds_ref, "time", np.flatnonzero(np.isin(ds_ref.time.values, list(valid_times)))))
    loaded = _preload(preload, preload_gb * 1e9)
    return (loaded[1] if len(loaded) > 1 else ds_model), loaded[0]


def _load_coords(ds: xr.Dataset) -> xr.Dataset:
    """Load lazy coordinates once; Gaussian grids otherwise re-read them on every use."""
    return ds.assign_coords({name: coord.compute() for name, coord in ds.coords.items()
                             if coord.chunks})


def _evaluate_block(
    model_zarr_path: str,
    ref_zarr_path: str,
    date_str: str,
    members: Optional[List[int]],
    lead_times: List[Tuple[str, np.timedelta64]],
    first: int,
    total: int,
    mode: str,
    verbose: bool,
    static_zarr_path: Optional[str] = None,
    model_name: str = "model",
    extended_spectra: bool = False,
    inputs: Optional[InputSelection] = None,
    spectra: Optional[List[Tuple[str, float]]] = None,
    metrics: Optional[List[str]] = None,
    threads: int = 1,
    preload_gb: float = DEFAULT_PRELOAD_GB,
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Evaluate all lead times of one date for a block of ensemble members.

    The stores are opened once and the data that the lead times share are read once,
    instead of once per lead time. Arguments not listed match _evaluate_one.

    Args:
        members: Positions of the ensemble members in this block, or None for all members.
        lead_times: List of (label, timedelta) lead times.
        first: Evaluation counter of the first lead time, for progress messages.
        threads: Dask threads for this task.
        preload_gb: Memory (GB) this task may fill with inputs; the rest is read lazily.

    Returns:
        One (summary_rows, ts_rows, spectrum_rows, lr_dist_rows) tuple per lead time, or the
        exception that lead time raised.
    """
    _set_scheduler(threads)
    ds_model = None
    cache: Dict[str, Any] = {}
    if mode in ("joint", "prediction", "model"):
        ds_model = _load_coords(open_zarr_anonymous(model_zarr_path))
        if "init_time" in ds_model.dims:
            ds_model = ds_model.rename({"init_time": "time"})
        try:  # missing leads are found on the first member of the store, as before
            ds_init = ds_model.sel(time=np.datetime64(date_str, "ns"))
            pred_td_dim = _detect_pred_td_dim(ds_init)
            if pred_td_dim in ds_init.dims:
                _nearest_lead(ds_init, pred_td_dim, lead_times[0][1], cache)
        except (KeyError, ValueError, AttributeError, RuntimeError, OSError):
            pass  # each lead time then finds its lead, or reports the failure, as before
        if members is not None:
            ens_dim = _detect_ensemble_dim(ds_model)
            # positions alone would relabel the members of later blocks
            if ens_dim not in ds_model.coords:
                ds_model = ds_model.assign_coords({ens_dim: np.arange(ds_model.sizes[ens_dim])})
            ds_model = ds_model.isel({ens_dim: members})
    ds_ref = _load_coords(open_zarr_anonymous(ref_zarr_path))
    if "valid_time" in ds_ref.dims:
        ds_ref = ds_ref.rename({"valid_time": "time"})
    # static fields come from the first time of the full reference store
    static = static_zarr_path or ds_ref
    # select before preloading, so dropped levels and fields use no memory
    inputs = inputs or InputSelection()
    ds_model = inputs.apply(ds_model, "forecast")
    ds_ref = inputs.apply(ds_ref, "reference")
    try:
        ds_model, ds_ref = _select_inputs(ds_model, ds_ref, date_str, lead_times, metrics,
                                          preload_gb, cache)
    except (KeyError, ValueError, AttributeError, RuntimeError, OSError) as exc:
        # each lead time then reads lazily, or reports the missing data, as before
        if verbose:
            print(f"  {date_str}: reading lazily ({exc})", flush=True)

    def window_end(i: int) -> np.timedelta64:
        lead_td = lead_times[i][1]
        return DRIFT_WINDOW_END.get(int(lead_td / np.timedelta64(1, "h")), lead_td)

    # the longest drift window first, so shorter windows reuse its series
    results: List[Any] = [None] * len(lead_times)
    for i in sorted(range(len(lead_times)), key=window_end, reverse=True):
        lead_label, lead_td = lead_times[i]
        # a failing lead time loses only its own rows, as when it was a task of its own
        try:
            results[i] = _evaluate_one(
                ds_model, ds_ref, date_str, lead_label, lead_td, first + i, total, mode, verbose,
                static, model_name, extended_spectra, inputs, spectra, metrics,
                threads=threads, cache=cache,
            )
        except (KeyError, ValueError, AttributeError, RuntimeError, OSError) as exc:
            results[i] = exc
    return results


def _layout_difference(first: xr.Dataset, other: xr.Dataset) -> Optional[str]:
    """Name what differs between two prediction stores apart from their dates, if anything."""
    pair = (first, other)
    variables = [{name: var.dims for name, var in ds.data_vars.items()} for ds in pair]
    if variables[0] != variables[1]:
        return "variables or their dimensions"
    sizes = [{dim: size for dim, size in ds.sizes.items() if dim != "time"} for ds in pair]
    for dim in sorted(set(sizes[0]) | set(sizes[1])):
        if sizes[0].get(dim) != sizes[1].get(dim):
            return f"the size of dimension {dim} ({sizes[0].get(dim)} and {sizes[1].get(dim)})"
    for name in sorted(set(first.indexes) | set(other.indexes)):
        if name == "time":
            continue
        if name not in first.indexes or name not in other.indexes or not (
            first.get_index(name).equals(other.get_index(name))
        ):
            return f"coordinate {name}"
    return None


# ============================================================================
# Object-Oriented Evaluation Pipeline
# ============================================================================


class EvaluationPipeline:
    """Object-oriented execution pipeline for physics metric evaluations."""

    def __init__(self, config: EvaluationConfig) -> None:
        """Initialize pipeline with evaluation configuration."""
        self.config = config
        self._opened: Dict[str, xr.Dataset] = {}

    def _prediction(self, store: str) -> xr.Dataset:
        """Open a prediction store once while tasks are planned, with its dates along time."""
        if store not in self._opened:
            ds = open_zarr_anonymous(store)
            if "init_time" in ds.dims:
                ds = ds.rename({"init_time": "time"})
            self._opened[store] = ds
        return self._opened[store]

    def _check_inputs(self, stores: Dict[str, str]) -> None:
        """Fail before any task when a requested level or the sea-level pressure is absent.

        A task that fails only loses its own rows, so every prediction store and the
        reference are checked once, up front.
        """
        inputs = self.config.inputs
        if inputs == InputSelection():
            return
        if self.config.mode in ("joint", "prediction", "model"):
            for store in dict.fromkeys(stores.values()):
                inputs.apply(self._prediction(store), "forecast")
        inputs.apply(_open(self.config.ref_zarr), "reference")

    def _date_stores(self) -> Dict[str, str]:
        """Find the prediction store that holds each date.

        Several stores must have the same variables, dimensions and coordinates apart from
        time, and no date may be in two of them. A date that no store holds goes to the first
        store, whose task then reports the date as missing, as with a single store.
        """
        stores = self.config.prediction_zarr
        if isinstance(stores, str) or self.config.mode not in ("joint", "prediction", "model"):
            first = stores if isinstance(stores, str) else stores[0]
            return dict.fromkeys(self.config.dates, first)
        owner: Dict[np.datetime64, str] = {}
        for store in stores:
            ds = self._prediction(store)
            if "time" not in ds.dims:
                raise ValueError(f"Prediction store {store} has no time dimension")
            difference = _layout_difference(self._prediction(stores[0]), ds)
            if difference:
                raise ValueError(
                    f"Prediction stores {stores[0]} and {store} differ in {difference}"
                )
            for time in ds.get_index("time").values.astype("datetime64[ns]"):
                if time in owner:
                    raise ValueError(
                        f"Date {np.datetime_as_string(time, unit='s')} is in both prediction "
                        f"stores {owner[time]} and {store}"
                    )
                owner[time] = store
        return {
            date_str: owner.get(np.datetime64(date_str, "ns"), stores[0])
            for date_str in self.config.dates
        }

    def _work_items(
        self, stores: Optional[Dict[str, str]] = None
    ) -> List[Tuple[int, str, Optional[List[int]]]]:
        """Split each date into blocks of ensemble members, enough to keep all workers busy.

        Args:
            stores: The prediction store of each date (default: from _date_stores).
        """
        if stores is None:
            stores = self._date_stores()
        starts, times = np.array([], dtype=int), set()
        if self.config.mode in ("joint", "prediction", "model"):
            try:
                cuts = None
                for store in dict.fromkeys(stores.values()):
                    ds = self._prediction(store)
                    ens_dim = _detect_ensemble_dim(ds)
                    if ens_dim:
                        # a block starts only where every variable of every store starts
                        # a stored chunk
                        if cuts is None:
                            cuts = np.ones(ds.sizes[ens_dim], dtype=bool)
                        for var in ds.data_vars.values():
                            if ens_dim in var.dims:
                                cuts &= np.diff(
                                    _chunk_ids(var.data, var.get_axis_num(ens_dim)), prepend=-1
                                ) > 0
                    if "time" in ds.dims:
                        times.update(ds["time"].values)
                if cuts is not None:
                    n = len(cuts)
                    starts = np.maximum.accumulate(np.where(cuts, np.arange(n), 0))
            except Exception as exc:  # the tasks then report unreadable stores as before
                if self.config.verbose:
                    print(f"  One task per date: {exc}")
        dates = self.config.dates
        blocks = min(len(set(starts)), -(-self.config.workers // max(len(dates), 1)))
        # members fall into blocks of about equal size, whole stored chunks at a time
        group = starts * blocks // max(len(starts), 1)
        items: List[Tuple[int, str, Optional[List[int]]]] = []
        for d, date_str in enumerate(dates):
            # a date missing from the forecast gives one error row per lead time
            if blocks > 1 and np.datetime64(date_str, "ns") in times:
                for g in np.unique(group):
                    items.append((d, date_str, np.flatnonzero(group == g).tolist()))
            else:
                items.append((d, date_str, None))
        return items

    def run(self) -> pd.DataFrame:
        """Execute the physics evaluation pipeline across all requested dates and lead times."""
        lead_times = self.config.lead_times
        n_combos = len(self.config.dates) * len(lead_times)
        stores = self._date_stores()
        self._check_inputs(stores)
        work_items = self._work_items(stores)
        self._opened.clear()  # each task opens its own store again
        tasks = max(min(self.config.workers, len(work_items)), 1)
        threads = -(-self.config.workers // max(len(work_items), 1))
        # --preload-gb bounds the whole run, so split it over the tasks running at once

        if self.config.verbose:
            prediction = self.config.prediction_zarr
            if not isinstance(prediction, str):
                prediction = f"{len(prediction)} stores, the first {prediction[0]}"
            print("\n" + "=" * 70)
            print("  PHYSICS EVALUATION — WeatherBench 2 Zarr Streaming")
            print("=" * 70)
            print(f"  Prediction : {prediction}")
            print(f"  Reference  : {self.config.ref_zarr}")
            print(f"  Dates      : {len(self.config.dates)}")
            print(f"  Lead times : {[label for label, _ in lead_times]}")
            print(f"  Total evals: {n_combos}")
            print(f"  Tasks      : {len(work_items)} ({threads} threads each)")
            print(f"  Workers    : {self.config.workers}")
            print(f"  Mode       : {self.config.mode}")
            print(f"  Output     : {self.config.output_csv}")
            print("=" * 70)

        all_rows: List[Dict[str, Any]] = []
        all_ts_rows: List[Dict[str, Any]] = []
        all_spectrum_rows: List[Dict[str, Any]] = []
        all_lr_dist_rows: List[Dict[str, Any]] = []
        results: List[Any] = [None] * len(work_items)

        TASK_TIMEOUT = 600

        with ProcessPoolExecutor(max_workers=self.config.workers) as pool:
            futures = {}
            for idx, (d, date_str, members) in enumerate(work_items):
                fut = pool.submit(
                    _evaluate_block,
                    stores[date_str],
                    self.config.ref_zarr,
                    date_str,
                    members,
                    lead_times,
                    d * len(lead_times) + 1,
                    n_combos,
                    self.config.mode,
                    self.config.verbose,
                    self.config.static_zarr,
                    self.config.model_name,
                    self.config.extended_spectra,
                    self.config.inputs,
                    self.config.spectra,
                    self.config.metrics,
                    threads,
                    self.config.preload_gb / tasks,
                )
                futures[fut] = (idx, date_str)

            completed_futures = as_completed(futures)
            if self.config.verbose and tqdm is not None:
                completed_futures = tqdm(
                    completed_futures,
                    total=len(work_items),
                    desc="Evaluating physics metrics",
                    unit="task",
                )

            for fut in completed_futures:
                idx, date_str = futures[fut]
                try:
                    results[idx] = fut.result(timeout=TASK_TIMEOUT)
                except TimeoutError:
                    if self.config.metrics is not None:
                        raise
                    if self.config.verbose:
                        print(
                            f"\n  ⚠ Task {idx + 1} ({date_str}) "
                            f"timed out after {TASK_TIMEOUT}s."
                        )
                except (
                    KeyError,
                    ValueError,
                    AttributeError,
                    RuntimeError,
                    OSError,
                    IOError,
                ) as exc:
                    results[idx] = [exc] * len(lead_times)

        # Each (date, lead time) gets the outcome it had as one task over all members:
        # a failure in any member block fails it. Rows follow date, lead time and member.
        markers = ("ERROR", "ALL_METRICS_FAILED")
        for d, date_str in enumerate(self.config.dates):
            blocks = [res for k, res in enumerate(results) if work_items[k][0] == d and res]
            for i, (lead_label, _) in enumerate(lead_times):
                parts = [b[i] for b in blocks]
                failed = next((p for p in parts if isinstance(p, Exception)), None)
                if failed is not None:
                    if self.config.metrics is not None:
                        raise failed
                    if self.config.verbose:
                        print(f"\n  ⚠ Worker exception ({date_str} {lead_label}): {failed}")
                    continue
                error = [r for p in parts for r in p[0] if r.get("metric_name") == "ERROR"]
                if error:
                    if self.config.verbose:
                        err_msg = (
                            f"  ⚠ Data loading failed for {date_str} ({lead_label}). "
                            f"Verify that {date_str} exists in your prediction "
                            f"and reference Zarr stores."
                        )
                        if tqdm is not None:
                            tqdm.write(err_msg)
                        else:
                            print(err_msg)
                    all_rows.append(error[0])
                    continue
                rows = [[r for r in p[0] if r.get("metric_name") not in markers] for p in parts]
                if not any(rows) and not any(p[1] or p[2] or p[3] for p in parts):
                    all_rows.extend([r for p in parts for r in p[0]][:1])
                    continue
                for summary_rows, (_, ts_rows, spectrum_rows, lr_dist_rows) in zip(rows, parts):
                    all_rows.extend(summary_rows)
                    all_ts_rows.extend(ts_rows)
                    all_spectrum_rows.extend(spectrum_rows)
                    all_lr_dist_rows.extend(lr_dist_rows)

        if not any((all_rows, all_ts_rows, all_spectrum_rows, all_lr_dist_rows)):
            if self.config.verbose:
                print("\n  ⚠ No successful results obtained.")
            return pd.DataFrame()

        all_rows.sort(
            key=lambda r: (
                r["date"],
                r["lead_time_hours"],
                r["metric_name"],
                r.get("ensemble_member", 0),
            )
        )
        df = pd.DataFrame(all_rows)
        self.config.output_csv.parent.mkdir(parents=True, exist_ok=True)
        if all_rows:
            df.to_csv(self.config.output_csv, index=False)

        if self.config.verbose and all_rows:
            print(f"\n  ✓ Summary saved → {self.config.output_csv} ({len(df)} rows)")

        if all_ts_rows:
            year_str = self.config.dates[0][:4] if self.config.dates else "unknown"
            ts_csv = (
                self.config.output_csv.parent
                / f"time_series_{self.config.model_name}_{year_str}.csv"
            )
            df_ts = pd.DataFrame(all_ts_rows)
            df_ts.drop_duplicates(
                subset=["date", "forecast_hour", "ensemble_member"], inplace=True
            )
            df_ts.sort_values(["date", "forecast_hour", "ensemble_member"], inplace=True)
            df_ts.to_csv(ts_csv, index=False)
            if self.config.verbose:
                print(f"  ✓ Time series saved → {ts_csv} ({len(df_ts)} rows)")

        if all_spectrum_rows:
            year_str = self.config.dates[0][:4] if self.config.dates else "unknown"
            spectra_csv = (
                self.config.output_csv.parent / f"spectra_{self.config.model_name}_{year_str}.csv"
            )
            df_spec = pd.DataFrame(all_spectrum_rows)
            df_spec.to_csv(spectra_csv, index=False)
            if self.config.verbose:
                print(f"  ✓ Spectra saved → {spectra_csv} ({len(df_spec)} rows)")

        if all_lr_dist_rows:
            year_str = self.config.dates[0][:4] if self.config.dates else "unknown"
            lr_dist_csv = (
                self.config.output_csv.parent / f"lapse_rate_dist_{self.config.model_name}_{year_str}.csv"
            )
            df_lr = pd.DataFrame(all_lr_dist_rows)
            df_lr.to_csv(lr_dist_csv, index=False)
            if self.config.verbose:
                print(f"  ✓ Lapse rate dists saved → {lr_dist_csv} ({len(df_lr)} rows)")

        return df


def run_evaluation(
    dates: List[str],
    output_csv: Path,
    mode: str = "joint",
    workers: int = DEFAULT_WORKERS,
    verbose: bool = True,
    prediction_zarr: Union[str, List[str]] = DEFAULT_MODEL_ZARR,
    ref_zarr: str = REF_ZARR,
    model_name: str = "model",
    lead_times: Optional[List[Tuple[str, np.timedelta64]]] = None,
    static_zarr: Optional[str] = None,
    extended_spectra: bool = False,
    inputs: Optional[InputSelection] = None,
    spectra: Optional[List[Tuple[str, float]]] = None,
    metrics: Optional[List[str]] = None,
    preload_gb: float = DEFAULT_PRELOAD_GB,
) -> pd.DataFrame:
    """Backward-compatible wrapper function for running evaluation pipeline.

    Args:
        dates: List of ISO date strings to evaluate.
        output_csv: Path object for destination summary CSV.
        mode: Evaluation mode ('joint', 'ref', 'model').
        workers: Parallel worker process count.
        verbose: Enable detailed progress logging.
        prediction_zarr: URL/Path to prediction dataset, or a list of stores that hold
            different initialisation dates with the same variables and coordinates.
        ref_zarr: URL/Path to reference dataset.
        model_name: Name identifier for evaluated model.
        lead_times: Optional list of (label, timedelta) lead times.
        static_zarr: Optional path to static fields Zarr.
        extended_spectra: Compute extra Q and 850hPa KE spectra.
        inputs: Pressure levels and surface-pressure source; None keeps everything.
        spectra: List of (variable, level) tuples for spectral analysis.
        preload_gb: Memory (GB) the run may fill with input data that lead times share.

    Returns:
        pandas DataFrame containing output evaluation summary table.
    """
    config = EvaluationConfig(
        dates=dates,
        output_csv=output_csv,
        mode=mode,
        workers=workers,
        verbose=verbose,
        prediction_zarr=prediction_zarr,
        ref_zarr=ref_zarr,
        model_name=model_name,
        lead_times=lead_times,
        static_zarr=static_zarr,
        extended_spectra=extended_spectra,
        inputs=inputs or InputSelection(),
        spectra=spectra,
        metrics=metrics,
        preload_gb=preload_gb,
    )
    pipeline = EvaluationPipeline(config)
    return pipeline.run()


# ============================================================================
# CLI Command Entrypoint
# ============================================================================


def main() -> None:
    """CLI entrypoint for physmetrics-run command."""
    parser = argparse.ArgumentParser(
        description="Physics evaluation for AI weather models (WB2 Zarr streaming)"
    )
    parser.add_argument("--year", type=int, default=2020, help="Year to evaluate (default: 2020).")
    parser.add_argument(
        "--dates", nargs="+", default=None, help="Dates to evaluate (e.g. 2020-01-01 2020-01-15)."
    )
    parser.add_argument(
        "--month", type=str, default=None, help="Evaluate all days of month (e.g. 2020-01)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Worker process count (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument("--output", type=str, default=None, help="Output CSV file path.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for generated CSV files.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["joint", "ref", "reference", "prediction", "model"],
        default="joint",
        help="Evaluation mode.",
    )
    parser.add_argument("--model", type=str, default="model", help="Model identifier name.")
    parser.add_argument(
        "--prediction-zarr",
        type=str,
        nargs="+",
        default=DEFAULT_MODEL_ZARR,
        help="Path/URL to prediction Zarr, or several stores that hold different dates.",
    )
    parser.add_argument(
        "--ref-zarr", type=str, default=REF_ZARR, help="Path/URL to reference Zarr."
    )
    parser.add_argument(
        "--lead-times",
        type=str,
        default=None,
        help="Comma-separated lead times (e.g. '12h,5d,10d').",
    )
    parser.add_argument(
        "--static-zarr", type=str, default=None, help="Path/URL to static fields Zarr."
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress output logging.")
    parser.add_argument(
        "--extended-spectra", action="store_true", help="Compute additional spectra."
    )
    parser.add_argument(
        "--surface-pressure", choices=SURFACE_PRESSURE_SOURCES, default="auto",
        help="auto: a dataset's own surface pressure, else rebuilt from mean sea-level "
             "pressure; msl: always rebuilt from mean sea-level pressure (default: auto).",
    )
    parser.add_argument(
        "--levels", type=int, nargs="+", default=None,
        help="Pressure levels (hPa) to evaluate in forecast and reference (default: all).",
    )
    parser.add_argument(
        "--spectra", type=str, default=None,
        help="Comma-separated target spectra (e.g. 'KE:500,Q:500,T:850')."
    )

    parser.add_argument("--metrics", nargs="+", choices=sorted(METRICS),
                        help="Compute the named diagnostics (default: standard suite).")
    parser.add_argument(
        "--preload-gb", type=float, default=DEFAULT_PRELOAD_GB,
        help="Memory (GB) the whole run may fill with input data that several lead times "
             f"share (default: {DEFAULT_PRELOAD_GB:g}); the rest is read lazily.",
    )
    args = parser.parse_args()
    dates = _resolve_dates(args)

    output_dir = Path(args.output_dir)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = output_dir / summary_csv_name(args.model, dates)

    lt = _parse_lead_times(args.lead_times) if args.lead_times else None
    spec_list = _parse_spectra_spec(args.spectra) if args.spectra else None

    run_evaluation(
        dates=dates,
        output_csv=output_path,
        mode=args.mode,
        workers=args.workers,
        verbose=not args.quiet,
        prediction_zarr=args.prediction_zarr,
        ref_zarr=args.ref_zarr,
        model_name=args.model,
        lead_times=lt,
        static_zarr=args.static_zarr,
        extended_spectra=args.extended_spectra,
        inputs=InputSelection(args.surface_pressure, args.levels),
        spectra=spec_list,
        metrics=args.metrics,
        preload_gb=args.preload_gb,
    )


if __name__ == "__main__":
    main()

