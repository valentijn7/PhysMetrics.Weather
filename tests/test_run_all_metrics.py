"""Unit tests for run_all_metrics.py CLI runner and helper functions."""

import argparse
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from physmetrics_weather import run_all_metrics as runner

from physmetrics_weather.run_all_metrics import (
    _align_ref_to_model,
    _grids_match,
    _parse_lead_times,
    _resolve_dates,
)


def test_parse_lead_times():
    """Test parsing of lead-time specification strings."""
    parsed = _parse_lead_times("12h,5d,10d")
    assert len(parsed) == 3
    assert parsed[0] == ("12h", np.timedelta64(12, "h"))
    assert parsed[1] == ("5d", np.timedelta64(120, "h"))
    assert parsed[2] == ("10d", np.timedelta64(240, "h"))

    with pytest.raises(ValueError):
        _parse_lead_times("invalid_time")


def test_resolve_dates():
    """Test resolution of date arguments."""
    args = argparse.Namespace(dates=["2022-01-01", "2022-01-02"], month=None, year=2022)
    resolved = _resolve_dates(args)
    assert resolved == ["2022-01-01T00:00:00", "2022-01-02T00:00:00"]

    args_month = argparse.Namespace(dates=None, month="2022-02", year=2022)
    resolved_month = _resolve_dates(args_month)
    assert len(resolved_month) == 28


def test_grids_match():
    """Test dataset grid matching comparison."""
    lats = np.linspace(90, -90, 32)
    lons = np.linspace(0, 350, 64)

    ds_a = xr.Dataset(coords={"latitude": lats, "longitude": lons})
    ds_b = xr.Dataset(coords={"latitude": lats, "longitude": lons})
    ds_c = xr.Dataset(coords={"latitude": np.linspace(90, -90, 16), "longitude": lons})

    assert _grids_match(ds_a, ds_b) is True
    assert _grids_match(ds_a, ds_c) is False


def test_align_ref_to_model():
    """Test grid alignment between reference and model datasets."""
    lats_ref = np.linspace(90, -90, 33)
    lats_mod = np.linspace(90, -90, 32)
    lons = np.linspace(0, 350, 64)

    ds_ref = xr.Dataset(
        data_vars={"temp": (["latitude", "longitude"], np.zeros((33, 64)))},
        coords={"latitude": lats_ref, "longitude": lons},
    )
    ds_mod = xr.Dataset(
        data_vars={"temp": (["latitude", "longitude"], np.zeros((32, 64)))},
        coords={"latitude": lats_mod, "longitude": lons},
    )

    aligned = _align_ref_to_model(ds_ref, ds_mod)
    assert aligned.sizes["latitude"] == 32


def _two_lead_datasets():
    init = np.datetime64("2020-01-01", "ns")
    leads = np.array([12, 24], dtype="timedelta64[h]")
    ref = xr.Dataset(coords={
        "time": init + leads, "level": [500, 850],
        "latitude": [-60., 0., 60.], "longitude": [0., 90., 180., 270.],
    })
    dims = ("time", "level", "latitude", "longitude")
    state = {"t": 280., "q": 0.01, "z": 0., "u": 0., "v": 0.}
    for name, value in state.items():
        ref[name] = (dims, np.full((2, 2, 3, 4), value))
    ref["surface_pressure"] = xr.ones_like(ref.t.isel(level=0, drop=True)) * 1e5
    ref["surface_pressure"][1] = 101000.
    surface = ref.z.isel(time=0, level=0, drop=True)
    ref["geopotential_at_surface"] = xr.zeros_like(surface)
    pred = ref.drop_vars("geopotential_at_surface")
    pred = pred.rename(time="prediction_timedelta")
    pred = pred.assign_coords(prediction_timedelta=leads).expand_dims(time=[init])
    members = xr.IndexVariable("ens", [0, 1])
    pred = xr.concat([pred, pred], dim=members, data_vars="all")
    pred["surface_pressure"][1] = 100000.
    return pred, ref, leads


@pytest.mark.parametrize("missing_reference", [False, True])
def test_cli_matches_reference_budget_trends(monkeypatch, missing_reference):
    pred, ref, leads = _two_lead_datasets()
    if missing_reference:
        ref = ref.isel(time=[1])
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    rows, *_ = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "24h", leads[-1], 1, 1, "joint", False
    )
    for name in ("water_mass_drift_pct_per_day", "total_energy_drift_pct_per_day"):
        values = [r["model_value"] for r in rows if r["metric_name"] == name]
        assert len(values) == 2
        if missing_reference:
            assert np.isnan(values).all()
        else:
            np.testing.assert_allclose(values, [0., -2.], atol=1e-9)


def test_balance_summary_pairs_12h_forecast_with_12h_reference(monkeypatch):
    pred, ref, leads = _two_lead_datasets()
    pred["surface_pressure"] = pred.surface_pressure + 200 * pred.ens
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)

    # Distinct lead/member markers isolate time pairing from numerical kernels.
    def marker(ds, area, level_dim):
        return ds.surface_pressure.isel(latitude=0, longitude=0, drop=True)

    monkeypatch.setattr(runner, "compute_hydrostatic_imbalance", marker)
    monkeypatch.setattr(runner, "compute_geostrophic_imbalance", marker)
    rows, series, *_ = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "12h", leads[0], 1, 1, "joint", False
    )
    for metric in ("hydrostatic_rmse", "geostrophic_rmse"):
        actual = {
            (row["lead_time_hours"], row["ensemble_member"]):
                (row["model_value"], row["ref_value"])
            for row in rows if row["metric_name"] == metric
        }
        assert actual == {(12, 0): (100000., 100000.), (12, 1): (100200., 100000.)}
        assert any(row["forecast_hour"] == 24 and row[metric] == 101000.
                   for row in series)


def test_single_lead_emits_balance_and_budgets_without_drift(monkeypatch):
    pred, ref, leads = _two_lead_datasets()
    stores = {"pred": pred.isel(prediction_timedelta=[0]), "ref": ref.isel(time=[0])}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    with pytest.warns(UserWarning, match="insufficient leads for drift rates"):
        rows, series, *_ = runner._evaluate_one(
            "pred", "ref", "2020-01-01", "12h", leads[0], 1, 1, "joint", False
        )
    assert {r["metric_name"] for r in rows} == {"hydrostatic_rmse", "geostrophic_rmse"}
    assert {(r["forecast_hour"], r["ensemble_member"]) for r in series} == {(12, 0), (12, 1)}
    assert all(np.isfinite(r["dry_mass_Eg"]) for r in series)


@pytest.mark.parametrize("gaussian", [False, True])
def test_selected_metric_matches_full_run(monkeypatch, gaussian):
    pred, ref, leads = _two_lead_datasets()
    init = np.datetime64("2020-01-01T06", "ns")
    pred = pred.assign_coords(time=[init])
    ref = ref.assign_coords(time=init + leads)
    if gaussian:
        nodes, _ = np.polynomial.legendre.leggauss(6)
        counts = [4, 6, 8, 8, 6, 4]
        coords = {
            "latitude": ("cell", np.repeat(np.degrees(np.arcsin(nodes)), counts)),
            "longitude": ("cell", np.concatenate([np.arange(n) * 360 / n for n in counts])),
        }

        def on_rings(ds):
            return ds.isel(latitude=0, longitude=0, drop=True).expand_dims(
                cell=sum(counts)
            ).assign_coords(coords)

        pred, ref = on_rings(pred), on_rings(ref)
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    # The regular-grid fixture is too small for a meaningful spectrum.
    if not gaussian:
        monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    args = ("pred", "ref", str(init), "12h", leads[0], 1, 1, "joint", False)
    if gaussian:
        with pytest.warns(UserWarning, match="Omitted .*spectrum"):
            full, series, *_ = runner._evaluate_one(*args)
        with pytest.warns(UserWarning, match="Omitted .*spectrum"):
            with pytest.raises(ValueError, match="Gaussian spectral transform"):
                runner._evaluate_one(*args, metrics=["spectrum"])
    else:
        full, series, *_ = runner._evaluate_one(*args)
    name = "hydrostatic_rmse"
    stores["ref"] = ref.drop_vars("geopotential_at_surface")
    selected, _, *_ = runner._evaluate_one(*args, metrics=[name])
    expected = [r for r in full if r["metric_name"] == name]
    assert len(selected) == len(expected) == 2
    for actual, original in zip(selected, expected):
        for key in ("date", "lead_time_hours", "ensemble_member", "metric_name"):
            assert actual[key] == original[key]
        assert np.isfinite(actual["model_value"])
        assert actual["model_value"] == pytest.approx(original["model_value"])
        assert actual["ref_value"] == pytest.approx(original["ref_value"])
    summary, only_water, *_ = runner._evaluate_one(*args, metrics=["water_mass_kg"])
    assert not summary
    assert len(series) == len(only_water) == 4
    for actual, original in zip(only_water, series):
        assert "total_energy_J" not in actual
        assert actual["water_mass_kg"] == pytest.approx(original["water_mass_kg"])


def _rows_for(results, members):
    return [[[r for r in rows if r.get("ensemble_member", 0) in members] for rows in result]
            for result in results]


@pytest.mark.parametrize("members", [None, [1]])
@pytest.mark.parametrize("preload_gb", [0., 4.])
def test_block_matches_lead_by_lead_evaluation(monkeypatch, members, preload_gb):
    pred, ref, leads = _two_lead_datasets()
    pred["surface_pressure"] = pred.surface_pressure + 200 * pred.ens
    # one stored chunk per member and level, as in Otter forecasts
    stores = {"pred": pred.chunk({"ens": 1, "level": 1}), "ref": ref.chunk({"time": 1})}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    lead_times = [("12h", leads[0]), ("24h", leads[1])]
    expected = [
        runner._evaluate_one("pred", "ref", "2020-01-01", label, td, i + 1, 2, "joint", False)
        for i, (label, td) in enumerate(lead_times)
    ]
    actual = runner._evaluate_block(
        "pred", "ref", "2020-01-01", members, lead_times, 1, 2, "joint", False,
        preload_gb=preload_gb,
    )
    labels = [0, 1] if members is None else members
    assert any(rows for result in actual for rows in result)
    np.testing.assert_equal(_rows_for(actual, labels), _rows_for(expected, labels))


def test_work_items_keep_stored_member_chunks_together(monkeypatch):
    pred, _, _ = _two_lead_datasets()
    pred = xr.concat([pred] * 3, dim="ens").assign_coords(ens=np.arange(6))
    stores = {"pred": pred.chunk({"ens": (2, 2, 1, 1)})}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    config = runner.EvaluationConfig(
        dates=["2020-01-01", "2020-01-05"], output_csv=None, prediction_zarr="pred", workers=6,
    )
    items = runner.EvaluationPipeline(config)._work_items()
    # three tasks per date, while a date missing from the forecast keeps one task
    assert items == [(0, "2020-01-01", [0, 1]), (0, "2020-01-01", [2, 3]),
                     (0, "2020-01-01", [4, 5]), (1, "2020-01-05", None)]


def test_pipeline_rows_follow_dates_leads_and_members(tmp_path):
    pred, ref, leads = _two_lead_datasets()
    pred["surface_pressure"] = pred.surface_pressure + 200 * pred.ens
    pred.chunk({"ens": 1, "level": 1}).to_zarr(tmp_path / "pred.zarr", zarr_format=2)
    ref.chunk({"time": 1}).to_zarr(tmp_path / "ref.zarr", zarr_format=2)
    lead_times = [("24h", leads[1]), ("12h", leads[0])]
    metrics = ["hydrostatic_rmse", "water_mass_kg", "water_mass_drift_pct_per_day"]
    tables = []
    for workers in (1, 2):
        out = tmp_path / f"w{workers}"
        runner.run_evaluation(
            ["2020-01-01"], out / "summary.csv", workers=workers, verbose=False,
            prediction_zarr=str(tmp_path / "pred.zarr"), ref_zarr=str(tmp_path / "ref.zarr"),
            lead_times=lead_times, metrics=metrics,
        )
        tables.append([(out / name).read_text() for name in sorted(p.name for p in out.iterdir())])
    expected = [
        runner._evaluate_one(str(tmp_path / "pred.zarr"), str(tmp_path / "ref.zarr"),
                             "2020-01-01", label, td, 1, 2, "joint", False, metrics=metrics)
        for label, td in lead_times
    ]
    assert tables[0] == tables[1]
    summary = sorted((r["lead_time_hours"], r["metric_name"], r["ensemble_member"], r["model_value"])
                     for result in expected for r in result[0])
    written = pd.read_csv(tmp_path / "w2" / "summary.csv")
    assert sorted(zip(written.lead_time_hours, written.metric_name, written.ensemble_member,
                      written.model_value)) == summary


def _two_dates():
    """Return a forecast with two initialisation dates, and a reference for both."""
    pred, ref, leads = _two_lead_datasets()
    day = np.timedelta64(1, "D")
    later = pred.assign_coords(time=pred.time + day)
    later["t"] = later.t + 1.5  # different dates give different results
    later["surface_pressure"] = later.surface_pressure + 300 * later.ens
    pred = xr.concat([pred, later], dim="time")
    ref = xr.concat([ref, ref.assign_coords(time=ref.time + day)], dim="time",
                    data_vars="minimal")
    return pred, ref, leads


def test_dates_in_separate_stores_match_one_store(tmp_path):
    pred, ref, leads = _two_dates()
    chunks = {"time": 1, "ens": 1, "level": 1}
    pred.chunk(chunks).to_zarr(tmp_path / "both.zarr", zarr_format=2)
    for i in range(2):
        pred.isel(time=[i]).chunk(chunks).to_zarr(tmp_path / f"date{i}.zarr", zarr_format=2)
    ref.chunk({"time": 1}).to_zarr(tmp_path / "ref.zarr", zarr_format=2)
    metrics = ["hydrostatic_rmse", "water_mass_kg", "water_mass_drift_pct_per_day"]
    # the stores may come in any order
    predictions = {
        "one": str(tmp_path / "both.zarr"),
        "split": [str(tmp_path / "date1.zarr"), str(tmp_path / "date0.zarr")],
    }
    tables = {}
    for name, prediction in predictions.items():
        out = tmp_path / name
        runner.run_evaluation(
            ["2020-01-01", "2020-01-02"], out / "summary.csv", workers=4, verbose=False,
            prediction_zarr=prediction, ref_zarr=str(tmp_path / "ref.zarr"),
            lead_times=[("12h", leads[0]), ("24h", leads[1])], metrics=metrics,
        )
        tables[name] = {p.name: p.read_text() for p in out.iterdir()}
    assert tables["one"] == tables["split"]
    summary = pd.read_csv(tmp_path / "split" / "summary.csv")
    values = summary.groupby("date").model_value.apply(tuple)
    assert len(values) == 2 and values.iloc[0] != values.iloc[1]


def test_prediction_stores_may_differ_only_in_dates(monkeypatch):
    pred, _, _ = _two_lead_datasets()
    later = pred.assign_coords(time=pred.time + np.timedelta64(1, "D"))
    stores = {
        "first": pred, "second": later, "again": pred,
        "levels": later.assign_coords(level=[500, 700]),
    }
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    dates = ["2020-01-02", "2020-01-01", "2020-01-09"]

    def date_stores(prediction):
        config = runner.EvaluationConfig(dates=dates, output_csv=None,
                                         prediction_zarr=prediction)
        return runner.EvaluationPipeline(config)._date_stores()

    # a date that no store holds goes to the first store, which reports it as missing
    assert date_stores(["second", "first"]) == {
        "2020-01-02": "second", "2020-01-01": "first", "2020-01-09": "second",
    }
    with pytest.raises(ValueError, match="in both"):
        date_stores(["first", "second", "again"])
    with pytest.raises(ValueError, match="coordinate level"):
        date_stores(["first", "levels"])
    # one store is passed on as before, without being opened to plan the tasks
    assert date_stores(["absent"]) == dict.fromkeys(dates, "absent")
