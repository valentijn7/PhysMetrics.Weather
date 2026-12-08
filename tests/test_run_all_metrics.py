"""Unit tests for run_all_metrics.py CLI runner and helper functions."""

import argparse
import sys

import dask
import dask.array
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from physmetrics_weather import run_all_metrics as runner
from physmetrics_weather.physics_metrics import (
    compute_dry_air_mass,
    derive_surface_pressure,
    get_grid_cell_area,
)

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


def _latitude_field(lats, lons):
    """A field whose value is its own latitude, so any relabelling shows."""
    values = np.broadcast_to(np.asarray(lats)[:, None], (len(lats), len(lons)))
    return xr.Dataset(
        data_vars={"temp": (["latitude", "longitude"], values.copy())},
        coords={"latitude": lats, "longitude": lons},
    )


@pytest.mark.parametrize("model_lats", [
    np.linspace(90, -90, 33)[:-1],          # same order, no south pole
    np.linspace(90, -90, 33)[1:],           # same order, no north pole
    np.linspace(90, -90, 33)[::-1],         # reversed, both poles
    np.linspace(90, -90, 33)[:-1][::-1],    # reversed, no south pole
    np.linspace(90, -90, 33)[1:][::-1],     # reversed, no north pole
])
def test_align_ref_to_model(model_lats):
    """The reference is reordered and trimmed, never relabelled."""
    lons = np.linspace(0, 350, 64)
    ds_ref = _latitude_field(np.linspace(90, -90, 33), lons)
    ds_mod = _latitude_field(model_lats, lons)

    aligned = _align_ref_to_model(ds_ref, ds_mod)
    np.testing.assert_array_equal(aligned.latitude, model_lats)
    xr.testing.assert_allclose(aligned.temp, ds_mod.temp)


@pytest.mark.parametrize("model_lats", [
    np.linspace(90, -90, 32),                    # 32 rows that are not 33 minus a pole
    np.linspace(90, -90, 33) - 2.8125,           # shifted by half a row
    np.linspace(90, -90, 33)[::2].repeat(2)[:33],  # neither order
])
def test_align_ref_to_model_rejects_other_latitudes(model_lats):
    lons = np.linspace(0, 350, 64)
    ds_ref = _latitude_field(np.linspace(90, -90, 33), lons)
    ds_mod = _latitude_field(model_lats, lons)
    with pytest.raises(ValueError, match="Latitude mismatch"):
        _align_ref_to_model(ds_ref, ds_mod)


def _hemisphere_datasets(reference_order):
    """A perfect forecast (south to north) whose lapse rate differs by hemisphere.

    The 500-850 hPa layer is 4 km thick and cools by gamma K/km, with gamma 8 K/km in the
    north and 5 K/km in the south, plus a small longitude spread. The reference holds the
    same state, stored in reference_order, with an asymmetric orography.
    """
    init = np.datetime64("2020-01-01", "ns")
    leads = np.array([12, 24], dtype="timedelta64[h]")
    lats = np.linspace(-90, 90, 13)
    lons = np.arange(0., 360., 45.)
    gamma = np.where(lats > 0, 8., np.where(lats < 0, 5., 6.5))[:, None] + (
        0.1 * np.arange(lons.size)[None, :])
    g = 9.80665
    phi850 = np.full(gamma.shape, 1500. * g)
    t850 = np.full(gamma.shape, 285.)
    shape = (leads.size, 2, lats.size, lons.size)
    phi = np.broadcast_to(np.stack([phi850 + 4000. * g, phi850]), shape)
    t = np.broadcast_to(np.stack([t850 - 4. * gamma, t850]), shape)
    # orography only in the north and surface pressure that varies with latitude
    orography = np.where(lats > 20, 3000. * g, 0.)[:, None] + np.zeros(lons.size)
    msl = 101325. + 10. * lats[:, None] + np.zeros(lons.size)
    dims = ("time", "level", "latitude", "longitude")
    ref = xr.Dataset(
        {
            "temperature": (dims, t.copy()),
            "geopotential": (dims, phi.copy()),
            "specific_humidity": (dims, np.full(shape, 0.005)),
            "mean_sea_level_pressure": (("time", "latitude", "longitude"), np.broadcast_to(
                msl, (leads.size, lats.size, lons.size)).copy()),
        },
        coords={"time": init + leads, "level": [500., 850.],
                "latitude": lats, "longitude": lons},
    )
    pred = ref.rename(time="prediction_timedelta")
    pred = pred.assign_coords(prediction_timedelta=leads).expand_dims(time=[init])
    ref["geopotential_at_surface"] = (("latitude", "longitude"), orography)
    if reference_order == "north_to_south":
        ref = ref.isel(latitude=slice(None, None, -1))
    return pred, ref, leads


LAPSE_REGIONS = ["lapse_rate_w1_nh_mid", "lapse_rate_w1_sh_mid", "lapse_rate_w1_tropics"]


@pytest.mark.parametrize("reference_order", ["south_to_north", "north_to_south"])
def test_perfect_forecast_lapse_rates_match_in_every_region(monkeypatch, reference_order):
    pred, ref, leads = _hemisphere_datasets(reference_order)
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    rows, _, _, distribution = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "24h", leads[-1], 1, 1, "joint", False,
        metrics=LAPSE_REGIONS + ["lapse_rate_distribution"],
    )
    values = {r["metric_name"]: r["model_value"] for r in rows}
    assert sorted(values) == sorted(LAPSE_REGIONS)
    np.testing.assert_allclose([values[k] for k in LAPSE_REGIONS], 0., atol=1e-9)
    table = pd.DataFrame(distribution)
    assert set(table.region) == {"tropics", "nh_mid", "sh_mid"}
    np.testing.assert_allclose(table.freq_pred, table.freq_ref)


def test_reference_on_other_latitudes_gives_no_lapse_rates(monkeypatch):
    pred, ref, leads = _hemisphere_datasets("south_to_north")
    ref = ref.assign_coords(latitude=ref.latitude + 7.5)
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    rows, _, _, distribution = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "24h", leads[-1], 1, 1, "joint", False,
        metrics=LAPSE_REGIONS + ["lapse_rate_distribution"],
    )
    assert not distribution
    assert not [r for r in rows if r["metric_name"] in LAPSE_REGIONS]


def test_forecast_budgets_use_orography_at_its_own_latitude(monkeypatch):
    """Forecast surface pressure comes from its sea-level pressure and the reference orography."""
    series = {}
    for order in ("south_to_north", "north_to_south"):
        pred, ref, leads = _hemisphere_datasets(order)
        stores = {"pred": pred, "ref": ref}
        monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
        _, rows, *_ = runner._evaluate_one(
            "pred", "ref", "2020-01-01", "24h", leads[-1], 1, 1, "joint", False,
            metrics=["dry_mass_Eg"],
        )
        series[order] = [r["dry_mass_Eg"] for r in rows]
    # expected: the same physics functions on fields that share one latitude order
    pred, ref, leads = _hemisphere_datasets("south_to_north")
    state = pred.isel(time=0, prediction_timedelta=-1)
    ps = derive_surface_pressure(state, ref[["geopotential_at_surface"]])
    expected = float(compute_dry_air_mass(state, ps, get_grid_cell_area(state),
                                          q_name="specific_humidity"))
    assert len(series["south_to_north"]) == 2
    np.testing.assert_allclose(series["south_to_north"], expected, rtol=1e-12)
    np.testing.assert_allclose(series["north_to_south"], expected, rtol=1e-12)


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
        "members": later.isel(ens=[0]),
        "renamed": later.rename(ens="member"),
        "deterministic": later.isel(ens=0, drop=True),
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
    with pytest.raises(ValueError, match=r"size of dimension ens \(2 and 1\)"):
        date_stores(["first", "members"])
    for other in ("renamed", "deterministic"):
        with pytest.raises(ValueError, match="variables or their dimensions"):
            date_stores(["first", other])
    # one store is passed on as before, without being opened to plan the tasks
    assert date_stores(["absent"]) == dict.fromkeys(dates, "absent")
    assert date_stores("absent") == dict.fromkeys(dates, "absent")


def test_config_takes_one_store_or_a_list():
    one = runner.EvaluationConfig(dates=[], output_csv=None, prediction_zarr="a.zarr")
    assert one.prediction_zarr == "a.zarr"
    # a list of one store runs exactly as that store alone
    single = runner.EvaluationConfig(dates=[], output_csv=None, prediction_zarr=["a.zarr"])
    assert single.prediction_zarr == "a.zarr"
    several = runner.EvaluationConfig(dates=[], output_csv=None, prediction_zarr=("a", "b"))
    assert several.prediction_zarr == ["a", "b"]
    with pytest.raises(ValueError, match="at least one"):
        runner.EvaluationConfig(dates=[], output_csv=None, prediction_zarr=[])


def _config_of_cli_run(monkeypatch, tmp_path, *arguments):
    """Run the physmetrics-run entry point without evaluating; return its configuration."""
    seen = []
    monkeypatch.setattr(runner.EvaluationPipeline, "run",
                        lambda self: seen.append(self.config) or pd.DataFrame())
    monkeypatch.setattr(sys, "argv", ["physmetrics-run", "--dates", "2020-01-01",
                                      "--output-dir", str(tmp_path), *arguments])
    runner.main()
    return seen[0]


def test_cli_keeps_a_single_prediction_store_a_string(monkeypatch, tmp_path):
    # the call syntax that exists before several stores were accepted
    config = _config_of_cli_run(monkeypatch, tmp_path, "--prediction-zarr", "one.zarr")
    assert config.prediction_zarr == "one.zarr"
    default = _config_of_cli_run(monkeypatch, tmp_path)
    assert default.prediction_zarr == runner.DEFAULT_MODEL_ZARR
    several = _config_of_cli_run(monkeypatch, tmp_path, "--prediction-zarr", "a.zarr", "b.zarr",
                                 "--ref-zarr", "ref.zarr")
    assert several.prediction_zarr == ["a.zarr", "b.zarr"]
    assert several.ref_zarr == "ref.zarr"


def test_cli_run_matches_python_call_for_one_store(monkeypatch, tmp_path):
    pred, ref, leads = _two_lead_datasets()
    pred["surface_pressure"] = pred.surface_pressure + 200 * pred.ens
    chunks = {"ens": 1, "level": 1}
    pred.chunk(chunks).to_zarr(tmp_path / "pred.zarr", zarr_format=2)
    ref.chunk({"time": 1}).to_zarr(tmp_path / "ref.zarr", zarr_format=2)
    metrics = ["hydrostatic_rmse", "water_mass_kg", "water_mass_drift_pct_per_day"]
    monkeypatch.setattr(sys, "argv", [
        "physmetrics-run", "--model", "m", "--prediction-zarr", str(tmp_path / "pred.zarr"),
        "--ref-zarr", str(tmp_path / "ref.zarr"), "--dates", "2020-01-01",
        "--lead-times", "12h,24h", "--workers", "2", "--quiet",
        "--output-dir", str(tmp_path / "cli"), "--metrics", *metrics,
    ])
    runner.main()
    runner.run_evaluation(
        ["2020-01-01T00:00:00"], tmp_path / "api" / "physics_evaluation_m_2020.csv", workers=2,
        verbose=False, prediction_zarr=str(tmp_path / "pred.zarr"), ref_zarr=str(tmp_path / "ref.zarr"),
        model_name="m", lead_times=[("12h", leads[0]), ("24h", leads[1])], metrics=metrics,
    )
    written = {p.name: p.read_text() for p in (tmp_path / "cli").iterdir()}
    assert written == {p.name: p.read_text() for p in (tmp_path / "api").iterdir()}
    assert "physics_evaluation_m_2020.csv" in written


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


def _with_members(pred, count):
    """Return the forecast with count members that differ from each other."""
    members = []
    for i in range(count):
        member = pred.isel(ens=[0]).assign_coords(ens=[i])
        member["surface_pressure"] = member.surface_pressure + 200. * i
        member["t"] = member.t + 0.5 * i
        members.append(member)
    return xr.concat(members, dim="ens")


def test_member_blocks_and_stores_match_one_task_per_date(tmp_path):
    """Three members, two dates and two stores: one task per date against member blocks."""
    pred, ref, leads = _two_dates()
    pred = _with_members(pred, 3)
    chunks = {"time": 1, "ens": 1, "level": 1}
    pred.chunk(chunks).to_zarr(tmp_path / "both.zarr", zarr_format=2)
    for i in range(2):
        pred.isel(time=[i]).chunk(chunks).to_zarr(tmp_path / f"date{i}.zarr", zarr_format=2)
    ref.chunk({"time": 1}).to_zarr(tmp_path / "ref.zarr", zarr_format=2)
    dates = ["2020-01-01", "2020-01-02"]
    lead_times = [("12h", leads[0]), ("24h", leads[1])]
    metrics = ["hydrostatic_rmse", "geostrophic_rmse", "water_mass_kg", "total_energy_J",
               "water_mass_drift_pct_per_day", "total_energy_drift_pct_per_day"]
    predictions = {
        # one worker plans one task per date, with all members, as before
        1: str(tmp_path / "both.zarr"),
        # six workers plan three member blocks of one member per date
        6: [str(tmp_path / "date0.zarr"), str(tmp_path / "date1.zarr")],
    }
    tables = {}
    for workers, prediction in predictions.items():
        out = tmp_path / f"w{workers}"
        runner.run_evaluation(
            dates, out / "summary.csv", workers=workers, verbose=False,
            prediction_zarr=prediction, ref_zarr=str(tmp_path / "ref.zarr"),
            lead_times=lead_times, metrics=metrics,
        )
        tables[workers] = {p.name: p.read_text() for p in out.iterdir()}
    assert tables[1] == tables[6]
    # float() reads the text exactly; the fast float parser of read_csv does not
    summary = pd.read_csv(tmp_path / "w6" / "summary.csv", dtype=str)
    assert sorted(summary.ensemble_member.astype(int).unique()) == [0, 1, 2]
    # the same values as a task of its own for each date, lead time and all members
    for date in dates:
        for label, lead in lead_times:
            rows, *_ = runner._evaluate_one(
                str(tmp_path / "both.zarr"), str(tmp_path / "ref.zarr"), f"{date}T00:00:00",
                label, lead, 1, 1, "joint", False, metrics=metrics,
            )
            hours = lead / np.timedelta64(1, "h")
            found = summary[summary.date.str.startswith(date)
                            & (summary.lead_time_hours.astype(float) == hours)]
            key = lambda r: (r["metric_name"], r["ensemble_member"])
            expected = {key(r): r["model_value"] for r in rows}
            actual = {(r.metric_name, int(r.ensemble_member)): float(r.model_value)
                      for r in found.itertuples()}
            assert actual == expected


def test_compute_window_serves_shorter_windows_from_the_cache():
    def unreadable():
        raise RuntimeError("the window should come from the cache")

    steps = np.arange(4)
    series = xr.Dataset({"x": ("step", np.arange(4.) * 2.)}, coords={"step": steps})
    cache = {}
    first = runner._compute_window(series.chunk(), "step", cache, "key")
    assert first.x.values.tolist() == [0., 2., 4., 6.]
    # a window inside the cached one is cut from it; its own data are never read
    broken = dask.array.from_delayed(dask.delayed(unreadable)(), shape=(2,), dtype=float)
    inside = xr.Dataset({"x": ("step", broken)}, coords={"step": [1, 2]})
    assert runner._compute_window(inside, "step", cache, "key").x.values.tolist() == [2., 4.]
    # a longer window is computed and replaces the cached one
    longer = xr.Dataset({"x": ("step", np.arange(6.))}, coords={"step": np.arange(6)})
    assert runner._compute_window(longer.chunk(), "step", cache, "key").sizes["step"] == 6
    assert cache["key"].sizes["step"] == 6
    # without a cache every call computes
    assert runner._compute_window(series.chunk(), "step", None, "key").sizes["step"] == 4


def _four_lead_datasets():
    """Return a forecast and reference with leads of 12, 24, 36 and 48 hours."""
    pred, ref, _ = _two_lead_datasets()
    leads = np.array([12, 24, 36, 48], dtype="timedelta64[h]")
    init = pred.time.values[0]
    ramp = np.arange(4)
    pred = pred.isel(prediction_timedelta=[0, 1, 0, 1]).assign_coords(prediction_timedelta=leads)
    ref = ref.isel(time=[0, 1, 0, 1]).assign_coords(time=init + leads)
    pred["t"] = pred.t + xr.DataArray(0.7 * ramp, dims="prediction_timedelta")
    ref["t"] = ref.t + xr.DataArray(0.7 * ramp, dims="time")
    pred["surface_pressure"] = (pred.surface_pressure + 200 * pred.ens
                                + xr.DataArray(30. * ramp, dims="prediction_timedelta"))
    ref["surface_pressure"] = ref.surface_pressure + xr.DataArray(30. * ramp, dims="time")
    return pred, ref, leads


def test_longest_window_serves_the_shorter_leads_of_a_block(monkeypatch):
    pred, ref, leads = _four_lead_datasets()
    stores = {"pred": pred.chunk({"ens": 1, "level": 1}), "ref": ref.chunk({"time": 1})}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    lead_times = [("24h", leads[1]), ("48h", leads[3])]
    expected = [
        runner._evaluate_one("pred", "ref", "2020-01-01", label, td, i + 1, 2, "joint", False)
        for i, (label, td) in enumerate(lead_times)
    ]
    served = []
    compute_window = runner._compute_window

    def spy(ds, dim, cache, key):
        known = None if cache is None else cache.get(key)
        hit = known is not None and bool(np.isin(ds[dim].values, known[dim].values).all())
        served.append((key, hit))
        return compute_window(ds, dim, cache, key)

    monkeypatch.setattr(runner, "_compute_window", spy)
    actual = runner._evaluate_block(
        "pred", "ref", "2020-01-01", None, lead_times, 1, 2, "joint", False,
    )
    # the 48 h window is computed first, the 24 h window is cut from it
    assert served == [("forecast", False), ("reference", False),
                      ("forecast", True), ("reference", True)]
    assert any(rows for result in actual for rows in result)
    np.testing.assert_equal(_rows_for(actual, [0, 1]), _rows_for(expected, [0, 1]))


def test_preload_reads_the_chunks_of_the_lead_times_once(monkeypatch):
    pred, ref, leads = _four_lead_datasets()
    reads = []

    def counted(ds):
        def read(block):
            reads.append(block.shape)
            return block
        return ds.map(lambda var: var.copy(data=var.data.map_blocks(read, dtype=var.dtype)))

    stores = {"pred": counted(pred.chunk({"ens": 1, "level": 1})),
              "ref": counted(ref.chunk({"time": 1}))}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    lead_times = [("12h", leads[0]), ("24h", leads[1]), ("48h", leads[3])]
    counts, rows = {}, {}
    for preload_gb in (0., 4.):
        reads.clear()
        rows[preload_gb] = runner._evaluate_block(
            "pred", "ref", "2020-01-01", None, lead_times, 1, 3, "joint", False,
            preload_gb=preload_gb,
        )
        counts[preload_gb] = len(reads)
    # a task that falls back to lazy reads is correct but slow, so this must fail
    assert counts[4.] < counts[0.]
    np.testing.assert_equal(_rows_for(rows[4.], [0, 1]), _rows_for(rows[0.], [0, 1]))


def test_cli_sets_the_preload_budget(monkeypatch, tmp_path):
    assert _config_of_cli_run(monkeypatch, tmp_path).preload_gb == runner.DEFAULT_PRELOAD_GB
    assert _config_of_cli_run(monkeypatch, tmp_path, "--preload-gb", "0").preload_gb == 0.


def test_reference_balance_is_computed_once_per_lead_time(monkeypatch):
    pred, ref, leads = _two_lead_datasets()
    pred["surface_pressure"] = pred.surface_pressure + 200 * pred.ens
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    calls = []

    def counted(name):
        function = getattr(runner, name)

        def wrapped(ds, *args, **kwargs):
            if "ens" not in ds.dims:  # the reference has no members
                calls.append(name)
            return function(ds, *args, **kwargs)

        monkeypatch.setattr(runner, name, wrapped)

    for name in ("compute_hydrostatic_imbalance", "compute_geostrophic_imbalance"):
        counted(name)
    rows, *_ = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "12h", leads[0], 1, 1, "joint", False,
        metrics=["hydrostatic_rmse", "geostrophic_rmse"],
    )
    assert sorted(calls) == ["compute_geostrophic_imbalance", "compute_hydrostatic_imbalance"]
    for metric in ("hydrostatic_rmse", "geostrophic_rmse"):
        reference = {r["ensemble_member"]: r["ref_value"] for r in rows if r["metric_name"] == metric}
        assert sorted(reference) == [0, 1] and len(set(reference.values())) == 1


def test_summary_csv_name_follows_the_evaluated_dates():
    """--dates or --month must not inherit the --year default (2020)."""
    from physmetrics_weather.run_all_metrics import summary_csv_name

    assert summary_csv_name("otter", ["2023-06-03T00:00:00", "2024-01-01T00:00:00"]) == (
        "physics_evaluation_otter_2023.csv"
    )
    assert summary_csv_name("wg", []) == "physics_evaluation_wg_unknown.csv"


def test_input_selection_checks_its_settings():
    """Levels are sorted and must be distinct and positive; the source must be known."""
    assert runner.InputSelection(levels=[850, 500]).levels == (500, 850)
    for bad in ([], [500, 500], [0, 500]):
        with pytest.raises(ValueError, match="pressure levels"):
            runner.InputSelection(levels=bad)
    with pytest.raises(ValueError, match="surface_pressure"):
        runner.InputSelection(surface_pressure="dry_hydro")


def test_input_selection_keeps_levels_and_drops_surface_pressure():
    """Only the requested levels remain; with "msl" no surface pressure remains."""
    _, ref, _ = _two_lead_datasets()
    ref["mean_sea_level_pressure"] = ref.surface_pressure

    kept = runner.InputSelection(levels=(850,)).apply(ref, "reference")
    assert kept.level.values.tolist() == [850]
    assert "surface_pressure" in kept
    rebuilt = runner.InputSelection("msl").apply(ref, "reference")
    assert "surface_pressure" not in rebuilt and rebuilt.sizes["level"] == 2
    assert runner.InputSelection().apply(None, "forecast") is None

    with pytest.raises(ValueError, match=r"lacks pressure levels \(hPa\): \[700\]"):
        runner.InputSelection(levels=(700, 850)).apply(ref, "reference")
    with pytest.raises(ValueError, match="no mean sea-level pressure"):
        runner.InputSelection("msl").apply(ref.drop_vars("mean_sea_level_pressure"), "forecast")


def _series_at_12h(monkeypatch, pred, ref, inputs):
    """Forecast budget series of member 0 at 12 h."""
    stores = {"pred": pred, "ref": ref}
    monkeypatch.setattr(runner, "open_zarr_anonymous", stores.__getitem__)
    monkeypatch.setattr(runner, "_align_ref_to_model", lambda *args: None)
    _, series, *_ = runner._evaluate_one(
        "pred", "ref", "2020-01-01", "12h", np.timedelta64(12, "h"), 1, 1, "joint", False,
        inputs=inputs, metrics=["water_mass_kg", "dry_mass_Eg"],
    )
    (row,) = [r for r in series if r["forecast_hour"] == 12 and r["ensemble_member"] == 0]
    return row


def test_levels_change_the_column_like_a_hand_integration(monkeypatch):
    """q = 0 at 500 hPa and 0.01 at 850 hPa, surface pressure 1000 hPa (member 0, 12 h).

    All levels: 0.005 x 350 hPa + 0.01 x 150 hPa = 3.25 hPa of water per g.
    Only 850 hPa, held up to 0 Pa: 0.01 x 1000 hPa = 10 hPa per g.
    """
    pred, ref, _ = _two_lead_datasets()
    for ds in (pred, ref):
        ds["q"] = ds.q.where(ds.level == 850, 0.0)
    area = runner.get_grid_cell_area(ref.isel(time=0, drop=True)).sum().item()
    g = 9.80665

    both = _series_at_12h(monkeypatch, pred, ref, None)
    lower = _series_at_12h(monkeypatch, pred, ref, runner.InputSelection(levels=(850,)))

    np.testing.assert_allclose(both["water_mass_kg"], area * 325.0 / g, rtol=1e-6)
    np.testing.assert_allclose(lower["water_mass_kg"], area * 1000.0 / g, rtol=1e-6)


def test_msl_policy_rebuilds_surface_pressure(monkeypatch):
    """Surface pressure 1000 hPa, sea-level pressure 1010 hPa over z_sfc = 0, q = 0.01.

    "auto" keeps 1000 hPa; "msl" rebuilds 1010 hPa, so the dry column (ps - water) / g
    with water = 0.01 ps grows by 1010 / 1000.
    """
    pred, ref, _ = _two_lead_datasets()
    for ds in (pred, ref):
        ds["mean_sea_level_pressure"] = xr.full_like(ds.surface_pressure, 101000.0)

    auto = _series_at_12h(monkeypatch, pred, ref, None)
    msl = _series_at_12h(monkeypatch, pred, ref, runner.InputSelection("msl"))

    assert auto["sp_method"] == "direct_sp"
    assert msl["sp_method"] == "hypsometric_msl_standard_atm"
    np.testing.assert_allclose(msl["dry_mass_Eg"] / auto["dry_mass_Eg"], 1.01, rtol=1e-6)


def test_cli_passes_levels_and_surface_pressure(monkeypatch, tmp_path):
    """--levels and --surface-pressure reach the configuration; the defaults keep all."""
    config = _config_of_cli_run(monkeypatch, tmp_path, "--levels", "850", "500",
                                "--surface-pressure", "msl")
    assert config.inputs == runner.InputSelection("msl", (500, 850))
    assert _config_of_cli_run(monkeypatch, tmp_path).inputs == runner.InputSelection()
