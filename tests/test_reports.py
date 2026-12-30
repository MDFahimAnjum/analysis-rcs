"""Report helpers (MATLAB rcsPlotter report* as DataFrames)."""
import numpy as np
import pandas as pd
import pytest

from analysis_rcs.models import RcsProcessedData
from analysis_rcs.reports import (
    report_data_quality,
    report_events,
    report_power_bands,
    report_stim_settings,
    session_index,
)

POWER_BAND_COLUMNS = [
    "band",
    "td_channel",
    "channel_label",
    "band_hz",
    "ld0_input",
    "ld1_input",
]
EVENT_COLUMNS = [
    "localTime",
    "SessionId",
    "HostUnixTime",
    "EventName",
    "EventType",
    "EventSubType",
    "UnixOnsetTime",
    "UnixOffsetTime",
]
STIM_DROP = {"GroupA", "GroupB", "GroupC", "GroupD", "therapyStatus", "HostUnixTime"}


def _utc_local(unix_ms, offset_h):
    local = pd.to_datetime(np.asarray(unix_ms, dtype=float) / 1000.0, unit="s", utc=True)
    if offset_h:
        local = local + pd.to_timedelta(float(offset_h), unit="h")
    if isinstance(local, pd.DatetimeIndex):
        return local.tz_convert(None)
    return local.dt.tz_localize(None)


def _power_result(**kwargs) -> RcsProcessedData:
    bands = {
        "powerBandsInHz": [f"{i}.0Hz-{i + 1}.0Hz" for i in range(8)],
    }
    td = pd.DataFrame(
        [
            {
                "chan1": "+0-2 LFP1-50 LFP2-160 SR-250",
                "chan2": "+4-5 LFP1-50 LFP2-160 SR-250",
                "chan3": "+8-9 no-lfp-tag SR-250",
                "chan4": "+12-14 LFP1-450 LFP2-350 SR-250",
            }
        ]
    )
    power = pd.DataFrame([{"powerBands": bands}])
    detector = pd.DataFrame(
        [
            {
                "Ld0": {"detectionInputs_BinaryCode": "00000011"},
                "Ld1": {"detectionInputs_BinaryCode": "10000000"},
            }
        ]
    )
    defaults = dict(
        device_folder="/tmp/devA",
        meta_data={"UTCoffset": -7, "subjectID": "SubjectA", "leadTargets": ["STN", "GPi"]},
        time_domain_settings=td,
        power_settings=power,
        detector_settings=detector,
    )
    defaults.update(kwargs)
    return RcsProcessedData(**defaults)


def test_report_power_bands_empty_without_settings():
    result = RcsProcessedData(device_folder="/tmp/empty")
    frame = report_power_bands(result)
    assert list(frame.columns) == POWER_BAND_COLUMNS
    assert len(frame) == 0


def test_report_power_bands_labels_and_reversed_ld_bits():
    frame = report_power_bands(_power_result())
    assert len(frame) == 8
    assert list(frame["band"]) == list(range(1, 9))
    assert list(frame["td_channel"]) == [1, 1, 2, 2, 3, 3, 4, 4]
    assert frame.loc[0, "channel_label"] == "+0-2 "
    assert frame.loc[4, "channel_label"] == "+8-9 no-lfp-tag SR-250"
    assert frame.loc[0, "band_hz"] == "0.0Hz-1.0Hz"
    # "00000011"[::-1] -> bands 1 and 2; "10000000"[::-1] -> band 8
    assert list(frame["ld0_input"]) == [True, True, False, False, False, False, False, False]
    assert list(frame["ld1_input"]) == [False, False, False, False, False, False, False, True]


def test_report_power_bands_missing_detector_flags_false():
    frame = report_power_bands(_power_result(detector_settings=None))
    assert not frame["ld0_input"].any()
    assert not frame["ld1_input"].any()


def test_report_events_filters_and_local_time():
    unix_ms = 1_600_000_000_000.0
    events = pd.DataFrame(
        [
            {
                "SessionId": "s",
                "HostUnixTime": unix_ms,
                "EventName": "keep",
                "EventType": "Marker",
                "EventSubType": "A",
                "UnixOnsetTime": unix_ms,
                "UnixOffsetTime": unix_ms,
            },
            {
                "SessionId": "s",
                "HostUnixTime": unix_ms,
                "EventName": "bat",
                "EventType": "CTMLeftBatteryLevel",
                "EventSubType": "80",
                "UnixOnsetTime": unix_ms,
                "UnixOffsetTime": unix_ms,
            },
            {
                "SessionId": "s",
                "HostUnixTime": unix_ms,
                "EventName": "info",
                "EventType": "PatientID",
                "EventSubType": "x",
                "UnixOnsetTime": unix_ms,
                "UnixOffsetTime": unix_ms,
            },
        ]
    )
    result = RcsProcessedData(
        device_folder="/tmp/e",
        meta_data={"UTCoffset": -7},
        event_log=events,
    )
    frame = report_events(result)
    assert list(frame.columns)[:1] == ["localTime"]
    assert len(frame) == 1
    assert frame.iloc[0]["EventType"] == "Marker"
    expected = _utc_local([unix_ms], -7)[0]
    assert frame.iloc[0]["localTime"] == expected


def test_report_events_empty_columns():
    frame = report_events(RcsProcessedData(device_folder="/tmp/e"))
    assert list(frame.columns) == EVENT_COLUMNS
    assert len(frame) == 0


def test_report_stim_settings_drops_groups_adds_local_time():
    unix_ms = 1_600_000_000_000.0
    stim = pd.DataFrame(
        [
            {
                "HostUnixTime": unix_ms,
                "activeGroup": "A",
                "therapyStatus": 1,
                "therapyStatusDescription": "On",
                "GroupA": {"amp": 1},
                "GroupB": {},
                "GroupC": {},
                "GroupD": {},
                "stimParams_prog1": "p1",
                "stimParams_prog2": "p2",
                "stimParams_prog3": "p3",
                "stimParams_prog4": "p4",
                "updatedParameters": ["GroupA"],
            }
        ]
    )
    frame = report_stim_settings(
        RcsProcessedData(
            device_folder="/tmp/s",
            meta_data={"UTCoffset": -7},
            stim_log_settings=stim,
        )
    )
    assert "localTime" == frame.columns[0]
    assert STIM_DROP.isdisjoint(frame.columns)
    assert frame.iloc[0]["therapyStatusDescription"] == "On"
    assert frame.iloc[0]["localTime"] == _utc_local([unix_ms], -7)[0]


def test_report_stim_settings_empty():
    frame = report_stim_settings(RcsProcessedData(device_folder="/tmp/s"))
    assert "localTime" in frame.columns
    assert STIM_DROP.isdisjoint(frame.columns)
    assert len(frame) == 0


def test_report_data_quality_known_hole():
    dt_ms = 4.0
    n = 25
    y = np.ones(n, dtype=float)
    y[10:15] = np.nan
    td = pd.DataFrame(
        {
            "key0": y,
            "samplerate": np.full(n, 250.0),
            "DerivedTime": 1_000.0 + np.arange(n) * dt_ms,
        }
    )
    result = RcsProcessedData(
        device_folder="/tmp/q",
        meta_data={"UTCoffset": 0},
        time_domain=td,
    )
    out = report_data_quality(result, channel=1)
    summary = out["summary"].iloc[0]
    assert summary["channel"] == 1
    assert summary["sample_rate"] == 250.0
    assert summary["recording_duration_s"] == pytest.approx(0.096)
    assert summary["data_duration_s"] == pytest.approx(0.076)
    assert summary["fraction_captured"] == pytest.approx(0.076 / 0.096)
    assert summary["n_segments"] == 2
    assert summary["n_gaps"] == 1
    assert summary["n_gaps_over_threshold"] == 0
    assert summary["gap_threshold_s"] == 6.0
    segs = out["segments"]
    assert len(segs) == 2
    assert segs.iloc[0]["duration_s"] == pytest.approx(0.040)
    assert segs.iloc[1]["duration_s"] == pytest.approx(0.036)
    gaps = out["gaps"]
    assert len(gaps) == 1
    assert gaps.iloc[0]["duration_s"] == pytest.approx(0.020)
    assert not bool(gaps.iloc[0]["over_threshold"])


def test_report_data_quality_all_nan_empty_runs():
    td = pd.DataFrame(
        {
            "key0": [np.nan, np.nan],
            "samplerate": [250.0, 250.0],
            "DerivedTime": [0.0, 4.0],
        }
    )
    out = report_data_quality(
        RcsProcessedData(device_folder="/tmp/q", time_domain=td),
        channel=1,
    )
    assert out["summary"].iloc[0]["fraction_captured"] == 0
    assert len(out["segments"]) == 0
    assert len(out["gaps"]) == 0


def test_report_data_quality_rejects_bad_channel_and_mixed_rate():
    result = RcsProcessedData(
        device_folder="/tmp/q",
        time_domain=pd.DataFrame(
            {
                "key0": [1.0, 1.0],
                "samplerate": [250.0, 500.0],
                "DerivedTime": [0.0, 4.0],
            }
        ),
    )
    with pytest.raises(ValueError, match="1-4"):
        report_data_quality(result, channel=5)
    with pytest.raises(ValueError, match="sample rate"):
        report_data_quality(result, channel=1)


def test_session_index_two_results():
    t0 = np.array([1_600_000_000_000.0, 1_600_000_001_000.0])
    a = RcsProcessedData(
        device_folder="/tmp/devA",
        meta_data={"UTCoffset": -7, "subjectID": "SubjectA", "leadTargets": ["STN", "GPi"]},
        unified_derived_times=t0,
        time_domain=pd.DataFrame({"DerivedTime": t0, "key0": [1.0, 2.0]}),
    )
    b = RcsProcessedData(
        device_folder="/tmp/devB",
        meta_data={"UTCoffset": 0, "subjectID": "SubjectB", "leadTargets": ["VIM"]},
        unified_derived_times=t0 + 5_000,
        time_domain=pd.DataFrame({"DerivedTime": [t0[0]], "key0": [1.0]}),
    )
    frame = session_index([a, b])
    assert list(frame["device_folder"]) == ["/tmp/devA", "/tmp/devB"]
    assert list(frame["subject_id"]) == ["SubjectA", "SubjectB"]
    assert list(frame["target"]) == ["STNGPi", "VIM"]
    assert list(frame["n_time_domain"]) == [2, 1]
    assert frame.iloc[0]["duration_s"] == pytest.approx(1.0)
    assert frame.iloc[0]["start_time"] == _utc_local([t0[0]], -7)[0]


def test_session_smoke_power_bands_and_events(benchtop_result):
    result = benchtop_result
    bands = result.report_power_bands()
    assert len(bands) == 8
    events = result.report_events()
    assert "localTime" in events.columns
