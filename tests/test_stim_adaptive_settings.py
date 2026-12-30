import pytest

from analysis_rcs.settings import convert_detector_codes, get_stim_parameters


def test_get_stim_parameters_updates_programs():
    prior = {}
    out = get_stim_parameters(
        {
            "RateInHz": 125.0,
            "program0": {"AmplitudeInMilliamps": 1.5, "PulseWidthInMicroseconds": 90},
            "program1": {"AmplitudeInMilliamps": 3.5, "PulseWidthInMicroseconds": 120},
        },
        prior,
    )
    assert out["RateInHz"] == 125.0
    assert out["ampInMilliamps"][:2] == [1.5, 3.5]
    assert out["pulseWidthInMicroseconds"][:2] == [90, 120]


def test_convert_detector_codes_scales_with_fft_interval():
    ld = {
        "biasTerm": [1, 2],
        "features": [],
        "fractionalFixedPointValue": 8,
        "updateRate": 1,
        "blankingDurationUponStateChange": 3,
        "onsetDuration": 0,
        "holdoffTime": 1,
        "terminationDuration": 2,
        "detectionInputs": 5,
        "detectionEnable": 0,
    }
    out = convert_detector_codes(ld, 500)
    assert out["updateRate"] == pytest.approx(0.5)
    assert out["blankingDurationUponStateChange"] == pytest.approx(1.5)
    assert out["holdoffTime"] == pytest.approx(0.5)
    assert out["terminationDuration"] == pytest.approx(1.0)
    assert out["detectionInputs_BinaryCode"] == "00000101"
    assert out["detectionEnable_BinaryCode"] == "00000000"
