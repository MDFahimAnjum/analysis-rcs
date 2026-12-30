from __future__ import annotations

from typing import Any, Mapping


def convert_detector_codes(input_ld: Mapping[str, Any], fft_interval: float) -> dict[str, Any]:
    """Port of convertDetectorCodes.m."""
    update_rate = (float(fft_interval) / 1000.0) * float(input_ld["updateRate"])
    blanking = (float(fft_interval) / 1000.0) * float(input_ld["blankingDurationUponStateChange"])
    return {
        "biasTerm": input_ld["biasTerm"],
        "features": input_ld["features"],
        "fractionalFixedPointValue": input_ld["fractionalFixedPointValue"],
        "updateRate": update_rate,
        "blankingDurationUponStateChange": blanking,
        "onsetDuration": float(input_ld["onsetDuration"]) * update_rate,
        "holdoffTime": float(input_ld["holdoffTime"]) * update_rate,
        "terminationDuration": float(input_ld["terminationDuration"]) * update_rate,
        "detectionInputs_BinaryCode": format(int(input_ld["detectionInputs"]), "08b"),
        "detectionEnable_BinaryCode": format(int(input_ld["detectionEnable"]), "08b"),
    }
