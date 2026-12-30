import json
from pathlib import Path

import pytest

from analysis_rcs import rcs_anonymize
from tests.paths import POWER_CALC_DEVICE as SRC

needs_benchtop = pytest.mark.skipif(
    not (SRC / "DeviceSettings.json").is_file(),
    reason="OpenMind ToTestPowerCalc Device folder not available",
)


@needs_benchtop
def test_rcs_anonymize_writes_device_npc_folder(tmp_path):
    src = tmp_path / "DeviceNPC700378H"
    src.mkdir()
    settings = (SRC / "DeviceSettings.json").read_text(encoding="utf-8")
    (src / "DeviceSettings.json").write_text(settings, encoding="utf-8")
    adaptive = (SRC / "AdaptiveLog.json").read_text(encoding="utf-8")
    (src / "AdaptiveLog.json").write_text(adaptive, encoding="utf-8")
    (src / "RawDataFFT.json").write_text("[]", encoding="utf-8")

    out = rcs_anonymize(src, replace=False)
    assert out == tmp_path / "DeviceNPC_Anonymized"
    assert (out / "DeviceSettings.json").is_file()
    assert (out / "AdaptiveLog.json").is_file()
    assert not (out / "RawDataFFT.json").exists()

    ds = (out / "DeviceSettings.json").read_text(encoding="utf-8")
    ad = (out / "AdaptiveLog.json").read_text(encoding="utf-8")
    assert "NPC700378H" not in ds
    assert "NPC700378H" not in ad
    assert "0000000000" in ds  # DeviceId is 10 chars
    assert '"DeviceId":"0000000000"' in ds
    assert "634521600" not in ds  # implantDate.seconds
    assert settings != ds
    # source untouched
    assert "NPC700378H" in (src / "DeviceSettings.json").read_text(encoding="utf-8")


@needs_benchtop
def test_rcs_anonymize_replace_in_place(tmp_path):
    src = tmp_path / "DeviceNPC700378H"
    src.mkdir()
    (src / "DeviceSettings.json").write_text(
        (SRC / "DeviceSettings.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    out = rcs_anonymize(src, replace=True)
    assert out == src
    text = (src / "DeviceSettings.json").read_text(encoding="utf-8")
    assert "NPC700378H" not in text


def test_anonymized_device_settings_remain_valid_json(tmp_path):
    src = tmp_path / "DeviceNPC000000A"
    src.mkdir()
    settings = [
        {
            "RecordInfo": {"DeviceId": "NPC000000A"},
            "GeneralData": {
                "deviceSerialNumber": [78, 80, 67],
                "hybridSerialNumber": [0, 2, 152],
                "telMDeviceId": [64, 0, 84],
                "implantDate": {"seconds": 634521600},
            },
            "SubjectInfo": {"ID": "SUBJ01", "BirthDateUnixTime": -631152000000},
            "LastPtmRtmInfo": {"PtmSerialNumber": "PTM0000001", "RtmSerialNumber": "RTM0000001"},
            "TelemetryModuleInfo": {"SerialNumber": "TM0000000001"},
        },
        {
            "RecordInfo": {"DeviceId": "NPC000000A"},
            "SubjectInfo": {"ID": "SUBJ01", "BirthDateUnixTime": -631152000000},
        },
    ]
    (src / "DeviceSettings.json").write_text(json.dumps(settings), encoding="utf-8")

    out = rcs_anonymize(src, replace=False)
    text = (out / "DeviceSettings.json").read_text(encoding="utf-8")
    parsed = json.loads(text)
    general = parsed[0]["GeneralData"]
    assert general["deviceSerialNumber"] == [0, 0, 0]
    assert general["hybridSerialNumber"] == [0, 0, 0]
    assert general["telMDeviceId"] == [0, 0, 0]
    assert general["implantDate"] == {"seconds": 0}
    assert parsed[0]["SubjectInfo"]["BirthDateUnixTime"] == 0
    assert parsed[1]["SubjectInfo"]["BirthDateUnixTime"] == 0
    assert parsed[0]["RecordInfo"]["DeviceId"] == "0000000000"
    assert parsed[1]["RecordInfo"]["DeviceId"] == "0000000000"
    assert parsed[0]["SubjectInfo"]["ID"] == "000000"
    assert parsed[0]["LastPtmRtmInfo"]["PtmSerialNumber"] == "0000000000"
    assert parsed[0]["TelemetryModuleInfo"]["SerialNumber"] == "000000000000"
    for secret in ("NPC000000A", "SUBJ01", "PTM0000001", "RTM0000001", "TM0000000001", "634521600", "-631152000000"):
        assert secret not in text
