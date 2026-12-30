from analysis_rcs.settings import convert_fft_codes, convert_td_codes


def test_convert_td_codes_second_lead_offset():
    chan = {
        "gain": 1, "hpf": 32, "lpf1": 36, "lpf2": 12,
        "minusInput": 32, "plusInput": 16, "sampleRate": 2,
    }
    out = convert_td_codes([chan] * 4)
    assert out[0]["chanOut"] == "+4-5"
    assert out[2]["chanOut"] == "+12-13"  # chans 3/4 shifted by 8
    assert out[0]["chanFullStr"] == "+4-5 LFP1-50 LFP2-350 SR-1000"
    assert out[0]["gain"] == 1000 and out[0]["hpf"] == 3.3


def test_convert_fft_codes():
    cfg = {
        "bandFormationConfig": 15, "interval": 500, "size": 3,
        "streamOffsetBins": 0, "streamSizeBins": 0, "windowLoad": 22,
    }
    out = convert_fft_codes(cfg)
    assert out["size"] == 1024 and out["streamSizeBins"] == 512
    assert out["windowLoad"] == "50% Hann"
    assert out["interval"] == 500
    assert cfg["size"] == 3  # input not mutated
