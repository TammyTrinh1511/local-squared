"""The energy meter, with the power sensor replaced by a fake."""
import time

from harness.meters import GpuEnergyMeter, smi_index


def test_constant_power_integrates_to_power_times_time():
    with GpuEnergyMeter(None, interval_s=0.02, read_watts=lambda: 60.0) as meter:
        time.sleep(0.3)
    assert meter.avg_power_w == 60.0
    # 60 W for 0.3 s is 0.005 Wh; allow for scheduling jitter
    assert 0.004 < meter.energy_wh < 0.008


def test_missing_sensor_reports_none():
    with GpuEnergyMeter(None) as meter:
        pass
    assert meter.energy_wh is None and meter.avg_power_w is None


def test_unreadable_samples_are_skipped():
    readings = iter([None, 50.0, None, 70.0] + [None] * 100)
    with GpuEnergyMeter(None, interval_s=0.01, read_watts=lambda: next(readings)) as meter:
        time.sleep(0.1)
    assert meter.avg_power_w == 60.0


def test_device_to_smi_index(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert smi_index("cpu") is None
    assert smi_index("cuda") == 0 and smi_index("cuda:1") == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert smi_index("cuda:0") == 1
