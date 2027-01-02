# ==== AnyChip power_state_hold: ADL function probe.
# Discovery proved ADL enumerates adapters but the legacy OD5 calls
# return nothing on this driver. This job probes, per adapter:
# (a) which candidate sensor functions EXIST in atiadlxx.dll,
# (b) legacy vs ADL2 (context-first) OD5 activity / OD parameters,
# (c) the modern PMLog readout as a raw int-pair dump, so the sensor
# layout can be identified from the values themselves.
import ctypes
import json


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


CANDIDATES = [
    "ADL_Overdrive5_CurrentActivity_Get",
    "ADL2_Overdrive5_CurrentActivity_Get",
    "ADL_Overdrive5_ODParameters_Get",
    "ADL2_Overdrive5_ODParameters_Get",
    "ADL2_Overdrive6_CurrentPower_Get",
    "ADL2_OverdriveN_SystemClocksX2_Get",
    "ADL2_OverdriveN_MemoryClocksX2_Get",
    "ADL2_OverdriveN_Temperature_Get",
    "ADL2_New_QueryPMLogData_Get",
    "ADL2_Overdrive8_PMLogSupport_Get",
    "ADL2_Adapter_PMLogSupport_Get",
    "ADL2_OverdriveN_PowerLimit_Get",
    "ADL2_OverdriveN_FanControl_Get",
]


def try_activity(fn, ctx, index):
    act = _ADLPMActivity()
    act.iSize = ctypes.sizeof(_ADLPMActivity)
    try:
        if ctx is None:
            rc = fn(index, ctypes.byref(act))
        else:
            rc = fn(ctx, index, ctypes.byref(act))
    except Exception as exc:
        return {"rc": f"exc {type(exc).__name__}: {exc}"}
    return {"rc": rc,
            "engine_raw": act.iEngineClock, "mem_raw": act.iMemoryClock,
            "vddc": act.iVddc, "activity": act.iActivityPercent,
            "perf_level": act.iCurrentPerformanceLevel,
            "bus_lanes": act.iCurrentBusLanes}


def main():
    dll = ctypes.WinDLL("atiadlxx.dll")
    exists = {}
    for name in CANDIDATES:
        try:
            getattr(dll, name)
            exists[name] = True
        except AttributeError:
            exists[name] = False
    result_line("exports", exists)

    for enum_mode in (1, 0):
        try:
            reader = ADLReader(enum_connected=enum_mode)
        except Exception as exc:
            result_line("ctx", {"enum": enum_mode,
                                "error": f"{type(exc).__name__}: {exc}"})
            continue
        for ad in reader.adapters():
            idx = ad["index"]
            row = {"enum": enum_mode, "adapter": ad["name"], "index": idx}
            if exists["ADL_Overdrive5_CurrentActivity_Get"]:
                row["legacy"] = try_activity(
                    dll.ADL_Overdrive5_CurrentActivity_Get, None, idx)
            if exists["ADL2_Overdrive5_CurrentActivity_Get"]:
                row["adl2"] = try_activity(
                    dll.ADL2_Overdrive5_CurrentActivity_Get,
                    reader.ctx, idx)
            result_line("activity", row)

        # PMLog raw dump on the first adapter only (layout discovery).
        if exists["ADL2_New_QueryPMLogData_Get"]:
            ad0 = reader.adapters()[0]
            buf = ctypes.create_string_buffer(8192)
            try:
                rc = dll.ADL2_New_QueryPMLogData_Get(
                    reader.ctx, ad0["index"],
                    ctypes.cast(buf, ctypes.c_void_p))
                ints = [int.from_bytes(buf.raw[i:i + 4], "little",
                                       signed=True)
                        for i in range(0, 1024, 4)]
                pairs = [[ints[i], ints[i + 1]]
                         for i in range(0, len(ints) - 1, 2)
                         if ints[i] != 0 or ints[i + 1] != 0]
                result_line("pmlog", {"rc": rc, "adapter": ad0["name"],
                                      "pairs": pairs[:80]})
            except Exception as exc:
                result_line("pmlog", {"error": f"{type(exc).__name__}: "
                                      f"{exc}"})
        reader.close()
    print("=== ANYCHIP-PSTATE-FNPROBE DONE (status=done) ===", flush=True)


main()
