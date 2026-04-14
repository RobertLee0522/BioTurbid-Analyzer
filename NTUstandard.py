"""
ntu_standard.py — NTU 濁度標準比對模組
用途：將主程式量測到的光學指標與標準曲線比對，輸出 PASS/FAIL 及偏差報告
"""

from typing import Dict, List, Optional, Tuple
import json

# ─────────────────────────────────────────────
#  標準數據庫（從 total.txt 建立）
#  key = NTU 值, value = 各指標平均值
# ─────────────────────────────────────────────
STANDARD_DB: Dict[int, Dict[str, float]] = {
    0: {
        "Intensity":  38.226,
        "Luminance":  14.990,
        "R":          35.071,
        "G":          41.230,
        "B":          39.376,
        "H":         150.472,
        "S":          26.542,
    },
    20: {
        "Intensity":  57.111,
        "Luminance":  22.396,
        "R":          50.145,
        "G":          59.196,
        "B":          63.235,
        "H":         189.079,
        "S":          22.061,
    },
    50: {
        "Intensity":  72.589,
        "Luminance":  28.466,
        "R":          69.248,
        "G":          72.940,
        "B":          76.108,
        "H":         190.753,
        "S":          12.779,
    },
    100: {
        "Intensity":  80.920,
        "Luminance":  31.733,
        "R":          77.038,
        "G":          79.718,
        "B":          85.967,
        "H":         212.672,
        "S":          10.281,
    },
    200: {
        "Intensity":  95.667,
        "Luminance":  37.516,
        "R":          96.428,
        "G":          93.981,
        "B":          96.519,
        "H":         214.278,
        "S":           5.669,
    },
}

# 預設容差百分比（可在主程式呼叫時覆寫）
DEFAULT_TOLERANCE_PCT: float = 10.0

# 自訂各指標的容差（若不設定則使用 DEFAULT_TOLERANCE_PCT）
# 格式：{ "指標名稱": 百分比數值 }
CUSTOM_TOLERANCE: Dict[str, float] = {
    # 範例：H（色相）允許較大偏差，S 較嚴格
    # "H": 20.0,
    # "S": 5.0,
}


# ─────────────────────────────────────────────
#  核心比對函式
# ─────────────────────────────────────────────

class NTUCheckResult:
    """單一指標的比對結果"""
    def __init__(
        self,
        metric: str,
        measured: float,
        standard: float,
        tolerance_pct: float,
        lower: float,
        upper: float,
        deviation_pct: float,
        passed: bool,
    ):
        self.metric        = metric
        self.measured      = measured
        self.standard      = standard
        self.tolerance_pct = tolerance_pct
        self.lower         = lower
        self.upper         = upper
        self.deviation_pct = deviation_pct
        self.passed        = passed

    def __repr__(self) -> str:
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return (
            f"{status}  {self.metric:<12}"
            f"measured={self.measured:>8.3f}  "
            f"std={self.standard:>8.3f}  "
            f"range=[{self.lower:.3f}, {self.upper:.3f}]  "
            f"dev={self.deviation_pct:+.2f}%"
        )


class NTUReport:
    """一次完整比對的報告"""
    def __init__(
        self,
        ntu: int,
        results: List[NTUCheckResult],
        overall_pass: bool,
    ):
        self.ntu          = ntu
        self.results      = results
        self.overall_pass = overall_pass

    def print(self, verbose: bool = True) -> None:
        """印出報告到 console"""
        sep = "=" * 65
        print(sep)
        print(f"  NTU 比對報告 — {self.ntu} NTU")
        print(sep)
        for r in self.results:
            print(" ", r)
        print(sep)
        verdict = "✅ 整體 PASS" if self.overall_pass else "❌ 整體 FAIL"
        print(f"  {verdict}")
        print(sep)

    def to_dict(self) -> dict:
        """轉為 dict，方便寫入 JSON 或傳給其他模組"""
        return {
            "ntu": self.ntu,
            "overall_pass": self.overall_pass,
            "metrics": [
                {
                    "metric":        r.metric,
                    "measured":      r.measured,
                    "standard":      r.standard,
                    "tolerance_pct": r.tolerance_pct,
                    "lower":         r.lower,
                    "upper":         r.upper,
                    "deviation_pct": r.deviation_pct,
                    "passed":        r.passed,
                }
                for r in self.results
            ],
        }


def check_ntu(
    ntu: int,
    intensity: float,
    luminance: float,
    r: float,
    g: float,
    b: float,
    h: float,
    s: float,
    tolerance_pct: Optional[float] = None,
    custom_tolerance: Optional[Dict[str, float]] = None,
    metrics_to_check: Optional[List[str]] = None,
) -> NTUReport:
    """
    主要比對函式 — 在你的主程式中呼叫這個

    Parameters
    ----------
    ntu              : 已知的 NTU 等級（0 / 20 / 50 / 100 / 200）
    intensity        : 主程式量測到的 Intensity
    luminance        : 主程式量測到的 Luminance %
    r, g, b          : RGB 值
    h                : Hue（色相）°
    s                : Saturation %
    tolerance_pct    : 全域容差百分比（覆寫模組預設的 DEFAULT_TOLERANCE_PCT）
    custom_tolerance : 針對特定指標的容差 dict，例如 {"H": 20.0}
    metrics_to_check : 只比對部分指標，None = 全部

    Returns
    -------
    NTUReport 物件
    """
    if ntu not in STANDARD_DB:
        raise ValueError(
            f"NTU={ntu} 不在標準庫中，可用值：{sorted(STANDARD_DB.keys())}"
        )

    # 整理傳入的量測值
    measured: Dict[str, float] = {
        "Intensity": intensity,
        "Luminance": luminance,
        "R": r,
        "G": g,
        "B": b,
        "H": h,
        "S": s,
    }

    std = STANDARD_DB[ntu]
    tol_base  = tolerance_pct if tolerance_pct is not None else DEFAULT_TOLERANCE_PCT
    tol_extra = custom_tolerance if custom_tolerance is not None else CUSTOM_TOLERANCE
    check_list = metrics_to_check if metrics_to_check else list(measured.keys())

    results: List[NTUCheckResult] = []

    for metric in check_list:
        if metric not in measured:
            continue

        m_val = measured[metric]
        s_val = std[metric]

        # 決定這個指標的容差
        tol = tol_extra.get(metric, tol_base)

        # 計算允許範圍
        margin = abs(s_val) * tol / 100.0
        lower  = s_val - margin
        upper  = s_val + margin

        # 計算偏差百分比（相對於標準值）
        if s_val != 0:
            dev_pct = (m_val - s_val) / abs(s_val) * 100.0
        else:
            dev_pct = float("inf") if m_val != 0 else 0.0

        passed = lower <= m_val <= upper

        results.append(NTUCheckResult(
            metric        = metric,
            measured      = m_val,
            standard      = s_val,
            tolerance_pct = tol,
            lower         = lower,
            upper         = upper,
            deviation_pct = dev_pct,
            passed        = passed,
        ))

    overall_pass = all(r.passed for r in results)
    return NTUReport(ntu=ntu, results=results, overall_pass=overall_pass)


# ─────────────────────────────────────────────
#  工具函式：列出所有標準值（供參考）
# ─────────────────────────────────────────────

def print_standard_table() -> None:
    """印出完整標準數據表"""
    metrics = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
    header  = f"{'NTU':>6}  " + "  ".join(f"{m:>10}" for m in metrics)
    print("=" * len(header))
    print("  標準數據表")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for ntu in sorted(STANDARD_DB.keys()):
        row = f"{ntu:>6}  " + "  ".join(
            f"{STANDARD_DB[ntu][m]:>10.3f}" for m in metrics
        )
        print(row)
    print("=" * len(header))