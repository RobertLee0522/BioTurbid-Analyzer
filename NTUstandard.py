"""
ntu_standard.py — NTU 濁度標準比對模組
用途：將主程式量測到的光學指標與標準曲線比對，輸出 達標/未達標 及偏差報告
"""

from typing import Dict, List, Optional, Tuple
import json

# ─────────────────────────────────────────────
#  標準數據庫（從 total.txt 建立）
#  key = NTU 值, value = 各指標平均值
# ─────────────────────────────────────────────
STANDARD_DB: Dict[int, Dict[str, float]] = {
    0: {
        "Intensity":     138.018,
        "Luminance":      54.125,
        "R":      87.602,
        "G":     164.561,
        "B":     187.725,
        "H":     187.797,
        "S":      51.109,
    },
    1: {
        "Intensity":      95.825,
        "Luminance":      37.579,
        "R":      59.106,
        "G":     121.013,
        "B":     129.024,
        "H":     177.996,
        "S":      63.797,
    },
    2: {
        "Intensity":     134.864,
        "Luminance":      52.888,
        "R":      95.184,
        "G":     167.661,
        "B":     170.943,
        "H":     175.378,
        "S":      44.886,
    },
    3: {
        "Intensity":      72.440,
        "Luminance":      28.408,
        "R":      39.947,
        "G":      95.083,
        "B":      99.665,
        "H":     174.978,
        "S":      72.625,
    },
    4: {
        "Intensity":     106.096,
        "Luminance":      41.606,
        "R":      71.765,
        "G":     135.149,
        "B":     126.171,
        "H":     161.432,
        "S":      53.134,
    },
    5: {
        "Intensity":     104.320,
        "Luminance":      40.910,
        "R":      62.047,
        "G":     132.123,
        "B":     144.820,
        "H":     179.803,
        "S":      64.200,
    },
    27: {
        "Intensity":      87.354,
        "Luminance":      34.256,
        "R":      61.463,
        "G":     111.492,
        "B":      94.983,
        "H":     156.299,
        "S":      51.357,
    },
    34: {
        "Intensity":     136.833,
        "Luminance":      53.660,
        "R":      99.614,
        "G":     173.433,
        "B":     143.356,
        "H":     156.722,
        "S":      32.698,
    },
    54: {
        "Intensity":     140.662,
        "Luminance":      55.162,
        "R":      95.048,
        "G":     177.898,
        "B":     184.232,
        "H":     177.970,
        "S":      43.080,
    },
    60: {
        "Intensity":     126.227,
        "Luminance":      49.501,
        "R":     101.662,
        "G":     150.200,
        "B":     126.542,
        "H":     145.516,
        "S":      25.088,
    },
    88: {
        "Intensity":     196.922,
        "Luminance":      77.224,
        "R":     142.149,
        "G":     244.902,
        "B":     251.219,
        "H":     174.313,
        "S":      90.019,
    },
    110: {
        "Intensity":      77.454,
        "Luminance":      30.375,
        "R":      54.214,
        "G":      94.012,
        "B":      96.452,
        "H":     165.664,
        "S":      49.097,
    },
    240: {
        "Intensity":      99.459,
        "Luminance":      39.003,
        "R":     100.654,
        "G":     115.723,
        "B":      89.713,
        "H":     101.528,
        "S":      23.035,
    },
    450: {
        "Intensity":      61.738,
        "Luminance":      24.211,
        "R":      28.982,
        "G":      89.916,
        "B":      86.490,
        "H":     168.489,
        "S":      75.898,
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
        status = "✅ OK" if self.passed else "❌ NG"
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
        verdict = "✅ 整體 OK" if self.overall_pass else "❌ 整體 NG"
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