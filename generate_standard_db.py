import re
import sys
from collections import defaultdict
from pathlib import Path


def parse_summary(txt_path: Path) -> dict | None:
    """從 _summary.txt 讀取平均值，回傳 dict；解析失敗回傳 None。"""
    fields = {
        "Intensity": r"Intensity[^:]*:\s*([\d.]+)",
        "Luminance": r"Luminance[^:]*:\s*([\d.]+)",
        "R":         r"^R\s*:\s*([\d.]+)",
        "G":         r"^G\s*:\s*([\d.]+)",
        "B":         r"^B\s*:\s*([\d.]+)",
        "H":         r"^H\s*:\s*([\d.]+)",
        "S":         r"^S\s*:\s*([\d.]+)",
    }
    try:
        text = txt_path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"  [警告] 無法讀取 {txt_path}: {e}")
        return None

    result = {}
    for key, pattern in fields.items():
        m = re.search(pattern, text, re.MULTILINE)
        if m:
            result[key] = float(m.group(1))
        else:
            print(f"  [警告] {txt_path.name} 找不到欄位 {key}")
            return None
    return result


def collect_samples(data_dir: Path) -> list:
    """掃描 data_dir 下所有子資料夾，回傳 [(folder_name, params), ...]。"""
    samples = []
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        txt = folder / f"{folder.name}_summary.txt"
        if not txt.exists():
            print(f"[略過] 找不到 {txt.name}")
            continue
        params = parse_summary(txt)
        if params is None:
            print(f"[略過] {folder.name} 解析失敗")
            continue
        samples.append((folder.name, params))
    return samples


def ask_wbc(samples: list) -> list:
    """逐一詢問每筆樣本的 WBC，回傳 [(wbc, params), ...]。"""
    results = []
    total = len(samples)
    print(f"\n共 {total} 筆樣本，請依提示輸入 WBC 值（整數，輸入 s 跳過）\n")
    for i, (name, params) in enumerate(samples, 1):
        while True:
            raw = input(f"[{i:2d}/{total}] 請輸入 {name} 的 WBC: ").strip()
            if raw.lower() == "s":
                print(f"  → 已跳過 {name}")
                break
            if re.fullmatch(r"\d+", raw):
                results.append((int(raw), params))
                break
            print("  請輸入正整數或 s 跳過")
    return results


def average_by_wbc(pairs: list) -> dict:
    """同 WBC 值的多筆資料取平均。"""
    bucket = defaultdict(list)
    for wbc, params in pairs:
        bucket[wbc].append(params)

    averaged = {}
    keys = list(next(iter(bucket.values()))[0].keys())
    for wbc in sorted(bucket):
        group = bucket[wbc]
        averaged[wbc] = {k: sum(p[k] for p in group) / len(group) for k in keys}
        if len(group) > 1:
            print(f"  WBC={wbc}: {len(group)} 筆取平均")
    return averaged


def generate_db():
    default_dir = Path(r"C:\Users\54-0461100-01\Downloads\drive-download-20260512T030445Z-3-001")
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir

    if not data_dir.exists():
        print(f"[錯誤] 找不到資料夾：{data_dir}")
        return

    print(f"資料來源：{data_dir}")
    samples = collect_samples(data_dir)
    if not samples:
        print("[錯誤] 沒有找到任何有效樣本")
        return

    pairs = ask_wbc(samples)
    if not pairs:
        print("[錯誤] 沒有輸入任何 WBC 值")
        return

    standard_db = average_by_wbc(pairs)

    output_code = "STANDARD_DB: Dict[int, Dict[str, float]] = {\n"
    for wbc, vals in standard_db.items():
        output_code += f"    {wbc}: {{\n"
        output_code += f"        \"Intensity\": {vals.get('Intensity', 0):>8.3f},\n"
        output_code += f"        \"Luminance\": {vals.get('Luminance', 0):>8.3f},\n"
        output_code += f"        \"R\":         {vals.get('R', 0):>8.3f},\n"
        output_code += f"        \"G\":         {vals.get('G', 0):>8.3f},\n"
        output_code += f"        \"B\":         {vals.get('B', 0):>8.3f},\n"
        output_code += f"        \"H\":         {vals.get('H', 0):>8.3f},\n"
        output_code += f"        \"S\":         {vals.get('S', 0):>8.3f},\n"
        output_code += "    },\n"
    output_code += "}\n"

    print("\n" + "=" * 60)
    print("產生完成！請將以下程式碼複製並覆蓋 NTUstandard.py 中的 STANDARD_DB：")
    print("=" * 60)
    print(output_code)


if __name__ == "__main__":
    generate_db()
