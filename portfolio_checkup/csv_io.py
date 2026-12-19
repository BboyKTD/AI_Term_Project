"""使用者 CSV 的共用處理：自動辨識編碼、補回被 Excel 去掉的開頭 0。"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

# Windows 繁中版 Excel「另存 CSV」預設是 Big5（cp950）；其他工具多半是 UTF-8（可能帶 BOM）
ENCODINGS = ("utf-8-sig", "cp950")


def read_csv_auto(file, **kwargs) -> pd.DataFrame:
    """依序嘗試 UTF-8、Big5 讀取 CSV。file 可以是路徑或檔案物件。"""
    data = file.read() if hasattr(file, "read") else Path(file).read_bytes()
    if isinstance(data, str):
        return pd.read_csv(io.StringIO(data), **kwargs)
    for enc in ENCODINGS:
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        return pd.read_csv(io.StringIO(text), **kwargs)
    raise ValueError("無法辨識 CSV 編碼，請另存為「CSV UTF-8」或 Big5 格式")


def restore_leading_zeros(code: str, market) -> tuple[str, bool]:
    """Excel 會把 0050 存成 50。查不到時補 0 到 4～6 碼再找，只有唯一符合才採用。回傳（代號, 是否有修正）。"""
    if market.has(code) or not code.isdigit():
        return code, False
    candidates = {code.zfill(n) for n in (4, 5, 6) if n > len(code)}
    found = sorted(c for c in candidates if market.has(c))
    return (found[0], True) if len(found) == 1 else (code, False)
