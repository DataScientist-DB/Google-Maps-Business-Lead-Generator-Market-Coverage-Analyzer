from __future__ import annotations

from io import BytesIO
from typing import Any, Dict, List

import pandas as pd


def to_dataframe(items: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(items)


def write_csv_bytes(df: pd.DataFrame) -> bytes:
    b = df.to_csv(index=False).encode("utf-8")
    return b


def write_xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="GeoLeads")
    return buf.getvalue()
