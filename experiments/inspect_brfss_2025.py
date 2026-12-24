"""Inspect downloaded CDC BRFSS 2025 without extracting the large XPT file.

Run from the project root: python experiments/inspect_brfss_2025.py
Dependencies: pandas, beautifulsoup4, lxml.
No records are modified and no model is trained.
"""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import zipfile

from bs4 import BeautifulSoup
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "reports" / "brfss_2025_audit.json"
TARGETS = ("DIABETE4", "PREDIAB2", "DIABTYPE")


def code_key(value):
    return "missing" if pd.isna(value) else str(int(value))


def read_codebook():
    archive_path = RAW_DIR / "codebook25_llcp-v2-508.zip"
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Invalid codebook archive member: {bad_member}")
        content = archive.read("codebook25_llcp-v2-508.html")
    soup = BeautifulSoup(content, "lxml")
    result = {}
    for variable in TARGETS:
        node = soup.find(
            string=re.compile(r"SAS Variable Name:\s*" + variable + r"\b")
        )
        if node is None:
            raise ValueError(f"Codebook lacks {variable}")
        rows = []
        for row in node.find_parent("table").find_all("tr"):
            cells = [
                cell.get_text(" ", strip=True)
                for cell in row.find_all(["td", "th"], recursive=False)
            ]
            if len(cells) == 5 and cells[0] in {"1", "2", "3", "4", "7", "9", "BLANK"}:
                rows.append(
                    {
                        "code": "missing" if cells[0] == "BLANK" else cells[0],
                        "description": cells[1],
                        "count": int(cells[2].replace(",", "")),
                    }
                )
        if not rows:
            raise ValueError(f"No frequency rows found for {variable}")
        result[variable] = rows
    return result


def inspect_data():
    counts = {variable: Counter() for variable in TARGETS}
    cross_counts = {
        "DIABETE4_x_PREDIAB2": Counter(),
        "DIABETE4_x_DIABTYPE": Counter(),
    }
    missing_counts = Counter()
    rows = 0
    columns = None
    with zipfile.ZipFile(RAW_DIR / "LLCP2025XPT.zip") as archive:
        members = [name for name in archive.namelist() if name.strip().upper().endswith(".XPT")]
        if len(members) != 1:
            raise ValueError(f"Expected one XPT member, found {members}")
        member = members[0]
        with archive.open(member) as stream:
            with pd.read_sas(stream, format="xport", iterator=True, chunksize=25000) as reader:
                expected_rows = int(reader.nobs)
                for chunk in reader:
                    if columns is None:
                        columns = chunk.columns.tolist()
                    rows += len(chunk)
                    missing_counts.update({name: int(value) for name, value in chunk.isna().sum().items()})
                    for variable in TARGETS:
                        for code, count in chunk[variable].value_counts(dropna=False).items():
                            counts[variable][code_key(code)] += int(count)
                    for other in ("PREDIAB2", "DIABTYPE"):
                        grouped = chunk[["DIABETE4", other]].fillna(-1).groupby(["DIABETE4", other]).size()
                        for (first, second), count in grouped.items():
                            first_key = "missing" if first == -1 else code_key(first)
                            second_key = "missing" if second == -1 else code_key(second)
                            cross_counts[f"DIABETE4_x_{other}"][f"{first_key}|{second_key}"] += int(count)
                    print(f"Inspected {rows:,}/{expected_rows:,} records", flush=True)
        # Check the complete member CRC, including any remaining XPT padding.
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Invalid data archive member: {bad_member}")
    if rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} records, read {rows}")
    return {
        "archive_member": member,
        "rows": rows,
        "column_count": len(columns),
        "columns": columns,
        "counts": {name: dict(counter) for name, counter in counts.items()},
        "null_counts_only_not_special_response_codes": dict(missing_counts),
        "crosstabs_row_code_then_column_code": {name: dict(counter) for name, counter in cross_counts.items()},
        "zip_crc_checked": True,
    }


def main():
    codebook = read_codebook()
    data = inspect_data()
    for variable in TARGETS:
        expected = {row["code"]: row["count"] for row in codebook[variable]}
        if expected != data["counts"][variable]:
            raise ValueError(f"Data/codebook frequency mismatch for {variable}")
    core_counts = data["counts"]["DIABETE4"]
    positive = core_counts["1"] + core_counts["4"]
    negative = core_counts["3"]
    result = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "data": "https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip",
            "codebook": "https://www.cdc.gov/brfss/annual_data/2025/zip/codebook25_llcp-v2-508.zip",
        },
        "data": data,
        "codebook_target_rows": codebook,
        "all_target_counts_match_codebook": True,
        "diabetes_status_binary_target": {
            "positive_codes": [1],
            "negative_codes": [3, 4],
            "exclude_codes": [2, 7, 9, "missing"],
            "positive_count": core_counts["1"],
            "negative_count": core_counts["3"] + core_counts["4"],
            "usable_before_feature_cleaning": positive + negative,
            "note": "Positive means reported being told diabetes; negative includes reported prediabetes and does not establish clinical absence of disease.",
        },
        "three_class_core_target": {
            "mapping": {"0": 3, "1": 4, "2": 1},
            "counts": {"0": core_counts["3"], "1": core_counts["4"], "2": core_counts["1"]},
            "exclude_codes": [2, 7, 9, "missing"],
            "note": "Classes describe responses to DIABETE4 only; core no responses can coexist with prediabetes reported in the optional module.",
        },
        "proposed_core_question_binary_target": {
            "positive_codes": [1, 4],
            "negative_codes": [3],
            "exclude_codes": [2, 7, 9, "missing"],
            "positive_count": positive,
            "negative_count": negative,
            "usable_before_feature_cleaning": positive + negative,
            "excluded_due_to_target": data["rows"] - positive - negative,
            "positive_percentage_among_usable": round(100 * positive / (positive + negative), 4),
            "note": "Uses DIABETE4 only. Code 3 does not establish absence of undiagnosed disease or prediabetes reported in a separate optional module.",
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": data["rows"], "columns": data["column_count"], "counts": data["counts"], "binary_target": result["proposed_core_question_binary_target"], "report": str(REPORT_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
