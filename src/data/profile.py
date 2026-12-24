"""Versioned, cleaned BRFSS input contract shared by training and the demo.

Survey nonresponse codes are cleaned offline. The public API accepts null for
unknown and never treats an unknown response as a negative medical history.
"""
from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping


SCHEMA_VERSION = "screening19.v1"
CLINICAL12_VERSION = "clinical12.v1"  # written by the earlier 12-input studies
CLINICAL12 = (
    "_AGE80", "BMI", "SEXVAR", "GENHLTH", "BPHIGH6", "TOLDHI3",
    "CHCKDNY2", "CHECKUP1", "EXERANY2", "CVDINFR4", "DIFFWALK", "MENTHLTH",
)
# The demo inputs: clinical12 plus the seven answers chosen in reports/dataset_v3.
SCREENING19 = (*CLINICAL12, "ALC_DAYS", "BLIND", "EMPLOY1", "CHCCOPD3", "HAVARTH", "_SMOKER3", "CVDCRHD4")
# Inputs of each model version and the known answers it needs before scoring.
SCHEMAS = {CLINICAL12_VERSION: (CLINICAL12, 10), SCHEMA_VERSION: (SCREENING19, 16)}
MINIMUM_KNOWN = SCHEMAS[SCHEMA_VERSION][1]
CONTINUOUS = ("_AGE80", "BMI", "GENHLTH", "MENTHLTH")
FEATURE_SCHEMA = {
    "_AGE80": {"label": "Tuổi", "kind": "integer", "min": 18, "max": 80,
               "required_for_score": True, "help": "80 đại diện cho tuổi từ 80 trở lên."},
    "BMI": {"label": "Chỉ số BMI", "kind": "number", "min": .01, "max": 99.99,
            "unit": "kg/m²", "required_for_score": True,
            "help": "BMI = cân nặng (kg) / bình phương chiều cao (m)."},
    "SEXVAR": {"label": "Giới tính theo biến khảo sát", "kind": "category",
               "choices": {1: "Nam", 2: "Nữ"}},
    "GENHLTH": {"label": "Tự đánh giá sức khỏe tổng quát", "kind": "category",
                "choices": {1: "Rất tốt (excellent)", 2: "Tốt (very good)",
                            3: "Khá (good)", 4: "Trung bình (fair)", 5: "Kém (poor)"}},
    "BPHIGH6": {"label": "Từng được thông báo tăng huyết áp", "kind": "category",
                "choices": {1: "Có", 2: "Chỉ trong thai kỳ", 3: "Không",
                            4: "Huyết áp ranh giới / tiền tăng huyết áp"}},
    "TOLDHI3": {"label": "Từng được thông báo cholesterol cao", "kind": "category",
                "choices": {1: "Có", 2: "Không"}},
    "CHCKDNY2": {"label": "Từng được thông báo bệnh thận", "kind": "category",
                 "choices": {1: "Có", 2: "Không"},
                 "help": "Câu hỏi BRFSS không tính sỏi thận, nhiễm trùng bàng quang hoặc tiểu không tự chủ."},
    "CHECKUP1": {"label": "Lần khám sức khỏe định kỳ gần nhất", "kind": "category",
                 "choices": {1: "Trong 1 năm", 2: "Từ 1 đến dưới 2 năm",
                             3: "Từ 2 đến dưới 5 năm", 4: "Từ 5 năm trở lên", 8: "Chưa từng"}},
    "EXERANY2": {"label": "Có tập thể dục trong 30 ngày qua", "kind": "category",
                 "choices": {1: "Có", 2: "Không"}, "help": "Không tính hoạt động trong công việc."},
    "CVDINFR4": {"label": "Từng được thông báo nhồi máu cơ tim", "kind": "category",
                 "choices": {1: "Có", 2: "Không"}},
    "DIFFWALK": {"label": "Khó đi lại hoặc leo cầu thang", "kind": "category",
                 "choices": {1: "Có", 2: "Không"}},
    "MENTHLTH": {"label": "Số ngày sức khỏe tinh thần kém trong 30 ngày qua",
                 "kind": "integer", "min": 0, "max": 30, "unit": "ngày"},
    "ALC_DAYS": {"label": "Số ngày uống rượu bia trong 30 ngày qua",
                 "kind": "integer", "min": 0, "max": 30, "unit": "ngày"},
    "BLIND": {"label": "Mù hoặc rất khó nhìn, kể cả khi đeo kính", "kind": "category",
              "choices": {1: "Có", 2: "Không"}},
    "EMPLOY1": {"label": "Tình trạng việc làm", "kind": "category",
                "choices": {1: "Làm công ăn lương", 2: "Tự làm chủ", 3: "Thất nghiệp từ 1 năm trở lên",
                            4: "Thất nghiệp dưới 1 năm", 5: "Nội trợ", 6: "Học sinh, sinh viên",
                            7: "Đã nghỉ hưu", 8: "Không có khả năng làm việc"}},
    "CHCCOPD3": {"label": "Từng được thông báo bệnh phổi mạn tính (COPD)", "kind": "category",
                 "choices": {1: "Có", 2: "Không"},
                 "help": "Gồm COPD, khí phế thũng và viêm phế quản mạn tính."},
    "HAVARTH": {"label": "Từng được thông báo viêm khớp", "kind": "category",
                "choices": {1: "Có", 2: "Không"},
                "help": "Gồm viêm khớp, viêm khớp dạng thấp, gút, lupus và đau cơ xơ hóa."},
    "_SMOKER3": {"label": "Tình trạng hút thuốc", "kind": "category",
                 "choices": {1: "Đang hút mỗi ngày", 2: "Thỉnh thoảng hút", 3: "Đã bỏ", 4: "Chưa từng hút"},
                 "help": "Chưa từng hút nghĩa là hút dưới 100 điếu trong đời."},
    "CVDCRHD4": {"label": "Từng được thông báo đau thắt ngực hoặc bệnh mạch vành", "kind": "category",
                 "choices": {1: "Có", 2: "Không"}},
}


HEIGHT_CM = (100, 250)
WEIGHT_KG = (20, 300)


def bmi_from(height_cm: float, weight_kg: float) -> float:
    """Body mass index from height and weight, rounded like the survey variable."""
    for value, (low, high) in ((height_cm, HEIGHT_CM), (weight_kg, WEIGHT_KG)):
        if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
            raise ValueError("height or weight is outside the supported range")
    return round(weight_kg / (height_cm / 100) ** 2, 2)


@dataclass(frozen=True)
class ValidatedProfile:
    values: dict[str, float | None]
    missing_features: tuple[str, ...]
    known_count: int
    ready: bool
    reasons: tuple[str, ...]


def validate_profile(profile: Mapping, schema_version: str = SCHEMA_VERSION) -> ValidatedProfile:
    features, minimum = SCHEMAS[schema_version]
    if not isinstance(profile, Mapping):
        raise ValueError("profile must be an object")
    if set(profile).difference(features):
        raise ValueError("profile contains unsupported fields")
    values = {}
    for name in features:
        value = profile.get(name)
        if value is None:
            values[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number or null")
        spec = FEATURE_SCHEMA[name]
        if spec["kind"] != "number" and value != int(value):
            raise ValueError(f"{name} must be an integer survey value")
        if spec["kind"] == "category" and value not in spec["choices"]:
            raise ValueError(f"{name} has an invalid survey category")
        if "min" in spec and not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name} is outside the supported range")
        values[name] = float(value)
    missing = tuple(name for name,value in values.items() if value is None)
    known = len(features) - len(missing)
    reasons = [f"{name}_required" for name in ("_AGE80", "BMI") if name in missing]
    if known < minimum:
        reasons.append(f"minimum_{minimum}_features")
    return ValidatedProfile(values, missing, known, not reasons, tuple(reasons))
