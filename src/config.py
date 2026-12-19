"""Cấu hình chung cho toàn bộ project.

Điểm quan trọng nhất của đề tài nằm ở đây: định nghĩa NHÓM ĐẶC TRƯNG và
THỜI ĐIỂM mà mỗi nhóm thực sự có sẵn. Mô hình ở thời điểm nào chỉ được
dùng các đặc trưng đã biết tại thời điểm đó, nếu không sẽ bị rò rỉ dữ liệu
(data leakage) và kết quả đánh giá sẽ đẹp một cách giả tạo.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "data.csv"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
METRICS_PATH = RESULTS_DIR / "metrics.json"
TEST_SET_PATH = RESULTS_DIR / "test_set.csv"

# ---------------------------------------------------------------------------
# Thiết lập thí nghiệm
# ---------------------------------------------------------------------------
TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]   # thứ tự lớp cố định cho mọi bảng
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Nhóm đặc trưng (tên cột đã được loại bỏ khoảng trắng/tab thừa)
# ---------------------------------------------------------------------------
FEATURE_GROUPS = {
    "demographic": [
        "Marital status", "Nacionality", "Displaced", "Gender",
        "Age at enrollment", "International", "Educational special needs",
    ],
    "family_socio": [
        "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation", "Scholarship holder",
    ],
    "academic_entry": [
        "Application mode", "Application order", "Course",
        "Daytime/evening attendance", "Previous qualification",
        "Previous qualification (grade)", "Admission grade",
    ],
    "macro": ["Unemployment rate", "Inflation rate", "GDP"],
    # Tình trạng nợ / đóng học phí là trạng thái TRONG năm học, không phải
    # lúc nhập học -> xếp vào giai đoạn 1 để tránh rò rỉ thông tin.
    "financial": ["Debtor", "Tuition fees up to date"],
    "sem1": [
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
    ],
    "sem2": [
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
    ],
}

GROUP_LABELS = {
    "demographic": "Nhân khẩu học",
    "family_socio": "Gia đình & kinh tế - xã hội",
    "academic_entry": "Học vấn đầu vào & tuyển sinh",
    "macro": "Kinh tế vĩ mô",
    "financial": "Tài chính trong năm học",
    "sem1": "Kết quả học kỳ 1",
    "sem2": "Kết quả học kỳ 2",
}

# Thời điểm dự đoán -> các nhóm đặc trưng có sẵn (tích lũy dần)
STAGES = {
    "T0": ["demographic", "family_socio", "academic_entry", "macro"],
    "T1": ["demographic", "family_socio", "academic_entry", "macro",
           "financial", "sem1"],
    "T2": ["demographic", "family_socio", "academic_entry", "macro",
           "financial", "sem1", "sem2"],
}

STAGE_LABELS = {
    "T0": "Lúc nhập học",
    "T1": "Sau học kỳ 1",
    "T2": "Sau học kỳ 2",
}

MODEL_LABELS = {"dt": "Decision Tree", "mlp": "MLP"}

# Cột mã hóa danh mục (nominal): số chỉ là mã, không có thứ tự
# -> phải one-hot, không được chuẩn hóa như số thực.
NOMINAL_COLS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]

# Nhãn dễ đọc cho một số mã (dùng trên web)
CODE_LABELS = {
    "Marital status": {1: "Độc thân", 2: "Đã kết hôn", 3: "Góa", 4: "Ly hôn",
                       5: "Sống chung", 6: "Ly thân"},
    "Gender": {1: "Nam", 0: "Nữ"},
    "Daytime/evening attendance": {1: "Học ban ngày", 0: "Học buổi tối"},
    "Course": {
        33: "Biofuel Production Technologies", 171: "Animation & Multimedia Design",
        8014: "Social Service (evening)", 9003: "Agronomy",
        9070: "Communication Design", 9085: "Veterinary Nursing",
        9119: "Informatics Engineering", 9130: "Equinculture",
        9147: "Management", 9238: "Social Service", 9254: "Tourism",
        9500: "Nursing", 9556: "Oral Hygiene",
        9670: "Advertising & Marketing Mgmt", 9773: "Journalism & Communication",
        9853: "Basic Education", 9991: "Management (evening)",
    },
}
BINARY_COLS = [
    "Displaced", "Gender", "International", "Educational special needs",
    "Scholarship holder", "Daytime/evening attendance", "Debtor",
    "Tuition fees up to date",
]


def stage_features(stage):
    """Danh sách cột đặc trưng được phép dùng ở một thời điểm."""
    cols = []
    for group in STAGES[stage]:
        cols.extend(FEATURE_GROUPS[group])
    return cols
