"""Đọc và tiền xử lý dữ liệu.

Thay đổi so với bản đầu:
- Không còn code chạy ở mức module (bản cũ đọc CSV và in ra mỗi lần import).
- Làm sạch tên cột ("Daytime/evening attendance\\t" có ký tự tab thừa).
- Tách dữ liệu MỘT lần, dùng chung cho mọi thời điểm và mọi mô hình,
  để so sánh công bằng.
- Chuẩn hóa nằm trong Pipeline -> chỉ học từ tập train (kể cả trong từng
  fold của cross-validation), không rò rỉ sang tập test.
- Cột mã danh mục (ngành, nghề nghiệp cha mẹ...) được one-hot thay vì
  StandardScaler, vì mã 9119 không "lớn hơn" mã 9003.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


# Ham doc du lieu
def load_data(path=config.DATA_PATH):
    """Đọc CSV, làm sạch tên cột, trả về X (DataFrame) và y (Series)."""
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]

    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return X, y
def split_data(X, y):
    """Chia train/test có phân tầng theo nhãn (giữ đúng tỉ lệ lớp)."""
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

def build_preprocessor(stage):
    """Bộ tiền xử lý cho một thời điểm: chỉ giữ cột của thời điểm đó."""
    features = config.stage_features(stage)
    nominal = [c for c in features if c in config.NOMINAL_COLS] # ma dinh danh khong co tinh so sanh
    binary = [c for c in features if c in config.BINARY_COLS] #co hoac k
    numeric = [c for c in features if c not in nominal and c not in binary] # dang so 

    return ColumnTransformer(
        transformers=[
            # Mã hiếm (< 10 mẫu) gộp thành 1 nhóm "infrequent";
            # mã chưa gặp khi dự đoán cũng rơi vào nhóm này.
            ("nominal", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=10,
                sparse_output=False,
            ), nominal),#Mã mới xuất hiện lúc predict/test không gây lỗi mà rơi vào nhóm hiếm (nếu có nhóm này).
            ("numeric", StandardScaler(), numeric),

            # chuan hoa gia tri moi cot thanh z= (x-(x trung bin huan luyen))/do lech chuan tren tap huan luyen
            # do lech chhuan cot do tren tap huan luyen bang căn(({1->n}Z(xi-x ngang))/n)
            ("binary", "passthrough", binary),
            # du lieu chi co co hoac khong giu nguyen
        ],
        remainder="drop",   #các cột còn lại của thời điểm sau bị loại bỏ
    )
def describe_data(X, y):
    """Thống kê nhanh để kiểm tra dữ liệu."""
    counts = y.value_counts().reindex(config.CLASSES)
    return {
        "n_rows": int(len(X)),# Tổng số dòng (mẫu) của tập đặc trưng X
        "n_features": int(X.shape[1]),# Tổng số cột đặc trưng (không gồm nhãn y)
        "missing_values": int(X.isna().sum().sum()),# Tổng số ô bị thiếu (NaN) trong toàn bộ X
        "duplicate_rows": int(pd.concat([X, y], axis=1).duplicated().sum()),# Số dòng trùng lặp hoàn toàn cả X lẫn nhãn y
        "class_counts": {k: int(v) for k, v in counts.items()},# Số lượng nhãn của từng lớp trong y (ép sang int chuẩn)
        "class_ratio": {k: round(float(v) / len(y), 4) for k, v in counts.items()},# Tỷ lệ từng lớp so với tổng y, làm tròn 4 chữ số thập phân
    }
if __name__ == "__main__":
    X, y = load_data()
    print("KICH THUOC DU LIEU:", X.shape)
    print("THONG KE:", describe_data(X, y))
    for stage in config.STAGES:
        print(stage, "-", len(config.stage_features(stage)), "dac trung")