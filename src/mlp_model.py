from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from . import config
from .preprocessing import build_preprocessor


def create_mlp(stage):
    """Pipeline = tiền xử lý theo thời điểm + MLP.

    MLPClassifier không có class_weight; việc cân bằng lớp được làm bằng
    sample_weight khi fit (xem experiment.py).
    early_stopping=True: giữ 10% train làm validation, dừng khi không cải
    thiện -> giảm overfitting so với chạy đủ 500 vòng.
    """
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16), #64 -> 32 -> 16 nơ-ron
        activation="relu",#Hàm kích hoạt ReLU cho các tầng ẩn
        solver="adam",# Thuật toán tối ưu trọng số Adam
        alpha=1e-3,# Hệ số điều chuẩn L2 (weight decay) chống overfitting
        max_iter=500,#vòng lặp huấn luyện tối đa
        early_stopping=True,# Tự dừng sớm nếu điểm validation không cải thiện
        n_iter_no_change=20,# Chờ tối đa 20 lần không cải thiện trước khi dừng
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([
        ("prep", build_preprocessor(stage)),  # Bước 1: tiền xử lý đặc trưng theo mốc thời gian
        ("model", model),                     # Bước 2: mô hình mạng nơ-ron MLP
    ])  # Trả về Pipeline gồm tiền xử lý + MLP (chưa fit)


MLP_PARAM_GRID = {
    "model__hidden_layer_sizes": [(64, 32, 16), (64, 32), (128, 64)],  # Lưới kiến trúc tầng ẩn cần thử
    "model__alpha": [1e-4, 1e-3, 1e-2],                               
}