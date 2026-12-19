from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import build_preprocessor


def create_decision_tree(stage, balanced=True):
    """Pipeline = tiền xử lý theo thời điểm + Decision Tree.

    class_weight="balanced" giúp cây chú ý hơn tới lớp ít mẫu (Enrolled),
    vốn là lớp có Recall thấp nhất khi không cân bằng.
    """
    model = DecisionTreeClassifier(
        max_depth=6,
        class_weight="balanced" if balanced else None,# giu do uu tien can bang khong uu tien doan dung lop nao nhieu nhat
        random_state=config.RANDOM_STATE, #do ngau nhien
    )
    return Pipeline([
        ("prep", build_preprocessor(stage)),
        ("model", model),
    ])# tra ve mot doi tuong gom 2 thao tac lien tiep la xu ly du lieu theo thoi gian
    # bước tra ve model
    #Đồng bộ 100% giữa lúc train và lúc dự đoán: Dữ liệu sinh viên mới gửi lên từ form/API 
    # vẫn là bảng thô ban đầu. Pipeline tự chạy lại đúng OneHotEncoder 
    # (với nhóm hiếm đã học), StandardScaler (với $\mu, \sigma$ cũ), passthrough 
    # rồi mới đưa vào cây quyết định. Không lo lệch cột hay lệch thứ tự.

# Lưới siêu tham số cho GridSearchCV (tên tham số có tiền tố "model__")
DT_PARAM_GRID = {
    "model__max_depth": [4, 6, 8, 10, None],# Độ sâu tối đa của cây (None = không giới hạn)
    "model__min_samples_leaf": [1, 5, 10, 20],# Số mẫu tối thiểu cần có ở mỗi nút lá
    "model__criterion": ["gini", "entropy"],# Tiêu chí đo độ hỗn tạp khi chọn điểm chia nhánh
}
