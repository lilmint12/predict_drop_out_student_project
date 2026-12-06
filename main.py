
from src.preprocessing import load_data, preprocess_data
from src.mlp_model import create_mlp
from src.decision_tree import create_decision_tree
from src.evaluation import evaluate_model


# 1. Đọc dữ liệu
X, y = load_data()

# 2. Tiền xử lý
X_train, X_test, y_train, y_test = preprocess_data(X, y)


# 3. Tạo mô hình MLP
mlp = create_mlp()

# Huấn luyện MLP
mlp.fit(X_train, y_train)

# Kiểm tra thứ tự các lớp
print("Cac lop MLP:", mlp.classes_)

# Đánh giá MLP
print("KET QUA MLP")
evaluate_model(mlp, X_test, y_test)


# 4. Tạo mô hình Decision Tree
dt = create_decision_tree()

# Huấn luyện Decision Tree
dt.fit(X_train, y_train)

# Kiểm tra thứ tự các lớp
print("Cac lop Decision Tree:", dt.classes_)

# Đánh giá Decision Tree
print("KET QUA DECISION TREE")
evaluate_model(dt, X_test, y_test)


# 5. Kiểm tra phân bố nhãn
print("\nPHAN BO NHAN TOAN BO DU LIEU:")
print(y.value_counts())

print("\nPHAN BO NHAN TAP TRAIN:")
print(y_train.value_counts())

print("\nPHAN BO NHAN TAP TEST:")
print(y_test.value_counts())
