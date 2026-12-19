"""Đánh giá mô hình: Macro-F1, Recall từng lớp, ma trận nhầm lẫn,
mức quan trọng theo NHÓM đặc trưng, và kiểm tra chênh lệch theo giới tính."""
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from . import config


def compute_metrics(y_true, y_pred):
    """Trả về dict số liệu (dùng để lưu JSON và hiển thị trên web)."""
    labels = config.CLASSES
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0) #co them thuoc tinh lablel la ra diem f1 cua mot nhan
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),        
        #macro f1 là trung binh cong f1 score cua tat ca cac nhan 
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), #(tỷ lệ đoán đúng trên tổng số mẫu)
        "recall": dict(zip(labels, map(float, recall))),#do phu (tỷ lệ đúng của từng lớp)(só đoán đúng / số đoán đúng + sô bỏ sót hay tổng lớp đó trong tập dl)
        "precision": dict(zip(labels, map(float, precision))),#do chinh sac cua tung lop(đoán c đúng / tổng số lớp đoán là c(cả sai cả đúng))
        "f1": dict(zip(labels, map(float, f1))),# f1 là trung bình điều hòa đánh giá f1-score theo từng lớp =2*(precision*recall/precision+recall)
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        # ma trận nhãn k * k ; mij với i=j là đoán đúng i !=j là đoán sai, hàng i là validate, j là dự đoán
    }


def print_report(title, y_true, y_pred):
    m = compute_metrics(y_true, y_pred) 
    print(f"\n=== {title} ===")
    print(f"Macro-F1: {m['macro_f1']:.4f}")
    print("Recall từng lớp:", {k: round(v, 4) for k, v in m["recall"].items()})
    print("Confusion Matrix (hàng = thật, cột = dự đoán; thứ tự", config.CLASSES, "):")
    print(np.array(m["confusion_matrix"]))
    print(classification_report(y_true, y_pred, labels=config.CLASSES, zero_division=0))
    return m


def group_permutation_importance(model, X_test, y_test, stage, n_repeats=10, seed=0):
    """Hoán vị CẢ NHÓM cột cùng lúc rồi đo Macro-F1 giảm bao nhiêu.

    Hoán vị theo nhóm (thay vì từng cột) phù hợp với câu hỏi của đề tài:
    "nhóm thông tin nào đóng góp nhiều nhất ở mỗi thời điểm?".
    Các cột trong một nhóm thường tương quan với nhau (vd. số môn đạt và
    điểm TB HK1) nên hoán vị từng cột riêng lẻ sẽ đánh giá thấp vai trò của nhóm.
    """
    #hoán vị dòng các nhóm cần check các dl còn lại giữ nguyên nếu m-f1 giảm thì chứng tỏ nhóm này có đóng góp nhiều
    # thay vì hoán vị một cột
    rng = np.random.default_rng(seed)
    #Khởi tạo bộ sinh số ngẫu nhiên
    base = f1_score(y_test, model.predict(X_test), average="macro")
    #hiệu suất ban đầu của mô hình
    result = {} # tập dict ket qua
    for group in config.STAGES[stage]:
        #chọn nhóm được định nghĩa trong config
        cols = config.FEATURE_GROUPS[group]
        # lay so cot
        drops = []
        # mang drop 
        for _ in range(n_repeats): # lap lai 10 lan de lay trung binh cong vi moi lan ket qua se hoi lech nhau
            X_perm = X_test.copy()
            idx = rng.permutation(len(X_perm)) # index hoan vi doi thu tu cac dong
            X_perm[cols] = X_perm[cols].to_numpy()[idx]
            score = f1_score(y_test, model.predict(X_perm), average="macro")# tinh mac-f1 score cua tat ca cac nhan
            drops.append(base - score) # mang drops them hieu cua base - score (nếu < trung bình tức nhom nay co anh huong)
        result[group] = {"mean": float(np.mean(drops)), "std": float(np.std(drops))}
        # Lưu trung bình: score càng thấp mean càng dương lớn > nhóm càng quan trọng còn 0 hoặc âm tức 0 ảnh hưởng nhiều 
        # và độ lệch chuẩn mức giảm Macro-F1 của nhóm càng to tức càng giao động mức ảnh hưởng lớn
    return result



def subgroup_metrics(X_test, y_test, y_pred, column="Gender"):

# Mô hình MLP có dự đoán tốt như nhau đối với sinh viên nam và sinh viên nữ không? 
# Mô hình có bỏ sót sinh viên thuộc nhóm Dropout ở nhóm nào nhiều hơn không?(recall)(số đoán đúng trên tổng số dự đoán)
    """Macro-F1 và Recall lớp Dropout theo từng nhóm (mặc định: giới tính).

    Dùng để phát hiện mô hình có hoạt động kém đều giữa các nhóm hay không -
    một phần của yêu cầu "không dùng để ra quyết định về sinh viên".
    """
    out = {}  # Tạo dict rỗng để chứa kết quả theo từng nhóm (VD: {"Nữ": {...}, "Nam": {...}})
    y_test = np.asarray(y_test)  # Ép y_test sang mảng NumPy để lọc bằng boolean mask đồng bộ
    y_pred = np.asarray(y_pred)  # Ép y_pred sang mảng NumPy để lọc bằng boolean mask đồng bộ
    for value in sorted(X_test[column].unique()):  # Lấy các giá trị riêng biệt của cột nhóm, sắp xếp tăng dần
        mask = (X_test[column] == value).to_numpy()  # Tạo mặt nạ boolean (True/False) true nếu trùng giá trị cột / false cho giá trị khác cho các dòng thuộc nhóm hiện tại
        label = config.CODE_LABELS.get(column, {}).get(int(value), str(value))  # Đổi mã số thành tên nhãn dễ đọc; nếu không có thì giữ chuỗi gốc
        out[label] = {  # lưu kết quả cho từng nhóm
            "n": int(mask.sum()),  # Đếm số mẫu thuộc nhóm này trong tập test (ép int chuẩn)
            "macro_f1": float(f1_score(y_test[mask], y_pred[mask],
                                       labels=config.CLASSES, average="macro",
                                       zero_division=0)),  # Tính Macro-F1 trên riêng nhóm này, giữ đủ danh sách lớp và tránh lỗi chia 0
            "recall_dropout": float(recall_score(y_test[mask], y_pred[mask],
                                                 labels=["Dropout"], average=None,
                                                 zero_division=0)[0]),  # Tính Recall riêng cho lớp "Dropout" trên nhóm này; [0] lấy phần tử đầu của mảng kết quả
        }
    return out  # Trả về dict tổng hợp các nhóm