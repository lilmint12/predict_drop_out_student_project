
from sklearn.metrics import (
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, X_test, y_test):

    # Du doan nhan
    y_pred = model.predict(X_test)

    # Tinh Macro-F1
    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    # Tinh Recall tung lop
    recall = recall_score(
        y_test,
        y_pred,
        average=None,
        labels=model.classes_,
        zero_division=0
    )

    # In ket qua
    print("Macro-F1:", macro_f1)
    print("Recall tung lop:", recall)

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=model.classes_,
        zero_division=0
    ))

    return y_pred
