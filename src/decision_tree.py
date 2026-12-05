from sklearn.tree import DecisionTreeClassifier

def create_decision_tree():
    model = DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    )

    return model