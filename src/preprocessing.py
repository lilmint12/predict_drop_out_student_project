import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Ham doc du lieu
def load_data():
    # Doc file CSV va luu du lieu vao DataFrame
    df = pd.read_csv("data/data.csv", sep=";")

    # Tao tap du lieu dac trung X
    X = df.drop(columns=["Target"])

    # Tao tap nhan y
    y = df["Target"]

    # Tra ve hai tap du lieu
    return X, y


# Ham tien xu ly du lieu
def preprocess_data(X, y):
    # Chia du lieu thanh tap huan luyen va tap kiem tra
    result = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,  # phân dữ liệu của dataframe con đúng tỉ lệ nhãn của thằng dataframe cha
    )

    # Lay tung tap du lieu tu ket qua chia
    X_train = result[0]
    X_test = result[1]
    y_train = result[2]
    y_test = result[3]

    # Khoi tao doi tuong chuan hoa
    scaler = StandardScaler()

    # Hoc thong so chuan hoa tu tap Train
    scaler.fit(X_train)

    # Chuan hoa tap Train
    X_train = scaler.transform(X_train)

    # Chuan hoa tap Test bang thong so cua tap Train
    X_test = scaler.transform(X_test)

    # Tra ve ket qua
    return X_train, X_test, y_train, y_test
# Doc truc tiep du lieu de kiem tra
df = pd.read_csv("data/data.csv", sep=";")

print("KICH THUOC DU LIEU:")
print(df.shape)

print("\nTEN CAC COT:")
print(df.columns.tolist())

print("\nKIEU DU LIEU CAC COT:")
print(df.dtypes)