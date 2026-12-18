"""Các hàm dùng chung của Nhóm 04. Dùng trong notebook: from utils import *"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

__all__ = ["nguon", "dem_ngoai_lai", "danh_gia_k", "chia_cum", "chan_dung", "bang_chan_dung"]


def nguon(cot, cot_census):
    """Trả về nguồn gốc của một biến trong Master_Data, dùng để lập từ điển dữ liệu.
    Args:
        cot: tên cột cần tra nguồn.
        cot_census: danh sách tên các cột của bảng Census (ví dụ census.columns).
    Returns:
        "ACSI / Census" cho ZIPCODE (khóa ghép bảng), "Calculated" cho 2 biến tự tính
        (POVERTY_RATE, RENT_INCOME_RATIO), "Census" nếu cột thuộc bảng Census, còn lại là "ACSI".
    Người viết: Lê Gia Bảo Linh """
    if cot == "ZIPCODE":
        return "ACSI / Census"
    if cot in ["POVERTY_RATE", "RENT_INCOME_RATIO"]:
        return "Calculated"
    if cot in cot_census:
        return "Census"
    return "ACSI"


def dem_ngoai_lai(X, cot):
    """Đếm ngoại lai theo quy tắc IQR: ngoài khoảng [Q1 - 1,5·IQR; Q3 + 1,5·IQR].
    Args:
        X: DataFrame chứa dữ liệu.
        cot: danh sách tên các cột số cần kiểm tra.
    Returns:
        DataFrame mỗi dòng là một cột, gồm Q1, Q3, can_duoi, can_tren, so_ngoai_lai và ty_le (%).
    Người viết: Lê Gia Bảo Linh"""
    q1 = X[cot].quantile(0.25)
    q3 = X[cot].quantile(0.75)
    iqr = q3 - q1
    can_duoi = q1 - 1.5 * iqr
    can_tren = q3 + 1.5 * iqr
    so_ngoai_lai = ((X[cot] < can_duoi) | (X[cot] > can_tren)).sum()
    return pd.DataFrame({"Q1": q1, "Q3": q3, "can_duoi": can_duoi, "can_tren": can_tren, "so_ngoai_lai": so_ngoai_lai, "ty_le": so_ngoai_lai / len(X) * 100}).round(2)


def danh_gia_k(X, ds_k, random_state=42):
    """Chạy K-Means với từng giá trị K để chọn số cụm bằng Elbow và Silhouette.
    Args:
        X: dữ liệu đã chuẩn hóa.
        ds_k: các giá trị K cần thử, ví dụ range(2, 11).
        random_state: số cố định để kết quả tái lập được.
    Returns:
        DataFrame gồm cột k, inertia (cho Elbow) và silhouette (độ tách cụm, càng cao càng tốt).
    Người viết: Lê Gia Bảo Linh"""
    ket_qua = []
    for k in ds_k:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        nhan = model.fit_predict(X)
        ket_qua.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, nhan)})
    return pd.DataFrame(ket_qua)


def chia_cum(X, k, random_state=42):
    """Chia dữ liệu thành k cụm bằng K-Means.
    Args:
        X: dữ liệu đã chuẩn hóa.
        k: số cụm.
        random_state: số cố định để kết quả tái lập được.
    Returns:
        Mảng nhãn cụm (0 đến k-1) của từng khách hàng, theo thứ tự dòng của X.
    Người viết: Lê Gia Bảo Linh"""
    return KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(X)


def chan_dung(X, nhan):
    """Mô tả từng cụm bằng trung bình và trung vị của các biến.
    Args:
        X: DataFrame các biến gốc (chưa chuẩn hóa).
        nhan: nhãn cụm của từng dòng, cùng độ dài với X.
    Returns:
        DataFrame trung bình và trung vị của từng biến theo cụm, làm tròn 2 chữ số.
    Người viết: Lê Gia Bảo Linh"""
    return X.assign(Cluster=nhan).groupby("Cluster").agg(["mean", "median"]).round(2)


def bang_chan_dung(df, cot):
    """Lập bảng chân dung từng cụm để xuất báo cáo.
    Args:
        df: DataFrame có cột Cluster (nhãn cụm).
        cot: danh sách các biến cần tính trung bình.
    Returns:
        DataFrame gồm Customers (số khách), trung bình các biến trong cot và Percentage (% khách mỗi cụm).
    Người viết: Lê Gia Bảo Linh"""
    bang = df.groupby("Cluster")[cot].mean()
    bang.insert(0, "Customers", df["Cluster"].value_counts().sort_index())
    bang["Percentage"] = bang["Customers"] / len(df) * 100
    return bang