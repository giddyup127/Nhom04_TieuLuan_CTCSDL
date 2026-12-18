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
    """Hàm thu thập Census và đánh giá hồi quy của Lê Mỹ Diệu My."""
import time
from io import BytesIO
from zipfile import ZipFile
import pandas as pd
import requests

# Giữ các tên hàm đã có khi dán phần này vào cuối utils.py chung.
if "__all__" not in globals():
    __all__ = []
__all__ += ["lay_json", "chon_bang", "doc_zip", "kiem_tra_census", "tai_census", "danh_gia_hoi_quy"]

API = "https://api.ipums.org"
tham_so = {"collection": "nhgis", "version": 2}

def lay_json(duong_dan, headers):
    """Đọc thông tin từ IPUMS NHGIS.
    Args:
        duong_dan: Đường dẫn đến dữ liệu cần tra.
        headers: Thông tin xác thực IPUMS.
    Returns:
        Dữ liệu JSON đã chuyển sang đối tượng Python.
    Người viết: Lê Mỹ Diệu My
    """
    r = requests.get(API + duong_dan, headers=headers, params=tham_so, timeout=60)
    r.raise_for_status()
    return r.json()

def chon_bang(headers):
    """Tra mã bốn bảng ACS giai đoạn 2011–2015.
    Args:
        headers: Thông tin xác thực IPUMS.
    Returns:
        Danh sách bảng theo bộ dữ liệu và từ điển mã cột NHGIS.
    Người viết: Lê Mỹ Diệu My
    """
    # Một bảng có tên theo Census và mã cột riêng của NHGIS.
    # Tên bảng dùng khi gửi yêu cầu, mã NHGIS dùng khi đọc tệp.
    lua_chon, ma = {}, {}
    for bo in ["2011_2015_ACS5a", "2011_2015_ACS5b"]:
        thong_tin = lay_json("/metadata/datasets/" + bo, headers)
        ten_bang = []
        for bang in thong_tin["dataTables"]:
            ten = bang["name"]
            if ten in ["B25064", "B01003", "B17001", "B19013"]:
                ten_bang.append(ten)
                ma[ten] = bang["nhgisCode"]
        lua_chon[bo] = {"dataTables": ten_bang, "geogLevels": ["zcta"]}
        time.sleep(1)
    return lua_chon, ma

def doc_zip(noi_dung, ma):
    """Ghép dữ liệu trong tệp ZIP theo mã khu vực GISJOIN.
    Args:
        noi_dung: Nội dung tệp ZIP tải về.
        ma: Từ điển mã cột NHGIS.
    Returns:
        DataFrame gồm ZIPCODE và năm chỉ tiêu Census.
    Người viết: Lê Mỹ Diệu My
    """
    # E là giá trị ước lượng. B17001 có hai chỉ tiêu để tính tỷ lệ nghèo.
    doi_ten = {
        ma["B25064"] + "E001": "B25064_001",
        ma["B01003"] + "E001": "B01003_001",
        ma["B17001"] + "E001": "B17001_001",
        ma["B17001"] + "E002": "B17001_002",
        ma["B19013"] + "E001": "B19013_001"
    }
    bang = []
    with ZipFile(BytesIO(noi_dung)) as z:
        for ten in z.namelist():
            if ten.lower().endswith(".csv"):
                with z.open(ten) as f:
                    df = pd.read_csv(f, encoding="latin-1", low_memory=False,
                                     usecols=lambda c: c == "GISJOIN" or c in doi_ten)
                if "GISJOIN" in df and len(df.columns) > 1:
                    bang.append(df)

    if not bang:
        raise ValueError("Thiếu bảng ZCTA trong tệp NHGIS.")
    df = bang[0]
    for bang_tiep in bang[1:]:
        df = df.merge(bang_tiep, on="GISJOIN", validate="one_to_one")
    df["ZIPCODE"] = df["GISJOIN"].str[-5:]
    # Giữ phạm vi 50 bang và Washington, D.C. như tệp Excel đã lưu.
    df = df.loc[df["ZIPCODE"].astype(int) >= 1000, ["ZIPCODE"] + list(doi_ten)]
    df = df.rename(columns=doi_ten).sort_values("ZIPCODE").reset_index(drop=True)
    kiem_tra_census(df)
    return df

def kiem_tra_census(df):
    """Kiểm tra cấu trúc và phạm vi của bảng Census dùng trong bài.
    Args:
        df: Bảng Census cần kiểm tra.
    Returns:
        None. Hàm báo lỗi nếu dữ liệu không đạt yêu cầu.
    Người viết: Lê Mỹ Diệu My
    """
    cot = ["ZIPCODE", "B25064_001", "B01003_001", "B17001_001", "B17001_002", "B19013_001"]
    if list(df.columns) != cot or len(df) != 32989:
        raise ValueError("Cần kiểm tra lại phạm vi và các cột Census.")
    if df["ZIPCODE"].nunique() != len(df):
        raise ValueError("Mã khu vực trống hoặc trùng.")
    if (df["B17001_002"] > df["B17001_001"]).any():
        raise ValueError("Số người dưới chuẩn nghèo vượt tổng số người được xét.")

def tai_census(api_key):
    """Gửi yêu cầu, chờ NHGIS xử lý và tải dữ liệu về.
    Args:
        api_key: Khóa truy cập IPUMS.
    Returns:
        DataFrame Census đã kiểm tra.
    Người viết: Lê Mỹ Diệu My
    """
    if not api_key.strip():
        raise ValueError("Cần khóa IPUMS để tải dữ liệu mới.")

    headers = {"Authorization": api_key.strip()}
    lua_chon, ma = chon_bang(headers)
    don = {"datasets": lua_chon, "dataFormat": "csv_no_header",
           "breakdownAndDataTypeLayout": "single_file"}
    r = requests.post(API + "/extracts", headers=headers, params=tham_so, json=don, timeout=60)
    r.raise_for_status()
    so_don = r.json()["number"]

    # Kiểm tra trạng thái mỗi 10 giây, tối đa 60 lần.
    for lan in range(60):
        time.sleep(10)
        kq = lay_json("/extracts/" + str(so_don), headers)
        if kq["status"] == "completed":
            link = kq["downloadLinks"]["tableData"]["url"]
            if not link.startswith(API + "/"):
                raise ValueError("Địa chỉ tải không thuộc IPUMS.")
            tep_zip = requests.get(link, headers=headers, timeout=180)
            tep_zip.raise_for_status()
            return doc_zip(tep_zip.content, ma)
        if kq["status"] not in ["queued", "started", "produced"]:
            break
    raise RuntimeError("NHGIS chưa hoàn tất đơn.")

def danh_gia_hoi_quy(ten, y_that, y_du_bao):
    """Tính sai số và R² của mô hình dự báo điểm REPUR.
    Args:
        ten: Tên mô hình hồi quy.
        y_that: Điểm REPUR thực tế của tập kiểm tra.
        y_du_bao: Điểm dự báo theo cùng thứ tự với y_that.
    Returns:
        Chuỗi gồm tên mô hình, MAE, RMSE và R² làm tròn đến 3 chữ số thập phân.
    Người viết: Lê Mỹ Diệu My
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(y_that, y_du_bao)
    rmse = mean_squared_error(y_that, y_du_bao) ** 0.5
    r2 = r2_score(y_that, y_du_bao)
    return f"{ten}\nMAE: {mae:.3f}\nRMSE: {rmse:.3f}\nR²: {r2:.3f}"
