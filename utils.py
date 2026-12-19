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


from pathlib import Path
import pandas as pd

__all__ = [
    "chuan_bi_du_lieu_eda",
    "thong_ke_theo_nhom",
    "tinh_tuong_quan_eda",
    "tong_hop_theo_zip_eda",
    "luu_ket_qua",
    "lap_bang_tan_suat",
    "phan_nhom_theo_zip"
]

def chuan_bi_du_lieu_eda(data, cot, cot_so=None, bo_thieu=True):
    """
    Chuẩn bị một tập dữ liệu con phục vụ phân tích và trực quan hóa EDA.

    Args:
        data: DataFrame dữ liệu đầu vào.
        cot: Danh sách các cột cần sử dụng.
        cot_so: Danh sách cột cần chuyển sang kiểu số.
        bo_thieu: Nếu True, loại các dòng thiếu dữ liệu ở các cột được chọn.

    Returns:
        DataFrame mới đã chọn cột, chuyển kiểu dữ liệu và xử lý giá trị thiếu.

    Người viết: Lê Ngọc Minh Hiếu
    """
    cot_thieu = [c for c in cot if c not in data.columns]

    if cot_thieu:
        raise KeyError(f"Không tìm thấy các cột: {cot_thieu}")

    ket_qua = data[cot].copy()

    if cot_so is not None:
        for c in cot_so:
            if c in ket_qua.columns:
                ket_qua[c] = pd.to_numeric(
                    ket_qua[c], errors="coerce"
                )

    if bo_thieu:
        ket_qua = ket_qua.dropna(subset=cot)

    return ket_qua


def thong_ke_theo_nhom(data, cot_nhom, cot_gia_tri):
    """
    Tính số lượng, trung bình và trung vị của một biến theo từng nhóm.

    Args:
        data: DataFrame dữ liệu đầu vào.
        cot_nhom: Cột dùng để phân nhóm.
        cot_gia_tri: Cột số cần thống kê.

    Returns:
        DataFrame gồm nhóm, số quan sát, giá trị trung bình và trung vị.

    Người viết: Lê Ngọc Minh Hiếu
    """
    ket_qua = (
        data.groupby(cot_nhom, observed=True)
        .agg(
            SO_QUAN_SAT=(cot_gia_tri, "count"),
            TRUNG_BINH=(cot_gia_tri, "mean"),
            TRUNG_VI=(cot_gia_tri, "median")
        )
        .reset_index()
    )

    return ket_qua.round(2)


def tinh_tuong_quan_eda(data, cot_x, cot_y, phuong_phap="spearman"):
    """
    Tính hệ số tương quan giữa hai biến trong phân tích EDA.

    Args:
        data: DataFrame dữ liệu đầu vào.
        cot_x: Tên biến thứ nhất.
        cot_y: Tên biến thứ hai.
        phuong_phap: Phương pháp pearson, spearman hoặc kendall.

    Returns:
        Hệ số tương quan dạng số thực.

    Người viết: Lê Ngọc Minh Hiếu
    """
    if phuong_phap not in ["pearson", "spearman", "kendall"]:
        raise ValueError("Phương pháp tương quan không hợp lệ.")

    du_lieu = data[[cot_x, cot_y]].copy()

    for cot in [cot_x, cot_y]:
        du_lieu[cot] = pd.to_numeric(
            du_lieu[cot], errors="coerce"
        )

    du_lieu = du_lieu.dropna()

    if len(du_lieu) < 2:
        raise ValueError("Không đủ dữ liệu để tính tương quan.")

    return du_lieu[cot_x].corr(
        du_lieu[cot_y], method=phuong_phap
    )


def tong_hop_theo_zip_eda(data, cot_zip, cot_khu_vuc,
                          cot_khach_hang):
    """
    Tổng hợp chỉ số kinh tế khu vực và kết quả khảo sát
    khách hàng theo ZIP Code.

    Args:
        data: DataFrame Master_Data.
        cot_zip: Tên cột mã ZIP Code.
        cot_khu_vuc: Danh sách biến Census cấp khu vực.
        cot_khach_hang: Danh sách biến khảo sát khách hàng.

    Returns:
        DataFrame gồm các chỉ số kinh tế, điểm trung bình
        khảo sát, số phản hồi và số phản hồi hợp lệ.

    Người viết: Lê Ngọc Minh Hiếu
    """

    # Kiểm tra các cột cần sử dụng
    cot_can = [cot_zip] + cot_khu_vuc + cot_khach_hang

    cot_thieu = [
        cot for cot in cot_can
        if cot not in data.columns
    ]

    if cot_thieu:
        raise KeyError(f"Không tìm thấy các cột: {cot_thieu}")

    # Tạo dữ liệu phục vụ tổng hợp
    du_lieu = data[cot_can].copy()

    # Chuyển các biến định lượng sang kiểu số
    for cot in cot_khu_vuc + cot_khach_hang:
        du_lieu[cot] = pd.to_numeric(
            du_lieu[cot], errors="coerce"
        )

    # Loại các dòng không có ZIP Code
    du_lieu = du_lieu.dropna(subset=[cot_zip])

    # Xây dựng các phép tính tổng hợp
    phep_tinh = {
        cot: "median" for cot in cot_khu_vuc
    }

    for cot in cot_khach_hang:
        phep_tinh[cot] = "mean"

    # Tổng hợp theo ZIP Code
    ket_qua = (
        du_lieu.groupby(cot_zip)
        .agg(phep_tinh)
        .reset_index()
    )

    # Đếm tổng số phản hồi theo ZIP Code
    so_luong = (
        du_lieu.groupby(cot_zip)
        .size()
        .rename("SO_PHAN_HOI")
        .reset_index()
    )

    ket_qua = ket_qua.merge(
        so_luong,
        on=cot_zip,
        how="left"
    )

    # Đếm số phản hồi hợp lệ của từng biến khảo sát
    for cot in cot_khach_hang:
        ten_cot = f"SO_HOP_LE_{cot}"

        so_hop_le = (
            du_lieu.groupby(cot_zip)[cot]
            .count()
            .rename(ten_cot)
            .reset_index()
        )

        ket_qua = ket_qua.merge(
            so_hop_le,
            on=cot_zip,
            how="left"
        )

    return ket_qua


def luu_ket_qua(data, duong_dan, ten_sheet="Ket_qua"):
    """
    Lưu một hoặc nhiều bảng kết quả của bài thành tệp CSV hoặc Excel.

    Args:
        data: DataFrame hoặc Dictionary chứa nhiều DataFrame.
        duong_dan: Đường dẫn và tên tệp .csv hoặc .xlsx.
        ten_sheet: Tên sheet khi xuất một DataFrame sang Excel.

    Returns:
        Đường dẫn tệp đã lưu.

    Người viết: Lê Ngọc Minh Hiếu
    """
    tep = Path(duong_dan)
    tep.parent.mkdir(parents=True, exist_ok=True)

    try:
        if tep.suffix.lower() == ".csv":
            if isinstance(data, pd.DataFrame):
                data.to_csv(tep, index=False, encoding="utf-8-sig")
            else:
                raise TypeError("Tệp CSV chỉ hỗ trợ một DataFrame.")

        elif tep.suffix.lower() == ".xlsx":
            with pd.ExcelWriter(tep, engine="openpyxl") as writer:
                if isinstance(data, pd.DataFrame):
                    data.to_excel(
                        writer, sheet_name=ten_sheet[:31], index=False
                    )

                elif isinstance(data, dict):
                    for ten, bang in data.items():
                        if not isinstance(bang, pd.DataFrame):
                            raise TypeError(
                                f"Giá trị '{ten}' không phải DataFrame."
                            )

                        bang.to_excel(
                            writer, sheet_name=str(ten)[:31], index=False
                        )

                else:
                    raise TypeError(
                        "Data phải là DataFrame hoặc Dictionary."
                    )

        else:
            raise ValueError("Chỉ hỗ trợ tệp CSV hoặc XLSX.")

    except PermissionError as loi:
        raise PermissionError(
            f"Không thể ghi tệp {tep}. "
            "Hãy đóng tệp nếu đang mở trong Excel."
        ) from loi

    return str(tep)

def phan_nhom_theo_zip(data, cot_zip, cot_gia_tri, ten_nhom="NHOM", so_nhom=4):
    """
    Chia ZIP Code thành các nhóm theo tứ phân vị của một biến khu vực.

    Args:
        data: DataFrame dữ liệu đầu vào.
        cot_zip: Tên cột ZIP Code.
        cot_gia_tri: Tên biến dùng để phân nhóm.
        ten_nhom: Tên cột nhóm kết quả.
        so_nhom: Số nhóm cần chia.

    Returns:
        DataFrame gồm ZIP Code, giá trị đại diện và nhóm tương ứng.
    """
    bang_zip = data[[cot_zip, cot_gia_tri]].dropna().drop_duplicates(cot_zip).copy()

    bang_zip[ten_nhom] = pd.qcut(
        bang_zip[cot_gia_tri],
        q=so_nhom,
        labels=False,
        duplicates="drop"
    )

    so_nhom_thuc_te = int(bang_zip[ten_nhom].nunique())
    ten_nhom_mac_dinh = ["Thấp", "Trung bình thấp", "Trung bình cao", "Cao"]

    bang_zip[ten_nhom] = bang_zip[ten_nhom].map(
        {i: ten_nhom_mac_dinh[i] for i in range(so_nhom_thuc_te)}
    )

    return bang_zip


def lap_bang_tan_suat(data, cot_hang, cot_cot, ds_hang=None, ds_cot=None):
    """
    Lập bảng tần suất giữa hai biến phân loại.

    Args:
        data: DataFrame đầu vào.
        cot_hang: Tên cột dùng làm hàng.
        cot_cot: Tên cột dùng làm cột.
        ds_hang: Danh sách thứ tự các giá trị hàng (nếu có).
        ds_cot: Danh sách thứ tự các giá trị cột (nếu có).

    Returns:
        DataFrame chứa bảng tần suất.

    Người viết: Lê Ngọc Minh Hiếu
    """
    bang = pd.crosstab(
        data[cot_hang],
        data[cot_cot],
        dropna=False
    )

    if ds_hang is not None:
        bang = bang.reindex(ds_hang, fill_value=0)

    if ds_cot is not None:
        bang = bang.reindex(columns=ds_cot, fill_value=0)

    return bang


__all__ += [
    "huan_luyen_mo_hinh",
    "danh_gia_phan_lop"
]
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

def huan_luyen_mo_hinh(X_train_processed, y_train):
    """Huấn luyện ba mô hình phân lớp.

    Args:
        X_train_processed: Dữ liệu huấn luyện đã xử lý.
        y_train: Nhãn của tập huấn luyện.

    Returns:
        Các mô hình đã huấn luyện.

    Người viết: Lê Ngọc Minh Hiếu
    """
    mo_hinh = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)
    }

    for ten, model in mo_hinh.items():
        model.fit(X_train_processed, y_train)

    return mo_hinh


def danh_gia_phan_lop(ten, y_test, y_pred):
    """Đánh giá kết quả dự đoán của mô hình phân lớp.

    Args:
        ten: Tên mô hình.
        y_test: Nhãn thực tế.
        y_pred: Nhãn dự đoán.

    Returns:
        Kết quả Accuracy, Precision, Recall và F1.

    Người viết: Lê Ngọc Minh Hiếu
    """
    return {"Mô hình": ten, "Accuracy": accuracy_score(y_test, y_pred), "Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0), "Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0), "F1": f1_score(y_test, y_pred, pos_label=1, zero_division=0)}
