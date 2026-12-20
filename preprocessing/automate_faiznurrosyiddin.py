from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(raw_path: Path) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {raw_path}")
    return pd.read_csv(raw_path)


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan seluruh tahapan preprocessing identik dengan notebook eksperimen."""
    df_clean = df.copy()

    # 1. Hapus kolom ID dan duplikat
    if "id" in df_clean.columns:
        df_clean = df_clean.drop(columns=["id"])
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    # 2. Hapus kategori langka 'Other' pada gender
    df_clean = df_clean[df_clean["gender"] != "Other"].reset_index(drop=True)

    # 3. Pastikan tipe numerik pada bmi
    df_clean["bmi"] = pd.to_numeric(df_clean["bmi"], errors="coerce")

    # 4. One-Hot Encoding fitur kategorikal
    categorical_cols = [
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
    ]
    df_encoded = pd.get_dummies(
        df_clean, columns=categorical_cols, drop_first=True, dtype=int
    )
    df_encoded.columns = (
        df_encoded.columns.str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    # 5. Split train/test secara stratified
    X = df_encoded.drop(columns=["stroke"])
    y = df_encoded["stroke"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # 6. Imputasi missing values bmi menggunakan median data latih
    bmi_median = X_train["bmi"].median()
    X_train["bmi"] = X_train["bmi"].fillna(bmi_median)
    X_test["bmi"] = X_test["bmi"].fillna(bmi_median)

    # 7. Penanganan outlier dengan IQR Capping (batas dihitung dari data latih)
    for col in ["avg_glucose_level", "bmi"]:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        X_train[col] = X_train[col].clip(lower=lower, upper=upper)
        X_test[col] = X_test[col].clip(lower=lower, upper=upper)

    # 8. Standarisasi fitur numerik kontinu
    num_cols = ["age", "avg_glucose_level", "bmi"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    train_df = pd.concat(
        [X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1
    )
    test_df = pd.concat(
        [X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1
    )
    return train_df, test_df


def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path) -> None:
    """Menyimpan dataset hasil preprocessing ke folder tujuan."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    print(f"Dataset berhasil disimpan di {output_dir}")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    raw_path = repo_root / "stroke_raw" / "healthcare-dataset-stroke-data.csv"
    output_dir = script_dir / "stroke_preprocessing"

    df = load_data(raw_path)
    train_df, test_df = preprocess_data(df)
    save_data(train_df, test_df, output_dir)


if __name__ == "__main__":
    main()