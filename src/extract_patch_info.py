from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_EXCEL_PATH = r"/home/m13672hz/Documents/test/temp project code/PIMO/pimo_core_master_P4.xlsx"
REQUIRED_COLUMNS = [
    "CORE_ID",
    "PATIENT_ID",
    "hs_path",
    "epi_mask_path",
    "tissue_mask_path",
    "masked_IHC_OD_path",
]


def safe_str(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def resolve_path(path_value: object, base_dir: Path) -> Path:
    path_str = safe_str(path_value)
    if not path_str:
        return Path()
    path = Path(path_str)
    if not path.is_absolute():
        path = base_dir / path
    return path


def _as_hw(value) -> tuple:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _compute_k(n: int, k_value) -> int:
    if k_value is None:
        return 0
    try:
        k_float = float(k_value)
    except (TypeError, ValueError):
        return 0
    if k_float <= 0:
        return 0
    if k_float <= 1:
        return int(np.floor(n * k_float))
    return int(k_float)


def extract_patch_info(
    excel_path: str = DEFAULT_EXCEL_PATH,
    output_path: str = "",
    patch_hw: tuple = (256, 256),
    stride: tuple = (128, 128),
    area_threshold: float = 0.5,
    topk: float = 0.2,
    bottomk: float = 0.2,
    stat: str = "mean",
) -> pd.DataFrame:
    """
    Sliding window on epi_mask_path to collect patch metadata and labels.

    - Keep window if mask coverage > area_threshold.
    - regression_label: use mean (default) or median of valid OD values inside epi_mask.
    - regression_label: 计算 patch 内**上皮区域**（epi_mask > 0）的平均 OD 值。
      注意：即使 masked_IHC_OD_path 已经经过 epi_mask 处理，在计算 patch 平均值时
      仍必须使用 epi_mask 进行二次过滤，只计算上皮区域的 OD 值（Masked Weighted Average）。
      这避免了背景像素（OD=0）被计入平均值，导致"弱阳性多像素"和"强阳性少像素+大量背景"
      的 patch 平均值相同的问题。
    - classification_label: topk -> 1, bottomk -> 0, others NaN.

    Returns DataFrame and saves to output_path if provided.
    """
    if not output_path:
        raise ValueError("output_path is required.")

    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    df = pd.read_excel(excel_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in Excel: {missing}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    patch_h, patch_w = _as_hw(patch_hw)
    stride_h, stride_w = _as_hw(stride)
    if patch_h <= 0 or patch_w <= 0 or stride_h <= 0 or stride_w <= 0:
        raise ValueError("patch_hw and stride must be positive.")
    if stat not in {"mean", "median"}:
        raise ValueError("stat must be 'mean' or 'median'.")

    rows = []
    base_dir = excel_path.parent

    for row in df.itertuples(index=False):
        epi_path = resolve_path(getattr(row, "epi_mask_path"), base_dir)
        od_path = resolve_path(getattr(row, "masked_IHC_OD_path"), base_dir)
        hs_path = safe_str(getattr(row, "hs_path"))
        tissue_mask_path = safe_str(getattr(row, "tissue_mask_path"))
        epi_mask_path = safe_str(getattr(row, "epi_mask_path"))
        patient_id = safe_str(getattr(row, "PATIENT_ID"))
        core_id = safe_str(getattr(row, "CORE_ID"))

        if not epi_path or not epi_path.exists():
            continue
        if not od_path or not od_path.exists():
            continue

        epi_mask = np.load(epi_path, allow_pickle=False)
        if epi_mask.ndim == 3:
            epi_mask = epi_mask[:, :, 0]
        epi_mask = (epi_mask > 0).astype(np.uint8)

        od = np.load(od_path, allow_pickle=False)
        # OD 图是 2D numpy 数组
        
        # 确保 OD 和 epi_mask 形状匹配
        H, W = epi_mask.shape
        if od.shape != (H, W):
            continue  # 形状不匹配，跳过这个 core
        if H < patch_h or W < patch_w:
            continue

        for y in range(0, H - patch_h + 1, stride_h):
            for x in range(0, W - patch_w + 1, stride_w):
                mask_patch = epi_mask[y : y + patch_h, x : x + patch_w]
                coverage = float(mask_patch.mean())
                if coverage <= area_threshold:
                    continue

                od_patch = od[y : y + patch_h, x : x + patch_w]
                # 关键：即使 masked_IHC_OD_path 已经经过 epi_mask 处理（背景被置为0），
                # 在计算 patch 的平均值时，仍然必须使用 epi_mask 进行二次过滤。
                # 原因：
                # 1. 滑动窗口提取的 patch 可能包含部分背景区域（epi_mask=0的位置）
                # 2. 如果直接对整个 patch 求平均，背景的 0 值会被计入分母，拉低平均值
                # 3. 这会导致"很多弱阳性像素"的 patch 和"少量强阳性+大量背景"的 patch 平均值相同
                # 解决方案：Masked Weighted Average
                #   公式：reg_label = sum(OD * epi_mask) / sum(epi_mask)
                #   分子：OD 强度图点乘上皮掩码后求和（只考虑有限值）
                #   分母：上皮掩码的大小（只考虑 OD 有限值的位置）
                # 先过滤有限值：只考虑 OD 为有限值（非 NaN/inf）的位置
                finite_mask = np.isfinite(od_patch)
                # 只在上皮区域且 OD 有限值的位置计算加权平均
                valid_mask = mask_patch.astype(bool) & finite_mask
                n_valid = valid_mask.sum()
                if n_valid == 0:
                    reg_label = np.nan
                else:
                    valid_values = od_patch[valid_mask]
                    if stat == "median":
                        reg_label = float(np.median(valid_values))
                    else:
                        # Masked Weighted Average: sum(OD * epi_mask) / sum(epi_mask)
                        # åœ¨æœ‰æ•ˆä½ç½®ï¼ˆä¸Šçš®åŒºåŸŸä¸?OD æœ‰é™å€¼ï¼‰ä¸Šè®¡ç®?
                        # æ³¨æ„ï¼šåœ¨ valid_mask ä½ç½®ï¼Œmask_patch éƒ½æ˜¯ 1ï¼Œæ‰€ä»¥ï¼š
                        # - (od_patch * mask_patch)[valid_mask] = od_patch[valid_mask]
                        # - mask_patch[valid_mask].sum() = n_valid
                        numerator = (od_patch * mask_patch)[valid_mask].sum()
                        denominator = mask_patch[valid_mask].sum()  # ç­‰äºŽ n_valid
                        reg_label = float(numerator / denominator)

                rows.append(
                    {
                        "patch_h": patch_h,
                        "patch_w": patch_w,
                        "stride_h": stride_h,
                        "stride_w": stride_w,
                        "patch_row": y,  # 改为patch_row（与GLUT1和训练脚本一致）
                        "patch_col": x,  # 改为patch_col（与GLUT1和训练脚本一致）
                        "PATIENT_ID": patient_id,
                        "CORE_ID": core_id,
                        "hs_path": hs_path,
                        "epi_mask_path": str(epi_path),
                        "tissue_mask_path": tissue_mask_path,
                        "masked_IHC_OD_path": str(od_path),
                        "regression_label": reg_label,
                    }
                )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        valid = out_df["regression_label"].notna()
        out_df["classification_label"] = np.nan
        n_valid = int(valid.sum())
        if n_valid > 0:
            k_top = min(_compute_k(n_valid, topk), n_valid)
            k_bottom = min(_compute_k(n_valid, bottomk), n_valid)

            sorted_desc = out_df.loc[valid].sort_values("regression_label", ascending=False)
            sorted_asc = out_df.loc[valid].sort_values("regression_label", ascending=True)

            top_idx = list(sorted_desc.index[:k_top]) if k_top > 0 else []
            top_set = set(top_idx)
            bottom_idx = [i for i in sorted_asc.index if i not in top_set][:k_bottom]

            if top_idx:
                out_df.loc[top_idx, "classification_label"] = 1
            if bottom_idx:
                out_df.loc[bottom_idx, "classification_label"] = 0

    out_df.to_excel(output_path, index=False)
    return out_df


# Example for IPython:
df = extract_patch_info(
    excel_path=r"/home/m13672hz/Documents/test/temp project code/PIMO/pimo_core_master_P4_D2.xlsx",
    output_path=r"/home/m13672hz/Documents/test/temp project code/PIMO/patch_level/patch_info_P4_D2_edited_epi_mask_32_32_16_16_0.1.xlsx",
    patch_hw=(32, 32),
    stride=(16, 16),
    area_threshold=0.1,
    topk=0.10,
    bottomk=0.10,
)
