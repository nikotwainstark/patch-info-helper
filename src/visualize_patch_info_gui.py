from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_EXCEL_PATH = r"E:\temp project code\PIMO\patch_level\patch_info_edited_epi_mask.xlsx"
REQUIRED_COLUMNS = [
    "CORE_ID",
    "PATIENT_ID",
    "masked_IHC_OD_path",
    "patch_row",
    "patch_col",
    "patch_h",
    "patch_w",
    "regression_label",
    "classification_label",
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


def _compute_vmin_vmax(img: np.ndarray, low: float = 1.0, high: float = 99.0, ignore_zero: bool = True):
    vals = img[np.isfinite(img)]
    if ignore_zero:
        vals = vals[vals != 0]
    if vals.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(vals, [low, high])
    if vmax <= vmin:
        vmin = float(vals.min())
        vmax = float(vals.max()) if vals.max() > vmin else vmin + 1.0
    return float(vmin), float(vmax)


def _to_uint8(img: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    scaled = (img - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)

def _compute_global_vmin_vmax(paths: list, low: float, high: float) -> tuple:
    all_values = []
    for path in paths:
        if not path or not path.exists():
            continue
        od = np.load(path, allow_pickle=False)
        if od.ndim == 3:
            od = np.mean(od.astype(np.float32, copy=False), axis=2)
        else:
            od = od.astype(np.float32, copy=False)
        vals = od[np.isfinite(od)]
        if vals.size:
            all_values.append(vals.reshape(-1))
    if not all_values:
        return 0.0, 1.0
    all_values = np.concatenate(all_values)
    vmin, vmax = np.percentile(all_values, [low, high])
    if vmax <= vmin:
        vmin = float(all_values.min())
        vmax = float(all_values.max()) if all_values.max() > vmin else vmin + 1.0
    return float(vmin), float(vmax)


def visualize_patch_info_gui(
    excel_path: str = DEFAULT_EXCEL_PATH,
    core_id_column: str = "CORE_ID",
    od_path_column: str = "masked_IHC_OD_path",
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    try:
        from PIL import Image, ImageDraw, ImageTk
    except ImportError as exc:
        raise ImportError("Pillow is required for GUI display: pip install pillow") from exc

    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    df = pd.read_excel(excel_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in Excel: {missing}")

    base_dir = excel_path.parent
    df = df.copy()
    df[core_id_column] = df[core_id_column].apply(safe_str)

    core_ids = list(dict.fromkeys(df[core_id_column].tolist()))
    if not core_ids:
        raise ValueError("No CORE_ID entries found.")

    reg_vals_all = pd.to_numeric(df["regression_label"], errors="coerce").to_numpy()
    reg_vals_all = reg_vals_all[np.isfinite(reg_vals_all)]
    if reg_vals_all.size > 0:
        global_reg_min = float(np.min(reg_vals_all))
        global_reg_max = float(np.max(reg_vals_all))
    else:
        global_reg_min = None
        global_reg_max = None

    core_paths = []
    for core_id in core_ids:
        core_df = df[df[core_id_column] == core_id]
        od_paths = core_df[od_path_column].apply(lambda p: resolve_path(p, base_dir)).tolist()
        od_paths = [p for p in od_paths if p and p.exists()]
        if od_paths:
            core_paths.append(od_paths[0])

    global_vmin, global_vmax = _compute_global_vmin_vmax(core_paths, low_percentile, high_percentile)

    idx = 0
    current_core = None
    current_img = None
    current_bg = None
    current_patches = []
    selected_patch = None
    current_reg_min = None
    current_reg_max = None
    scale = 1.0
    offset = (0, 0)
    photo = None

    root = tk.Tk()
    root.title("Patch Viewer")

    title_label = tk.Label(root, text="")
    title_label.pack(pady=6)

    canvas = tk.Canvas(root, highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    status_label = tk.Label(root, text="", fg="gray")
    status_label.pack(pady=4)

    button_frame = tk.Frame(root)
    button_frame.pack(pady=8)
    prev_button = tk.Button(button_frame, text="Prev")
    prev_button.pack(side="left", padx=6)
    next_button = tk.Button(button_frame, text="Next")
    next_button.pack(side="left", padx=6)
    save_button = tk.Button(button_frame, text="Save")
    save_button.pack(side="left", padx=6)

    def build_patch_list(core_df: pd.DataFrame):
        patches = []
        for i, row in enumerate(core_df.itertuples(index=False), start=1):
            patches.append(
                {
                    "patch_id": i,
                    "x": int(getattr(row, "patch_col")),
                    "y": int(getattr(row, "patch_row")),
                    "w": int(getattr(row, "patch_w")),
                    "h": int(getattr(row, "patch_h")),
                    "regression_label": getattr(row, "regression_label"),
                    "classification_label": getattr(row, "classification_label"),
                }
            )
        return patches

    def load_core(core_index: int) -> None:
        nonlocal idx, current_core, current_img, current_bg, current_patches, selected_patch
        nonlocal current_reg_min, current_reg_max
        idx = core_index
        selected_patch = None
        current_core = core_ids[idx]
        core_df = df[df[core_id_column] == current_core]
        od_paths = core_df[od_path_column].apply(lambda p: resolve_path(p, base_dir)).tolist()
        od_paths = [p for p in od_paths if p and p.exists()]
        if not od_paths:
            current_img = None
            current_patches = []
            status_label.config(text="Missing OD image for this core.")
            update_display()
            return
        od_path = od_paths[0]
        od = np.load(od_path, allow_pickle=False)
        if od.ndim == 3:
            od = np.mean(od.astype(np.float32, copy=False), axis=2)
        else:
            od = od.astype(np.float32, copy=False)
        vmin, vmax = global_vmin, global_vmax
        current_img = od
        current_bg = _to_uint8(od, vmin, vmax)
        current_patches = build_patch_list(core_df)
        current_reg_min = global_reg_min
        current_reg_max = global_reg_max
        title_label.config(text=f"CORE_ID: {current_core} ({idx + 1}/{len(core_ids)})")
        status_label.config(text=f"Patches: {len(current_patches)} | Image: {od_path.name}")
        update_display()

    def color_for_reg(val) -> tuple:
        if (
            current_reg_min is None
            or current_reg_max is None
            or current_reg_max <= current_reg_min
            or not isinstance(val, (int, float))
            or not np.isfinite(val)
        ):
            return (180, 0, 180, 140)
        t = (val - current_reg_min) / (current_reg_max - current_reg_min)
        t = float(np.clip(t, 0.0, 1.0))
        r = int(0 + t * 255)
        g = int(128 + t * (0 - 128))
        b = int(255 + t * (128 - 255))
        return (r, g, b, 160)

    def draw_overlay() -> Image.Image:
        if current_bg is None:
            return Image.new("RGBA", (10, 10), (0, 0, 0, 255))

        h, w = current_bg.shape
        base = Image.fromarray(current_bg).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for patch in current_patches:
            x0 = patch["x"]
            y0 = patch["y"]
            x1 = x0 + patch["w"]
            y1 = y0 + patch["h"]
            reg_val = patch.get("regression_label")
            draw.rectangle([x0, y0, x1, y1], outline=color_for_reg(reg_val), width=2)

        if selected_patch is not None and 0 <= selected_patch < len(current_patches):
            patch = current_patches[selected_patch]
            x0 = patch["x"]
            y0 = patch["y"]
            x1 = x0 + patch["w"]
            y1 = y0 + patch["h"]
            draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 0, 220), width=3)

            reg_val = patch["regression_label"]
            if isinstance(reg_val, (int, float)) and np.isfinite(reg_val):
                label = f"#{patch['patch_id']} reg={reg_val:.4g}"
            else:
                label = f"#{patch['patch_id']} reg=nan"
            cls = patch["classification_label"]
            if isinstance(cls, (int, float)) and np.isfinite(cls):
                label += f" cls={int(cls)}"

            text_x = x0
            text_y = y0 - 14 if y0 > 16 else y0 + 2
            draw.rectangle([text_x, text_y, text_x + 260, text_y + 14], fill=(0, 0, 0, 140))
            draw.text((text_x + 2, text_y), label, fill=(255, 255, 0, 255))

        return Image.alpha_composite(base, overlay)

    def update_display() -> None:
        nonlocal photo, scale, offset
        if current_bg is None:
            canvas.delete("img")
            return

        img = draw_overlay()
        w, h = img.size
        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            canvas_w = 800
            canvas_h = 800
        scale = min(canvas_w / w, canvas_h / h)
        disp_w = max(1, int(w * scale))
        disp_h = max(1, int(h * scale))
        offset = ((canvas_w - disp_w) // 2, (canvas_h - disp_h) // 2)

        if scale != 1.0:
            img = img.resize((disp_w, disp_h), Image.NEAREST)

        photo = ImageTk.PhotoImage(img)
        canvas.delete("img")
        canvas.create_image(offset[0], offset[1], anchor="nw", image=photo, tags="img")

    def find_patch_at(x_img: float, y_img: float):
        for i, patch in enumerate(current_patches):
            if patch["x"] <= x_img <= patch["x"] + patch["w"] and patch["y"] <= y_img <= patch["y"] + patch["h"]:
                return i
        return None

    def on_click(event) -> None:
        nonlocal selected_patch
        if current_bg is None:
            return
        if scale <= 0:
            return
        x_img = (event.x - offset[0]) / scale
        y_img = (event.y - offset[1]) / scale
        if x_img < 0 or y_img < 0:
            return
        selected = find_patch_at(x_img, y_img)
        selected_patch = selected
        update_display()

    def on_prev() -> None:
        new_idx = (idx - 1) % len(core_ids)
        load_core(new_idx)

    def on_next() -> None:
        new_idx = (idx + 1) % len(core_ids)
        load_core(new_idx)

    def on_save() -> None:
        if current_bg is None:
            return
        file_path = filedialog.asksaveasfilename(
            title="Save visualization",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if not file_path:
            return
        try:
            img = draw_overlay()
            img.save(file_path)
            messagebox.showinfo("Saved", f"Saved to: {file_path}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))

    canvas.bind("<Button-1>", on_click)
    canvas.bind("<Configure>", lambda event: update_display())
    prev_button.config(command=on_prev)
    next_button.config(command=on_next)
    save_button.config(command=on_save)

    load_core(0)
    root.mainloop()


# Example for IPython:
visualize_patch_info_gui(
    excel_path=r"/home/m13672hz/Documents/test/temp project code/PIMO/patch_level/patch_info_P4_edited_epi_mask_32_32_16_16_0.5.xlsx"
)
