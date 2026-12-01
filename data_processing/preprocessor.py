"""
NIfTI 预处理：加载、可选分位/范围裁剪、归一化、可选重采样。
"""
import numpy as np
import logging
try:
    import nibabel as nib
except ImportError:
    nib = None

class NiftiPreprocessor:
    """处理 FULL.nii(.gz) 图像与 Seg.nii(.gz) 标签 (值域 {0..5})."""
    def __init__(self,
                 target_shape=(64,64,64),
                 intensity_norm: bool = True,
                 clip_percentiles=(1.0, 99.0),
                 clip_range=None,
                 allow_resize: bool = True):
        self.target_shape = tuple(int(x) for x in target_shape)
        self.intensity_norm = bool(intensity_norm)
        self.clip_percentiles = clip_percentiles
        self.clip_range = clip_range
        self.allow_resize = bool(allow_resize)
        self.logger = logging.getLogger(__name__)
        if nib is None:
            self.logger.warning("nibabel 未安装，无法加载 NIfTI 文件。")

    def load_nifti(self, path: str) -> np.ndarray:
        if nib is None:
            raise ImportError("缺少 nibabel 依赖，无法加载 NIfTI 文件。")
        img = nib.load(path)
        data = img.get_fdata().astype(np.float32) if hasattr(img, 'get_fdata') else np.asarray(img.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        return data

    def process_image(self, path: str) -> np.ndarray:
        data = self.load_nifti(path)
        # 分位裁剪
        try:
            pmin, pmax = np.percentile(data, self.clip_percentiles)
            if np.isfinite(pmin) and np.isfinite(pmax) and pmax > pmin:
                data = np.clip(data, pmin, pmax)
        except Exception:
            pass
        # 固定范围裁剪
        if self.clip_range is not None:
            lo, hi = self.clip_range
            if hi > lo:
                data = np.clip(data, lo, hi)
        # 归一化
        if self.intensity_norm:
            vmin, vmax = float(data.min()), float(data.max())
            data = (data - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(data, dtype=np.float32)
        if self.allow_resize:
            data = self._resize(data)
        return data.astype(np.float32)

    def process_label(self, path: str) -> np.ndarray:
        label = self.load_nifti(path)
        label = np.rint(label).astype(np.int32, copy=False)
        valid = np.isin(label, [0,1,2,3,4,5])
        if not np.all(valid):
            label[~valid] = 0
        if self.allow_resize:
            label = self._resize(label)
        return label.astype(np.float32)

    def _resize(self, vol: np.ndarray) -> np.ndarray:
        if vol.shape == self.target_shape:
            return vol
        scale = tuple(float(t)/float(s) for t,s in zip(self.target_shape, vol.shape))
        order = 0 if vol.dtype.kind in ['i','u'] else 1
        from scipy.ndimage import zoom
        return zoom(vol, scale, order=order, mode='constant', cval=0.0)
