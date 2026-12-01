"""
数据集管理模块（NIfTI 专用）
仅支持新数据结构：每个样本子目录包含 FULL.nii[.gz] 和 Seg.nii[.gz]。
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
import logging
from .preprocessor import NiftiPreprocessor
from .augmentation import VoxelAugmentation, MedicalAugmentation
import torch.nn.functional as F

class SkullSegmentationDataset(Dataset):
    """颅骨分割数据集 (NIfTI) - 输出图像 (1,C,D,H,W) 与前景多标签 one-hot (5,C,D,H,W)。"""

    def __init__(self, 
                 data_dir: str = None,
                 data_list: List[Dict] = None,
                 nifti_preprocessor: Optional[NiftiPreprocessor] = None,
                 train_augmenter: Optional[VoxelAugmentation] = None,
                 medical_augmenter: Optional[MedicalAugmentation] = None,
                 target_shape: Tuple[int, int, int] = (64, 64, 64),
                 apply_augmentation: bool = True,
                 cache_data: bool = False):

        self.target_shape = target_shape
        self.apply_augmentation = apply_augmentation
        self.cache_data = cache_data
        self.logger = logging.getLogger(__name__)

        # 仅 NIfTI 模式
        self.nifti_mode = True

        if data_dir is not None:
            self.data_manager = DatasetManager(data_dir, target_shape)
            self.data_list = self.data_manager.scan_data_directory()
        elif data_list is not None:
            self.data_list = data_list
        else:
            raise ValueError("必须提供 data_dir 或 data_list")
        
        # 预处理器
        self.nifti_preprocessor = nifti_preprocessor or NiftiPreprocessor(target_shape=target_shape, intensity_norm=True)

        # 增强器
        self.train_augmenter = train_augmenter
        self.medical_augmenter = medical_augmenter
        
        # 可选缓存（缓存原始整数标签图，one-hot 在取样时生成）
        self.cache = {} if cache_data else None
        if cache_data:
            self._preload_data()
    
    def split_dataset(self, train_ratio=0.8, val_ratio=0.1, random_seed=42):
        """划分数据集为训练、验证、测试集"""
        import random
        test_ratio = 1.0 - train_ratio - val_ratio
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"
        random.seed(random_seed)
        np.random.seed(random_seed)
        data_copy = self.data_list.copy()
        random.shuffle(data_copy)
        n_total = len(data_copy)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val
        train_data = data_copy[:n_train]
        val_data = data_copy[n_train:n_train + n_val]
        test_data = data_copy[n_train + n_val:]
        self.logger.info(f"Dataset split - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

        mk = dict(
            nifti_preprocessor=self.nifti_preprocessor,
            train_augmenter=self.train_augmenter,
            medical_augmenter=self.medical_augmenter,
            target_shape=self.target_shape,
            apply_augmentation=True,
            cache_data=self.cache_data,
        )
        train_dataset = SkullSegmentationDataset(data_list=train_data, **mk)
        val_dataset = SkullSegmentationDataset(data_list=val_data, apply_augmentation=False, **{k:v for k,v in mk.items() if k!='apply_augmentation'})
        test_dataset = SkullSegmentationDataset(data_list=test_data, apply_augmentation=False, **{k:v for k,v in mk.items() if k!='apply_augmentation'})
        return train_dataset, val_dataset, test_dataset
    
    def get_num_classes(self):
        """返回前景类别数 (仅 5 个前景；背景不单独占通道)。"""
        return 5

    def _preload_data(self):
        self.logger.info("Preloading NIfTI samples into memory...")
        for idx in range(len(self.data_list)):
            if idx not in self.cache:
                try:
                    image, label = self._load_raw_data(idx)
                    self.cache[idx] = (image, label)
                    if (idx + 1) % 10 == 0:
                        self.logger.info(f"Loaded {idx + 1}/{len(self.data_list)} samples")
                except Exception as e:
                    self.logger.error(f"预加载 samples {idx} 失败: {e}")
        self.logger.info("Preloading completed")

    def _sanitize_labels(self, label_vol: np.ndarray) -> np.ndarray:
        """确保标签位于 {0,1,2,3,4,5}，其余置 0。"""
        if label_vol is None:
            return np.zeros(self.target_shape, dtype=np.float32)
        label = np.rint(label_vol).astype(np.int32, copy=False)
        valid = np.isin(label, np.array([0,1,2,3,4,5], dtype=np.int32))
        if not np.all(valid):
            label[~valid] = 0
        return label.astype(np.float32)

    def _load_raw_data(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        sample = self.data_list[idx]
        image_voxel = self.nifti_preprocessor.process_image(sample['image'])
        label_raw = self.nifti_preprocessor.process_label(sample['label_path'])
        label_voxel = self._sanitize_labels(label_raw)
        return image_voxel, label_voxel
    
    def __len__(self):
        return len(self.data_list)
    
    def _to_one_hot_5(self, label_voxel: np.ndarray) -> torch.Tensor:
        """将单通道整数标签 (0..5) 转换为 5 通道 one-hot (不含背景)。"""
        # shape (D,H,W)
        label_int = torch.from_numpy(label_voxel.astype(np.int64))  # (D,H,W)
        # F.one_hot -> (D,H,W,6); 丢弃背景 0 并permute
        oh = F.one_hot(label_int, num_classes=6)[..., 1:]  # (D,H,W,5)
        oh = oh.permute(3,0,1,2).contiguous().float()      # (5,D,H,W)
        return oh

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            if self.cache is not None and idx in self.cache:
                image_voxel, label_voxel = self.cache[idx]
            else:
                image_voxel, label_voxel = self._load_raw_data(idx)
            # 增强（对整数标签在增强前保持整数，增强后再 one-hot）
            if self.apply_augmentation and self.train_augmenter is not None:
                image_voxel, label_voxel = self.train_augmenter.apply_augmentation(image_voxel, label_voxel)
            if self.apply_augmentation and self.medical_augmenter is not None:
                image_voxel, label_voxel = self.medical_augmenter.augment_medical_data(image_voxel, label_voxel)
            image_voxel = image_voxel.astype(np.float32)
            label_voxel = np.round(label_voxel).astype(np.float32)
            # 转 one-hot
            label_one_hot = self._to_one_hot_5(label_voxel)  # (5,D,H,W)
            # 转 tensor
            image_tensor = torch.from_numpy(image_voxel).unsqueeze(0)        # (1,D,H,W)
            label_tensor = label_one_hot                                    # (5,D,H,W)
            return image_tensor, label_tensor
        except Exception as e:
            self.logger.error(f"加载 samples {idx} 时出错: {e}")
            return torch.zeros(1, *self.target_shape), torch.zeros(5, *self.target_shape)

    def get_sample_info(self, idx: int) -> Dict:
        sample = self.data_list[idx]
        return {
            'image': sample['image'],
            'label': sample['label_path'],
            'num_labels': 5
        }

    def get_class_distribution(self) -> Dict[int, int]:
        class_counts = {}
        for idx in range(len(self.data_list)):
            try:
                _, label = self._load_raw_data(idx)
                unique_labels, counts = np.unique(label, return_counts=True)
                for label_id, count in zip(unique_labels, counts):
                    label_id = int(label_id)
                    class_counts[label_id] = class_counts.get(label_id, 0) + int(count)
            except Exception as e:
                self.logger.error(f"统计 samples {idx} 类别分布时出错: {e}")
        return class_counts

class DatasetManager:
    """NIfTI 专用数据集管理器：扫描 FULL/Seg 配对"""

    def __init__(self, data_dir: str, target_shape: Tuple[int, int, int] = (64, 64, 64)):
        self.data_dir = data_dir
        self.target_shape = target_shape
        self.logger = logging.getLogger(__name__)
    
    def scan_data_directory(self) -> List[Dict]:
        data_list = []
        if not os.path.exists(self.data_dir):
            self.logger.error(f"数据目录不存在: {self.data_dir}")
            return data_list
        matched = 0
        for root, _, files in os.walk(self.data_dir):
            if not files:
                continue
            files_lower = {f.lower(): f for f in files}
            full_name = files_lower.get('full.nii.gz') or files_lower.get('full.nii')
            seg_name = files_lower.get('seg.nii.gz') or files_lower.get('seg.nii')
            if full_name and seg_name:
                data_list.append({
                    'folder': os.path.basename(root),
                    'image': os.path.join(root, full_name),
                    'label_path': os.path.join(root, seg_name),
                    'num_labels': 5
                })
                matched += 1
        if matched == 0:
            self.logger.warning(f"未找到 FULL/Seg 成对的 NIfTI 样本于: {self.data_dir}")
        else:
            self.logger.info(f"Found {matched} NIfTI samples (FULL + Seg)")
        return data_list

    def create_dataloaders(self,
                          train_data: List[Dict],
                          val_data: List[Dict],
                          test_data: List[Dict],
                          batch_size: int = 4,
                          num_workers: int = 4,
                          pin_memory: bool = True,
                          cache_data: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader]:
        train_dataset = SkullSegmentationDataset(data_list=train_data, target_shape=self.target_shape, apply_augmentation=True, cache_data=cache_data)
        val_dataset = SkullSegmentationDataset(data_list=val_data, target_shape=self.target_shape, apply_augmentation=False, cache_data=cache_data)
        test_dataset = SkullSegmentationDataset(data_list=test_data, target_shape=self.target_shape, apply_augmentation=False, cache_data=cache_data)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
        return train_loader, val_loader, test_loader

    def save_dataset_info(self, data_list: List[Dict], save_path: str):
        dataset_info = {
            'total_samples': len(data_list),
            'target_shape': self.target_shape,
            'data_dir': self.data_dir,
            'samples': data_list
        }
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Dataset info saved to: {save_path}")
    
    def load_dataset_info(self, load_path: str) -> List[Dict]:
        with open(load_path, 'r', encoding='utf-8') as f:
            dataset_info = json.load(f)
        self.logger.info(f"Loaded {load_path}  {dataset_info['total_samples']} 个samples")
        return dataset_info['samples']
