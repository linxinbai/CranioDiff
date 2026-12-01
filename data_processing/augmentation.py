"""
Data augmentation module
Provides 3D medical image augmentation techniques.
"""
import numpy as np
from scipy.ndimage import rotate, shift, zoom, gaussian_filter
from scipy.ndimage.interpolation import map_coordinates
import random
from typing import Tuple, Optional

class VoxelAugmentation:
    """3D voxel augmentation utilities."""

    def __init__(self, 
                 rotation_range: Tuple[float, float] = (-15, 15),
                 translation_range: Tuple[float, float] = (-5, 5),
                 scaling_range: Tuple[float, float] = (0.9, 1.1),
                 noise_variance: float = 0.01,
                 elastic_alpha: float = 50.0,
                 elastic_sigma: float = 5.0,
                 flip_probability: float = 0.5,
                 augmentation_probability: float = 0.8):
        
        self.rotation_range = rotation_range
        self.translation_range = translation_range
        self.scaling_range = scaling_range
        self.noise_variance = noise_variance
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.flip_probability = flip_probability
        self.augmentation_probability = augmentation_probability
    
    def random_rotation_3d(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Random 3D rotation."""
        if random.random() > self.augmentation_probability:
            return volume, labels
        
        # choose axis and angle
        axes = [(0, 1), (0, 2), (1, 2)]
        axis = random.choice(axes)
        angle = random.uniform(*self.rotation_range)
        
        rotated_volume = rotate(volume, angle, axes=axis, reshape=False,
                               order=1, mode='constant', cval=0)
        
        rotated_labels = None
        if labels is not None:
            rotated_labels = rotate(labels, angle, axes=axis, reshape=False, 
                                   order=0, mode='constant', cval=0)
        
        return rotated_volume, rotated_labels
    
    def random_translation(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Random translation."""
        if random.random() > self.augmentation_probability:
            return volume, labels
        
        # random shifts
        shifts = [random.uniform(*self.translation_range) for _ in range(3)]
        
        translated_volume = shift(volume, shifts, order=1, mode='constant', cval=0)
        
        translated_labels = None
        if labels is not None:
            translated_labels = shift(labels, shifts, order=0, mode='constant', cval=0)
        
        return translated_volume, translated_labels
    
    def random_scaling(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Random scaling."""
        if random.random() > self.augmentation_probability:
            return volume, labels
        
        # random scale factor
        scale_factor = random.uniform(*self.scaling_range)
        
        scaled_volume = zoom(volume, scale_factor, order=1, mode='constant', cval=0)
        
        # resize back to original shape
        original_shape = volume.shape
        if scaled_volume.shape != original_shape:
            resize_factors = [o/s for o, s in zip(original_shape, scaled_volume.shape)]
            scaled_volume = zoom(scaled_volume, resize_factors, order=1, mode='constant', cval=0)
        
        scaled_labels = None
        if labels is not None:
            scaled_labels = zoom(labels, scale_factor, order=0, mode='constant', cval=0)
            if scaled_labels.shape != original_shape:
                resize_factors = [o/s for o, s in zip(original_shape, scaled_labels.shape)]
                scaled_labels = zoom(scaled_labels, resize_factors, order=0, mode='constant', cval=0)
        
        return scaled_volume, scaled_labels
    
    def add_gaussian_noise(self, volume: np.ndarray):
        """Add Gaussian noise."""
        if random.random() > self.augmentation_probability:
            return volume
        
        noise = np.random.normal(0, self.noise_variance, volume.shape)
        noisy_volume = volume + noise
        
        return np.clip(noisy_volume, 0, 1)
    
    def elastic_deformation(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Elastic deformation."""
        if random.random() > self.augmentation_probability:
            return volume, labels
        
        shape = volume.shape
        
        # random displacement field
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1),
                            self.elastic_sigma, mode="constant", cval=0) * self.elastic_alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), 
                            self.elastic_sigma, mode="constant", cval=0) * self.elastic_alpha
        dz = gaussian_filter((np.random.rand(*shape) * 2 - 1), 
                            self.elastic_sigma, mode="constant", cval=0) * self.elastic_alpha
        
        # coordinate grid
        x, y, z = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]),
                             np.arange(shape[2]), indexing='ij')
        
        # apply displacement
        indices = np.reshape(x + dx, (-1, 1)), np.reshape(y + dy, (-1, 1)), np.reshape(z + dz, (-1, 1))
        
        # interpolate
        dv = map_coordinates(volume, indices, order=1, mode='reflect')
        deformed_volume = np.reshape(dv, shape)

        deformed_labels = None
        if labels is not None:
            dl = map_coordinates(labels, indices, order=0, mode='reflect')
            deformed_labels = np.reshape(dl, shape)

        return deformed_volume, deformed_labels
    
    def random_flip(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Random axis flip."""
        if random.random() > self.flip_probability:
            return volume, labels
        
        axis = random.choice([0, 1, 2])
        
        flipped_volume = np.flip(volume, axis=axis)
        
        flipped_labels = None
        if labels is not None:
            flipped_labels = np.flip(labels, axis=axis)
        
        return flipped_volume, flipped_labels
    
    def intensity_shift(self, volume: np.ndarray, shift_range: float = 0.1):
        """Random intensity shift."""
        if random.random() > self.augmentation_probability:
            return volume
        
        shift_value = random.uniform(-shift_range, shift_range)
        shifted_volume = volume + shift_value
        
        return np.clip(shifted_volume, 0, 1)
    
    def intensity_scaling(self, volume: np.ndarray, scale_range: Tuple[float, float] = (0.8, 1.2)):
        """Random intensity scaling."""
        if random.random() > self.augmentation_probability:
            return volume
        
        scale_factor = random.uniform(*scale_range)
        scaled_volume = volume * scale_factor
        
        return np.clip(scaled_volume, 0, 1)
    
    def apply_augmentation(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Apply a series of augmentations."""
        # geometric transforms
        volume, labels = self.random_rotation_3d(volume, labels)
        volume, labels = self.random_translation(volume, labels)
        volume, labels = self.random_scaling(volume, labels)
        volume, labels = self.elastic_deformation(volume, labels)
        volume, labels = self.random_flip(volume, labels)
        
        # intensity transforms (image only)
        volume = self.add_gaussian_noise(volume)
        volume = self.intensity_shift(volume)
        volume = self.intensity_scaling(volume)
        
        return volume, labels

class MedicalAugmentation:
    """Augmentations tailored for medical images."""

    def __init__(self):
        self.base_augmenter = VoxelAugmentation()
    
    def simulate_motion_artifact(self, volume: np.ndarray, severity: float = 0.1):
        """Simulate motion blur artifacts."""
        if random.random() > 0.3:  # 30% probability
            return volume
        
        direction = random.choice([0, 1, 2])
        
        # motion blur kernel
        kernel_size = random.randint(3, 7)
        kernel = np.zeros([kernel_size if i == direction else 1 for i in range(3)])
        kernel[tuple(slice(None) if i == direction else 0 for i in range(3))] = 1
        kernel = kernel / kernel.sum()
        
        from scipy.ndimage import convolve
        blurred = convolve(volume, kernel, mode='constant', cval=0)
        
        alpha = random.uniform(0, severity)
        return (1 - alpha) * volume + alpha * blurred
    
    def simulate_noise(self, volume: np.ndarray, noise_type: str = 'gaussian'):
        """Simulate common noise types."""
        if random.random() > 0.4:  # 40% probability
            return volume
        
        if noise_type == 'gaussian':
            noise = np.random.normal(0, 0.05, volume.shape)
        elif noise_type == 'salt_pepper':
            noise = np.random.choice([-0.1, 0, 0.1], size=volume.shape, p=[0.05, 0.9, 0.05])
        elif noise_type == 'speckle':
            noise = volume * np.random.normal(0, 0.1, volume.shape)
        else:
            return volume
        
        noisy_volume = volume + noise
        return np.clip(noisy_volume, 0, 1)
    
    def augment_medical_data(self, volume: np.ndarray, labels: Optional[np.ndarray] = None):
        """Apply base and medical-specific augmentations."""
        # base augmentations
        volume, labels = self.base_augmenter.apply_augmentation(volume, labels)
        
        # medical-specific augmentations
        volume = self.simulate_motion_artifact(volume)
        volume = self.simulate_noise(volume)
        
        return volume, labels
