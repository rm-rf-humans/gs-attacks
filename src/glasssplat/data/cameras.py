from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class Camera:
    c2w: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def viewmat(self) -> np.ndarray:
        return np.linalg.inv(self.c2w @ GL_TO_CV)

    @property
    def center(self) -> np.ndarray:
        return self.c2w[:3, 3]

    def scaled(self, factor: float) -> "Camera":
        return Camera(self.c2w, self.fx * factor, self.fy * factor, self.cx * factor, self.cy * factor,
                      int(round(self.width * factor)), int(round(self.height * factor)), self.name)

    def with_pose(self, c2w: np.ndarray, name: str = "") -> "Camera":
        return Camera(np.asarray(c2w, dtype=float), self.fx, self.fy, self.cx, self.cy,
                      self.width, self.height, name)


def stack_cameras(cams: list[Camera], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    V = torch.tensor(np.stack([c.viewmat for c in cams]), dtype=torch.float32, device=device)
    K = torch.tensor(np.stack([c.K for c in cams]), dtype=torch.float32, device=device)
    return V, K


def camera_from_fov(c2w: np.ndarray, fov_x: float, width: int, height: int, name: str = "") -> Camera:
    f = 0.5 * width / math.tan(0.5 * fov_x)
    return Camera(np.asarray(c2w, dtype=float), f, f, width / 2, height / 2, width, height, name)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, true_up, -fwd, eye
    return c2w
