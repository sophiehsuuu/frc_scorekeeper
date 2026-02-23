from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2


@dataclass
class VideoInfo:
	path: str
	fps: float
	size: Tuple[int, int]  # (w, h)
	frame_count: int


class VideoReader:
	def __init__(self, path: str):
		self.path = path
		self.cap: Optional[cv2.VideoCapture] = None
		self.info: Optional[VideoInfo] = None

	def open(self) -> VideoInfo:
		cap = cv2.VideoCapture(self.path)
		if not cap.isOpened():
			raise RuntimeError(f"Cannot open video: {self.path}")
		fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
		w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
		h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
		n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
		self.cap = cap
		self.info = VideoInfo(path=self.path, fps=fps, size=(w, h), frame_count=n)
		return self.info

	def frames(self) -> Generator[Tuple[int, "cv2.Mat"], None, None]:
		if self.cap is None:
			self.open()
		assert self.cap is not None
		i = 0
		while True:
			ok, frame = self.cap.read()
			if not ok:
				break
			yield i, frame
			i += 1

	def close(self) -> None:
		if self.cap is not None:
			self.cap.release()
			self.cap = None

	def __enter__(self):
		self.open()
		return self

	def __exit__(self, exc_type, exc, tb):
		self.close()


class VideoWriter:
	"""
	Simple writer that prefers H.264 MP4 and falls back to MJPG AVI if codec unsupported.
	"""
	def __init__(self, out_path: str, fps: float, size: Tuple[int, int], prefer_mp4: bool = True):
		self.out_path = out_path
		self.fps = fps
		self.size = size
		self.prefer_mp4 = prefer_mp4
		self.writer: Optional[cv2.VideoWriter] = None

	def open(self) -> None:
		ext = Path(self.out_path).suffix.lower()
		w, h = self.size
		fourcc = None
		# Try MP4 if requested or extension suggests it
		if self.prefer_mp4 or ext == ".mp4":
			self._ensure_parent()
			# Try H.264 'avc1' first
			try_codecs = [("avc1", ".mp4"), ("mp4v", ".mp4")]  # then MPEG-4 Part 2
			self.writer = None
			for codec, suffix in try_codecs:
				fourcc = cv2.VideoWriter_fourcc(*codec)
				self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (w, h))
				if self.writer is not None and self.writer.isOpened():
					break
				# Force extension to match container
				self.out_path = str(Path(self.out_path).with_suffix(suffix))
				self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (w, h))
				if self.writer is not None and self.writer.isOpened():
					break
			# If still not opened, fallback to MJPG AVI
			if self.writer is None or not self.writer.isOpened():
				self.out_path = str(Path(self.out_path).with_suffix(".avi"))
				fourcc = cv2.VideoWriter_fourcc(*"MJPG")
				self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (w, h))
		else:
			# Default to MJPG AVI
			self._ensure_parent()
			fourcc = cv2.VideoWriter_fourcc(*"MJPG")
			self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (w, h))

		if self.writer is None or not self.writer.isOpened():
			raise RuntimeError(f"Failed to open video writer: {self.out_path}")

	def write(self, frame: "cv2.Mat") -> None:
		if self.writer is None:
			self.open()
		assert self.writer is not None
		self.writer.write(frame)

	def close(self) -> None:
		if self.writer is not None:
			self.writer.release()
			self.writer = None

	def _ensure_parent(self) -> None:
		Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)

	def __enter__(self):
		self.open()
		return self

	def __exit__(self, exc_type, exc, tb):
		self.close()

