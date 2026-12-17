"""本机摄像头采集、拼写确认和最新帧缓存。"""

import logging
import sys
from base64 import b64encode
from dataclasses import dataclass, field, replace
from pickle import UnpicklingError
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np

from dataset import LETTERS
from demo_utils import FullScreenHandTracker, SignRecognizer, VoteSmoother
from landmark_model import LandmarkRecognizer, extract_features, extract_hand_features, train_landmark_model


LOG = logging.getLogger(__name__)
REPEAT_PAUSE = 0.30
RECORD_FRAMES = 90
RECORD_FPS = 26
JPEG_PARAMS = (cv2.IMWRITE_JPEG_QUALITY, 78)


@dataclass(frozen=True)
class CameraSettings:
    model: str
    alignment: str = "auto"
    soften: bool = False
    threshold: float = 0.60
    votes: int = 4
    repeat: bool = True


@dataclass
class Recording:
    label: str
    deadline: float
    next_sample: float
    features: list = field(default_factory=list)


class Speller:
    """只统计同一字母的连续高置信度命中。"""

    def __init__(self):
        self.sentence = ""
        self.held = None
        self.paused_since = None
        self.smoother = VoteSmoother(4, 4)
        self.candidate = None
        self.hits = 0

    def reset(self, *, release=False):
        self.candidate = None
        self.hits = 0
        self.paused_since = None
        self.smoother.clear()
        if release:
            self.held = None

    def observe(self, letter, confidence, settings, now):
        eligible = letter if confidence is not None and confidence >= settings.threshold else None
        if self.held and eligible != self.held:
            if self.paused_since is None:
                self.paused_since = now
        else:
            if (settings.repeat and self.paused_since is not None
                    and now - self.paused_since >= REPEAT_PAUSE):
                self.held = None
            self.paused_since = None

        if self.smoother.min_votes != settings.votes:
            self.smoother = VoteSmoother(settings.votes, settings.votes)
        if eligible != self.candidate:
            self.smoother.clear()
            self.candidate = eligible
        if eligible is None:
            self.hits = 0
            return False

        stable, self.hits = self.smoother.update(eligible)
        if stable is None or stable == self.held:
            return False

        self.sentence += stable
        self.held = stable
        self.paused_since = None
        return True


def open_camera(index):
    if sys.platform == "win32":
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index, cv2.CAP_MSMF)
    else:
        camera = cv2.VideoCapture(index)
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def jpeg_part(frame):
    ok, payload = cv2.imencode(".jpg", frame, JPEG_PARAMS)
    if not ok:
        return None
    image = payload.tobytes()
    return (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(image)).encode("ascii") + b"\r\n\r\n" + image + b"\r\n")


def model_preview(pixels):
    if pixels is None:
        return None
    ok, payload = cv2.imencode(".png", pixels)
    return b64encode(payload).decode("ascii") if ok else None


def pose_preview(features):
    canvas = np.full((128, 128, 3), (28, 31, 39), dtype=np.uint8)
    coordinates = features.reshape(21, 3)[:, :2]
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    center = (low + high) / 2
    scale = 98 / max(float(max(high - low)), 0.01)
    pixels = np.rint((coordinates - center) * scale + 64).astype(np.int32)
    for chain in ((0, 1, 2, 3, 4), (0, 5, 9, 13, 17, 0), (5, 6, 7, 8),
                  (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        cv2.polylines(canvas, [pixels[list(chain)]], False, (190, 218, 110), 2, cv2.LINE_AA)
    for x, y in pixels:
        cv2.circle(canvas, (x, y), 3, (253, 241, 222), -1, cv2.LINE_AA)
    return model_preview(canvas)


def draw_camera_hud(frame, detection, hits, required, locked, candidates):
    cyan, green = (255, 242, 175), (85, 255, 30)
    color = green if locked else cyan
    height, width = frame.shape[:2]
    if detection is not None:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        if detection.landmarks is not None:
            for x, y in np.rint(detection.landmarks).astype(int):
                cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (width, min(69, height)), (27, 30, 38), cv2.FILLED)
    label = " | ".join(f"{candidate} {score:.0%}" for candidate, score in candidates[:2])
    if not label:
        label = "Hand detected" if detection is not None else "No hand detected"
    cv2.putText(frame, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .61, (245, 250, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Lock {hits}/{required}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, .46,
                (214, 224, 238), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (12, 54), (width - 12, 62), (78, 83, 95), cv2.FILLED)
    if hits:
        end = 12 + round((width - 24) * min(hits / required, 1))
        cv2.rectangle(frame, (12, 54), (end, 62), color, cv2.FILLED)


class CameraWorker:
    """一个后台线程独占摄像头，HTTP 客户端共用一个最新 JPEG。"""

    def __init__(self, model_paths, cnn_model, recognizer, *, default_model=None, samples=None):
        self.model_paths = model_paths
        self._models = {cnn_model: recognizer}
        self._device = recognizer.device
        self._settings = CameraSettings(default_model or cnn_model)
        self._speller = Speller()
        self._condition = Condition()
        self._next_index = None
        self._thread = None
        self._stop = None
        self._index = 0
        self._revision = 0
        self._frame_id = 0
        self._locked_until = 0.0
        self._status = "摄像头未开启。"
        self._phase = "off"
        self._letter = self._confidence = self._preview = None
        self._candidates = ()
        self._idle_packet = self._placeholder("Camera off")
        self._packet = self._idle_packet
        self._samples = samples
        self._landmark_capable = False
        self._recording = None
        self._data_busy = False
        self._recording_status = "请选择字母并启动录制。"
        self._training_status = (
            "当前项目已保存关键点模型。" if "landmark" in model_paths and model_paths["landmark"].is_file()
            else "尚无关键点权重。每个字母录制一组，至少录制两个不同字母后可训练。"
        )

    @staticmethod
    def _placeholder(text):
        frame = np.full((360, 480, 3), (27, 30, 38), dtype=np.uint8)
        cv2.putText(frame, text, (25, 185), cv2.FONT_HERSHEY_SIMPLEX, .7, (225, 232, 243),
                    1, cv2.LINE_AA)
        return jpeg_part(frame)

    def _publish_locked(self, packet):
        if packet:
            self._packet = packet
            self._frame_id += 1
            self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            return {
                "letter": self._letter, "confidence": self._confidence, "top_two": self._candidates,
                "sentence": self._speller.sentence, "preview": self._preview,
                "preview_kind": "landmarks" if self._settings.model == "landmark" else "image",
                "status": self._status, "running": self._phase == "running",
                "phase": self._phase, "camera": self._index,
                "model": self._settings.model, "hits": self._speller.hits,
                "required_votes": self._settings.votes, "frame_id": self._frame_id,
            }

    def next_packet(self, previous_id):
        with self._condition:
            self._condition.wait_for(lambda: self._frame_id != previous_id, timeout=0.75)
            return self._frame_id, self._packet

    def configure(self, settings):
        path = self.model_paths.get(settings.model)
        if path is None or (settings.model != "landmark" and not path.is_file()):
            raise ValueError(f"找不到模型权重 {path.name if path else settings.model}。")
        with self._condition:
            if settings != self._settings:
                changed_input = (settings.model, settings.alignment, settings.soften) != (
                    self._settings.model, self._settings.alignment, self._settings.soften
                )
                self._settings = settings
                self._revision += 1
                self._speller.reset(release=changed_input)
                self._locked_until = 0.0
                if changed_input:
                    self._letter = self._confidence = self._preview = None
                    self._candidates = ()

    def sample_status(self):
        counts = self._samples.counts()
        with self._condition:
            return (self._recording_status, self._training_status,
                    [[letter, counts[letter]] for letter in LETTERS if counts[letter]])

    def _require_idle_samples_locked(self):
        if self._recording is not None or self._data_busy:
            raise ValueError("请等待当前的录制、保存或训练完成。")

    def start_recording(self, label):
        if label not in LETTERS:
            raise ValueError("请选择要录制的字母。")
        with self._condition:
            self._require_idle_samples_locked()
            if self._phase != "running":
                raise ValueError("请先开启摄像头并等待画面。")
            if not self._landmark_capable:
                raise ValueError("当前追踪后端未提供 MediaPipe 三维关键点。")
            now = monotonic()
            self._recording = Recording(label, now + 12, now)
            self._recording_status = f"正在录制 {label} · 0/{RECORD_FRAMES} 帧"
            self._speller.reset(release=True)

    def _cancel_recording_locked(self, message):
        if self._recording is not None:
            self._recording = None
            self._recording_status = message

    def _record_frame_locked(self, features, now):
        recording = self._recording
        if recording is None:
            return
        if now >= recording.deadline:
            self._cancel_recording_locked("录制超时。当前片段未采满 90 帧，请将手放入画面后重试。")
            return
        if features is None or now < recording.next_sample:
            return

        try:
            extract_hand_features(features)
        except ValueError:
            return
        recording.features.append(features)
        count = len(recording.features)
        recording.next_sample = max(recording.next_sample + 1 / RECORD_FPS, now)
        self._recording_status = f"正在录制 {recording.label} · {count}/{RECORD_FRAMES} 帧"
        if count == RECORD_FRAMES:
            self._recording = None
            self._data_busy = True
            self._recording_status = f"录制满 {RECORD_FRAMES} 帧，正在保存 {recording.label}…"
            Thread(target=self._save_recording, args=(recording,), name="sign-recording-save").start()

    def _save_recording(self, recording):
        status = "录制保存失败。"
        try:
            self._samples.append(recording.label, recording.features)
            status = f"已保存 {recording.label} 的 {RECORD_FRAMES} 帧。"
        except (OSError, ValueError) as exc:
            LOG.exception("Could not save landmark recording")
            status = f"录制保存失败。{exc}"
        finally:
            with self._condition:
                self._recording_status = status
                self._data_busy = False

    def delete_samples(self, label=None):
        with self._condition:
            self._require_idle_samples_locked()
            self._data_busy = True
        try:
            count = self._samples.delete(label)
            with self._condition:
                self._recording_status = f"已删除 {count} 帧" + (f" {label} 样本。" if label else "录制样本。")
        finally:
            with self._condition:
                self._data_busy = False

    def train_landmarks(self):
        with self._condition:
            self._require_idle_samples_locked()
            self._data_busy = True
            self._training_status = "正在训练关键点分类器…"
        try:
            features, labels = self._samples.training_data()
            started = monotonic()
            model = train_landmark_model(features, labels, self.model_paths["landmark"])
            elapsed = monotonic() - started
            with self._condition:
                self._models["landmark"] = model
                self._settings = replace(self._settings, model="landmark")
                self._revision += 1
                self._speller.reset(release=True)
                self._locked_until = 0.0
                self._letter = self._confidence = self._preview = None
                self._candidates = ()
                self._training_status = (
                    f"已训练并切换到关键点模型 · {len(model.classes)} 类 · "
                    f"{len(labels)} 帧 · {elapsed:.2f} 秒"
                )
        except Exception:
            with self._condition:
                self._training_status = "训练未完成。请核对录制样本后重试。"
            raise
        finally:
            with self._condition:
                self._data_busy = False

    def edit(self, operation):
        with self._condition:
            self._speller.sentence = operation(self._speller.sentence)
            self._speller.reset()
            self._locked_until = 0.0
            self._revision += 1

    def start(self, index):
        self._switch(index, start_if_off=True)

    def change_index(self, index):
        self._switch(index, start_if_off=False)

    def _switch(self, index, start_if_off):
        with self._condition:
            if self._thread is None:
                if start_if_off:
                    stop = self._begin_device_locked(index)
                    self._thread = Thread(target=self._run_sessions, args=(index, stop),
                                          name="sign-camera", daemon=True)
                    self._thread.start()
            elif not self._stop.is_set() and self._index == index:
                return
            elif start_if_off or not self._stop.is_set() or self._next_index is not None:
                self._next_index = index
                self._request_stop_locked(f"正在切换到摄像头 {index}…")

    def _begin_device_locked(self, index):
        self._stop = Event()
        self._index = index
        self._phase = "starting"
        self._status = f"正在开启摄像头 {index}…"
        self._letter = self._confidence = self._preview = None
        self._candidates = ()
        self._speller.reset(release=True)
        self._locked_until = 0.0
        self._publish_locked(self._idle_packet)
        return self._stop

    def _request_stop_locked(self, status):
        self._stop.set()
        self._cancel_recording_locked("录制已取消，未满 90 帧的片段未保存。")
        self._phase = "stopping"
        self._status = status
        self._letter = self._confidence = self._preview = None
        self._candidates = ()
        self._speller.reset(release=True)
        self._locked_until = 0.0
        self._publish_locked(self._idle_packet)

    def stop(self, *, wait=True):
        with self._condition:
            self._next_index = None
            thread = self._thread
            if thread is not None:
                self._request_stop_locked("正在释放摄像头…")
            else:
                self._phase = "off"
                self._status = "摄像头已停止。"
        if thread is not None and wait:
            thread.join(timeout=3)

    def _run_sessions(self, index, stop):
        while True:
            try:
                error = self._run_camera(index, stop)
            except Exception:
                LOG.exception("Camera %s worker failed", index)
                error = f"摄像头 {index} 的实时处理已中断。请停止后重试。"

            with self._condition:
                if self._next_index is not None:
                    index, self._next_index = self._next_index, None
                    stop = self._begin_device_locked(index)
                    continue

                self._thread = None
                self._cancel_recording_locked("摄像头已停止，未满 90 帧的片段未保存。")
                self._landmark_capable = False
                self._phase = "error" if error and not stop.is_set() else "off"
                self._status = error if self._phase == "error" else "摄像头已停止。"
                self._letter = self._confidence = self._preview = None
                self._candidates = ()
                self._speller.reset(release=True)
                self._locked_until = 0.0
                self._publish_locked(self._idle_packet)
                return

    def _model(self, key):
        with self._condition:
            cached = self._models.get(key)
        if cached is not None:
            return cached
        path = self.model_paths[key]
        model = LandmarkRecognizer.load(path) if key == "landmark" else SignRecognizer(path, device=self._device)
        with self._condition:
            return self._models.setdefault(key, model)

    def _run_camera(self, index, stop):
        camera = tracker = None
        try:
            camera = open_camera(index)
            if not camera.isOpened():
                return f"无法开启摄像头 {index}。请关闭占用摄像头的应用，或切换编号。"
            if stop.is_set():
                return
            tracker = FullScreenHandTracker()
            failures = 0
            failed_model = None
            retry_at = 0.0
            while not stop.is_set():
                ok, frame = camera.read()
                if not ok or frame is None:
                    failures += 1
                    if failures == 15:
                        return f"摄像头 {index} 未返回画面。请重新连接后启动。"
                    stop.wait(0.035)
                    continue
                failures = 0
                with self._condition:
                    settings, revision = self._settings, self._revision
                height, width = frame.shape[:2]
                scale = 480 / width
                resized = cv2.resize(frame, (480, max(1, round(height * scale))),
                                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                detection = tracker.detect(rgb)
                pose = detection.aligned_pose() if detection is not None else None
                try:
                    features = extract_features(pose) if pose is not None else None
                except ValueError:
                    features = None

                now = monotonic()
                with self._condition:
                    if revision != self._revision or stop.is_set():
                        continue
                    self._landmark_capable = tracker.supports_landmarks
                    recording = self._recording is not None
                    if not self._landmark_capable:
                        self._cancel_recording_locked("追踪后端未提供 MediaPipe 三维关键点，录制已取消。")
                    self._record_frame_locked(features, now)

                letter = confidence = preview = None
                candidates = ()
                is_landmark = settings.model == "landmark"
                status = f"{tracker.backend} · 未检测到手"
                if is_landmark and features is None:
                    status = f"{tracker.backend} · 等待有效的三维手部关键点"
                elif is_landmark and not self.model_paths["landmark"].is_file():
                    status = "还没有关键点权重，请先录制手势并训练。"
                elif detection is not None:
                    status = f"{tracker.backend} · {self.model_paths[settings.model].name}"
                    model_version = (settings.model, revision)
                    if failed_model != model_version or now >= retry_at:
                        try:
                            model = self._model(settings.model)
                        except (OSError, RuntimeError, ValueError, KeyError, UnpicklingError) as exc:
                            LOG.warning("Could not load camera model %s: %s", settings.model, exc)
                            failed_model, retry_at = model_version, now + 2
                        else:
                            failed_model = None

                    if failed_model == model_version:
                        status = f"无法载入摄像头模型 {self.model_paths[settings.model].name}。"
                    elif is_landmark:
                        try:
                            candidates = model.predict_top(features)
                        except ValueError:
                            status = f"{tracker.backend} · 掌面几何不清楚，请调整手势"
                        else:
                            letter, confidence = candidates[0]
                            preview = pose_preview(features)
                    else:
                        gray = tracker.prepare(rgb, detection, alignment=settings.alignment,
                                               soften_background=settings.soften)
                        letter, confidence, candidates, pixels = model.predict_with_preview(gray)
                        preview = model_preview(pixels)

                now = monotonic()
                with self._condition:
                    if revision != self._revision or stop.is_set():
                        continue
                    accepted = not recording and self._recording is None and self._speller.observe(
                        letter, confidence, settings, now
                    )
                    if accepted:
                        self._locked_until = now + 0.22
                    locked = now < self._locked_until
                    hits = self._speller.hits
                draw_camera_hud(resized, detection, hits, settings.votes, locked, candidates)
                packet = jpeg_part(resized)
                with self._condition:
                    if revision == self._revision and not stop.is_set():
                        self._phase = "running"
                        self._status = status
                        self._letter, self._confidence, self._preview = letter, confidence, preview
                        self._candidates = tuple(candidates[:2])
                        self._publish_locked(packet)
        finally:
            try:
                if camera is not None:
                    camera.release()
            finally:
                if tracker is not None:
                    tracker.close()