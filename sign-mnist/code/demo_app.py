"""Sign-MNIST 的单图识别、实时拼写与实验指标演示台。"""

import argparse
import asyncio
import json
import webbrowser
from contextlib import asynccontextmanager
from functools import lru_cache
from inspect import signature
from pathlib import Path
from random import randrange
from threading import Thread
from time import monotonic, sleep

import cv2
import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

from dataset import LETTERS, csv_label_to_letter, load_csv
from camera_worker import RECORD_FRAMES, CameraSettings, CameraWorker
from demo_utils import SignRecognizer, image_to_rgb_gray, is_upscaled_sample, prepare_sign_photo
from landmark_model import LandmarkSamples, extract_features


ROOT = Path(__file__).resolve().parent
STYLE = """
.gradio-container { max-width: 1120px !important; margin-inline: auto; }
.model-input img { image-rendering: pixelated; object-fit: contain; }
.camera-preview-slot { min-height: 128px; }
#camera-video-feed { display: block; aspect-ratio: 4/3; max-height: min(60vh, 540px); object-fit: contain; background: #1b1e26; }
"""


LEGACY_CAMERA_POLL = """() => {
    async function refresh() {
        const sentence = document.querySelector("#camera-sentence textarea");
        const image = document.querySelector("#camera-model-preview img");
        const message = document.querySelector("#camera-state-summary");
        try {
            if (sentence && image && message) {
                const response = await fetch("/api/state", {cache: "no-store"});
                if (response.ok) {
                    const state = await response.json();
                    sentence.value = state.sentence;
                    if (state.preview) image.src = "data:image/png;base64," + state.preview;
                    else image.removeAttribute("src");
                    image.hidden = !state.preview;
                    const label = state.top_two.length ? " · " + state.top_two.map(
                        ([letter, score]) => letter + " " + Math.round(100 * score) + "%"
                    ).join(" | ") : "";
                    message.textContent = state.status + label;
                }
            }
        } finally {
            setTimeout(refresh, 250);
        }
    }
    refresh();
    return [];
}"""


def preview_markup(preview, kind="image"):
    label = "模型输入 · 21 个关键点" if kind == "landmarks" else "模型输入 · 28 × 28"
    source = f' src="data:image/png;base64,{preview}"' if preview else ' hidden'
    image = f'<img{source} alt="{label}" width="128" height="128" style="image-rendering:pixelated;">'
    return f'<strong>{label}</strong><div class="camera-preview-slot">{image}</div>'


def label_scores(predictions):
    scores = {letter: float(probability) for letter, probability in predictions}
    if not all(0.0 <= score <= 1.0 for score in scores.values()):
        raise ValueError("模型返回了无效的置信度，请检查模型权重。")
    return scores


def recognize_image(image, model_key, load_model, cnn_key, *, drawing=False):
    rgb, gray = image_to_rgb_gray(image)
    is_photo = not drawing and max(gray.shape) > 64 and not is_upscaled_sample(rgb, gray)
    if is_photo:
        gray, hand = prepare_sign_photo(rgb)
        if model_key == "landmark":
            model = load_model(model_key)
            features = extract_features(hand.aligned_pose())
            probabilities = model.probabilities(features)[0]
            indices = np.argsort(-probabilities, kind="stable")[:3]
            cropped = Image.fromarray(gray).resize((28, 28), Image.Resampling.BILINEAR)
            return cropped, label_scores((model.classes[index], probabilities[index]) for index in indices)

    cnn = load_model(cnn_key if model_key == "landmark" else model_key)
    _, _, top3, pixels = cnn.predict_with_preview(gray, allow_inversion=is_photo or drawing)
    return Image.fromarray(pixels), label_scores(top3)


@lru_cache(maxsize=1)
def read_test_samples(path, file_version):
    return load_csv(path)


def sample_test_image(path):
    try:
        samples, labels = read_test_samples(path, path.stat().st_mtime_ns)
    except FileNotFoundError as exc:
        raise gr.Error("找不到 data/sign_mnist_test.csv，请确认测试集已放入 data 目录。") from exc
    except (OSError, ValueError) as exc:
        raise gr.Error("测试集 CSV 无法读取，请检查文件格式。") from exc

    if len(labels) == 0:
        raise gr.Error("测试集 CSV 没有样本。")
    row = randrange(len(labels))
    return Image.fromarray(samples[row].squeeze(0)), csv_label_to_letter(labels[row])


def load_metrics(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        report = payload["report"]
        accuracy = float(payload["accuracy"])
        macro_f1 = float(report["macro avg"]["f1-score"])
        weighted_f1 = float(report["weighted avg"]["f1-score"])
        rows = [
            [letter, *(f"{float(report[letter][key]):.2%}" for key in ("precision", "recall", "f1-score"))]
            for letter in LETTERS
        ]
    except FileNotFoundError:
        return "暂无测试指标。运行评估脚本后，重新启动演示台即可查看。", []
    except (OSError, ValueError, KeyError, TypeError):
        return "无法读取测试指标，请检查 checkpoints/metrics.json 或重新评估。", []

    summary = (
        f"### 测试集总准确率 {accuracy:.2%}\n"
        f"**Macro F1** {macro_f1:.2%}　·　**Weighted F1** {weighted_f1:.2%}"
    )
    return summary, rows


def show_artifact(path, title, height):
    try:
        with Image.open(path) as source:
            image = source.copy()
    except OSError:
        gr.Markdown(f"**{title}**\n\n暂未找到可读取的图片 `{path.name}`。")
        return

    gr.Image(value=image, label=title, height=height, interactive=False)


def build_demo(worker, model_choices, default_model, image_cnn_key, root, style):
    png = {"format": "png"} if "format" in signature(gr.Image).parameters else {}

    def image_model_choices():
        return [(label, key) for label, key in model_choices
                if key != "landmark" or worker.model_paths[key].is_file()]

    def refresh_camera():
        state = worker.snapshot()
        status = state["status"]
        if state["top_two"]:
            candidates = " | ".join(f"{letter} {confidence:.0%}" for letter, confidence in state["top_two"])
            status += f" · {candidates}"
        return state["sentence"], preview_markup(state["preview"], state["preview_kind"]), status

    def configure_camera(model, alignment, soften, threshold, votes, repeat):
        try:
            worker.configure(CameraSettings(model, alignment, soften, float(threshold), int(votes), repeat))
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return refresh_camera()

    def start_camera(index, *settings):
        configure_camera(*settings)
        worker.start(int(index))
        return refresh_camera()

    def stop_camera():
        worker.stop(wait=False)
        return refresh_camera()

    def switch_camera(index):
        worker.change_index(int(index))
        return refresh_camera()

    def edit_sentence(operation):
        worker.edit(operation)
        return refresh_camera()

    def refresh_samples():
        try:
            return worker.sample_status()
        except (OSError, ValueError) as exc:
            return f"录制文件无法读取。{exc}", "请检查录制数据后再训练。", []

    def refresh_workbench():
        return (*refresh_camera(), *refresh_samples())

    def record_samples(label):
        try:
            worker.start_recording(label)
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        return refresh_samples()

    def delete_samples(label):
        try:
            worker.delete_samples(label)
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        return refresh_samples()

    def train_landmark_weights():
        try:
            worker.train_landmarks()
        except (OSError, RuntimeError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        return (gr.update(value="landmark"), *refresh_workbench(), gr.update(choices=image_model_choices()))

    def infer_image(image, model_key, *, drawing=False):
        return recognize_image(image, model_key, worker._model, image_cnn_key, drawing=drawing)

    def predict_upload(image, model_key):
        if image is None:
            gr.Warning("请先上传或粘贴一张图片。")
            return None, None, ""
        try:
            preview, top3 = infer_image(image, model_key)
        except (OSError, ValueError) as exc:
            gr.Warning(str(exc))
            return None, None, ""
        return preview, top3, ""

    def predict_drawing(drawing, model_key):
        composite = drawing.get("composite") if drawing else None
        if composite is None:
            raise gr.Error("请先在画板上绘制手势。")
        preview, top3 = infer_image(composite, model_key, drawing=True)
        return preview, top3, ""

    def predict_sample(model_key):
        image, letter = sample_test_image(root / "data" / "sign_mnist_test.csv")
        preview, top3 = infer_image(image, model_key)
        return image, preview, top3, letter

    summary, rows = load_metrics(root / "checkpoints" / "metrics.json")
    with gr.Blocks(title="Sign-MNIST 演示台", analytics_enabled=False, **style) as demo:
        gr.Markdown("# Sign-MNIST 手语识别演示台")
        with gr.Tab("单图识别与测试集抽样"):
            with gr.Row():
                with gr.Column():
                    image_model = gr.Dropdown(image_model_choices(), value=image_cnn_key, label="单图识别模型")
                    with gr.Tab("上传或粘贴"):
                        image = gr.Image(sources=["upload", "clipboard"], type="pil", image_mode=None,
                                         label="手势图片", height=290, **png)
                        upload = gr.Button("识别图片", variant="primary")
                    with gr.Tab("画板"):
                        drawing = gr.ImageEditor(Image.new("RGBA", (280, 280), "white"),
                                                 sources=[], type="pil", label="绘制手势", height=290)
                        draw = gr.Button("识别画板", variant="primary")
                    sample = gr.Button("从测试集随机抽取一张")
                with gr.Column():
                    truth = gr.Textbox(label="测试样本真实字母", interactive=False,
                                      placeholder="抽样后显示")
                    preview = gr.Image(label="模型输入 · 28 × 28 灰度", height=180,
                                       elem_classes=["model-input"], interactive=False, **png)
                    prediction = gr.Label(label="前 3 名预测", num_top_classes=3)
                    gr.Markdown("关键点模型用手部姿态预测，灰度图供核对裁剪。测试集小图和画板使用 CNN。")
            image_outputs = [preview, prediction, truth]
            image_events = {"concurrency_id": "single_image", "concurrency_limit": 1}
            upload.click(predict_upload, [image, image_model], image_outputs,
                         api_name="predict_image", **image_events)
            draw.click(predict_drawing, [drawing, image_model], image_outputs,
                       api_name="predict_drawing", **image_events)
            sample.click(predict_sample, image_model, [image, *image_outputs],
                         api_name="sample_test", trigger_mode="always_last", **image_events)

        with gr.Tab("摄像头实时手语拼写"):
            gr.Markdown("开启本机摄像头并保持手势，直到进度条锁定。重复字母时可短暂停顿再摆回。")
            with gr.Row():
                index = gr.Dropdown([("摄像头 0", 0), ("摄像头 1", 1)], value=0, label="摄像头编号")
                start = gr.Button("开启摄像头", variant="primary")
                stop = gr.Button("停止摄像头")
            with gr.Row():
                with gr.Column(scale=3):
                    gr.HTML(
                        '<img id="camera-video-feed" src="/video_feed" alt="本机摄像头实时识别" '
                        'style="width:100%; border-radius:12px;">'
                    )
                with gr.Column(scale=1, min_width=255):
                    camera_preview = gr.HTML(preview_markup(None, "landmarks" if default_model == "landmark" else "image"),
                                             elem_id="camera-model-preview")
                    camera_info = gr.Markdown("摄像头未开启。", elem_id="camera-state-summary")
                    sentence = gr.Textbox(label="拼写结果", lines=2, interactive=False, elem_id="camera-sentence")
                    with gr.Row():
                        clear = gr.Button("清空句子")
                        backspace = gr.Button("删除最后一个字母（退格）")
                        space = gr.Button("添加空格")
            with gr.Row():
                weights = gr.Dropdown(model_choices, value=default_model, label="摄像头模型")
                alignment = gr.Dropdown(
                    [("自动对齐右手方向", "auto"), ("保持摄像头方向", "keep"), ("水平翻转", "flip")],
                    value="auto", label="图像 CNN 左右手矫正",
                )
                soften = gr.Checkbox(label="图像 CNN 弱化背景", value=False)
            with gr.Row():
                votes = gr.Slider(1, 10, value=4, step=1, label="最小确认票数")
                threshold = gr.Slider(0, 1, value=0.60, step=0.01, label="最低置信度")
                repeat = gr.Checkbox(label="短暂停顿后允许重复字母", value=True)


            controls = [weights, alignment, soften, threshold, votes, repeat]
            outputs = [sentence, camera_preview, camera_info]
            event_options = {"queue": False, "show_progress": "hidden", "api_name": False}
            start.click(start_camera, [index, *controls], outputs, **event_options)
            stop.click(stop_camera, outputs=outputs, **event_options)
            index.change(switch_camera, index, outputs, **event_options)
            for component in controls:
                component.change(configure_camera, controls, outputs, **event_options)
            clear.click(lambda: edit_sentence(lambda _: ""), outputs=outputs, **event_options)
            backspace.click(lambda: edit_sentence(lambda text: text[:-1]), outputs=outputs, **event_options)
            space.click(lambda: edit_sentence(lambda text: text + " "), outputs=outputs, **event_options)
            with gr.Accordion("录制手势与一键训练", open=True):
                gr.Markdown(f"每次采集 {RECORD_FRAMES} 个有效帧，约 3.5 秒。保持手势不变，缓慢小幅左右偏转手腕，并前后移动。再次录制同一字母会追加样本。")
                with gr.Row():
                    target_letter = gr.Dropdown(LETTERS, value=LETTERS[0], label="目标字母")
                    record = gr.Button(f"录制 / 继续追加当前字母 · {RECORD_FRAMES} 帧", variant="primary")
                initial_recording, initial_training, initial_counts = refresh_samples()
                recording_info = gr.Markdown(initial_recording)
                counts = gr.Dataframe(value=initial_counts, headers=["字母", "样本帧数"],
                                      datatype=["str", "number"], interactive=False, label="已录制样本")
                with gr.Row():
                    delete = gr.Button("删除当前选中字母样本")
                    clear_samples = gr.Button("清空全部录制样本", variant="stop")
                train_model = gr.Button("一键训练关键点模型", variant="primary")
                training_info = gr.Markdown(initial_training)
            sample_outputs = [recording_info, training_info, counts]
            record.click(record_samples, target_letter, sample_outputs, **event_options)
            delete.click(delete_samples, target_letter, sample_outputs, **event_options)
            clear_samples.click(lambda: delete_samples(None), outputs=sample_outputs, **event_options)
            train_model.click(train_landmark_weights, outputs=[weights, *outputs, *sample_outputs, image_model],
                              api_name=False, concurrency_limit=1, show_progress="minimal")
            if hasattr(gr, "Timer"):
                gr.Timer(0.25).tick(refresh_workbench, outputs=[*outputs, *sample_outputs],
                                    trigger_mode="always_last", **event_options)
            elif "every" in signature(demo.load).parameters:
                demo.load(refresh_workbench, outputs=[*outputs, *sample_outputs], every=0.25, api_name=False)
            else:
                demo.load(None, js=LEGACY_CAMERA_POLL, **event_options)

        with gr.Tab("实验指标与可视化看板"):
            with gr.Group():
                gr.Markdown(summary)
            gr.Dataframe(value=rows, headers=["字母", "Precision", "Recall", "F1"],
                         datatype=["str"] * 4, interactive=False, label="24 类分类指标")
            with gr.Row():
                with gr.Column():
                    show_artifact(root / "checkpoints" / "history.png", "训练曲线", 320)
                with gr.Column():
                    show_artifact(root / "checkpoints" / "confusion_matrix.png", "混淆矩阵", 320)
            show_artifact(root / "samples.png", "24 类样本网格", 390)
    return demo.queue(max_size=8)


def build_server(recognizer, root=ROOT, *, initial_weights=None, port=7860):
    model_paths = {
        "simple": (root / "checkpoints" / "simple_best.pt").resolve(),
        "deep": (root / "checkpoints" / "deep_best.pt").resolve(),
        "landmark": (root / "checkpoints" / "landmark_mlp.pt").resolve(),
    }
    model_choices = [
        ("关键点专属模型 · landmark_mlp.pt（抗背景干扰，推荐）", "landmark"),
        ("轻量 · simple_best.pt", "simple"),
        ("深层 · deep_best.pt", "deep"),
    ]
    initial_weights = Path(initial_weights or model_paths["simple"]).resolve()
    cnn_key = next((key for key in ("simple", "deep") if model_paths[key] == initial_weights), "custom")
    if cnn_key == "custom":
        model_paths["custom"] = initial_weights
        model_choices.append((f"启动权重 · {initial_weights.name}", "custom"))

    default_model = "landmark" if model_paths["landmark"].is_file() else cnn_key
    worker = CameraWorker(model_paths, cnn_key, recognizer, default_model=default_model,
                          samples=LandmarkSamples(root / "data" / "custom_landmarks.csv"))

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            await asyncio.to_thread(worker.stop)

    app = FastAPI(title="Sign-MNIST", lifespan=lifespan)

    @app.get("/video_feed")
    async def video_feed(request: Request):
        async def frames():
            previous_id = -1
            while not await request.is_disconnected():
                previous_id, packet = await asyncio.to_thread(worker.next_packet, previous_id)
                if packet:
                    yield packet

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/state")
    async def camera_state():
        return JSONResponse(worker.snapshot(), headers={"Cache-Control": "no-store"})

    style = {"theme": gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"), "css": STYLE}
    mount_params = signature(gr.mount_gradio_app).parameters
    mount_style = {key: value for key, value in style.items() if key in mount_params}
    blocks_style = {key: value for key, value in style.items() if key not in mount_style}
    image_cnn_key = "deep" if cnn_key == "simple" and model_paths["deep"].is_file() else cnn_key
    demo = build_demo(worker, model_choices, default_model, image_cnn_key, root, blocks_style)
    return gr.mount_gradio_app(app, demo, path="/", server_name="127.0.0.1", server_port=port, **mount_style)


def open_browser_when_ready(server, url):
    deadline = monotonic() + 20
    while not server.started and not server.should_exit and monotonic() < deadline:
        sleep(0.1)
    if server.started:
        webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description="启动 Sign-MNIST Web 演示台")
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/simple_best.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1 到 65535 之间。")

    weights = args.weights
    if not weights.is_absolute() and not weights.is_file():
        weights = ROOT / weights
    if not weights.is_file():
        parser.error(f"找不到模型权重 {weights}。请检查 --weights 或先训练模型。")

    if args.device == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    cv2.setNumThreads(1)
    recognizer = SignRecognizer(weights, device=args.device)
    app = build_server(recognizer, initial_weights=weights, port=args.port)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
                                           access_log=False, timeout_graceful_shutdown=3))
    url = f"http://127.0.0.1:{args.port}/"
    Thread(target=open_browser_when_ready, args=(server, url), daemon=True).start()
    server.run()
    if not server.started:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
