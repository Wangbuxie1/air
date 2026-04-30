"""
高级跑道检测Web应用
支持多文件上传、批量检测、实时预览、视频流实时检测
"""
from pathlib import Path
import uuid
import shutil
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import queue

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for, Response, stream_with_context
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "web_outputs"

# 图片检测模型（baseline）
IMAGE_MODEL_PATH = ROOT / "runs" / "exp1_baseline" / "weights" / "best.pt"
# 视频检测模型（airfnelei）
VIDEO_MODEL_PATH = r"e:/airfnelei/runs/yolov11_runway_detect_baseline/weights/best.pt"

HISTORY_FILE = ROOT / "web" / "history.json"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder=str(ROOT / "web" / "templates"), static_folder=str(ROOT / "web" / "static"))

# 加载两个模型
image_model = YOLO(str(IMAGE_MODEL_PATH))
video_model = YOLO(str(VIDEO_MODEL_PATH))

# 线程池用于并行处理
executor = ThreadPoolExecutor(max_workers=4)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}


def allowed_suffix(name: str) -> bool:
    suffix = Path(name).suffix.lower()
    return suffix in IMAGE_EXTS or suffix in VIDEO_EXTS


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def detect_single_image(input_path: Path, output_path: Path, conf: float = 0.25):
    """检测单张图片 - 使用图片专用模型，返回原图和结果图"""
    results = image_model.predict(source=str(input_path), conf=conf, save=False, verbose=False)
    plotted = results[0].plot()
    plotted = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
    Image.fromarray(plotted).save(output_path)
    
    # 同时保存原图到outputs目录用于对比
    original_output = output_path.parent / f"original_{output_path.name}"
    shutil.copy2(input_path, original_output)
    
    # 提取检测信息
    boxes = results[0].boxes
    detections = []
    if boxes is not None:
        for box in boxes:
            detections.append({
                "confidence": float(box.conf[0]),
                "class": int(box.cls[0]),
                "bbox": box.xyxy[0].tolist()
            })
    
    return {
        "detections": detections,
        "count": len(detections),
        "original_filename": f"original_{output_path.name}"
    }


def detect_single_video(input_path: Path, output_path: Path, conf: float = 0.25):
    """检测单个视频 - 使用视频专用模型"""
    results = video_model.predict(source=str(input_path), conf=conf, save=False, stream=True, verbose=False)
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_count = 0
    max_detections = 0
    
    try:
        for result in results:
            frame = result.plot()
            writer.write(frame)
            frame_count += 1
            
            if result.boxes is not None:
                max_detections = max(max_detections, len(result.boxes))
    finally:
        writer.release()
    
    return {
        "frames_processed": frame_count,
        "total_frames": total_frames,
        "max_detections": max_detections
    }


def generate_video_stream(input_path: Path, conf: float = 0.25):
    """
    生成视频实时检测流 - 使用视频专用模型
    使用MJPEG格式流式传输检测结果
    """
    cap = cv2.VideoCapture(str(input_path))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 对单帧进行检测
        results = video_model.predict(source=frame, conf=conf, save=False, verbose=False)
        
        # 绘制检测结果
        plotted = results[0].plot()
        
        # 编码为JPEG
        ret, buffer = cv2.imencode('.jpg', plotted)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        
        # 使用multipart格式发送帧
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()


def generate_video_stream_with_progress(input_path: Path, conf: float = 0.25):
    """
    生成视频实时检测流，包含进度信息 - 使用视频专用模型
    """
    cap = cv2.VideoCapture(str(input_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    current_frame = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_frame += 1
        progress = (current_frame / total_frames * 100) if total_frames > 0 else 0
        
        # 对单帧进行检测
        results = video_model.predict(source=frame, conf=conf, save=False, verbose=False)
        plotted = results[0].plot()
        
        # 添加进度信息到画面
        progress_text = f"Progress: {progress:.1f}% ({current_frame}/{total_frames})"
        cv2.putText(plotted, progress_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 添加检测数量
        det_count = len(results[0].boxes) if results[0].boxes else 0
        det_text = f"Detections: {det_count}"
        cv2.putText(plotted, det_text, (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 编码为JPEG
        ret, buffer = cv2.imencode('.jpg', plotted, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()


def save_to_history(results_list):
    """保存检测历史"""
    try:
        history = []
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
        
        for result in results_list:
            history.append({
                "timestamp": datetime.now().isoformat(),
                "filename": result["original_name"],
                "type": result["media_type"],
                "detections": result.get("detection_info", {})
            })
        
        # 只保留最近100条
        history = history[-100:]
        
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存历史记录失败: {e}")


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/detect")
def detect():
    """
    批量检测接口
    图片：直接处理返回结果
    视频：返回video_id，前端通过/video_feed/<id>获取实时流
    """
    files = request.files.getlist("files")
    
    if not files or len(files) == 0:
        return jsonify({"error": "请先选择图片或视频文件"}), 400
    
    # 验证所有文件
    invalid_files = [f.filename for f in files if not allowed_suffix(f.filename)]
    if invalid_files:
        return jsonify({
            "error": f"以下文件格式不支持: {', '.join(invalid_files)}"
        }), 400
    
    results_list = []
    conf = float(request.form.get("conf", 0.25))
    stream_mode = request.form.get("stream_mode", "true").lower() == "true"  # 默认使用流模式
    
    # 处理每个文件
    for file in files:
        file_id = uuid.uuid4().hex
        suffix = Path(file.filename).suffix.lower()
        input_path = UPLOAD_DIR / f"{file_id}{suffix}"
        file.save(input_path)
        
        try:
            if is_image(input_path):
                # 图片直接处理
                output_name = f"result_{file_id}{suffix}"
                output_path = OUTPUT_DIR / output_name
                detection_info = detect_single_image(input_path, output_path, conf)
                results_list.append({
                    "message": "检测完成",
                    "media_type": "image",
                    "result_url": url_for("serve_output", filename=output_name),
                    "original_url": url_for("serve_output", filename=detection_info.get("original_filename", "")),
                    "original_name": file.filename,
                    "detection_info": detection_info,
                    "supports_comparison": True
                })
            else:
                # 视频：保存信息，返回stream_url
                video_info = {
                    'id': file_id,
                    'path': str(input_path),
                    'filename': file.filename,
                    'conf': conf
                }
                info_file = UPLOAD_DIR / f"stream_{file_id}_info.json"
                with open(info_file, 'w') as f:
                    json.dump(video_info, f)
                
                if stream_mode:
                    # 流模式：返回stream_url，前端实时显示
                    results_list.append({
                        "message": "视频流准备就绪",
                        "media_type": "video_stream",
                        "stream_url": f"/video_feed/{file_id}",
                        "original_name": file.filename,
                        "video_id": file_id
                    })
                else:
                    # 非流模式：后台处理完整视频
                    output_name = f"result_{file_id}{suffix}"
                    output_path = OUTPUT_DIR / output_name
                    detection_info = detect_single_video(input_path, output_path, conf)
                    results_list.append({
                        "message": "检测完成",
                        "media_type": "video",
                        "result_url": url_for("serve_output", filename=output_name),
                        "original_name": file.filename,
                        "detection_info": detection_info
                    })
        except Exception as e:
            results_list.append({
                "error": f"处理失败: {str(e)}",
                "original_name": file.filename
            })
    
    # 保存历史记录
    save_to_history(results_list)
    
    return jsonify({
        "success": True,
        "total": len(files),
        "completed": len([r for r in results_list if "error" not in r]),
        "results": results_list
    })


@app.get("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


@app.post("/reset")
def reset_files():
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    UPLOAD_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    return jsonify({"message": "已清空历史文件"})


@app.get("/history")
def get_history():
    """获取检测历史"""
    try:
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
            return jsonify({"history": history[-20:]})  # 返回最近20条
        return jsonify({"history": []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/stats")
def get_stats():
    """获取统计信息"""
    try:
        # 统计输出目录中的文件
        output_files = list(OUTPUT_DIR.glob("*"))
        image_count = sum(1 for f in output_files if is_image(f))
        video_count = sum(1 for f in output_files if is_video(f))
        
        return jsonify({
            "total_processed": len(output_files),
            "images": image_count,
            "videos": video_count,
            "model": "YOLOv11 Runway Detection"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==================== 视频实时流检测 API ====================

@app.post("/detect_video_stream")
def detect_video_stream():
    """
    视频实时流检测
    上传视频文件，实时返回检测流
    """
    if 'video' not in request.files:
        return jsonify({"error": "请上传视频文件"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400
    
    if not is_video(Path(file.filename)):
        return jsonify({"error": "只支持视频文件格式"}), 400
    
    # 保存上传的视频
    file_id = uuid.uuid4().hex
    suffix = Path(file.filename).suffix.lower()
    input_path = UPLOAD_DIR / f"stream_{file_id}{suffix}"
    file.save(input_path)
    
    conf = float(request.form.get("conf", 0.25))
    show_progress = request.form.get("progress", "true").lower() == "true"
    
    # 返回MJPEG流
    if show_progress:
        generator = generate_video_stream_with_progress(input_path, conf)
    else:
        generator = generate_video_stream(input_path, conf)
    
    return Response(
        stream_with_context(generator),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.post("/detect_video_stream_start")
def detect_video_stream_start():
    """
    启动视频流检测，返回视频ID，后续通过/video_feed/<id>获取流
    """
    if 'video' not in request.files:
        return jsonify({"error": "请上传视频文件"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400
    
    if not is_video(Path(file.filename)):
        return jsonify({"error": "只支持视频文件格式"}), 400
    
    # 保存上传的视频
    file_id = uuid.uuid4().hex
    suffix = Path(file.filename).suffix.lower()
    input_path = UPLOAD_DIR / f"stream_{file_id}{suffix}"
    file.save(input_path)
    
    # 存储视频信息（用于后续流式读取）
    video_info = {
        'id': file_id,
        'path': str(input_path),
        'filename': file.filename,
        'conf': float(request.form.get("conf", 0.25))
    }
    
    # 保存到临时存储（实际应用中可以使用Redis等）
    info_file = UPLOAD_DIR / f"stream_{file_id}_info.json"
    with open(info_file, 'w') as f:
        json.dump(video_info, f)
    
    return jsonify({
        "success": True,
        "video_id": file_id,
        "stream_url": f"/video_feed/{file_id}",
        "message": "视频上传成功，请访问stream_url获取实时检测流"
    })


@app.get("/video_feed/<video_id>")
def video_feed(video_id: str):
    """
    获取视频实时检测流
    """
    # 读取视频信息
    info_file = UPLOAD_DIR / f"stream_{video_id}_info.json"
    if not info_file.exists():
        return jsonify({"error": "视频ID不存在或已过期"}), 404
    
    with open(info_file, 'r') as f:
        video_info = json.load(f)
    
    input_path = Path(video_info['path'])
    conf = video_info.get('conf', 0.25)
    
    if not input_path.exists():
        return jsonify({"error": "视频文件不存在"}), 404
    
    # 返回MJPEG流
    return Response(
        stream_with_context(generate_video_stream_with_progress(input_path, conf)),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.post("/detect_camera_stream")
def detect_camera_stream():
    """
    摄像头实时检测流
    通过RTSP/HTTP流地址进行实时检测
    """
    data = request.get_json()
    if not data or 'stream_url' not in data:
        return jsonify({"error": "请提供摄像头流地址stream_url"}), 400
    
    stream_url = data['stream_url']
    conf = float(data.get('conf', 0.25))
    
    def generate_camera_stream():
        cap = cv2.VideoCapture(stream_url)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                # 尝试重新连接
                cap.release()
                cap = cv2.VideoCapture(stream_url)
                continue
            
            # 对单帧进行检测 - 使用视频专用模型
            results = video_model.predict(source=frame, conf=conf, save=False, verbose=False)
            plotted = results[0].plot()
            
            # 添加时间戳
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(plotted, timestamp, (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 编码为JPEG
            ret, buffer = cv2.imencode('.jpg', plotted, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if not ret:
                continue
                
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        cap.release()
    
    return Response(
        stream_with_context(generate_camera_stream()),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
