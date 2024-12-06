from flask import Flask, request, jsonify
import logging
import base64
import os
import cv2,time
from single_image_infer import single_image_test
app = Flask(__name__)

# 设置日志记录
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 定义保存图片的目录
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/upload', methods=['POST'])
def upload_image():
    logger.info("Received request to /upload")  # 日志记录请求到达
    # 检查请求是否包含文件
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    # 获取文件
    file = request.files['image']

    # 确保文件是有效的
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # 保存文件
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)
    start_time = time.time()
    logger.info('开始调用')
    img = single_image_test(file_path)
    end_time = time.time()
    
    # 计算处理时间
    processing_time = end_time - start_time
    logger.info(f"处理时间： {processing_time:.2f} seconds")

    _, buffer = cv2.imencode('.jpg', img)
    logger.info("处理完成正在返回")  # 日志记录请求到达

    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'message': 'Image processed successfully',
        'image': f"data:image/jpeg;base64,{img_base64}",
        'processing_time': f"{processing_time:.2f} seconds"  # 返回处理时间
    }), 200

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)