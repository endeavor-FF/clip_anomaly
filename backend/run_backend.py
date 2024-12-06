from flask import Flask, request, jsonify
import logging
import base64
import os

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
    data = request.json.get('image')

    if not data:
        logger.warning("No image data provided")  # 如果没有数据，记录警告
        return jsonify({'error': 'No image data provided'}), 400

    # 检查数据格式
    if ',' not in data:
        logger.error("Invalid image data format")
        return jsonify({'error': 'Invalid image data format'}), 400

    # 解码 Base64 图片
    try:
        header, encoded = data.split(',', 1)
        img_data = base64.b64decode(encoded)
    except Exception as e:
        logger.error(f"Error decoding image: {e}")  # 记录错误
        return jsonify({'error': str(e)}), 400

    # 保存图片
    file_path = os.path.join(UPLOAD_FOLDER, 'uploaded_image.png')
    with open(file_path, 'wb') as f:
        f.write(img_data)

    logger.info(f"Image saved successfully at {file_path}")  # 记录成功保存消息
    return jsonify({'message': 'Image saved successfully', 'path': file_path}), 200

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)