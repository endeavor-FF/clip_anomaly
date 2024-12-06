from flask import Flask, request, jsonify
import base64
import os

app = Flask(__name__)

# 定义保存图片的目录
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/upload', methods=['POST'])
def upload_image():
    print('请求来到')
    data = request.json.get('image')
    
    if not data:
        return jsonify({'error': 'No image data provided'}), 400

    # 解码 Base64 图片
    try:
        header, encoded = data.split(',', 1)
        img_data = base64.b64decode(encoded)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    # 保存图片
    file_path = os.path.join(UPLOAD_FOLDER, 'uploaded_image.png')
    with open(file_path, 'wb') as f:
        f.write(img_data)

    return jsonify({'message': 'Image saved successfully', 'path': file_path}), 200

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)