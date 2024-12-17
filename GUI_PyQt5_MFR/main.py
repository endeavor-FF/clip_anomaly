import sys
import base64
import requests
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, \
    QMessageBox, QLineEdit, QComboBox, QTextEdit
from PyQt5.QtGui import QPixmap, QPainter, QColor, QBrush, QImage, QIcon
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
import cv2

LOCAL_IMAGE = './architecture.png'


class ImageProcessingThread(QThread):
    image_processed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, image_data):
        super().__init__()
        self.image_data = image_data

    def run(self):
        try:
            # 发送图像数据到远程服务器
            response = requests.post(
                'http://45.126.120.50:80/upload',  # 替换为实际的服务器地址
                files={'image': ('uploaded_image.jpg', self.image_data)},
                timeout=20000  # 设置超时时间
            )
            # print(self.image_data)
            response.raise_for_status()  # 如果请求失败，抛出异常

            # 获取处理后的图像数据
            processed_image_data = response.json()
            img_data = processed_image_data['image'].split(',')[1]
            # dict
            if processed_image_data:
                self.image_processed.emit(img_data)
            else:
                self.error_occurred.emit("服务器返回的数据格式不正确")
        except requests.RequestException as e:
            self.error_occurred.emit(f"网络连接异常：{e}")
        except Exception as e:
            self.error_occurred.emit(f"处理图像时发生错误: {e}")


class NEUDefectDetection(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.is_connected = False

    def initUI(self):
        # 设置窗口标题和大小
        self.setWindowTitle('NEU 多模态缺陷检测可视化V1.0')
        self.setGeometry(100, 100, 1000, 800)
        self.setWindowIcon(QIcon('./neu.svg.png'))

        main_layout = QVBoxLayout()
        title_layout = QHBoxLayout()
        # logo
        pixmap = QPixmap('./neu.svg.png')
        self.image_label = QLabel(self)
        self.image_label.setPixmap(pixmap)
        self.image_label.setFixedSize(50, 50)
        self.image_label.setScaledContents(True)  # 使图片自适应标签大小

        title_layout.addWidget(self.image_label)

        # 添加标题标签
        title_label = QLabel('NEU 多模态工业缺陷检测软件', self)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        title_layout.addWidget(title_label)
        title_layout.setAlignment(Qt.AlignCenter)
        main_layout.addLayout(title_layout)

        # 创建上方水平布局用于放置两个图像显示区域
        top_images_layout = QHBoxLayout()

        self.local_image_label = QLabel(self)
        self.local_image_label.setAlignment(Qt.AlignCenter)
        self.local_image_label.setText("本地图像将显示在这里")
        self.local_image_label.setStyleSheet("border: 2px solid #cccccc; min-width: 600px; min-height: 400px;")
        top_images_layout.addWidget(self.local_image_label)

        self.upload_label = QLabel(self)
        self.upload_label.setAlignment(Qt.AlignCenter)
        self.upload_label.setText("上传图像")
        self.upload_label.setStyleSheet("border: 2px solid #cccccc; min-width: 400px; min-height: 400px;")
        top_images_layout.addWidget(self.upload_label)

        self.local_image_label.setPixmap(
            QPixmap(LOCAL_IMAGE).scaled(400, 350, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))

        # 将上方图像布局添加到主布局
        main_layout.addLayout(top_images_layout)

        bottom_layout = QHBoxLayout()
        # 下方控件：显示处理后的图像

        text_layout = QHBoxLayout()

        # 创建标签和输入框
        self.label = QLabel('远程计算服务:')
        self.line_edit = QLineEdit()
        self.line_edit.setText('45.126.120.50')
        bottom_left_layout = QVBoxLayout()
        # 将标签和输入框添加到布局中
        text_layout.addWidget(self.label)
        text_layout.addWidget(self.line_edit)
        text_layout.setAlignment(Qt.AlignTop)
        layout_select = QHBoxLayout()

        # 创建标签
        self.label = QLabel('请选择当前模型权重:')
        layout_select.addWidget(self.label)

        # 创建下拉选择框
        self.combo_box = QComboBox()
        self.combo_box.addItems(['pmt_2_ViT336_14', 'pmt_1_ViT336_12'])
        layout_select.addWidget(self.combo_box)
        # 上传图像按钮
        button_layout = QHBoxLayout()
        self.upload_button = QPushButton('上传图像', self)
        self.upload_button.clicked.connect(self.upload_image)
        button_layout.addWidget(self.upload_button)

        # 连接远程计算平台按钮
        self.connect_button = QPushButton('连接远程计算平台', self)
        self.connect_button.clicked.connect(self.toggle_connection)
        button_layout.addWidget(self.connect_button)
        button_layout.setAlignment(Qt.AlignBottom)

        self.log_text_edit = QTextEdit()
        self.log_text_edit.setReadOnly(True)  # 设置为只读

        bottom_left_layout.addLayout(text_layout)
        bottom_left_layout.addLayout(layout_select)
        bottom_left_layout.addWidget(self.log_text_edit)
        bottom_left_layout.addLayout(button_layout)
        bottom_left_layout.setAlignment(Qt.AlignTop)
        bottom_layout.addLayout(bottom_left_layout)

        self.result_label = QLabel(self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setText("检测结果")
        self.result_label.setStyleSheet("border: 2px solid #cccccc; min-width: 800px; min-height: 200px;")
        bottom_layout.addWidget(self.result_label)
        main_layout.addLayout(bottom_layout)

        # 设置主布局
        self.setLayout(main_layout)

    # import cv2
    def upload_image(self):
        self.upload_label.clear()
        self.upload_label.setText("上传图像")
        self.result_label.clear()
        self.result_label.setText("检测结果")
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "图像文件 (*.png *.jpg *.bmp)")

        if file_name:
            # 显示上传的图片
            self.log_text_edit.append(f"上传图片:{file_name}")
            pixmap = QPixmap(file_name)
            self.upload_label.setPixmap(
                pixmap.scaled(self.upload_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

            with open(file_name, "rb") as image_file:
                image = cv2.imread(file_name)
                _, encoded_image = cv2.imencode('.jpg', image)
                image_bytes = encoded_image.tobytes()

            # 创建并启动图像处理线程
            self.log_text_edit.append(f"编码上传")
            self.processing_thread = ImageProcessingThread(image_bytes)
            self.processing_thread.image_processed.connect(self.display_processed_image)
            self.processing_thread.error_occurred.connect(self.show_error_message)
            self.processing_thread.start()

            # 禁用上传按钮，防止重复上传
            self.upload_button.setEnabled(False)

    def display_processed_image(self, image_data):
        print('解码')
        self.log_text_edit.append(f"检测完成 解码显示")

        img_bytes = base64.b64decode(image_data)

        # 将字节数据转换为 QImage
        image = QImage.fromData(img_bytes)

        # 将 QImage 转换为 QPixmap
        pixmap = QPixmap.fromImage(image)

        # pixmap = QPixmap()
        # pixmap.loadFromData(image_bytes)
        self.result_label.setPixmap(
            pixmap.scaled(self.result_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # 重新启用上传按钮
        self.upload_button.setEnabled(True)

    def show_error_message(self, message):
        QMessageBox.critical(self, "错误", message)

        # 重新启用上传按钮
        self.upload_button.setEnabled(True)

    def toggle_connection(self):
        if not self.is_connected:
            self.connect_to_server()
        else:
            self.disconnect_from_server()

    def connect_to_server(self):
        # Implement your server connection logic here
        # For demonstration, we'll just simulate a successful connection
        self.log_text_edit.append(f"连接:{self.line_edit.text()}")
        self.is_connected = True
        self.connect_button.setText('断开远程计算平台')

    def disconnect_from_server(self):
        # Implement your server disconnection logic here
        self.is_connected = False
        self.connect_button.setText('连接远程计算平台')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = NEUDefectDetection()
    ex.show()
    sys.exit(app.exec_())
