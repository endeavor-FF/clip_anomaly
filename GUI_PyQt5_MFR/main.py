import sys
import base64
import requests
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, \
    QMessageBox
from PyQt5.QtGui import QPixmap, QPainter, QColor, QBrush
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
                timeout=300  # 设置超时时间
            )
            print(self.image_data)
            response.raise_for_status()  # 如果请求失败，抛出异常

            # 获取处理后的图像数据
            processed_image_data = response.json().get('processed_image')

            if processed_image_data:
                self.image_processed.emit(processed_image_data)
            else:
                self.error_occurred.emit("服务器返回的数据格式不正确")
        except requests.RequestException as e:
            self.error_occurred.emit(f"网络请求错误: {str(e)}")
        except Exception as e:
            self.error_occurred.emit(f"处理图像时发生错误: {str(e)}")


class BreathingLight(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(20, 20)
        self.color = QColor(255, 0, 0)  # Start with red color
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.toggle_light)
        self.is_on = False
        self.start_blinking()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if self.is_on:
            painter.setBrush(QBrush(self.color))
        else:
            painter.setBrush(QBrush(Qt.black))
        painter.drawEllipse(self.rect())

    def setColor(self, color):
        self.color = color
        self.update()

    def toggle_light(self):
        self.is_on = not self.is_on
        self.update()

    def start_blinking(self):
        self.timer.start(10)  # 50Hz = 20ms period, so 10ms on and 10ms off

    def stop_blinking(self):
        self.timer.stop()
        self.is_on = False
        self.update()


class NEUDefectDetection(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.is_connected = False
        self.heartbeat_timer = QTimer(self)
        self.heartbeat_timer.timeout.connect(self.send_heartbeat)
        self.breathing_light.setColor(QColor(255, 0, 0))  # Start with red color
        self.breathing_light.start_blinking()

    def initUI(self):
        # 设置窗口标题和大小
        self.setWindowTitle('NEU 多模态缺陷检测可视化')
        self.setGeometry(100, 100, 1000, 800)

        # 创建主布局
        main_layout = QVBoxLayout()

        # 添加标题标签
        title_label = QLabel('NEU 多模态缺陷检测', self)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        main_layout.addWidget(title_label)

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
            QPixmap(LOCAL_IMAGE).scaled(310, 310, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))

        # 将上方图像布局添加到主布局
        main_layout.addLayout(top_images_layout)

        # 下方控件：显示处理后的图像
        self.result_label = QLabel(self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setText("处理后的图像将显示在这里")
        self.result_label.setStyleSheet("border: 2px solid #cccccc; min-width: 800px; min-height: 200px;")
        main_layout.addWidget(self.result_label)

        # 添加间距
        spacer = QWidget()
        spacer.setFixedHeight(20)
        main_layout.addWidget(spacer)

        # 创建按钮布局
        button_layout = QHBoxLayout()

        # 上传图像按钮
        self.upload_button = QPushButton('上传图像', self)
        self.upload_button.clicked.connect(self.upload_image)
        button_layout.addWidget(self.upload_button)

        # 连接远程计算平台按钮
        self.connect_button = QPushButton('连接远程计算平台', self)
        self.connect_button.clicked.connect(self.toggle_connection)
        button_layout.addWidget(self.connect_button)
        self.detection_button = QPushButton('检测当前图像', self)
        self.detection_button.clicked.connect(self.toggle_connection)
        button_layout.addWidget(self.detection_button)
        # 将按钮布局添加到主布局
        main_layout.addLayout(button_layout)

        # 添加呼吸灯
        self.breathing_light = BreathingLight(self)
        main_layout.addWidget(self.breathing_light, alignment=Qt.AlignLeft | Qt.AlignBottom)

        # 设置主布局
        self.setLayout(main_layout)
# import cv2
    def upload_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "图像文件 (*.png *.jpg *.bmp)")
        if file_name:
            # 显示上传的图片
            pixmap = QPixmap(file_name)
            self.upload_label.setPixmap(
                pixmap.scaled(self.upload_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

            with open(file_name, "rb") as image_file:
                # image_data = base64.b64encode(image_file.read()).decode('utf-8')
                image = cv2.imread(file_name)
                _, encoded_image = cv2.imencode('.jpg', image)
                image_bytes = encoded_image.tobytes()

            # 创建并启动图像处理线程
            self.processing_thread = ImageProcessingThread(image_bytes)
            self.processing_thread.image_processed.connect(self.display_processed_image)
            self.processing_thread.error_occurred.connect(self.show_error_message)
            self.processing_thread.start()

            # 禁用上传按钮，防止重复上传
            self.upload_button.setEnabled(False)

    def display_processed_image(self, image_data):
        image_bytes = base64.b64decode(image_data)
        pixmap = QPixmap()
        pixmap.loadFromData(image_bytes)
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
        self.is_connected = True
        self.breathing_light.setColor(QColor(0, 255, 0))  # Green light
        self.breathing_light.start_blinking()
        self.connect_button.setText('断开远程计算平台')
        self.heartbeat_timer.start(5000)  # Send heartbeat every 5 seconds

    def disconnect_from_server(self):
        # Implement your server disconnection logic here
        self.is_connected = False
        self.breathing_light.setColor(QColor(255, 0, 0))  # Red light
        self.breathing_light.start_blinking()
        self.connect_button.setText('连接远程计算平台')
        self.heartbeat_timer.stop()

    def send_heartbeat(self):
        # Implement your heartbeat sending logic here
        # For demonstration, we'll just print a message
        print("Sending heartbeat to server")
        # If the heartbeat fails, call self.disconnect_from_server()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = NEUDefectDetection()
    ex.show()
    sys.exit(app.exec_())
