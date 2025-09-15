import sys, cv2, time, queue, numpy as np, sounddevice as sd
from PyQt5.QtWidgets import (
    QApplication,
    QLabel,
    QVBoxLayout,
    QWidget,
    QPushButton,
    QSlider,
    QTabWidget,
    QSpinBox,
    QSplitter,
    QToolBar,
    QAction,
    QListWidget,
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from scipy.signal import savgol_filter


class EggSexingResearchApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Egg Sexing Research Workstation")
        self.setGeometry(50, 50, 1700, 950)

        # --- State ---
        self.cap = cv2.VideoCapture(0)
        self.zoom_level = 1.0
        self.audio_queue = queue.Queue()
        self.audio_data = np.zeros(1024)
        self.scatter_x, self.scatter_y = [], []

        # Raman data storage
        self.raman_x = np.linspace(100, 3500, 500)
        self.raman_y = np.zeros_like(self.raman_x)
        self.spectra = {}  # dict: name -> y-values

        # --- Timers ---
        self.snapshot_timer = QTimer()
        self.snapshot_timer.timeout.connect(self.take_snapshot)

        self.preview_timer = QTimer()
        self.preview_timer.timeout.connect(self.update_preview)
        self.preview_timer.start(100)

        self.heartbeat_timer = QTimer()
        self.heartbeat_timer.timeout.connect(self.simulate_heartbeat)

        self.raman_timer = QTimer()
        self.raman_timer.timeout.connect(self.simulate_raman)

        # --- Tabs ---
        self.tabs = QTabWidget()
        self.tab_live, self.tab_prediction, self.tab_analysis = (
            QWidget(),
            QWidget(),
            QWidget(),
        )
        self.tab_raman, self.tab_settings = QWidget(), QWidget()

        self.tabs.addTab(self.tab_live, "Live Monitoring")
        self.tabs.addTab(self.tab_prediction, "AI Predictions")
        self.tabs.addTab(self.tab_analysis, "Egg Analysis")
        self.tabs.addTab(self.tab_raman, "Raman Spectrum")
        self.tabs.addTab(self.tab_settings, "Settings")

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.tabs)
        self.setLayout(main_layout)

        # --- Live Monitoring Tab ---
        live_layout = QVBoxLayout()
        self.webcam_label = QLabel("Webcam Feed")
        live_layout.addWidget(self.webcam_label)

        self.fig1, self.ax1 = plt.subplots()
        self.canvas1 = FigureCanvas(self.fig1)
        live_layout.addWidget(self.canvas1)

        self.start_btn = QPushButton("Start Monitoring")
        self.start_btn.clicked.connect(self.start_monitoring)
        live_layout.addWidget(self.start_btn)
        self.tab_live.setLayout(live_layout)

        # --- Prediction Tab ---
        pred_layout = QVBoxLayout()
        self.pred_label = QLabel("Prediction Feed with Dots")
        pred_layout.addWidget(self.pred_label)

        self.fig_pred, self.ax_pred = plt.subplots()
        self.canvas_pred = FigureCanvas(self.fig_pred)
        pred_layout.addWidget(QLabel("Prediction Scatter Plot"))
        pred_layout.addWidget(self.canvas_pred)
        self.tab_prediction.setLayout(pred_layout)

        # --- Analysis Tab ---
        analysis_layout = QVBoxLayout()
        self.fig2, self.ax2 = plt.subplots()
        self.canvas2 = FigureCanvas(self.fig2)
        analysis_layout.addWidget(QLabel("Simulated Egg Heartbeat"))
        analysis_layout.addWidget(self.canvas2)
        self.tab_analysis.setLayout(analysis_layout)

        # --- Raman Tab ---
        raman_layout = QVBoxLayout()
        self.toolbar_raman = QToolBar("Raman Tools")
        baseline_act, smoothing_act, noise_act, save_act = (
            QAction("Baseline", self),
            QAction("Smooth", self),
            QAction("Denoise", self),
            QAction("Save Spectrum", self),
        )
        self.toolbar_raman.addAction(baseline_act)
        self.toolbar_raman.addAction(smoothing_act)
        self.toolbar_raman.addAction(noise_act)
        self.toolbar_raman.addAction(save_act)

        baseline_act.triggered.connect(self.apply_baseline_correction)
        smoothing_act.triggered.connect(self.apply_smoothing)
        noise_act.triggered.connect(self.apply_noise_filter)
        save_act.triggered.connect(self.save_current_spectrum)

        self.dataset_list, self.meta_info = QListWidget(), QLabel("No dataset selected")
        self.dataset_list.itemClicked.connect(self.plot_selected_spectrum)

        left_panel = QWidget()
        lp_layout = QVBoxLayout()
        lp_layout.addWidget(QLabel("Spectra Datasets"))
        lp_layout.addWidget(self.dataset_list)
        lp_layout.addWidget(QLabel("Metadata"))
        lp_layout.addWidget(self.meta_info)
        left_panel.setLayout(lp_layout)

        self.fig_raman, self.ax_raman = plt.subplots()
        self.canvas_raman = FigureCanvas(self.fig_raman)
        right_panel = QWidget()
        rp_layout = QVBoxLayout()
        rp_layout.addWidget(self.toolbar_raman)
        rp_layout.addWidget(self.canvas_raman)
        right_panel.setLayout(rp_layout)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        raman_layout.addWidget(splitter)
        self.tab_raman.setLayout(raman_layout)

        # --- Settings Tab ---
        settings_layout = QVBoxLayout()
        settings_layout.addWidget(QLabel("Zoom Level"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(1, 5)
        self.zoom_slider.setValue(1)
        self.zoom_slider.valueChanged.connect(self.set_zoom)
        settings_layout.addWidget(self.zoom_slider)

        settings_layout.addWidget(QLabel("Snapshot Interval (sec)"))
        self.interval_box = QSpinBox()
        self.interval_box.setRange(5, 60)
        self.interval_box.setValue(10)
        settings_layout.addWidget(self.interval_box)
        self.tab_settings.setLayout(settings_layout)

    # -----------------------
    # Main functions
    # -----------------------
    def set_zoom(self, value):
        self.zoom_level = value

    def start_monitoring(self):
        self.snapshot_timer.start(self.interval_box.value() * 1000)
        self.heartbeat_timer.start(2000)
        self.raman_timer.start(6000)
        self.start_audio_stream()

    def take_snapshot(self):
        ret, frame = self.cap.read()
        if ret:
            filename = f"snapshot_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            self.dataset_list.addItem(filename)
            self.meta_info.setText(f"Saved {filename} (zoom {self.zoom_level})")

    def update_preview(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        h, w, _ = frame.shape
        cx, cy, new_w, new_h = (
            w // 2,
            h // 2,
            int(w / self.zoom_level),
            int(h / self.zoom_level),
        )
        x1, y1, x2, y2 = (
            cx - new_w // 2,
            cy - new_h // 2,
            cx + new_w // 2,
            cy + new_h // 2,
        )
        cropped = frame[y1:y2, x1:x2]
        frame_zoomed = cv2.resize(cropped, (w, h))

        frame_rgb = cv2.cvtColor(frame_zoomed, cv2.COLOR_BGR2RGB)
        qimg = QImage(frame_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self.webcam_label.setPixmap(QPixmap.fromImage(qimg))

        frame_pred, label, p_female, p_male = self.predict_frame(frame_zoomed)
        frame_rgb2 = cv2.cvtColor(frame_pred, cv2.COLOR_BGR2RGB)
        qimg2 = QImage(frame_rgb2.data, w, h, 3 * w, QImage.Format_RGB888)
        self.pred_label.setPixmap(QPixmap.fromImage(qimg2))

        self.scatter_x.append(p_female)
        self.scatter_y.append(p_male)
        self.ax_pred.clear()
        self.ax_pred.scatter(self.scatter_x, self.scatter_y, c="blue")
        self.ax_pred.set_xlabel("Female Probability")
        self.ax_pred.set_ylabel("Male Probability")
        self.ax_pred.set_title("AI Prediction Scatter")
        self.canvas_pred.draw()

    # -----------------------
    # Audio
    # -----------------------
    def start_audio_stream(self):
        def callback(indata, frames, time_, status):
            if status:
                print(status)
            self.audio_queue.put(indata[:, 0].copy())

        self.stream = sd.InputStream(
            callback=callback, channels=1, samplerate=44100, blocksize=1024
        )
        self.stream.start()
        self.audio_timer = QTimer()
        self.audio_timer.timeout.connect(self.plot_audio)
        self.audio_timer.start(100)

    def plot_audio(self):
        if not self.audio_queue.empty():
            self.audio_data = self.audio_queue.get()
            self.ax1.clear()
            self.ax1.plot(self.audio_data, color="blue")
            self.ax1.set_ylim([-1, 1])
            self.ax1.set_title("Live Audio Waveform")
            self.canvas1.draw()

    # -----------------------
    # Heartbeat & Raman
    # -----------------------
    def simulate_heartbeat(self):
        t = np.linspace(0, 1, 500)
        heartbeat = 0.1 * np.sin(2 * np.pi * 5 * t) * np.exp(-5 * t)
        noise = np.random.normal(0, 0.01, 500)
        self.ax2.clear()
        self.ax2.plot(heartbeat + noise, color="red")
        self.ax2.set_title("Simulated Egg Heartbeat")
        self.canvas2.draw()

    def simulate_raman(self):
        y = np.exp(-(((self.raman_x - 1500) / 100) ** 2)) + 0.5 * np.exp(
            -(((self.raman_x - 2800) / 200) ** 2)
        )
        y += np.random.normal(0, 0.05, size=y.shape)
        self.raman_y = y
        self.ax_raman.clear()

        # Overlay all spectra
        for i, (name, spec) in enumerate(self.spectra.items()):
            self.ax_raman.plot(self.raman_x, spec, label=name)

        # Plot the current live spectrum
        self.ax_raman.plot(self.raman_x, y, color="purple", label="Current")
        self.ax_raman.set_title("Simulated Raman Spectrum (Overlay Mode)")
        self.ax_raman.set_xlabel("Raman Shift (cm⁻¹)")
        self.ax_raman.set_ylabel("Intensity")
        self.ax_raman.legend()
        self.canvas_raman.draw()

    def save_current_spectrum(self):
        if self.raman_y is None:
            return
        name = f"Spectrum_{int(time.time())}"
        self.spectra[name] = self.raman_y.copy()
        self.dataset_list.addItem(name)
        self.meta_info.setText(f"Saved {name} (500 points)")

    def plot_selected_spectrum(self, item):
        name = item.text()
        if name in self.spectra:
            self.ax_raman.clear()
            for n, spec in self.spectra.items():
                self.ax_raman.plot(self.raman_x, spec, label=n)
            self.ax_raman.plot(
                self.raman_x,
                self.raman_y,
                color="purple",
                linestyle="--",
                label="Current",
            )
            self.ax_raman.set_title(f"Overlay Spectra (Selected: {name})")
            self.ax_raman.legend()
            self.canvas_raman.draw()
            self.meta_info.setText(
                f"{name}: stored spectrum with {len(self.raman_x)} points"
            )

    def apply_baseline_correction(self):
        if self.raman_y is None:
            return
        baseline = np.min(self.raman_y)
        self.raman_y -= baseline
        self.simulate_raman()

    def apply_smoothing(self):
        if self.raman_y is None:
            return
        self.raman_y = savgol_filter(self.raman_y, 21, 3)
        self.simulate_raman()

    def apply_noise_filter(self):
        if self.raman_y is None:
            return
        self.raman_y = np.convolve(self.raman_y, np.ones(5) / 5, mode="same")
        self.simulate_raman()

    # -----------------------
    # AI Prediction
    # -----------------------
    def predict_frame(self, frame):
        prob_female = np.random.rand()
        prob_male = 1 - prob_female
        label = "Female" if prob_female > prob_male else "Male"
        h, w, _ = frame.shape
        color = (0, 255, 0) if label == "Female" else (255, 0, 0)
        cv2.circle(frame, (w // 2, h // 2), 15, color, -1)
        cv2.putText(
            frame,
            f"{label} ({prob_female:.2f}/{prob_male:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
        )
        return frame, label, prob_female, prob_male

    # -----------------------
    # Cleanup
    # -----------------------
    def closeEvent(self, event):
        print("Closing...")
        try:
            self.snapshot_timer.stop()
            self.preview_timer.stop()
            self.heartbeat_timer.stop()
            self.raman_timer.stop()
            if hasattr(self, "audio_timer"):
                self.audio_timer.stop()
            if hasattr(self, "stream"):
                self.stream.stop()
                self.stream.close()
            if self.cap.isOpened():
                self.cap.release()
        except Exception as e:
            print("Cleanup error:", e)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = EggSexingResearchApp()
    win.show()
    sys.exit(app.exec_())
