import sys
import pandas as pd
import numpy as np
import io
import joblib
import os
from sklearn.model_selection import train_test_split
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QComboBox, QLabel, QSpinBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit,
    QMessageBox, QListWidget, QAbstractItemView, QGroupBox, QProgressBar
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ===============================
# IMPORTS DA LÓGICA EXISTENTE
# ===============================
from data_handler import (
    load_data,
    separate_features_target,
    identify_problem_type,
    split_data,
    create_sequences
)

from pipeline_builder import (
    build_pipeline,
    MODEL_MAP,
    SCALER_OPTIONS,
    SAMPLER_OPTIONS
)

from experiment_runner import (
    evaluate_model,
    generate_plots,
    save_pipeline_to_buffer,
    run_lstm_experiment
)

from reporter import generate_report

# ===============================
# IMPORTS LSTM
# ===============================
from models import lstm_models

# ===============================
# MAPA DE MODELOS LSTM
# ===============================
LSTM_MODELS = {
    "LSTM Simples": "lstm_simple",
    "LSTM Empilhada": "lstm_stacked",
    "LSTM Bidirecional": "lstm_bidirectional",
    "LSTM Atenção": "lstm_attention"
}


# ======================================================
# WORKER THREAD 
# ======================================================
class MLWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, df, target_column, problem_type, selected_models, params):
        super().__init__()
        self.df = df
        self.target_column = target_column
        self.problem_type = problem_type
        self.selected_models = selected_models
        self.params = params

    def run(self):
        try:
            all_results = {}

            self.progress.emit("Preparando dados...")

            X, y = separate_features_target(self.df, self.target_column)
            X_train, X_test, y_train, y_test = split_data(
                X, y,
                self.params["test_size"],
                self.params["seed"],
                self.problem_type
            )

            for model_name in self.selected_models:

                # =================================================
                # 🔵 FLUXO LSTM
                # =================================================
                if model_name in LSTM_MODELS:
                    self.progress.emit(f"Treinando {model_name} (LSTM temporal)...")

                    drop_cols = [
                        self.target_column,
                        "subject_id",
                        "stay_id",
                        "janela_index",
                        "inicio_janela",
                        "charttime_representativo"
                    ]

                    stay_ids = self.df["stay_id"].unique()
                    train_ids, test_ids = train_test_split(
                        stay_ids,
                        test_size=self.params["test_size"],
                        random_state=self.params["seed"]
                    )

                    df_train = self.df[self.df["stay_id"].isin(train_ids)]
                    df_test  = self.df[self.df["stay_id"].isin(test_ids)]

                    X_train_lstm = df_train.drop(columns=drop_cols, errors="ignore")
                    y_train_lstm = df_train[self.target_column]

                    X_test_lstm = df_test.drop(columns=drop_cols, errors="ignore")
                    y_test_lstm = df_test[self.target_column]

                    X_train_seq, y_train_seq = create_sequences(
                        X_train_lstm, y_train_lstm, window_size=10
                    )
                    X_test_seq, y_test_seq = create_sequences(
                        X_test_lstm, y_test_lstm, window_size=10
                    )

                    model_fn = getattr(
                        lstm_models,
                        LSTM_MODELS[model_name]
                    )

                    res = run_lstm_experiment(
                        model_fn,
                        X_train_seq,
                        y_train_seq,
                        X_test_seq,
                        y_test_seq
                    )

                    # 🚨 NÃO GERAR GRÁFICOS AQUI
                    all_results[model_name] = {
                        "metrics": res["metrics"],
                        "pipeline": None,
                        "y_test": y_test_seq,
                        "y_pred": res["y_pred"],
                        "y_score": res["y_score"]
                    }

                    continue

                # =================================================
                # 🟢 FLUXO MODELOS CLÁSSICOS
                # =================================================
                self.progress.emit(f"Treinando {model_name} (modelo clássico)...")

                pipeline = build_pipeline(
                    self.params["scaler"],
                    self.params["sampler"],
                    model_name,
                    self.problem_type,
                    self.params["seed"]
                )

                res = evaluate_model(
                    pipeline,
                    X_train, y_train,
                    X_test, y_test,
                    self.problem_type
                )

                # 🚨 NÃO GERAR GRÁFICOS AQUI
                all_results[model_name] = {
                    "metrics": res["metrics"],
                    "pipeline": res["pipeline"],
                    "y_test": y_test,
                    "y_pred": res["y_pred"],
                    "y_score": res["y_score"]
                }

            self.finished.emit(all_results)

        except Exception as e:
            self.error.emit(str(e))

# ======================================================
# JANELA PRINCIPAL
# ======================================================
class MLApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Reprodutível Desktop v3")
        self.setGeometry(100, 100, 1200, 850)

        self.df = None
        self.target_column = None
        self.problem_type = None
        self.current_filename = ""

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ===============================
        # SIDEBAR
        # ===============================
        sidebar = QWidget()
        sidebar.setFixedWidth(320)
        sidebar_layout = QVBoxLayout(sidebar)

        group_data = QGroupBox("1. Dados")
        data_layout = QVBoxLayout()

        self.btn_load = QPushButton("Carregar Arquivo")
        self.btn_load.clicked.connect(self.load_file)

        self.lbl_file = QLabel("Nenhum arquivo carregado")
        self.combo_target = QComboBox()
        self.combo_target.currentIndexChanged.connect(self.target_changed)

        data_layout.addWidget(self.btn_load)
        data_layout.addWidget(self.lbl_file)
        data_layout.addWidget(QLabel("Variável Target:"))
        data_layout.addWidget(self.combo_target)

        group_data.setLayout(data_layout)

        group_models = QGroupBox("3. Modelos (Máx 3)")
        models_layout = QVBoxLayout()
        self.list_models = QListWidget()
        self.list_models.setSelectionMode(
            QAbstractItemView.SelectionMode.MultiSelection
        )
        models_layout.addWidget(self.list_models)
        group_models.setLayout(models_layout)

        self.lbl_status = QLabel("Pronto")
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)

        self.btn_run = QPushButton("Executar Experimento")
        self.btn_run.clicked.connect(self.run_experiment)

        sidebar_layout.addWidget(group_data)
        sidebar_layout.addWidget(group_models)
        sidebar_layout.addWidget(self.lbl_status)
        sidebar_layout.addWidget(self.progress_bar)
        sidebar_layout.addWidget(self.btn_run)
        sidebar_layout.addStretch()

        self.tabs = QTabWidget()
        self.tabs.addTab(QWidget(), "Início")

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.tabs)

    def load_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Abrir Dados", "", "Dados (*.csv *.parquet)"
        )
        if file_path:
            self.df = load_data(file_path)
            self.current_filename = os.path.basename(file_path)
            self.lbl_file.setText(self.current_filename)
            self.combo_target.clear()
            self.combo_target.addItems(self.df.columns.tolist())

    def target_changed(self):
        target = self.combo_target.currentText()
        if target:
            self.target_column = target
            self.problem_type = identify_problem_type(self.df[target])
            self.list_models.clear()

            self.list_models.addItems(
                MODEL_MAP.get(self.problem_type, [])
            )

            if self.problem_type == "Classification":
                self.list_models.addItems(LSTM_MODELS.keys())

    def run_experiment(self):
        selected = [i.text() for i in self.list_models.selectedItems()]
        if not selected or len(selected) > 3:
            QMessageBox.warning(self, "Aviso", "Selecione até 3 modelos.")
            return

        params = {
            "test_size": 0.2,
            "seed": 42,
            "scaler": "StandardScaler",
            "sampler": "None",
            "filename": self.current_filename
        }

        self.worker = MLWorker(
            self.df,
            self.target_column,
            self.problem_type,
            selected,
            params
        )

        self.worker.progress.connect(self.lbl_status.setText)
        self.worker.finished.connect(self.display_results)
        self.worker.error.connect(
            lambda e: QMessageBox.critical(self, "Erro", e)
        )

        self.progress_bar.setVisible(True)
        self.worker.start()

    def display_results(self, results):
        self.progress_bar.setVisible(False)
        self.lbl_status.setText("Concluído")

        self.tabs.clear()

    
        metrics_tab = QWidget()
        metrics_layout = QVBoxLayout(metrics_tab)

        metrics_table = QTableWidget()
        metrics_table.setColumnCount(7)
        metrics_table.setHorizontalHeaderLabels([
        "Modelo",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "AUROC",
        "AUPRC"
        ])

        metrics_table.setRowCount(len(results))

        for row, (model_name, data) in enumerate(results.items()):
            metrics = data["metrics"]

            metrics_table.setItem(row, 0, QTableWidgetItem(model_name))
            metrics_table.setItem(row, 1, QTableWidgetItem(f"{metrics.get('accuracy', 0):.4f}"))
            metrics_table.setItem(row, 2, QTableWidgetItem(f"{metrics.get('precision', 0):.4f}"))
            metrics_table.setItem(row, 3, QTableWidgetItem(f"{metrics.get('recall', 0):.4f}"))
            metrics_table.setItem(row, 4, QTableWidgetItem(f"{metrics.get('f1_score', 0):.4f}"))
            metrics_table.setItem(row, 5, QTableWidgetItem(f"{metrics.get('roc_auc', 0):.4f}"))
            metrics_table.setItem(row, 6, QTableWidgetItem(f"{metrics.get('auprc', 0):.4f}"))

        metrics_layout.addWidget(metrics_table)


        plots_tab = QWidget()
        plots_layout = QVBoxLayout(plots_tab)

        for model_name, data in results.items():
            label = QLabel(f"Gráficos — {model_name}")
            label.setStyleSheet("font-weight: bold; font-size: 14px;")
            plots_layout.addWidget(label)

       
            figs = generate_plots(
                data["y_test"],
                data["y_pred"],
                data["y_score"],
                self.problem_type
            )

            if isinstance(figs, list):
                for fig in figs:
                    if hasattr(fig, "set_canvas"):  # confirma que é figura matplotlib
                        canvas = FigureCanvas(fig)
                        plots_layout.addWidget(canvas)

        self.tabs.addTab(metrics_tab, "Métricas")
        self.tabs.addTab(plots_tab, "Gráficos")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MLApp()
    window.show()
    sys.exit(app.exec())
