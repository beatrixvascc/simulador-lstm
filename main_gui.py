import sys
import pandas as pd
import numpy as np
import io
import joblib
import os
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QFileDialog, QComboBox, QLabel, QSpinBox, 
    QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit, 
    QMessageBox, QListWidget, QAbstractItemView, QGroupBox, QProgressBar
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# Importando lógica existente
from data_handler import load_data, separate_features_target, identify_problem_type, split_data
from pipeline_builder import build_pipeline, MODEL_MAP, SCALER_OPTIONS, SAMPLER_OPTIONS
from experiment_runner import evaluate_model, generate_plots, save_pipeline_to_buffer
from reporter import generate_report

# --- Worker Thread para Processamento Pesado ---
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
            self.progress.emit("Dividindo dados...")
            X, y = separate_features_target(self.df, self.target_column)
            X_train, X_test, y_train, y_test = split_data(
                X, y, self.params['test_size'], self.params['seed'], self.problem_type
            )
            
            all_results = {}
            for model_name in self.selected_models:
                self.progress.emit(f"Treinando {model_name}...")
                pipeline = build_pipeline(
                    self.params['scaler'], self.params['sampler'], 
                    model_name, self.problem_type, self.params['seed']
                )
                res = evaluate_model(pipeline, X_train, y_train, X_test, y_test, self.problem_type)
                
                self.progress.emit(f"Gerando gráficos para {model_name}...")
                plots = generate_plots(y_test, res["y_pred"], res["y_score"], self.problem_type)
                
                report = generate_report(
                    {"filename": self.params['filename'], "target_column": self.target_column, "total_samples": len(self.df), "total_features": len(X.columns)},
                    {"test_size": self.params['test_size'], "scaler_name": self.params['scaler'], "sampler_name": self.params['sampler'], "model_name": model_name},
                    res["metrics"], self.problem_type, self.params['seed']
                )
                
                all_results[model_name] = {
                    "metrics": res["metrics"],
                    "pipeline": res["pipeline"],
                    "plots": plots,
                    "report": report,
                    "y_test": y_test,
                    "y_pred": res["y_pred"]
                }
            
            self.finished.emit(all_results)
        except Exception as e:
            self.error.emit(str(e))

# --- Janela Principal ---
class MLApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Reprodutível Desktop v3 (Otimizado)")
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
        
        # --- Painel Lateral ---
        sidebar = QWidget()
        sidebar.setFixedWidth(320)
        sidebar_layout = QVBoxLayout(sidebar)
        
        # 1. Dados
        group_data = QGroupBox("1. Dados (CSV ou Parquet)")
        data_layout = QVBoxLayout()
        self.btn_load = QPushButton("Carregar Arquivo")
        self.btn_load.clicked.connect(self.load_file)
        self.lbl_file = QLabel("Nenhum arquivo carregado")
        self.lbl_file.setWordWrap(True)
        self.combo_target = QComboBox()
        self.combo_target.currentIndexChanged.connect(self.target_changed)
        data_layout.addWidget(self.btn_load)
        data_layout.addWidget(self.lbl_file)
        data_layout.addWidget(QLabel("Variável Target:"))
        data_layout.addWidget(self.combo_target)
        group_data.setLayout(data_layout)
        
        # 2. Parâmetros
        group_params = QGroupBox("2. Parâmetros Metodológicos")
        params_layout = QVBoxLayout()
        params_layout.addWidget(QLabel("Proporção Teste (%):"))
        self.spin_test = QSpinBox()
        self.spin_test.setRange(10, 50); self.spin_test.setValue(20)
        params_layout.addWidget(self.spin_test)
        
        params_layout.addWidget(QLabel("Seed Fixa:"))
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 9999); self.spin_seed.setValue(42)
        params_layout.addWidget(self.spin_seed)
        
        params_layout.addWidget(QLabel("Scaler:"))
        self.combo_scaler = QComboBox(); self.combo_scaler.addItems(SCALER_OPTIONS)
        params_layout.addWidget(self.combo_scaler)
        
        params_layout.addWidget(QLabel("Sampler (Classificação):"))
        self.combo_sampler = QComboBox(); self.combo_sampler.addItems(SAMPLER_OPTIONS)
        params_layout.addWidget(self.combo_sampler)
        group_params.setLayout(params_layout)
        
        # 3. Modelos
        group_models = QGroupBox("3. Modelos (Máx 3)")
        models_layout = QVBoxLayout()
        self.list_models = QListWidget()
        self.list_models.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        models_layout.addWidget(self.list_models)
        group_models.setLayout(models_layout)
        
        # Status e Progresso
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.lbl_status = QLabel("Pronto")
        
        self.btn_run = QPushButton(" Executar Experimento")
        self.btn_run.setStyleSheet("background-color: #2E7D32; color: white; font-weight: bold; height: 45px;")
        self.btn_run.clicked.connect(self.run_experiment)
        
        sidebar_layout.addWidget(group_data)
        sidebar_layout.addWidget(group_params)
        sidebar_layout.addWidget(group_models)
        sidebar_layout.addWidget(self.lbl_status)
        sidebar_layout.addWidget(self.progress_bar)
        sidebar_layout.addWidget(self.btn_run)
        sidebar_layout.addStretch()
        
        # --- Painel Principal ---
        self.tabs = QTabWidget()
        self.welcome_tab = QWidget()
        welcome_layout = QVBoxLayout(self.welcome_tab)
        welcome_layout.addWidget(QLabel("<h1>ML Reprodutível v3</h1>"))
        welcome_layout.addWidget(QLabel("Suporte a <b>Parquet</b> e processamento em <b>segundo plano</b> para arquivos grandes."))
        welcome_layout.addStretch()
        self.tabs.addTab(self.welcome_tab, "Início")
        
        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.tabs)

    def load_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Abrir Dados", "", "Dados (*.csv *.parquet *.pqt)")
        if file_path:
            self.lbl_status.setText("Carregando arquivo...")
            self.btn_load.setEnabled(False)
            try:
                self.df = load_data(file_path)
                self.current_filename = os.path.basename(file_path)
                self.lbl_file.setText(f"Arquivo: {self.current_filename}")
                self.combo_target.clear()
                self.combo_target.addItems([None] + self.df.columns.tolist())
                self.lbl_status.setText("Arquivo carregado.")
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Falha ao carregar: {e}")
                self.lbl_status.setText("Erro no carregamento.")
            finally:
                self.btn_load.setEnabled(True)

    def target_changed(self):
        target = self.combo_target.currentText()
        if target and self.df is not None:
            self.target_column = target
            self.problem_type = identify_problem_type(self.df[target])
            self.list_models.clear()
            self.list_models.addItems(MODEL_MAP.get(self.problem_type, []))
            self.combo_sampler.setEnabled(self.problem_type == "Classification")

    def run_experiment(self):
        selected_items = self.list_models.selectedItems()
        if not selected_items or len(selected_items) > 3:
            QMessageBox.warning(self, "Aviso", "Selecione entre 1 e 3 modelos.")
            return
        
        params = {
            'test_size': self.spin_test.value() / 100.0,
            'seed': self.spin_seed.value(),
            'scaler': self.combo_scaler.currentText(),
            'sampler': self.combo_sampler.currentText() if self.problem_type == "Classification" else "None",
            'filename': self.current_filename
        }
        
        # Configurar Worker Thread
        self.worker = MLWorker(self.df, self.target_column, self.problem_type, [i.text() for i in selected_items], params)
        self.worker.progress.connect(self.update_status)
        self.worker.finished.connect(self.display_results)
        self.worker.error.connect(self.handle_error)
        
        # UI Feedback
        self.btn_run.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0) # Modo indeterminado
        self.worker.start()

    def update_status(self, msg):
        self.lbl_status.setText(msg)

    def handle_error(self, msg):
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Erro no Processamento", msg)
        self.lbl_status.setText("Erro.")

    def display_results(self, results):
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_status.setText("Concluído!")
        
        while self.tabs.count() > 1: self.tabs.removeTab(1)
        
        # Aba Comparação
        comp_tab = QWidget(); comp_layout = QVBoxLayout(comp_tab)
        table = QTableWidget(); comp_layout.addWidget(QLabel("<h2>Comparação de Métricas</h2>")); comp_layout.addWidget(table)
        self.tabs.addTab(comp_tab, "Comparação")
        
        metrics_list = []
        for m_name, m_res in results.items():
            # Aba Individual
            model_tab = QWidget(); model_layout = QHBoxLayout(model_tab)
            left = QVBoxLayout(); right = QVBoxLayout()
            
            txt = QTextEdit(); txt.setPlainText(m_res["report"]); txt.setReadOnly(True)
            btn_exp = QPushButton(f"Exportar Pipeline ({m_name})")
            btn_exp.clicked.connect(lambda ch, p=m_res["pipeline"], n=m_name: self.export_pipeline(p, n))
            left.addWidget(QLabel(f"<h3>{m_name}</h3>")); left.addWidget(txt); left.addWidget(btn_exp)
            
            if m_res["plots"]:
                for fig in m_res["plots"].values(): right.addWidget(FigureCanvas(fig))
            else: right.addWidget(QLabel("Sem gráficos disponíveis."))
            
            model_layout.addLayout(left, 1); model_layout.addLayout(right, 2)
            self.tabs.addTab(model_tab, m_name)
            
            m_data = {"Modelo": m_name}; m_data.update(m_res["metrics"])
            metrics_list.append(m_data)
            
        # Preencher Tabela
        if metrics_list:
            headers = list(metrics_list[0].keys())
            table.setColumnCount(len(headers)); table.setRowCount(len(metrics_list))
            table.setHorizontalHeaderLabels(headers)
            for r, data in enumerate(metrics_list):
                for c, k in enumerate(headers):
                    v = data[k]
                    table.setItem(r, c, QTableWidgetItem(f"{v:.4f}" if isinstance(v, float) else str(v)))
        
        self.tabs.setCurrentIndex(1)

    def export_pipeline(self, pipeline, model_name):
        path, _ = QFileDialog.getSaveFileName(self, "Salvar", f"pipeline_{model_name.lower()}.joblib", "Joblib (*.joblib)")
        if path: joblib.dump(pipeline, path); QMessageBox.information(self, "Sucesso", "Salvo!")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MLApp(); window.show()
    sys.exit(app.exec())
