# ML Reprodutível Desktop 🖥️

Este é um aplicativo nativo desenvolvido em Python com **PyQt6** para realizar experimentos de Machine Learning com rigor acadêmico.

## Funcionalidades
- **Interface Nativa:** Janela desktop profissional com abas organizadas.
- **Comparação de Modelos:** Selecione até 3 modelos para comparar métricas lado a lado.
- **Gráficos Integrados:** Matriz de Confusão, Curva ROC e Precision-Recall exibidos diretamente no app.
- **Exportação:** Salve o pipeline treinado (`.joblib`) e relatórios técnicos (`.txt`).
- **Rigor Metodológico:** Divisão treino/teste controlada, sementes fixas e prevenção de vazamento de dados.

## Como Executar

### 1. Instalar Dependências
Certifique-se de ter o Python instalado e execute:
```bash
pip install PyQt6 matplotlib seaborn scikit-learn pandas numpy imbalanced-learn joblib
```

### 2. Rodar o Aplicativo
```bash
python main_gui.py
```

## Estrutura do Projeto
- `main_gui.py`: Código da interface gráfica.
- `data_handler.py`: Lógica de carregamento e divisão de dados.
- `pipeline_builder.py`: Construção de pipelines scikit-learn.
- `experiment_runner.py`: Execução de treinos e geração de gráficos.
- `reporter.py`: Geração de relatórios técnicos.
