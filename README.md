# Análise de Dados e Modelagem com RNA MLP (Breast Cancer e Concrete)

Repositório dedicado à **Atividade Prática 03 (AVA03)** da disciplina **Introdução ao Aprendizado de Máquina (ENGG67)**, ministrada pelo Prof. Dr. Antônio C. L. Fernandes Jr. no Departamento de Engenharia Elétrica e de Computação da **Universidade Federal da Bahia (UFBA)**.

## Identificação

- **Instituição:** Universidade Federal da Bahia (UFBA) — Departamento de Engenharia Elétrica e de Computação
- **Disciplina:** Introdução ao Aprendizado de Máquina (ENGG67)
- **Docente:** Prof. Dr. Antônio C. L. Fernandes Jr.
- **Avaliação:** Atividade Prática 03 (AVA03)
- **Data de Entrega:** 04/12/2026
- **Discentes:**
  - André da Silva Caldas Chagas
  - Brian Paranhos da Paixão
  - Leandro Gabriel dos Santos

## Objetivo do Projeto

Explorar, pré-processar, treinar, otimizar e avaliar Redes Neurais Artificiais do tipo **MLP (*Multilayer Perceptron*)** em dois cenários distintos de aprendizado supervisionado: **classificação binária** e **regressão não linear**.

## Estrutura do Repositório

- `IAM_AVA03_Andrédasilva_BrianPaixão_LeandroGabriel.ipynb`: notebook principal contendo código em Python, gráficos, métricas e análises críticas das duas questões.
- `requirements.txt`: lista de dependências Python utilizadas no ambiente virtual.
- `.gitignore`: arquivos e diretórios ignorados pelo controle de versão (como `.venv/` e arquivos temporários).

## Escopo das Questões

### 1ª Questão — Classificação com MLP (*Breast Cancer Wisconsin - Diagnostic*)

- **Base de dados:** [Breast Cancer Wisconsin (Diagnostic) — UCI Machine Learning Repository (ID 17)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (569 amostras, 30 atributos numéricos contínuos).
- **Problema:** classificação binária de tumores mamários (`1 = Maligno`, `0 = Benigno`), priorizando o controle de Falsos Negativos.
- **Etapas implementadas:**
  - Carregamento e análise exploratória inicial (integridade, balanceamento, escalas, correlações e boxplots).
  - Padronização com `StandardScaler` encapsulada em `Pipeline` para evitar vazamento de dados (*data leakage*).
  - Divisão estratificada (80% treino / 20% teste) e validação cruzada estratificada (`StratifiedKFold`, 5 folds).
  - Ajuste de hiperparâmetros com `GridSearchCV` (`hidden_layer_sizes`, `activation`, `alpha` e `learning_rate_init`), otimizando pelo F1-Score.
  - Avaliação final com Acurácia, Precisão, Recall, F1-Score, ROC-AUC, Matriz de Confusão, Curva ROC e curva de convergência (*loss curve*).

### 2ª Questão — Regressão com MLP (*Concrete Compressive Strength*)

- **Base de dados:** [Concrete Compressive Strength — UCI Machine Learning Repository (ID 165)](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) (1.030 registros brutos, 8 variáveis preditoras e alvo contínuo em MPa).
- **Problema:** predição da resistência à compressão do concreto a partir da composição da mistura e da idade de cura.
- **Etapas implementadas:**
  - Carregamento automático da base oficial da UCI com *fallback* para espelhos públicos.
  - Pré-processamento: verificação de valores ausentes, remoção de 25 registros duplicados exatos para evitar vazamento de dados, inspeção de outliers via IQR e padronização via `StandardScaler` em `Pipeline`.
  - Divisão em treino (80%) e teste (20%) e treinamento de modelo baseline com `MLPRegressor` avaliado em validação cruzada `KFold` (5 folds).
  - Otimização de hiperparâmetros com `GridSearchCV` (`hidden_layer_sizes`, `activation`, `alpha` e comparação entre os otimizadores `adam` e `lbfgs`), minimizando o RMSE.
  - Avaliação final comparativa (Baseline vs. Otimizado) com RMSE, MAE, MSE, R², MAPE, análise gráfica de resíduos e importância das variáveis por permutação (`permutation_importance`).

## Tecnologias Utilizadas

- Python 3
- NumPy e Pandas
- Scikit-learn (`MLPClassifier`, `MLPRegressor`, `Pipeline`, `StandardScaler`, `GridSearchCV`)
- Matplotlib e Seaborn
- Jupyter / VS Code

## Como Executar Localmente

1. Clone o repositório:
   ```bash
   git clone [https://github.com/SEU_USUARIO/ml_mlp_breast_cancer_concrete.git](https://github.com/SEU_USUARIO/ml_mlp_breast_cancer_concrete.git)
   cd ml_mlp_breast_cancer_concrete
   ```

2. Crie e ative o ambiente virtual:
   ```bash
   python -m venv .venv
   ```
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - Linux/macOS ou Git Bash:
     ```bash
     source .venv/bin/activate
     ```

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Abra o arquivo `IAM_AVA03_Andrédasilva_BrianPaixão_LeandroGabriel.ipynb` no VS Code ou Jupyter, selecione o kernel do `.venv` e execute todas as células (**Run All**).
