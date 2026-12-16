# Relatório Final do Curso – IA e ML para Soluções Práticas

**Curso:** Qualificação Profissional em Inteligência Artificial e Aprendizado de Máquina para Soluções Práticas (Fundação Cecierj — 160 horas)  
**Autor:** Ricardo Oliveira Junqueira Leite  
**Conclusão:** 25 de agosto de 2025

## 1. Introdução e objetivos do projeto

Este relatório consolida os aprendizados, decisões de modelagem, avaliações e boas práticas desenvolvidas ao longo dos 9 capítulos do repositório **CECIERJ – IA e ML para Soluções Práticas**, voltado à aplicação prática de Inteligência Artificial e Machine Learning com **Python** e **Scikit-learn**.

O objetivo central do projeto foi percorrer o ciclo completo de ciência de dados e aprendizado de máquina — da análise exploratória (EDA) e pré-processamento à modelagem supervisionada, não supervisionada, introdução ao aprendizado por reforço e governança ética — priorizando reprodutibilidade (`random_state=42`), prevenção de *data leakage* via `Pipeline` e `ColumnTransformer`, e escolha criteriosa de métricas alinhadas ao problema.

## 2. Dados utilizados e pré-processamento aplicado

Para garantir reprodutibilidade sem dependência de downloads externos, foram utilizados conjuntos de dados embutidos do `scikit-learn` e exemplos tabulares didáticos:

- **Breast Cancer (`load_breast_cancer`)** — Classificação binária (tumor maligno vs. benigno), utilizada nos Capítulos 1, 4 e 6.
- **Iris (`load_iris`) e Wine (`load_wine`)** — Classificação multiclasse, análise exploratória (EDA) e agrupamento/redução de dimensionalidade sem rótulos, utilizadas nos Capítulos 2, 3 e 7.
- **Diabetes (`load_diabetes`)** — Regressão contínua, utilizada no Capítulo 5.
- **Dados categóricos simulados e ambiente 1D** — Dados tabulares de imóveis (bairro, quartos, área, preço) para `ColumnTransformer` (Capítulos 2 e 3) e grid 1D de 10 estados (`N=10`) para Q-Learning tabular (Capítulo 8).

### Estratégia de pré-processamento e prevenção de vazamento (*data leakage*)
- **Divisão treino/teste:** `train_test_split` com `test_size=0.2` (ou `0.25` no exemplo tabular), `random_state=42` e `stratify=y` nos problemas de classificação (`src/preprocessing.py`).
- **Tratamento de ausentes:** Simulação de valores nulos em 1% dos registros com imputação pela mediana (`fillna(median)`).
- **Escalonamento e codificação:** Padronização Z-score (`StandardScaler`) aplicada exclusivamente após o *split* (fit no treino, transform no teste) e `OneHotEncoder(drop="first")` para atributos categóricos dentro de `ColumnTransformer` e `Pipeline`.

## 3. Modelos treinados e hiperparâmetros

### Aprendizado Supervisionado — Classificação (Capítulos 1, 4 e 6)
- **LogisticRegression:** `max_iter=1000` (Capítulos 1, 4 e 6) e `max_iter=200` em `src/models.py`, precedido por `StandardScaler`.
- **KNeighborsClassifier (KNN):** Configuração padrão em `Pipeline` com `StandardScaler`.
- **DecisionTreeClassifier:** `random_state=42`.
- **SVC (SVM):** `probability=True` com `StandardScaler`, otimizado via `GridSearchCV` (`StratifiedKFold` com 5 *splits*, `scoring="roc_auc"`) testando `clf__C` (`[0.1, 1, 10]`), `clf__kernel` (`["linear", "rbf"]`) e `clf__gamma` (`["scale", 0.01]`).

### Aprendizado Supervisionado — Regressão (Capítulo 5)
- **Baseline:** Predição pela média do conjunto de treino (`y_train.mean()`).
- **Lineares:** `LinearRegression`, `Ridge` e `Lasso` (`max_iter=5000`), todos com `StandardScaler`.
- **RandomForestRegressor:** Otimizado via `GridSearchCV` (5 folds, `scoring="neg_root_mean_squared_error"`) testando `n_estimators` (`[100, 300]`), `max_depth` (`[None, 10, 20]`) e `min_samples_split` (`[2, 5]`), seguido de análise de importância por permutação (`permutation_importance`).

### Aprendizado Não Supervisionado e Redução de Dimensionalidade (Capítulo 7)
- **PCA:** `PCA(n_components=2, random_state=42)` sobre os dados padronizados do dataset `Wine`.
- **KMeans:** Varredura de `k` entre `2` e `10` (`n_init=10`, `random_state=42`), selecionando o melhor `k` pelo maior **Silhouette Score** e pelo método do cotovelo (*Elbow / Inertia*).
- **DBSCAN:** `eps=1.5`, `min_samples=5` aplicado sobre os 2 componentes principais (`PCA2`) para identificação de densidade e ruído (`-1`).

### Aprendizado por Reforço (Capítulo 8)
- **Q-Learning Tabular:** Tabela `Q(10, 2)` treinada por `500` episódios com taxa de aprendizado `alpha=0.1`, fator de desconto `gamma=0.95` e política ε-greedy (`eps=0.1`), com recompensa `+1.0` ao atingir o estado terminal e `-0.01` por passo.

## 4. Resultados (métricas e gráficos)

As avaliações implementadas em `src/evaluation.py` e nos notebooks contemplam as seguintes métricas e visualizações diagnósticas:

| Frente | Métricas avaliadas | Gráficos e diagnósticos gerados | Valores observados na execução |
| :--- | :--- | :--- | :--- |
| Classificação (Cap. 4 e 6) | `accuracy`, `precision`, `recall`, `F1`, `ROC-AUC` e média/desvio em 5-fold `StratifiedKFold` | Matriz de confusão, Curva ROC, *Learning Curve*, *Validation Curve* (`clf__C`) e *Calibration Curve* | `[Registrar saída da execução do notebook 04 e 06]` |
| Regressão (Cap. 5) | `MAE`, `MSE`, `RMSE` e `R²` comparados à *baseline* | Gráfico de barras de `permutation_importance` (Top 10 atributos) | `[Registrar saída da execução do notebook 05]` |
| Clustering + PCA (Cap. 7) | Variância explicada (2 PCs), *Inertia* (Elbow), *Silhouette Score* e contagem de clusters/ruído no DBSCAN | Gráfico de *Elbow*, gráfico de *Silhouette* e dispersão 2D (`PC1 × PC2`) para KMeans e DBSCAN | `[Registrar saída da execução do notebook 07]` |
| Q-Learning (Cap. 8) | Convergência da tabela `Q` e caminho ótimo aprendido (`0 → 9`) | Inspeção da `Q-table` aprendida e trajetória do agente | `[Registrar trajetória obtida no notebook 08]` |

### Principais conclusões técnicas
- **Pré-processamento e escala:** Algoritmos baseados em distância ou gradiente (`KNN`, `SVM`, `Regressão Logística`, `KMeans`, `PCA`) dependem diretamente de padronização (`StandardScaler`).
- **Validação e calibração:** A combinação de validação cruzada estratificada com *Learning Curves* e *Calibration Curves* permite diagnosticar *overfitting/underfitting* e avaliar a confiabilidade das probabilidades em cenários de risco (como saúde).
- **Persistência:** Os modelos finais foram serializados com `joblib` para reuso e reprodutibilidade.

## 5. Interpretação e considerações éticas

Conforme trabalhado no Capítulo 9, o desempenho estatístico isolado não garante uma aplicação segura ou justa. Ao longo do curso foram consolidados os seguintes pilares de **Ética, Governança e Responsabilidade em IA**:

- **Viés e representatividade:** Auditar os dados de treino para evitar que modelos reproduzam ou amplifiquem discriminações históricas contra grupos sub-representados.
- **Privacidade e LGPD:** Garantir base legal, consentimento informado, finalidade explícita e minimização de dados pessoais.
- **Transparência e explicabilidade:** Utilizar técnicas interpretáveis (como coeficientes em modelos lineares, `permutation_importance`, **SHAP** e **LIME**) para explicar decisões a *stakeholders*.
- **Governança e segurança:** Documentar versões de bibliotecas, sementes aleatórias (`random_state`), manter plano de monitoramento de *drift* em produção e prever estratégia de *rollback* em caso de falha.

## 6. Próximos passos

- **Execução e registro final:** Rodar os notebooks `04` a `08` no ambiente local (`.venv`) e preencher na tabela da Seção 4 os valores exatos obtidos.
- **Expansão para dados reais:** Aplicar o mesmo fluxo (`ColumnTransformer` + `Pipeline` + `GridSearchCV`) em conjuntos de dados abertos externos com valores ausentes reais e desbalanceamento de classes.
- **Operacionalização (MLOps):** Evoluir a persistência simples com `joblib` para rastreamento de experimentos com **MLflow**, empacotamento em **Docker** e exposição via API REST (**FastAPI**).
- **Auditoria de equidade:** Integrar bibliotecas como **Fairlearn** ou **SHAP** ao relatório final ao trabalhar com dados sensíveis.
