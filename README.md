# Inteligência Artificial e Aprendizado de Máquina para Soluções Práticas — Fundação Cecierj

![Carga Horária](https://img.shields.io/badge/Carga%20Hor%C3%A1ria-160h-blue)
![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo%20(Ago%2F2025)-brightgreen)
![Python](https://img.shields.io/badge/Python-Scikit--learn-orange)
![Licença](https://img.shields.io/badge/Licen%C3%A7a-MIT-lightgrey)

Curso de qualificação profissional da **Fundação Cecierj** com foco na aplicação prática de Inteligência Artificial e Machine Learning em Python/Scikit-learn. Abrange EDA, pré-processamento, pipelines, classificação, regressão, clustering (`KMeans`, `DBSCAN`), `PCA`, avaliação de modelos, introdução a reforço (`Q-Learning`) e práticas de ética, governança e responsabilidade no uso da IA.

## Certificação

- **Concluinte:** Ricardo Oliveira Junqueira Leite
- **Instituição:** Fundação Centro de Ciências e Educação Superior a Distância do Estado do Rio de Janeiro (Fundação Cecierj)
- **Curso:** Qualificação Profissional em Inteligência Artificial e Aprendizado de Máquina para Soluções Práticas
- **Carga horária:** 160 horas
- **Conclusão:** 25 de agosto de 2025 (Rio de Janeiro/RJ)

![Certificado Fundação Cecierj](docs/certificado-cecierj.jpg)

## Estrutura do repositório

```text
cecierj-ia-ml-solucoes-praticas/
├── docs/
│   └── certificado-cecierj.jpg
├── env/
│   └── requirements.txt
├── notebooks/
│   ├── 01_intro_ia_ml.ipynb
│   ├── 02_python_scikitlearn_setup.ipynb
│   ├── 03_preprocessamento_dados.ipynb
│   ├── 04_supervisionado_classificacao.ipynb
│   ├── 05_supervisionado_regressao.ipynb
│   ├── 06_avaliacao_modelos.ipynb
│   ├── 07_nao_supervisionado_kmeans_pca.ipynb
│   ├── 08_reforco_introducao.ipynb
│   └── 09_etica_futuro_ia.ipynb
├── reports/
│   └── relatorio_final.md
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   └── evaluation.py
├── .gitignore
├── LICENSE
└── README.md
```

## Conteúdo programático (notebooks)

| Módulo | Notebook | Principais tópicos |
| :---: | :--- | :--- |
| 01 | `01_intro_ia_ml.ipynb` | Introdução à IA e ML, paradigmas de aprendizado e exemplos práticos |
| 02 | `02_python_scikitlearn_setup.ipynb` | Fundamentos de Python, `pip`/`venv` e configuração do Scikit-learn |
| 03 | `03_preprocessamento_dados.ipynb` | EDA, limpeza, *encoding*, normalização/padronização, *pipelines* e divisão treino/teste |
| 04 | `04_supervisionado_classificacao.ipynb` | Classificação com `LogisticRegression`, `KNN` e `DecisionTree` (`load_iris`, `load_wine`) |
| 05 | `05_supervisionado_regressao.ipynb` | Regressão com `LinearRegression` e `RandomForestRegressor` (`load_diabetes`) |
| 06 | `06_avaliacao_modelos.ipynb` | *Holdout*, *cross-validation* e métricas (`accuracy`, `precision`, `recall`, `F1`, `ROC-AUC`, `MAE`, `MSE`, `RMSE`) |
| 07 | `07_nao_supervisionado_kmeans_pca.ipynb` | Clustering (`KMeans`, `DBSCAN`) e redução de dimensionalidade com `PCA` |
| 08 | `08_reforco_introducao.ipynb` | Aprendizado por Reforço: agente, ambiente, recompensa e introdução a `Q-Learning` |
| 09 | `09_etica_futuro_ia.ipynb` | Ética, governança, transparência, mitigação de viés e responsabilidade no uso da IA |

## Como executar localmente

```bash
# Clonar o repositório
git clone https://github.com/[seu-usuario]/cecierj-ia-ml-solucoes-praticas.git
cd cecierj-ia-ml-solucoes-praticas

# Criar e ativar o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .\.venv\Scriptsctivate  # Windows PowerShell

# Instalar dependências e iniciar o Jupyter Lab
pip install -r env/requirements.txt
python -m ipykernel install --user --name cecierj-ia-ml
jupyter lab
```

## Referência

- Edital 2025.1 — Cursos de Qualificação Profissional — Diretoria de Extensão / Fundação Cecierj.

## Autor

**Ricardo Oliveira Junqueira Leite**

## Licença

Distribuído sob a licença MIT. Consulte o arquivo `LICENSE` para mais informações.
