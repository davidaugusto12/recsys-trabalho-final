# Comparação de Algoritmos de Filtragem Colaborativa no MovieLens 100k

Trabalho final da disciplina **Introdução à Teoria de Sistemas de Recomendação**.

## Objetivo

Comparar algoritmos de filtragem colaborativa para previsão de notas utilizando o dataset MovieLens 100k.

Foram implementados e avaliados:

* Baseline: média global das avaliações;
* User-based KNN: algoritmo memory-based;
* Regularized SVD: algoritmo model-based com fatores latentes, biases de usuários e itens.

## Dataset

Foi utilizada a base MovieLens 100k, composta por:

* 100.000 avaliações;
* 943 usuários;
* 1.682 filmes;
* notas entre 1 e 5.

A matriz usuário-item possui densidade aproximada de 6,30%, representando um cenário esparso de recomendação.

## Métricas de avaliação

Os modelos foram avaliados utilizando os cinco folds oficiais do dataset.

As métricas utilizadas foram:

* RMSE;
* MAE;
* Coverage.

## Ajuste de hiperparâmetros

### User-based KNN

Foram avaliados os seguintes valores de `k`:

```text
10, 20, 40, 60 e 80
```

O melhor resultado foi obtido com `k = 40`.

### Regularized SVD

Foram avaliadas as seguintes quantidades de fatores latentes:

```text
10, 20 e 40
```

O melhor resultado foi obtido com `10` fatores latentes.

## Resultados finais

| Modelo          | Configuração | RMSE médio | MAE médio | Coverage |
| --------------- | ------------ | ---------: | --------: | -------: |
| Regularized SVD | 10 fatores   |     0.9255 |    0.7266 |      1.0 |
| User-based KNN  | k = 40       |     0.9388 |    0.7322 |      1.0 |
| Média global    | Baseline     |     1.1256 |    0.9447 |      1.0 |

O Regularized SVD apresentou o melhor desempenho entre os modelos avaliados.

## Estrutura do projeto

```text
recsys-trabalho-final/
├── data/
│   ├── raw/                 # Dataset MovieLens 100k (não versionado)
│   └── processed/
├── results/
│   ├── figures/             # Gráficos gerados
│   └── tables/              # Tabelas dos experimentos
├── src/
│   ├── baseline.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── metrics.py
│   ├── regularized_svd.py
│   ├── run_experiments.py
│   └── user_knn.py
├── requirements.txt
└── README.md
```

## Como executar

### 1. Criar e ativar o ambiente virtual

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Instalar dependências

```powershell
python -m pip install -r requirements.txt
```

### 3. Baixar e extrair o MovieLens 100k

```powershell
Invoke-WebRequest `
  -Uri "https://files.grouplens.org/datasets/movielens/ml-100k.zip" `
  -OutFile "data\raw\ml-100k.zip"

Expand-Archive `
  -Path "data\raw\ml-100k.zip" `
  -DestinationPath "data\raw" `
  -Force

Remove-Item "data\raw\ml-100k.zip"
```

### 4. Executar a análise exploratória

```powershell
python -m src.eda
```

### 5. Executar os experimentos

```powershell
python -m src.run_experiments
```

Os gráficos e tabelas serão salvos automaticamente em `results/`.