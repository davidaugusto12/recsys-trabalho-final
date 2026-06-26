# Comparação de Algoritmos de Filtragem Colaborativa no MovieLens 100k

Trabalho final da disciplina **Introdução à Teoria de Sistemas de Recomendação**.

## Objetivo

Comparar algoritmos de filtragem colaborativa para previsão de notas utilizando o dataset MovieLens 100k.

Foram implementados e avaliados:

* **Baseline:** média global das avaliações;
* **User-based KNN:** algoritmo *memory-based*;
* **Regularized SVD:** algoritmo *model-based* com fatores latentes e vieses de usuários e itens.

## Dataset

Foi utilizada a base MovieLens 100k, composta por:

* 100.000 avaliações;
* 943 usuários;
* 1.682 filmes;
* notas entre 1 e 5.

A matriz usuário-item possui densidade aproximada de 6,30%, representando um cenário esparso de recomendação.

Foram utilizadas as cinco divisões oficiais do dataset, identificadas como `u1` a `u5`.

## Métricas de avaliação

Os modelos foram avaliados na tarefa de previsão de notas utilizando:

* **RMSE:** penaliza mais intensamente previsões muito distantes das avaliações reais;
* **MAE:** representa o erro absoluto médio das previsões;
* **Coverage:** proporção de avaliações de teste para as quais o algoritmo conseguiu gerar uma previsão válida.

Para RMSE e MAE, valores menores indicam melhor desempenho.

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
| User-based KNN  | `k = 40`     |     0.9388 |    0.7322 |      1.0 |
| Média global    | Baseline     |     1.1256 |    0.9447 |      1.0 |

O Regularized SVD apresentou o melhor desempenho entre os modelos avaliados.

## Reprodutibilidade

Os experimentos utilizam as cinco divisões oficiais do MovieLens 100k, de `u1` a `u5`.

### Configuração do User-based KNN

* Similaridade do cosseno entre usuários;
* avaliações centralizadas pela média individual de cada usuário;
* valores de `k` avaliados: `10`, `20`, `40`, `60` e `80`;
* fallback para a média do usuário ou para a média global quando não há vizinhos válidos.

### Configuração do Regularized SVD

* Fatores latentes avaliados: `10`, `20` e `40`;
* 30 épocas de treinamento;
* taxa de aprendizado: `0.01`;
* regularização: `0.05`;
* seed aleatória: `42`.

As métricas reportadas correspondem à média dos resultados nas cinco divisões oficiais.

## Estrutura do projeto

```text
recsys-trabalho-final/
├── data/
│   ├── raw/                 # Dataset MovieLens 100k (não versionado)
│   └── processed/
├── paper/
│   ├── Comparacao_Filtragem_Colaborativa_MovieLens100k.pdf
│   ├── main.tex
│   └── references.bib
├── results/
│   ├── figures/             # Gráficos gerados
│   └── tables/              # Tabelas dos experimentos
├── src/
│   ├── __init__.py
│   ├── baseline.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── metrics.py
│   ├── regularized_svd.py
│   ├── run_experiments.py
│   └── user_knn.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Como executar

### 1. Criar e ativar o ambiente virtual

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Instalar as dependências

```powershell
python -m pip install -r requirements.txt
```

### 3. Baixar e extrair o MovieLens 100k

```powershell
New-Item -ItemType Directory -Force data\raw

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

Os gráficos e as tabelas serão salvos automaticamente na pasta `results/`.