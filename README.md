# DataMasters | Previsão de Churn M+3 para Streaming de Música

Projeto de Machine Learning proposto como requisito para avaliação de programa interno
de certificação do Banco Santander para prever, com 3 meses de antecedência, quais
clientes ativos de uma plataforma de streaming de música têm maior probabilidade de churn.

## Visão de Negócio

A empresa atua de forma reativa: quando detecta que um cliente não renovou, oferece uma
ação de retenção. O objetivo deste projeto é antecipar o risco de churn em M+3 para
permitir campanhas preventivas, priorizando os clientes com maior probabilidade de
cancelamento antes que o evento aconteça.

Principais recomendações do modelo:

- Clientes sem auto-renovação ativa concentram grande parte do risco. Ações de incentivo
  para reativar a renovação devem ser priorizadas.
- Instabilidade em método de pagamento, valor pago ou plano contratado é um forte sinal
  de risco. Esses clientes devem entrar em réguas preventivas.
- A área de retenção deve focar nos clientes de maior risco, maximizando retorno financeiro
  e reduzindo desperdício de incentivo.

## Premissas do Problema

- Target: cliente ativo na safra M0 que não permanece ativo em M+3.
- Horizonte de previsão: 3 meses de antecedência.
- Tipo de problema: classificação binária supervisionada.
- Validação temporal: treino/teste em safras históricas e validação Out-of-Time em safra futura.
- Métrica técnica principal: AUC-ROC e GINI.
- Critério de sucesso: GINI acima de 60%.
- Métrica de negócio: potencial de retorno financeiro de uma campanha proativa.

## Resultados

| Métrica | Resultado |
| --- | ---: |
| AUC validação | 85.18% |
| GINI validação | 70.37% |
| GINI OOT | 73.00% |
| KS OOT | 60.03% |

Esses resultados mostram forte poder de separação entre clientes ativos e clientes com
churn futuro, com estabilidade temporal confirmada pela base OOT.

## Estrutura do Repositório

```text
DataMasters/
├── data/
│   ├── raw/          # dados originais: members, transactions, user_logs
│   ├── interim/      # checkpoints intermediários
│   └── processed/    # ABTs de treino, teste e OOT
├── models/           # artefatos treinados
├── notebooks/        # notebook de portfólio executado
├── src/datamasters/  # código reutilizável do projeto
├── requirements.txt
└── README.md
```

## Dados Esperados

O case está disponível no Kaggle: [Case Data Master 2024](https://www.kaggle.com/datasets/gcenachi/case-data-master-2024?resource=download).

Os dados não são versionados por tamanho. Para executar o projeto, coloque os arquivos
abaixo em `data/raw/`:

- `members.parquet`
- `transactions.parquet`
- `user_logs.parquet`

## Como Rodar

Crie e ative um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Abra o notebook principal:

```bash
jupyter notebook notebooks/01_churn_m3_portfolio.ipynb
```

## Metodologia

1. Criação da target M+3 a partir da presença do cliente ativo no futuro.
2. Análise exploratória da taxa de churn e remoção de safras anômalas.
3. Split temporal e por ID para reduzir vazamento de dados.
4. Feature engineering estática, financeira e de engajamento.
5. Consolidação da ABT.
6. Seleção de variáveis com IV/WOE, Random Forest e correlação de Spearman.
7. Comparação de modelos e otimização de hiperparâmetros com Optuna.
8. Otimização de threshold por retorno financeiro.
9. Avaliação com AUC, GINI, KS e leitura financeira.
10. Interpretabilidade com SHAP values.
11. Perfilamento de clientes com KMeans e régua de retenção por segmento.

## Tecnologias

- Python
- pandas e NumPy
- scikit-learn
- XGBoost
- Optuna
- SHAP
- Matplotlib e Seaborn
- Parquet com PyArrow
- Jupyter Notebook
