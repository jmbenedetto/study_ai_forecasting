# Plano de Implementação: LightGBM Global para Previsão de Demanda

## Visão Geral
Implementar modelo de Gradient Boosting global para prever demanda de 405.000 séries temporais (produto × loja) com horizonte de 90 dias.

## Estrutura de Diretórios
```
/home/jmb/code/study_ai_forecasting/
├── data/
│   ├── raw/              # Dados originais
│   └── processed/        # Dados processados
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── train_lgbm.py
│   │   └── predict_lgbm.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── utils/
│       └── config.py
├── notebooks/            # Exploração e validação
├── models/               # Modelos salvos
└── requirements.txt
```

## Fases de Implementação

### Fase 1: Setup e Estrutura (1 dia)
- Criar estrutura de diretórios
- Criar `requirements.txt` com dependências
- Criar `config.py` com configurações globais

### Fase 2: Preparação de Dados (2-3 dias)

#### 2.1 Carregamento de Dados
- Ler histórico de vendas (produto × loja × dia)
- Ler calendário de promoções
- Ler dados climáticos
- Ler feriados e eventos
- Ler hierarquia de produtos (categoria > subcategoria > família)
- Ler preços e estoque

#### 2.2 Feature Engineering Temporal
- Day of week, day of month, day of year
- Week of year, month, quarter
- Weekend flag
- Start/end of month flag
- Season flags (verão, outono, inverno, primavera)

#### 2.3 Features de Histórico
- Lag features (vendas de 7, 14, 21, 28, 56 dias atrás)
- Rolling statistics (média, std, min, max em janelas 7, 14, 28 dias)
- Rolling growth rates (7d, 14d, 28d)
- Exponential moving average (7, 14, 28 dias)
- Última venda (dias desde última venda)

#### 2.4 Features de Promoções e Eventos
- Promoção ativa (0/1)
- Dias até próxima promoção
- Dias desde última promoção
- Tipo de promoção (one-hot encoding)
- Feriado flag
- Pré-feriado flag (2 dias antes)
- Pós-feriado flag (2 dias depois)

#### 2.5 Features de Clima
- Temperatura atual
- Temperatura média (7, 14 dias)
- Precipitação atual
- Precipitação acumulada (7, 14 dias)
- Flags de temperatura (muito frio, muito quente)

#### 2.6 Features de Hierarquia e Produto
- Categoria, subcategoria, família (codificados)
- Categoria × loja
- Preço médio do produto
- Preço atual
- Variação de preço
- Estoque atual
- Flag de estoque baixo

#### 2.7 Target Encoding
- Vendas do dia (target)
- Vendas agregadas (produto, loja, categoria, subcategoria)

#### 2.8 Segmentação de Produtos
- Calcular média diária de vendas por produto-loja
- Calcular coeficiente de variação (CV = std/mean)
- Segmentar: alto giro (≥0.5/dia), médio (0.1-0.5/dia), baixo (<0.1/dia)
- Calcular volatilidade: alta (CV ≥ 1.0), baixa (CV < 1.0)

### Fase 3: Preparação para Treinamento (1-2 dias)

#### 3.1 Validação Temporal
- Split temporal: treino (primeiros 70%), validação (20%), teste (10%)
- Ou usar TimeSeriesSplit com 5 folds
- Garantir ordem cronológica

#### 3.2 Formatação de Dados para LightGBM
- Converter features categóricas para dtype 'category'
- Criar datasets de treino, validação, teste
- Criar Dataset objects do LightGBM

### Fase 4: Treinamento do Modelo (2-3 dias)

#### 4.1 Modelo Base
- Inicializar LGBMRegressor com hiperparâmetros padrão
- Configurar early_stopping_rounds=100
- Usar features categóricas nativas

#### 4.2 Otimização de Hiperparâmetros
- Grid search ou Optuna para tunagem
- Hiperparâmetros principais:
  - learning_rate: 0.01-0.1
  - num_leaves: 31-255
  - min_data_in_leaf: 10-100
  - feature_fraction: 0.6-1.0
  - bagging_fraction: 0.6-1.0
  - max_depth: -1 (sem limite) ou 10-30

#### 4.3 Treinamento por Segmento
- Treinar modelo específico para alto giro
- Treinar modelo específico para médio giro
- Baixo giro usar StatsForecast (fase posterior)

#### 4.4 Feature Importance
- Extrair feature importance do modelo
- Identificar features mais importantes
- Selecionar features relevantes

### Fase 5: Avaliação (1-2 dias)

#### 5.1 Métricas de Avaliação
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error) para alto giro
- SMAPE (Symmetric MAPE)
- MASE (Mean Absolute Scaled Error)
- WMAPE (Weighted MAPE)

#### 5.2 Análise de Erros
- Distribuição de erros por segmento
- Análise de resíduos
- Previsão vs real por dia/semana/mês
- Análise por tipo de produto

#### 5.3 Validação de Negócio
- Comparar com método atual
- Impacto em estoque
- Análise de outliers

### Fase 6: Inferência em Batch (1-2 dias)

#### 6.1 Pipeline de Previsão
- Carregar modelo treinado
- Gerar features para horizonte de 90 dias
- Iterar por data de predição (90 dias futuros)
- Para cada dia, gerar features temporais
- Fazer predição

#### 6.2 Reconciliation Hierárquico (Opcional)
- Prever em nível produto-loja
- Agregar para loja, subcategoria, categoria
- Aplicar reconciliation (BottomUp ou MinTrace)
- Garantir coerência entre níveis

#### 6.3 Exportação
- Salvar previsões em formato parquet
- Incluir colunas: produto, loja, data, predição, intervalo_confiança

### Fase 7: Otimização e Monitoramento (Contínuo)
- Monitorar performance ao longo do tempo
- Retreinar periodicamente (mensal/semanal)
- Comparar novos modelos com baseline

## Hiperparâmetros Iniciais Sugeridos

```python
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 255,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'early_stopping_rounds': 100,
    'verbose': -1,
    'num_threads': -1
}
```

## Hardware Recomendado
- CPU: 8-16 cores
- RAM: 16-32 GB
- Tempo estimado: 30-60 minutos para 10M amostras

## Dependências

```
pandas
numpy
lightgbm
scikit-learn
hierarchicalforecast
```

## Observações
- **Batch processing**: Processar em chunks se necessário
- **Features futuras**: Para covariates futuras (promoções, clima), usar previsões ou médias históricas
- **Cold start**: Para novos produtos sem histórico, usar features de hierarquia e similaridade
