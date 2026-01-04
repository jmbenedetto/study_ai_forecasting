# Forecasting Methods for Wholesaler Product Demand

## Business Context

### Main Challenge
- **100 product series** at company level
- **36 months of historical data** (monthly granularity)
- **Forecast 12 months** ahead
- **Batch processing** for all products

### Demand Characteristics
- **Wholesale volumes**: Higher quantities per transaction
- **Product hierarchy**: 3 levels (L1/L2/L3 categories)
- **Inventory-driven**: Stock levels affect ordering patterns
- **Seasonal patterns**: Monthly seasonality in consumer products
- **Fire event**: March 2024 inventory destruction

### Available Features
- Monthly sales and inventory data (client-aggregated to company level)
- 3-level product hierarchy (L1/L2/L3)
- Inventory metrics (turnover, stockouts, reorder points)
- Monthly temporal features (season, quarter, year)
- No promotions or weather data (B2B wholesale context)

### Objectives
- **Priority**: Accuracy > Interpretability
- Focus on inventory and seasonal patterns
- Company-level forecasting (no individual client predictions)

---

## 1. LightGBM Global com Feature Engineering

### Descrição Teórica
Gradient Boosting que treina um único modelo em todas as séries temporais simultaneamente, usando features que capturam características temporais, hierárquicas e contextuais. O modelo aprende padrões globais e aplica a cada série específica.

### Por que é Adequado para este Contexto
- **Escalabilidade**: Treina um único modelo para 405k séries (viável)
- **Pooling**: Produtos similares aprendem uns com os outros
- **Covariates**: Suporta nativamente promoções, clima, preços, feriados
- **Sparse data**: Lida bem com produtos de baixo giro através de features
- **Hierarquia**: Features de categoria/subcategoria/família capturam padrões
- **Velocidade**: Treinamento rápido, inferência em batch eficiente
- **Melhor para**: Produtos de alto e médio giro com alta volatilidade

### Quando Usar
- Produtos com histórico suficiente (>30 dias de vendas)
- Quando covariates (promoções, clima) são importantes
- Necessidade de previsões em batch para grande volume
- Foco em previsibilidade máxima

### Implementações Recomendadas

**1. LightGBM**
- **Biblioteca**: `lightgbm`
- **Instalação**: `pip install lightgbm`
- **Classe principal**: `lightgbm.LGBMRegressor` ou `lightgbm.train()`
- **Vantagens**: Suporte nativo a features categóricas, muito rápido, excelente para grandes volumes

**2. XGBoost**
- **Biblioteca**: `xgboost`
- **Instalação**: `pip install xgboost`
- **Classe principal**: `xgboost.XGBRegressor`
- **Vantagens**: Alternativa robusta ao LightGBM, amplamente utilizado, boa performance

**Bibliotecas Complementares**
- `pandas`, `numpy`: Manipulação de dados
- `sklearn.model_selection.TimeSeriesSplit`: Validação temporal
- `sklearn.metrics`: Métricas de avaliação (MAE, RMSE, MAPE)

### Prós
- Escalável para 405k séries
- Suporta múltiplas covariates (promoções, clima, preços)
- Treinamento rápido (minutos/horas)
- Lida bem com sparse data através de features
- Features de hierarquia capturam padrões globais
- Melhor previsibilidade para alto/médio giro

### Contras
- Requer feature engineering extensiva
- Não captura dependências temporais complexas nativamente
- Interpretabilidade limitada (feature importance parcial)
- Performance degrada em produtos muito baixo giro sem histórico

### Hiperparâmetros Principais
- `learning_rate`: 0.01-0.1 (padrão: 0.05)
- `num_leaves` / `max_depth`: 31-255 (padrão: 255)
- `min_data_in_leaf`: 10-100 (padrão: 20)
- `feature_fraction`: 0.6-1.0 (padrão: 0.8)
- `bagging_fraction`: 0.6-1.0 (padrão: 0.8)
- `early_stopping_rounds`: 50-200 (padrão: 100)

### Tempo de Treinamento (Estimado)
- 1M amostras: 5-10 minutos
- 10M amostras: 30-60 minutos
- 100M amostras: 2-4 horas
- Hardware recomendado: 8-16 CPUs, 16-32GB RAM

---

## 2. Temporal Fusion Transformer (TFT)

### Descrição Teórica
Arquitetura Transformer especializada para séries temporais que combina:
- **Encoder-decoder**: Processa histórico e futuro
- **Multi-head attention**: Captura dependências temporais complexas
- **Gated residual networks**: Seleciona features importantes
- **Variable selection networks**: Escolhe automaticamente covariates relevantes
- **Interpretability**: Feature importance temporal e estática

### Por que é Adequado para este Contexto
- **Múltiplas covariates**: Promoções, clima, preços, feriados processados nativamente
- **Interpretação parcial**: Mostra importance de cada covariate no tempo
- **Padrões complexos**: Captura interações não-lineares entre features
- **Sazonalidades**: Lida com múltiplas sazonalidades (semanal, mensal, sazonal)
- **Hierarquia**: Features estáticas (categoria, subcategoria) usadas como context
- **Melhor para**: Produtos de alto/médio giro com promoções complexas e sazonalidades

### Quando Usar
- Quando interpretação parcial é importante
- Covariates são múltiplas e complexas
- Padrões temporais não-lineares
- Dados suficientes para treinar deep learning
- Recursos computacionais disponíveis

### Implementações Recomendadas

**1. PyTorch Forecasting**
- **Biblioteca**: `pytorch-forecasting`
- **Instalação**: `pip install pytorch-forecasting pytorch-lightning`
- **Classe principal**: `pytorch_forecasting.models.TemporalFusionTransformer`
- **Vantagens**: API PyTorch completa, documentação extensa, comunidade ativa

**2. Darts**
- **Biblioteca**: `darts`
- **Instalação**: `pip install darts torch`
- **Classe principal**: `darts.models.TFTModel`
- **Vantagens**: API simplificada, suporta múltiplos modelos, fácil de usar

**Bibliotecas Complementares**
- `torch`, `pytorch-lightning`: Framework deep learning
- `torch.nn`: Módulos neurais
- `pytorch_lightning.callbacks`: Early stopping, LR monitoring

### Prós
- Captura dependências temporais complexas
- Interpretação parcial (feature importance)
- Suporta múltiplas covariates nativamente
- Lida com múltiplas sazonalidades
- Quantile forecasting (intervalos de confiança)
- Arquitetura state-of-the-art

### Contras
- Treinamento lento (horas/dias)
- Requer GPU para escala
- Complexo de configurar
- Requer muitos dados
- Overfitting em séries curtas

### Hiperparâmetros Principais
- `hidden_size`: 8-64 (padrão: 16)
- `attention_head_size`: 1-8 (padrão: 4)
- `dropout`: 0.0-0.3 (padrão: 0.1)
- `learning_rate`: 0.001-0.1 (padrão: 0.03)
- `input_chunk_length`: 30-180 (padrão: 90)
- `output_chunk_length`: 1-90 (padrão: 90)
- `batch_size`: 32-256 (padrão: 128)

### Tempo de Treinamento (Estimado)
- CPU: 10-24 horas para 100k séries
- GPU (V100): 2-6 horas para 100k séries
- Hardware recomendado: GPU com 16-32GB VRAM

---

## 3. N-HiTS (Neural Hierarchical Interpolation for Time Series)

### Descrição Teórica
Arquitetura neural especializada para forecasting global que usa:
- **Multi-rate signal sampling**: Captura padrões em diferentes escalas temporais
- **Hierarchical interpolation**: Combina previsões em diferentes resoluções
- **Max pooling**: Reduz dimensionalidade e foca em padrões importantes
- **Residual connections**: Permite aprendizado profundo sem vanishing gradient

### Por que é Adequado para este Contexto
- **Global model**: Treina em todas as séries, ideal para 405k séries
- **Escalável**: Muito mais rápido que TFT/LSTM
- **Multi-scale**: Captura padrões diários, semanais, mensais simultaneamente
- **Sparse-friendly**: Lida melhor com produtos baixo giro
- **Hierarquia nativa**: Arquitetura foi criada para forecasting hierárquico
- **Melhor para**: Escalabilidade máxima com boa previsibilidade

### Quando Usar
- Grande quantidade de séries temporais
- Necessidade de escalabilidade
- Recursos computacionais limitados
- Produtos com histórico moderado
- Foco em previsibilidade e velocidade

### Implementações Recomendadas

**1. PyTorch Forecasting**
- **Biblioteca**: `pytorch-forecasting`
- **Instalação**: `pip install pytorch-forecasting pytorch-lightning`
- **Classe principal**: `pytorch_forecasting.models.NHiTSModel`
- **Vantagens**: Performance otimizada, suporte PyTorch completo

**2. Darts**
- **Biblioteca**: `darts`
- **Instalação**: `pip install darts torch`
- **Classe principal**: `darts.models.NHiTSModel`
- **Vantagens**: Interface simplificada, fácil integração com outros modelos Darts

**Bibliotecas Complementares**
- `torch`, `pytorch-lightning`: Framework deep learning
- `pytorch_forecasting.metrics`: SMAPE, outras métricas

### Prós
- Escalável (treina rápido em CPU)
- Captura múltiplas escalas temporais
- Hierarquias tratadas nativamente
- Melhor que NBEATS para séries complexas
- Simples de configurar
- Bom balanceamento previsibilidade/velocidade

### Contras
- Menos interpretação que TFT
- Menos suporte a covariates que TFT
- Requer tunagem de arquitetura
- Performance degrada em muito sparse data

### Hiperparâmetros Principais
- `hidden_size`: 32-512 (padrão: 64)
- `num_stacks`: 2-4 (padrão: 3)
- `num_blocks`: 1-3 (padrão: 1)
- `num_layers`: 1-3 (padrão: 2)
- `learning_rate`: 0.0001-0.01 (padrão: 0.001)
- `batch_size`: 64-512 (padrão: 256)

### Tempo de Treinamento (Estimado)
- CPU: 1-3 horas para 100k séries
- GPU: 20-40 minutos para 100k séries
- Hardware recomendado: 8-16 CPUs ou GPU com 8GB VRAM

---

## 4. Global Prophet (com covariates e hierarquia)

### Descrição Teórica
Modelo aditivo generalizado que combina:
- **Trend**: Mudanças de longo prazo (changepoints)
- **Seasonality**: Múltiplas sazonalidades (semanal, mensal, anual)
- **Holidays**: Efeitos de feriados e eventos
- **Regressors**: Covariates contínuas (promoções, clima, preços)
- **Reconciliation**: Coerência hierárquica entre previsões

### Por que é Adequado para este Contexto
- **Promoções/feriados**: Suporte nativo para eventos
- **Interpretação**: Componentes visuais (trend, seasonality, holidays)
- **Robustez**: Lida bem com outliers e dados faltantes
- **Hierarquia**: Reconciliation garante soma correta entre níveis
- **Global moderno**: Versões recentes (NeuralProphet) suportam pooling
- **Melhor para**: Produtos com promoções/feriados importantes e necessidade de interpretação

### Quando Usar
- Promoções/feriados são drivers principais
- Interpretação é importante
- Produtos com tendências claras
- Reconciliation hierárquico necessário
- Recursos computacionais moderados

### Implementações Recomendadas

**1. NeuralProphet**
- **Biblioteca**: `neuralprophet`
- **Instalação**: `pip install neuralprophet`
- **Classe principal**: `neuralprophet.NeuralProphet`
- **Vantagens**: Suporta pooling (treino global em múltiplas séries), suporte a covariates, melhor escalabilidade

**2. Prophet**
- **Biblioteca**: `prophet`
- **Instalação**: `pip install prophet`
- **Classe principal**: `prophet.Prophet`
- **Vantagens**: Biblioteca original Meta/Facebook, amplamente testada, excelente interpretação

**Bibliotecas Complementares para Reconciliation Hierárquico**
- `hierarchicalforecast`: `pip install hierarchicalforecast`
- Classe principal: `HierarchicalReconciliation`
- Métodos: `BottomUp`, `MinTrace`, `OptimalCombination`

### Prós
- Suporte nativo a feriados/promoções
- Interpretação excelente (componentes visuais)
- Reconciliation hierárquico garante soma correta
- Robusto a outliers
- Lida bem com dados faltantes
- NeuralProphet permite pooling

### Contras
- Escala limitada (treinamento individual por série)
- Performance degrada em 405k séries
- Menos flexível que deep learning
- Menos preciso que TFT/N-HiTS em séries complexas

### Hiperparâmetros Principais
- `changepoint_prior_scale`: 0.001-0.5 (padrão: 0.05)
- `seasonality_prior_scale`: 0.01-10.0 (padrão: 10.0)
- `holidays_prior_scale`: 0.01-10.0 (padrão: 10.0)
- `seasonality_mode`: 'additive' ou 'multiplicative'
- `n_changepoints`: 10-50 (padrão: 25)
- `learning_rate`: 0.001-0.1 (padrão: 0.01, NeuralProphet)

### Tempo de Treinamento (Estimado)
- Prophet tradicional: 1-3 minutos por série (inviável para 405k séries)
- NeuralProphet pooling: 30-60 minutos para 10k séries por categoria
- Hardware recomendado: 8-16 CPUs

---

## 5. StatsForecast (AutoETS + AutoARIMA + Croston)

### Descrição Teórica
Biblioteca de forecasting estatístico de alta performance que combina:
- **AutoETS**: Automatic Exponential Smoothing (seleciona melhor modelo ETS automaticamente)
- **AutoARIMA**: Seleção automática de melhores parâmetros ARIMA
- **Croston/TSB**: Modelos específicos para demanda intermitente (sparse)
- **ADIDA**: Aggregate-Disaggregate Intermittent Demand Approach

### Por que é Adequado para este Contexto
- **Sparse demand**: Produtos com 0-1 vendas/mês são tratados especificamente
- **Velocidade extremo**: Milhões de previsões em minutos
- **Auto-seleção**: Não precisa tunagem manual
- **Baselines sólidos**: Bons para produtos de baixo giro
- **Fácil de deploy**: Leve, sem dependências pesadas
- **Melhor para**: Produtos de baixo giro e sparse demand forecasting

### Quando Usar
- Produtos com baixíssimo giro (sparse data)
- Necessidade de baseline rápido
- Recursos computacionais limitados
- Produtos sem histórico suficiente para deep learning
- Complemento a modelos mais complexos

### Implementações Recomendadas

**1. StatsForecast**
- **Biblioteca**: `statsforecast`
- **Instalação**: `pip install statsforecast`
- **Classes principais**:
  - `StatsForecast`: Classe principal para forecasting
  - `AutoETS`: Suavização exponencial automática
  - `AutoARIMA`: ARIMA com seleção automática
  - `Croston`: Para demanda intermitente
  - `TSB`: Teunter-Syntetos-Babai para sparse data
  - `ADIDA`: Aggregate-Disaggregate Intermittent Demand Approach
- **Vantagens**: Extremamente rápido, suporta paralelização, ideal para sparse data

**2. HierarchicalForecast (para reconciliation)**
- **Biblioteca**: `hierarchicalforecast`
- **Instalação**: `pip install hierarchicalforecast`
- **Classes principais**:
  - `HierarchicalReconciliation`: Reconciliation hierárquico
  - `BottomUp`, `MinTrace`, `OptimalCombination`: Métodos de reconciliation
- **Vantagens**: Garante soma correta entre níveis hierárquicos

### Prós
- Extremamente rápido (milhões de previsões em minutos)
- Modelos específicos para sparse data (Croston, TSB, ADIDA)
- Auto-seleção de modelos (sem tunagem manual)
- Leve, sem dependências pesadas
- Excelente baseline
- Ideal para produtos baixo giro

### Contras
- Menos preciso que LightGBM/TFT em produtos alto giro
- Menos suporte a covariates complexas
- Arquitetura não captura padrões não-lineares
- Menos flexível que deep learning

### Hiperparâmetros Principais
- **AutoETS**:
  - `season_length`: 7 (semanal), 30 (mensal)
  - `model`: 'ZZZ' (automático)

- **AutoARIMA**:
  - `season_length`: 7 ou 30
  - `d`: ordem de diferenciação (automático)

- **Croston**: sem hiperparâmetros

- **TSB**:
  - `alpha_d`: 0.01-0.3 (suavização da demanda)
  - `alpha_p`: 0.01-0.3 (suavização da probabilidade)

- **ADIDA**: sem hiperparâmetros

### Tempo de Treinamento (Estimado)
- 100k séries: 2-5 minutos
- 405k séries: 10-20 minutos
- Hardware recomendado: 8-16 CPUs

---

## Recomendações Práticas

### 1. Segmentação de Produtos por Método

| Segmento | Critérios | Método Principal | Método Alternativo |
|----------|-----------|-----------------|-------------------|
| **Alto giro + alta volatilidade** | Média ≥ 0.5/dia, CV ≥ 1.0 | LightGBM | TFT |
| **Alto giro + baixa volatilidade** | Média ≥ 0.5/dia, CV < 1.0 | LightGBM | N-HiTS |
| **Médio giro** | 0.1 ≤ Média < 0.5/dia | LightGBM / N-HiTS | Prophet |
| **Baixo giro (sparse)** | Média < 0.1/dia | StatsForecast (Croston/TSB) | AutoETS |

### 2. Estratégia de Validação

**Time Series Cross-Validation**
- Biblioteca: `sklearn.model_selection.TimeSeriesSplit`
- N-windows: 3-5
- Test size: 90 dias (horizonte de previsão)
- Gap: 0 dias

**Bibliotecas para Métricas**
- `sklearn.metrics`: MAE, RMSE
- Métricas customizadas para sparse data:
  - WMAPE (Weighted MAPE)
  - MASE (Mean Absolute Scaled Error)
  - RMSSE (Root Mean Squared Scaled Error)

### 3. Métricas Adequadas

**Para produtos de alto giro:**
- MAPE (Mean Absolute Percentage Error)
- SMAPE (Symmetric Mean Absolute Percentage Error)
- RMSE (Root Mean Squared Error)

**Para produtos de baixo giro (sparse):**
- MASE (Mean Absolute Scaled Error)
- WMAPE (Weighted Mean Absolute Percentage Error)
- RMSSE (Root Mean Squared Scaled Error)

### 4. Pipeline de Batch Processing

**Estrutura recomendada:**

1. **Carregamento**: `pandas` para dados históricos
2. **Segmentação**: Customizado por volume/volatilidade
3. **Feature Engineering**: `pandas`, `numpy`
4. **Treinamento por segmento**:
   - Alto/médio giro: LightGBM ou N-HiTS
   - Baixo giro: StatsForecast
5. **Previsão**: Modelos treinados
6. **Reconciliation Hierárquico**: `hierarchicalforecast`
7. **Consolidação**: `pandas`
8. **Salvamento**: `parquet` (mais eficiente que CSV)

### 5. Prioridade de Implementação

**Fase 1 - Baseline (1-2 semanas):**
- Implementar StatsForecast para todos os produtos
- Estabelecer métricas de baseline

**Fase 2 - LightGBM Global (2-4 semanas):**
- Implementar LightGBM para alto/médio giro
- Feature engineering completo

**Fase 3 - N-HiTS (2-3 semanas):**
- Implementar N-HiTS para produtos complexos
- Comparar com LightGBM

**Fase 4 - TFT (opcional, 3-4 semanas):**
- Implementar TFT se recursos permitirem
- Foco em produtos mais valiosos

**Fase 5 - Prophet (1-2 semanas):**
- Implementar para produtos com muitas promoções
- Interpretação para stakeholders

---

## Comparativo Final dos Métodos

| Método | Escalabilidade | Precisão Alto Giro | Precisão Baixo Giro | Interpretação | Velocidade Treino | Covariates |
|--------|----------------|-------------------|---------------------|--------------|-------------------|------------|
| **LightGBM Global** | ★★★★★ | ★★★★★ | ★★★ | ★★★ | ★★★★★ | ★★★★★ |
| **TFT** | ★★★ | ★★★★★ | ★★ | ★★★★★ | ★ | ★★★★★ |
| **N-HiTS** | ★★★★★ | ★★★★★ | ★★★ | ★★ | ★★★★ | ★★★ |
| **Prophet** | ★★ | ★★★★ | ★★ | ★★★★★ | ★★★ | ★★★★ |
| **StatsForecast** | ★★★★★ | ★★★ | ★★★★★ | ★★★★ | ★★★★★ | ★★ |

### Resumo de Recomendação

1. **Produtos Alto/Médio Giro** (top 20%): LightGBM Global (previsibilidade máxima)
2. **Produtos Alta Volatilidade**: TFT (se recursos disponíveis) ou LightGBM
3. **Produtos com Promoções Críticas**: Prophet + LightGBM (ensemble)
4. **Produtos Baixo Giro** (bottom 80%): StatsForecast (Croston/TSB/ADIDA)

Esta abordagem maximiza a previsibilidade enquanto mantém viabilidade operacional e escalabilidade para 405k séries.

---

## Bibliotecas Python Utilizadas

### Bibliotecas Principais por Método

| Método | Biblioteca Principal | Biblioteca Alternativa |
|--------|---------------------|----------------------|
| **LightGBM Global** | `lightgbm` | `xgboost` |
| **TFT** | `pytorch-forecasting` | `darts` |
| **N-HiTS** | `pytorch-forecasting` | `darts` |
| **Prophet** | `neuralprophet` | `prophet` |
| **StatsForecast** | `statsforecast` | - |

### Bibliotecas de Suporte

| Finalidade | Biblioteca | Instalação |
|------------|------------|------------|
| Manipulação de dados | `pandas` | `pip install pandas` |
| Computação numérica | `numpy` | `pip install numpy` |
| Validação | `sklearn` | `pip install scikit-learn` |
| Reconciliation hierárquico | `hierarchicalforecast` | `pip install hierarchicalforecast` |
| Deep Learning (TFT, N-HiTS) | `torch` | `pip install torch` |
| PyTorch Lightning | `pytorch-lightning` | `pip install pytorch-lightning` |

### Comandos de Instalação

```bash
# LightGBM e XGBoost
pip install lightgbm xgboost

# TFT e N-HiTS (PyTorch)
pip install pytorch-forecasting pytorch-lightning torch

# TFT e N-HiTS (Darts)
pip install darts torch

# Prophet
pip install prophet

# NeuralProphet
pip install neuralprophet

# StatsForecast e HierarchicalForecast
pip install statsforecast hierarchicalforecast

# Bibliotecas de suporte
pip install pandas numpy scikit-learn
```

---

## Referências

1. **LightGBM**: Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree.
2. **TFT**: Lim, B. et al. (2021). Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting.
3. **N-HiTS**: Challu, C. et al. (2023). N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting.
4. **Prophet**: Taylor, S. J. & Letham, B. (2018). Forecasting at Scale.
5. **StatsForecast**: Nixtla (2023). Lightning Fast Forecasting with StatsForecast.
6. **Croston**: Croston, J. D. (1972). Forecasting and Stock Control for Intermittent Demands.
7. **TSB**: Teunter, R. et al. (2011). Demand forecasting and classification for spare parts.
8. **Hierarchical Reconciliation**: Athanasopoulos, G. et al. (2017). Forecasting with Temporal Hierarchies.
