# Regressão e Previsão de Temperatura (`temps`)

Projeto acadêmico de Machine Learning aplicado a um problema de regressão sobre o dataset `temps`, avaliando pré-processamento sem vazamento de dados, estabilidade em validação cruzada, controle de *overfitting* via `GridSearchCV` e experimentos com variáveis adicionais.

## Metodologia e Boas Práticas
- **Pré-processamento em `Pipeline`:** `StandardScaler` nas variáveis numéricas e `OneHotEncoder` (quando aplicável) dentro de `ColumnTransformer` e `Pipeline`, evitando *data leakage* entre treino, validação e teste.
- **Validação Cruzada (5-fold):** avaliação do $R^2$ por dobra (treino e validação), média e desvio-padrão exclusivamente no conjunto de treino.
- **Otimização (`GridSearchCV`):** busca de hiperparâmetros na Árvore de Decisão (como `min_samples_leaf`, `max_depth`, `min_samples_split` e `criterion`) para reduzir o *overfitting* em relação à árvore sem restrições (`max_depth=None`) e retreino automático (`refit=True`).
- **Métricas de Avaliação:** `MAE`, `MSE`, `RMSE`, `MAPE (%)` e `R²`, além da comparação de generalização (`R² treino - R² teste`).

## Principais Resultados e Conclusões
- A **Árvore de Decisão (padrão)** apresentou *overfitting* acentuado (`R²` de treino `1.0000` e queda na validação/teste), enquanto o **`GridSearchCV`** reduziu a diferença treino–teste e elevou o desempenho da árvore.
- Na **validação cruzada de 5 dobras**, a **Floresta Aleatória** obteve maior $R^2$ médio (`0.8029`) e menor desvio (`0.0392`).
- Na **avaliação final no conjunto de teste**, a **Regressão Linear** alcançou `R²` de `0.8400`, menor `RMSE` e menor diferença treino–teste (`-0.0221`), liderando também no experimento extra com `week` codificada via `One-Hot`.

## Como Executar
1. Clone o repositório e abra o notebook ou script principal.
2. Instale as dependências (`numpy`, `pandas`, `scikit-learn`).
3. Execute as células em ordem para reproduzir a EDA, validação cruzada, `GridSearchCV`, avaliação no teste e experimentos extras.
