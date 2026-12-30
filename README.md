# Detecção de Fraude em Transações de Cartão de Crédito

Projeto desenvolvido para o bootcamp **Santander | Dados com Python e IA** (DIO), focado na detecção de transações fraudulentas utilizando Machine Learning e explicabilidade com SHAP.

## 1. O Problema e o Desbalanceamento
Em transações financeiras reais, as fraudes representam uma fração mínima do total (apenas **0,17%** da base, contra **99,83%** de transações normais). Em cenários altamente desbalanceados, a **acurácia engana**: um modelo que simplesmente classifica todas as transações como normais atinge 99,8% de acurácia, mas falha em detectar qualquer fraude. Por isso, a avaliação foca na classe minoritária (fraude) utilizando **Recall**, **Precisão**, **F1-Score** e a **Curva Precision-Recall**.

## 2. Preparação dos Dados
* **Carregamento direto:** A base foi lida diretamente via URL (`pd.read_csv`), evitando o versionamento de arquivos pesados (>100 MB) no repositório.
* **Transformação e Escala:** Aplicou-se transformação logarítmica (`np.log1p`) na variável `Amount` para reduzir a assimetria dos valores e padronização com `StandardScaler` para colocar as variáveis na mesma escala.
* **Divisão Estratificada:** Os dados foram divididos em treino e teste utilizando `stratify=y` para preservar a mesma proporção de 0,17% de fraudes em ambos os conjuntos.

## 3. Comparação entre Modelos
Foram treinados e comparados três algoritmos com tratamento de peso para a classe minoritária (`class_weight='balanced'` / `scale_pos_weight`):
* **Regressão Logística (Baseline):** Alta sensibilidade (Recall elevado), capturando grande parte das fraudes, mas gerando mais falsos positivos (Precisão menor).
* **Random Forest:** Excelente equilíbrio entre Precisão e Recall, reduzindo falsos alarmes mantendo boa taxa de detecção.
* **XGBoost:** Alto poder preditivo e excelente desempenho na curva Precision-Recall, destacando-se na separação entre transações legítimas e fraudulentas.

## 4. Limiar de Decisão e Explicabilidade (SHAP)
* **Ajuste de Limiar (0.5 → 0.3):** Ao reduzir o limiar de probabilidade para `0.3` no pipeline otimizado com `GridSearchCV` (focado em Recall), o modelo passou a capturar ainda mais fraudes reais, priorizando evitar prejuízos financeiros diretos mesmo ao custo de revisar algumas transações legítimas adicionais.
* **SHAP:** A análise de valores SHAP permitiu identificar quais componentes principais (`V1` a `V28`) mais influenciaram cada decisão individual, trazendo transparência para explicar por que uma transação foi bloqueada.

## 5. Evoluções Aplicadas em Relação ao Baseline
* Uso de `Pipeline` integrado com `StandardScaler` e `GridSearchCV` otimizado diretamente pela métrica de **Recall**.
* Implementação comparativa simultânea entre modelos lineares e baseados em árvores (Random Forest e XGBoost) com análise visual via Curvas ROC e Precision-Recall.
