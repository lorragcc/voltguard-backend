## 🔋 VoltGuard — EV Battery Health API & Embedded ML Service

API RESTful desenvolvida em **Python 3** com **Flask-OpenAPI3**, **SQLAlchemy**, **Pydantic** e **Scikit-Learn** para diagnóstico preditivo do Estado de Saúde (*State of Health* — $\text{SoH}$) e risco operacional de **Baterias de Fosfato de Ferro-Lítio ($\text{LiFePO}_4$ / LFP) em Veículos Elétricos ($\text{EV}$)** no ecossistema **VoltGuard**.

Diferente de químicas baseadas em óxidos metálicos (como NMC ou LCO), a curva de tensão de circuito aberto (*Open Circuit Voltage* — $\text{OCV}$) das células LFP apresenta um **platô extremamente plano** entre $20\%$ e $80\%$ do Estado de Carga ($\text{SoC}$), mantendo-se praticamente constante entre $3,20\text{ V}$ e $3,35\text{ V}$ por célula. Por esse motivo, o serviço utiliza um *pipeline* de **Machine Learning supervisionado** embarcado para classificar a saúde do *pack* automotivo a partir de $6$ indicadores físico-operacionais acumulados pelo Sistema de Gerenciamento de Baterias (BMS), persistindo cada diagnóstico em banco relacional para auditoria.

- **Repositório Front-End (Interface Web):** [`voltguard-frontend`](https://github.com/lorragcc/voltguard-frontend)
- **Documentação Interativa da API (Swagger UI):** disponível em `http://127.0.0.1:5000/openapi/swagger` após iniciar o servidor.
- **Dataset Base:** [*EV Battery Health & Degradation Dataset*](https://www.kaggle.com/datasets/vinay24baghira/ev-battery-health-and-degradation-dataset) (autor: **`vinay24baghira`** — Kaggle), filtrado exclusivamente para a química **`LFP`** ($13.945$ registros reais de veículos elétricos) e versionado em `data/ev_battery_health_lfp.csv` para reprodutibilidade via URL `raw`.
- **Vídeo de Apresentação (Demonstração Full-Stack):** [Assistir à apresentação do VoltGuard](https://youtu.be/SOWDSUtq62c)
- **Notebook de Treinamento (Google Colab):** [Abrir notebook executável no Colab](https://colab.research.google.com/drive/1TPBiIbQOdNi_XSEtzK_tjE0rP7Pc2VQp#scrollTo=qXK9shhCL6f8)

---

## 🚀 Tecnologias Utilizadas

* **Python 3.10+**
* **Flask 3.0+ & Flask-OpenAPI3 (4.3.2)** — Framework web micro com geração automática de documentação Swagger/RapiDoc.
* **Scikit-Learn 1.6.1 & Joblib (1.6.0)** — *Pipeline* de classificação embarcado (`SimpleImputer` + estimador otimizado) com versões fixadas para evitar *train-serving skew* e garantir compatibilidade de desserialização.
* **Pandas (3.1.2) & NumPy (2.4.6)** — Manipulação e vetorização dos dados tabulares da telemetria BMS.
* **SQLAlchemy (2.1.10)** — ORM relacional para persistência do histórico de diagnósticos em **SQLite 3**.
* **Pydantic (2.14.4)** — Validação rigorosa de contratos DTO e limites físicos dos sensores BMS veiculares.
* **Flask-CORS (6.0.5)** — Habilitação de requisições *Cross-Origin* para integração com o front-end.
* **Pytest (9.2.0) & Flake8 (7.5.0)** — Auditoria automatizada de métricas do modelo (*Quality Gate*), testes funcionais caixa-preta (`CT01` a `CT12`) e análise estática PEP-8.

---

## 🏛️ Arquitetura do Projeto & Estrutura de Arquivos

O serviço combina o padrão **MVC (Model-View-Controller)** com uma camada dedicada de **Machine Learning (`ml/`)** aderente aos princípios **SOLID** (Responsabilidade Única, Inversão de Dependência e padrão *Singleton* para carregamento do artefato `.pkl`):

```text
voltguard-backend/
├── artifacts/                    # Artefatos binários e de auditoria gerados no Colab
│   ├── lfp_soh_model.pkl              # Pipeline Scikit-Learn completo serializado
│   └── golden_dataset.csv             # Conjunto de teste holdout inédito para PyTest
├── controllers/                  # Camada de Controle (Rotas REST & Transações)
│   └── prediction_controller.py       # Endpoints POST, GET, PUT (recálculo) e DELETE por ID
├── data/                         # Versionamento do dataset bruto para reprodutibilidade
│   └── ev_battery_health_lfp.csv      # Base EV Battery Health & Degradation (Kaggle)
├── database/                     # Diretório de persistência do banco SQLite (db.sqlite3)
├── ml/                           # Camada de Inteligência Artificial (Princípios SOLID)
│   ├── loader.py                      # Carregador (SRP): leitura e validação de features
│   ├── predictor.py                   # Modelo (SRP/Singleton): carga do .pkl e limiar calibrado
│   └── evaluator.py                   # Avaliador (SRP): cálculo de acurácia, precisão e recall
├── model/                        # Camada de Dados (ORM / SQLAlchemy & SQLite 3)
│   └── prediction.py                  # Mapeamento ORM da tabela LFP_BATTERY_DIAGNOSES
├── notebook/                     # Experimentação e treinamento reprodutível
│   └── lfp_soh_model_training.ipynb   # Pipeline Google Colab (10-Fold CV + GridSearchCV)
├── schemas/                      # DTOs, Validações Físicas Pydantic v2 & OpenAPI
│   └── prediction.py                  # Contratos de rota, entrada BMS, resposta e erro
├── tests/                        # Suíte Automatizada de Qualidade (PyTest)
│   ├── conftest.py                    # Fixtures e isolamento de banco de testes
│   ├── test_model.py                  # Quality Gate de desempenho do modelo (.pkl)
│   └── test_api.py                    # Testes caixa-preta (CT01 a CT12: Limite e CRUD)
├── app.py                        # Ponto de entrada Flask-OpenAPI3, CORS e rotas
├── requirements.txt              # Gerenciador de dependências Python
└── .flake8                       # Configuração de análise estática PEP-8
```

### 📂 Detalhamento das Camadas do Back-End

- **`ml/` (Camada de Machine Learning — SOLID):**
  - **`loader.py` (`Carregador`):** Lê arquivos CSV (como o `golden_dataset.csv`), valida a presença das $6$ colunas físicas na ordem canônica e separa a matriz de entrada $X$ do vetor alvo $y$.
  - **`predictor.py` (`Modelo`):** Carrega o *pipeline* `.pkl` uma única vez em memória (*Singleton*) para baixa latência e aplica o limiar de decisão calibrado (`DECISION_THRESHOLD = 0.25`) sobre `predict_proba()`.
  - **`evaluator.py` (`Avaliador`):** Calcula de forma padronizada as métricas de classificação (`accuracy`, `precision`, `recall` e `f1_score`) aplicando o mesmo limiar calibrado sobre conjuntos de validação.
- **`controllers/` (Controladores REST):**
  - **`prediction_controller.py`:** Orquestra a recepção dos indicadores BMS, aciona o módulo `Modelo.predizer()` e gerencia as transações (`commit`/`rollback`) de criação (`POST`), listagem (`GET`), edição com recálculo (`PUT` por ID) e exclusão individual (`DELETE` por ID) no SQLite.
- **`model/` (Mapeamento de Dados / ORM):**
  - **`prediction.py`:** Define a engine SQLite, a sessão transacional e a entidade relacional `LfpBatteryDiagnosis`, responsável por armazenar os parâmetros enviados e o diagnóstico emitido.
- **`schemas/` (Validação DTO & Swagger):**
  - **`prediction.py`:** Define `PredictionPathSchema` e `LfpBatteryInputSchema` com restrições físicas estritas (`ge` / `le`) para bloquear leituras absurdas de sensores antes mesmo da inferência (`HTTP 422`).

---

## 🛢️ Modelagem do Banco de Dados & DER

O banco de dados relacional **SQLite 3** (`database/db.sqlite3`) é gerenciado pelo ORM **SQLAlchemy 2.0**, garantindo histórico auditável de todas as análises de telemetria submetidas à API.

```mermaid
erDiagram
    LFP_BATTERY_DIAGNOSES {
        INTEGER id PK "Auto-incremento"
        INTEGER cycle_count "Ciclos acumulados [0 a 5000]"
        FLOAT battery_temp_c "Temperatura média (°C) [-30.0 a 90.0]"
        FLOAT internal_resistance_mohm "Resistência interna (mOhm) [1.0 a 250.0]"
        FLOAT fast_charge_pct "Percentual recarga rápida DC (%) [0.0 a 100.0]"
        FLOAT avg_c_rate "Taxa média C-rate [0.01 a 5.0]"
        FLOAT depth_of_discharge_pct "Profundidade descarga (%) [5.0 a 100.0]"
        VARCHAR20 prediction_label "Diagnóstico: healthy ou degraded"
        FLOAT probability_degraded "Probabilidade de degradação [0.0 a 1.0]"
        DATETIME created_at "Carimbo de Data/Hora UTC"
    }
```

---

## 📋 Detalhamento dos Parâmetros de Telemetria (BMS)

### 1. Atributos de Entrada ($X$) e Limites Físicos do BMS (`LfpBatteryInputSchema`)

Selecionamos $6$ indicadores físico-operacionais representativos das quatro dimensões medidas pelo BMS veicular no dataset (padrões de uso, comportamento de recarga, ambiente térmico e medições elétricas):

| Atributo Padronizado no Sistema | Unidade | Faixa Física Válida | Significado Eletroquímico e Operacional |
| :--- | :--- | :--- | :--- |
| **`cycle_count`** | $\text{ciclos}$ | $[0;\; 5000]$ | Contagem acumulada de ciclos equivalentes de carga/descarga do *pack* |
| **`battery_temp_c`** | $^\circ\text{C}$ | $[-30,0;\; 90,0]$ | Temperatura média operacional das células registrada pelo BMS |
| **`internal_resistance_mohm`** | $\text{m}\Omega$ | $[1,0;\; 250,0]$ | Resistência interna ôhmica/polarização (indicador direto de envelhecimento LFP) |
| **`fast_charge_pct`** | $\%$ | $[0,0;\; 100,0]$ | Percentual de sessões realizadas em recarga rápida DC (alta corrente) |
| **`avg_c_rate`** | $\text{C-rate}$ ($\text{h}^{-1}$) | $[0,01;\; 5,00]$ | Taxa média de corrente normalizada pela capacidade nominal do *pack* |
| **`depth_of_discharge_pct`** | $\%$ | $[5,0;\; 100,0]$ | Profundidade média de descarga ($\text{DoD}$) por ciclo operacional |

#### 🔍 Detalhamento Físico de Cada Indicador:
- **`cycle_count` (Integer / Obrigatório):** Quantidade total de ciclos equivalentes acumulados pelo *pack* LFP do veículo elétrico. Apesar da alta durabilidade da estrutura olivina ($\text{LiFePO}_4$), a ciclagem elevada promove perda gradual de inventário de lítio ativo.
- **`battery_temp_c` (Float / Obrigatório):** Temperatura média registrada pelos termistores do BMS. Operações contínuas acima de $40^\circ\text{C}$ aceleram o crescimento da camada passivadora SEI (*Solid Electrolyte Interphase*).
- **`internal_resistance_mohm` (Float / Obrigatório):** Resistência interna medida por pulso ($\text{m}\Omega$). O aumento da impedância interna eleva a queda ôhmica sob aceleração/recarga e reduz a potência útil do veículo.
- **`fast_charge_pct` (Float / Obrigatório):** Proporção percentual de recargas rápidas em corrente contínua (DC *fast charging*). Correntes elevadas durante a recarga aumentam o risco de deposição metálica de lítio (*lithium plating*) no ânodo de grafite.
- **`avg_c_rate` (Float / Obrigatório):** Taxa média de corrente normalizada pela capacidade nominal ($\text{C-rate} = P_{\text{kW}} / E_{\text{kWh}}$). Valores altos indicam regime severo de solicitação elétrica.
- **`depth_of_discharge_pct` (Float / Obrigatório):** Profundidade média de descarga ($\text{DoD}$) por ciclo. Ciclos profundos próximos a $100\%$ impõem maior estresse mecânico nos eletrodos.

### 2. Atributos de Saída Calculados pelo Modelo (`DiagnosisResponseSchema`)

- **`prediction_label` (String):** Classificação binária emitida pelo *pipeline* (aplicando `DECISION_THRESHOLD = 0.25`):
  - **`healthy` (`0`):** *Pack* LFP operando dentro da janela nominal de retenção de capacidade ($\text{SoH} \ge 85,0\%$).
  - **`degraded` (`1`):** Alerta preventivo de degradação ($\text{SoH} < 85,0\%$), recomendando inspeção antes do fim de vida útil automotivo ($\text{EoL} = 80,0\%$).
- **`probability_degraded` (Float / $[0,0;\; 1,0]$):** Probabilidade posterior estimada pelo classificador de o *pack* pertencer à classe `degraded`.

---

## 🧠 Especificação do Sistema Inteligente & Pipeline de ML

### 1. Contexto Técnico, Engenharia de Dados e Prevenção de *Data Leakage*

- **Dataset Base:** *EV Battery Health & Degradation Dataset* (`vinay24baghira` — Kaggle), filtrado exclusivamente para a química **`LFP`** ($13.945$ registros reais de veículos elétricos) e versionado em `data/ev_battery_health_lfp.csv`.
- **Definição Preventiva da Classe Alvo ($Y$):** Como o fim de vida útil automotivo ($\text{EoL}$) ocorre em $\text{SoH} = 80,0\%$, adotamos o corte preventivo em **$\text{SoH} = 85,0\%$**:
  - `0` (**`healthy`**): $\text{SoH} \ge 85,0\%$ (operação nominal).
  - `1` (**`degraded`**): $\text{SoH} < 85,0\%$ (alerta preventivo de manutenção).
- - **Prevenção de *Target Leakage* e Minimização de Dados:** Antes da divisão treino/teste ($80\% / 20\%$ estratificado), descartamos explicitamente:
  - `state_of_health_pct` e `capacity_fade_pct` ($100\% - \text{SoH}$), por conterem matematicamente a própria resposta do alvo e exigirem ensaio completo não disponível em tempo real no BMS;
  - `remaining_useful_life_cycles` ($\text{RUL}$), por ser uma grandeza futura (*look-ahead*) conhecida apenas ao fim da vida útil da bateria;
  - `degradation_category` e `failure_risk_label`, por serem rótulos derivados diretamente do estado de degradação;
  - Identificadores de unidade/veículo, prevenindo tanto memorização espúria pelo modelo quanto violação de privacidade (LGPD).
- **Tratamento de Ruído, Escalas Distintas e Calibração de Limiar:** Como `cycle_count` ($0$ a $5000$) e `avg_c_rate` ($0,01$ a $5,00$) operam em ordens de grandeza distintas e a base contém lacunas pontuais de leitura (*missing values*), o *pipeline* encapsula **`SimpleImputer(strategy="median")`** ajustado exclusivamente nos *folds* de treino (`StratifiedKFold(10)`). Na etapa de inferência, aplica-se o limiar calibrado **`DECISION_THRESHOLD = 0.25`** para minimizar falsos negativos em frotas elétricas.

### 2. MVP Canvas — *VoltGuard LFP-Health ML*

| Bloco | Definição |
| :--- | :--- |
| **Proposta de Valor** | Diagnosticar preventivamente a degradação ($\text{SoH} < 85,0\%$) de *packs* de baterias $\text{LiFePO}_4$ em veículos elétricos a partir da telemetria operacional do BMS, apoiando decisões de manutenção de frota antes da perda crítica de autonomia ($\text{EoL} = 80,0\%$). |
| **Personas** | Engenheiro de Manutenção de Frotas Elétricas, Especialista em Diagnóstico de Pós-Venda Automotivo e Gestor de Ativos $\text{EV}$. |
| **Jornadas Principais** | 1. Submeter os $6$ indicadores operacionais do BMS veicular via API REST ou interface web.<br>2. Obter em tempo real a classificação (`healthy` ou `degraded`), a probabilidade associada e gerenciar o histórico persistido no SQLite (`GET`, `PUT` com recálculo e `DELETE` por ID). |
| **Métricas de Validação** | Acurácia $\ge 95,0\%$, *Recall* da classe `degraded` $\ge 85,0\%$ (via limiar calibrado `0.25`) e latência de inferência $< 100\text{ ms}$. |

### 3. História de Usuário e Critérios de Aceitação (BDD)

> **História de Usuário:**
> **Como** engenheiro de manutenção de frotas de veículos elétricos,
> **quero** submeter, consultar, editar e gerenciar os indicadores operacionais acumulados do *pack* de baterias $\text{LiFePO}_4$ em uma API integrada a um modelo preditivo,
> **para** identificar antecipadamente veículos em processo de degradação ($\text{SoH} < 85,0\%$) e programar intervenções preventivas antes da queda de autonomia em rota.

```gherkin
Funcionalidade: Diagnóstico Preditivo de Saúde de Baterias LFP em Veículos Elétricos

  Cenário: Classificação bem-sucedida de pack LFP em operação
    Dado que o modelo de classificação LFP está carregado em memória na API
    E os 6 indicadores operacionais respeitam os limites físicos do BMS veicular
    Quando o cliente envia uma requisição POST para "/api/v1/predict"
    Então a API retorna status HTTP 200
    E a resposta apresenta a classe predita ("healthy" ou "degraded") e a probabilidade de degradação
    E o diagnóstico é persistido no banco de dados SQLite

  Cenário: Rejeição de parâmetros fora dos limites físicos (ISO/IEC 25010 - Proteção contra erros)
    Dado que o cliente informa um percentual de recarga rápida inválido (fast_charge_pct = 100.1) ou ciclos negativos
    Quando o cliente envia a requisição POST para "/api/v1/predict"
    Então a API bloqueia a inferência e retorna status HTTP 422 (Unprocessable Entity)
    E detalha qual atributo violou os limites físicos do domínio

  Cenário: Edição de telemetria BMS com recálculo preditivo e exclusão individual
    Dado que existe um diagnóstico persistido no SQLite
    Quando o cliente envia uma requisição PUT para "/api/v1/predictions/{id}" com novos parâmetros BMS
    Então a API recalcula a predição no pipeline .pkl e atualiza o registro (HTTP 200)
    E quando envia DELETE para "/api/v1/predictions/{id}", remove apenas o registro alvo (HTTP 200)

  Cenário: Auditoria automatizada de desempenho antes de release (Quality Gate)
    Dado o conjunto de teste estratificado inédito (Golden Dataset LFP)
    Quando a suíte PyTest executa a verificação do artefato serializado (.pkl)
    Então a acurácia global deve ser maior ou igual a 0.95
    E o recall da classe "degraded" deve ser maior ou igual a 0.85
```

### 4. Matriz PerSpecML e ML Canvas

| Dimensão | Especificação Técnica |
| :--- | :--- |
| **Tarefa de ML** | Classificação supervisionada binária (`healthy` vs. `degraded`) sobre dados tabulares numéricos do BMS veicular. |
| **Atributos de Entrada ($X$)** | `cycle_count` ($[0; 5000]$), `battery_temp_c` ($[-30; 90]^\circ\text{C}$), `internal_resistance_mohm` ($[1; 250]\;\text{m}\Omega$), `fast_charge_pct` ($[0; 100]\%$), `avg_c_rate` ($[0,01; 5,0]\text{ C}$) e `depth_of_discharge_pct` ($[5; 100]\%$). |
| **Modo de Inferência** | *On-line* síncrono via endpoint REST (`POST /api/v1/predict` e `PUT /api/v1/predictions/{id}`), com *pipeline* `.pkl` embarcado em memória (padrão *Singleton*) e limiar calibrado `0.25`. |
| **Engenharia de Atributos** | Encapsulamento via `sklearn.pipeline.Pipeline` com `SimpleImputer(strategy="median")` ajustado exclusivamente no conjunto de treino; modelo vencedor `cart-orig` (`DecisionTreeClassifier(criterion='gini', max_depth=4)`). |
| **Segurança e Privacidade (LGPD)** | Base composta exclusivamente por telemetria físico-operacional de baterias veiculares, sem dados pessoais identificáveis (PII); sanitização estrita de *payloads* via Pydantic e suporte a CORS. |

### 5. Pipeline de Ciência de Dados (`notebook/lfp_soh_model_training.ipynb`)

O treinamento foi estruturado no Google Colab carregando o dataset diretamente via URL `raw` do GitHub para assegurar reprodutibilidade:

1. **Validação Cruzada Estratificada ($k = 10$):** Comparação sistemática entre **KNN**, **Árvore de Decisão (CART)**, **Naïve Bayes** e **SVM (RBF)** sob três regimes de escala (com imputação mediana integrada): dados originais (`-orig`), padronizados (`StandardScaler` — `-padr`) e normalizados (`MinMaxScaler` — `-norm`).
2. **Otimização de Hiperparâmetros (`GridSearchCV`):** Ajuste fino utilizando o mesmo `StratifiedKFold(10)`, selecionando o *pipeline* **`cart-orig`** (`DecisionTreeClassifier` com critério `gini` e `max_depth=4`), que atingiu **$99,54\%$ de acurácia média na CV** e **$99,64\%$ no teste inédito** sem *overfitting*.
3. **Exportação de Artefatos:** Persistência do conjunto de validação *holdout* inédito (`artifacts/golden_dataset.csv`) **antes** do retreino completo e serialização do *pipeline* vencedor (`artifacts/lfp_soh_model.pkl`) para auditoria contínua.

### 6. Reflexão sobre Desenvolvimento de Software Seguro

Aplicando os princípios de **Desenvolvimento de Software Seguro** ao contexto de telemetria de baterias em veículos elétricos ($\text{EV}$), o **VoltGuard** incorpora quatro mecanismos de proteção e privacidade desde a concepção (*Security & Privacy by Design*):

1. **Anonimização e Minimização de Dados (LGPD):** Durante a preparação do *dataset* e na definição do contrato da API, quaisquer identificadores de veículo, chassi (VIN), proprietário ou localização geográfica são descartados. O modelo opera exclusivamente sobre $6$ grandezas físico-operacionais anônimas do *pack* (`cycle_count`, `battery_temp_c`, `internal_resistance_mohm`, `fast_charge_pct`, `avg_c_rate`, `depth_of_discharge_pct`), impossibilitando a reidentificação de condutores ou frotas.
2. **Validação Defensiva de Fronteira (*Input Validation* — OWASP):** Todos os *payloads* recebidos pela API passam por validação estrita de tipo e faixa física via **Pydantic v2** (`LfpBatteryInputSchema`), bloqueando injeção de tipos malformados ou valores fisicamente impossíveis (`HTTP 422`) antes que atinjam o modelo ou o banco de dados.
3. **Prevenção de *SQL Injection* via ORM:** Toda a persistência no SQLite é realizada por meio de consultas parametrizadas do **SQLAlchemy**, eliminando concatenação direta de strings SQL.
4. **Integridade da Cadeia de Suprimentos de ML (*Model Provenance*):** Como arquivos serializados com `joblib`/`pickle` podem representar risco de execução arbitrária caso adulterados, o back-end carrega o artefato apenas de diretório interno controlado (`artifacts/lfp_soh_model.pkl`), nunca aceitando *uploads* externos de modelos, além de validar seu comportamento via *Quality Gate* automatizado no `PyTest`.


---

## 🧪 Endpoints da API (Resumo RESTful)

| Categoria | Método | Rota | Descrição | Status Esperados |
| :--- | :---: | :--- | :--- | :--- |
| **Diagnóstico ML** | `POST` | `/api/v1/predict` | Executa a classificação LFP (`threshold = 0.25`) e persiste no SQLite | `200 OK`, `422 Unprocessable Entity`, `500` |
| **Histórico** | `GET` | `/api/v1/predictions` | Lista os $20$ diagnósticos mais recentes persistidos | `200 OK` |
| **Histórico / ML** | `PUT` | `/api/v1/predictions/{prediction_id}` | Atualiza os $6$ indicadores BMS de um registro e **recalcula** o diagnóstico | `200 OK`, `404 Not Found`, `422`, `500` |
| **Histórico** | `DELETE` | `/api/v1/predictions/{prediction_id}` | Remove um diagnóstico específico pelo seu `id` | `200 OK`, `404 Not Found` |

---

## 📌 Sequência Recomendada para Testes da API (Workflow do Avaliador)

Para validar e testar a API no **Swagger UI** de forma fluida, siga a ordem sugerida abaixo:

1. **`GET /api/v1/predictions` (Passo Inicial Recomendado):** Execute esta rota primeiro para verificar o estado atual do banco SQLite e visualizar diagnósticos já registrados.
2. **`POST /api/v1/predict` (Cenário EV Saudável):** Envie uma telemetria nominal (ex.: `cycle_count: 250`, `battery_temp_c: 24.0`, `internal_resistance_mohm: 12.5`, `fast_charge_pct: 10.0`, `avg_c_rate: 0.75`, `depth_of_discharge_pct: 45.0`) e observe o retorno `healthy` com status `200 OK` (anote o `id` retornado).
3. **`POST /api/v1/predict` (Cenário EV Degradado):** Envie uma telemetria severa (ex.: `cycle_count: 3100`, `battery_temp_c: 46.5`, `internal_resistance_mohm: 88.0`, `fast_charge_pct: 82.0`, `avg_c_rate: 2.80`, `depth_of_discharge_pct: 92.0`) para validar a detecção preventiva `degraded`.
4. **`POST /api/v1/predict` (Teste de Fronteira Inválida):** Teste um valor fora do limite físico (ex.: `cycle_count: -1` ou `fast_charge_pct: 100.1`) para confirmar o bloqueio preventivo com `422 Unprocessable Entity`.
5. **`PUT /api/v1/predictions/{prediction_id}` e `DELETE /api/v1/predictions/{prediction_id}`:** Atualize o registro criado no Passo 2 enviando parâmetros degradados para confirmar o recálculo automático para `degraded` (`200 OK`), e em seguida remova-o pelo seu `id` (`200 OK`).

---

## 🛡️ Garantia de Qualidade e Estratégia de Testes

### 1. Auditoria Automatizada do Modelo (`tests/test_model.py`)

Carrega o artefato serializado `artifacts/lfp_soh_model.pkl` e o conjunto inédito `artifacts/golden_dataset.csv`, validando automaticamente se **Acurácia** ($\ge 0,95$) e **Recall** ($\ge 0,85$) atendem aos limiares estabelecidos nos critérios de aceitação (BDD) antes de qualquer *release*.

### 2. Casos de Teste Caixa-Preta (`tests/test_api.py`)

Projetados aplicando **Particionamento em Classes de Equivalência**, **Análise do Valor Limite** e **Validação CRUD**:

| Caso de Teste | Técnica | Condição Avaliada | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CT01** | Partição Válida (Interior) | Todos os $6$ indicadores em valores operacionais nominais | `HTTP 200` + predição e gravação no SQLite |
| **CT02** | Valor Limite (Mínimo Válido) | Fronteira inferior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT03** | Valor Limite (Máximo Válido) | Fronteira superior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT04** | Valor Limite (Inválido Inferior) | `cycle_count = -1` ($< 0$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT05** | Valor Limite (Inválido Superior) | `fast_charge_pct = 100.1` ($> 100,0\%$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT06** | Valor Limite (Inválido Inferior) | `internal_resistance_mohm = 0.9` ($< 1,0\;\text{m}\Omega$) | `HTTP 422` |
| **CT07** | Valor Limite (Inválido Superior) | `depth_of_discharge_pct = 100.1` ($> 100,0\%$) | `HTTP 422` |
| **CT08** | Partição Inválida (Tipo) | String não numérica enviada em atributo numérico (`battery_temp_c = "alta"`) | `HTTP 422` |
| **CT09** | Integração (Persistência) | Consulta `GET /api/v1/predictions` após inferências | `HTTP 200` + lista de registros persistidos |
| **CT10** | CRUD & Recálculo ML | `PUT /api/v1/predictions/{id}` atualizando telemetria nominal para degradada | `HTTP 200` + registro atualizado e recalculado |
| **CT11** | Tratamento de Erro (404) | `PUT /api/v1/predictions/999999` para ID inexistente | `HTTP 404 Not Found` |
| **CT12** | CRUD (Exclusão Individual) | `DELETE /api/v1/predictions/{id}` em registro válido e repetição no mesmo ID | `HTTP 200` na primeira chamada e `HTTP 404` na segunda |

---

## ⚙️ Como Executar o Back-End Localmente

### 1. Clonar o Repositório
```bash
git clone https://github.com/lorragcc/voltguard-backend.git
cd voltguard-backend
```

### 2. Criar e Ativar o Ambiente Virtual (`venv`)
- **Windows (PowerShell / CMD):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  python3 -m venv env
  source env/bin/activate
  ```

> **Nota para Windows (PowerShell):** Caso receba um erro de permissão ao ativar o ambiente virtual (`ps1 não pode ser carregado`), execute o comando abaixo no PowerShell antes de ativar:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Ou utilize o terminal **Command Prompt (CMD)**.

### 3. Instalar Dependências
```bash
pip install -r requirements.txt
```

### 4. Executar Análise Estática e Testes Automatizados
```bash
# Validação de estilo e boas práticas PEP-8
flake8 .

# Execução dos 14 testes (Quality Gate do .pkl + testes caixa-preta CT01 a CT12)
pytest -v
```

### 5. Executar a Aplicação
```bash
python app.py
```
O servidor estará acessível em `http://127.0.0.1:5000`.

---

## 📑 Documentação Interativa (OpenAPI 3 / Swagger)

Com a API em execução, acesse no navegador:
- **Swagger UI:** [http://127.0.0.1:5000/openapi/swagger](http://127.0.0.1:5000/openapi/swagger)
- **RapiDoc:** [http://127.0.0.1:5000/openapi/rapidoc](http://127.0.0.1:5000/openapi/rapidoc)
- **Especificação JSON OpenAPI:** [http://127.0.0.1:5000/openapi/openapi.json](http://127.0.0.1:5000/openapi/openapi.json)
