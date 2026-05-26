# MBA IA - Pull, Otimização e Avaliação de Prompts com LangChain e LangSmith

## Objetivo

Este projeto implementa um pipeline completo de Prompt Engineering utilizando LangChain e LangSmith para:

1. Fazer pull de prompts de baixa qualidade do LangSmith Prompt Hub
2. Refatorar e otimizar prompts utilizando técnicas avançadas de Prompt Engineering
3. Publicar os prompts otimizados novamente no LangSmith
4. Executar avaliações automatizadas utilizando métricas customizadas
5. Validar a qualidade dos prompts através de experimentos repetidos no LangSmith

---

# Tecnologias Utilizadas

- Python 3.11
- LangChain
- LangSmith
- OpenAI GPT-4o-mini
- OpenAI GPT-4o
- YAML
- Pytest

---

# Estrutura do Projeto

```bash
mba-ia-pull-evaluation-prompt/
├── prompts/
│   ├── bug_to_user_story_v1.yml
│   └── bug_to_user_story_v2.yml
│
├── datasets/
│   └── bug_to_user_story.jsonl
│
├── src/
│   ├── pull_prompts.py
│   ├── push_prompts.py
│   ├── evaluate.py
│   ├── run_experiment.py
│   ├── metrics.py
│   └── utils.py
│
├── results-img
│   ├── run01.png
│   ├── run02.png
│   └── table1.png
│
├── tests/
│   └── test_prompts.py
│
└── README.md
```

---

# Configuração do Ambiente

## 1. Criar ambiente virtual

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 2. Instalar dependências

```bash
pip install -r requirements.txt
```

---

## 3. Configurar variáveis de ambiente

Criar arquivo `.env`:

```env
LANGSMITH_API_KEY=
OPENAI_API_KEY=
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
EVAL_MODEL=gpt-4o
USERNAME_LANGSMITH_HUB=
LANGSMITH_PROJECT=prompt-optimization-challenge-resolved
```

---

# Ordem de Execução

## 1. Clone e configure o arquivo `.env`

```bash
cp .env.example .env
```

---

## 2. Fazer push do prompt otimizado para o LangSmith

```bash
python src/push_prompts.py
```

---

## 3. Executar avaliação local

```bash
python src/evaluate.py
```

Esta etapa:

- executa o dataset localmente
- calcula métricas customizadas
- publica traces no LangSmith

---

## 4. (Opcional) Executar experimentos oficiais no LangSmith

```bash
python src/run_experiment.py
```

Esta etapa:

- executa experimentos oficiais do LangSmith
- gera dashboards comparativos
- publica métricas agregadas
- executa múltiplas repetições automaticamente

---

# Técnicas Aplicadas (Fase 2)

## FEW-SHOT LEARNING

Foi utilizado para fornecer contexto adicional sobre os cenários simples, médios e complexos, reduzindo a necessidade de inferência por parte do agente e aumentando aderência estrutural ao dataset.

```text
seção: FEW-SHOT EXAMPLES
EXEMPLO 1 — BUG SIMPLES
EXEMPLO 2 — BUG MÉDIO
EXEMPLO 3 — BUG COMPLEXO
```

---

## ROLE-PROMPTING

Eu utilizei a técnica de Role Prompting para direcionar o modelo a atuar como um Product Manager sênior, buscando obter respostas mais consistentes, técnicas e alinhadas às práticas de mercado, aumentando clareza, precisão e preservação de contexto; além disso, em arquiteturas MoE (Mixture of Experts), essa especialização também pode favorecer roteamento mais consistente ao ativar subconjuntos de parâmetros mais relevantes para a função atribuída ao agente.

```text
Você é um Product Manager sênior especializado em:
Sua responsabilidade é transformar relatos de bugs, chats de suporte,
incidentes operacionais e problemas técnicos em:
```

---

## STRUCTURED-OUTPUT

No caso de uma solução agregadora de fontes para um público específico (N clientes -> time de suporte ou desenvolvimento), uma saída estruturada e padronizada facilita o entendimento por parte dos times consumidores, além de servir como fonte de verdade padronizada para outros agentes, pipelines automatizados e esteiras que dependem de um formato consistente.

```text
seção: FORMATO OBRIGATÓRIO DE SAÍDA
```

---

## CHAIN-OF-THOUGHT

A técnica foi utilizada para garantir que a forma de trabalho do agente permanecesse consistente entre diferentes prompts e entradas. Como o produto possui etapas concretas de análise (identificar atores, ação, problema e contexto), o CoT permite controle fino do processo de reasoning, definindo etapas explícitas de raciocínio e reduzindo deriva semântica durante a geração.

```text
seção: PROCESSO DE ANÁLISE
```

---

## CONSTRAINT-BASED-GENERATION

Foram utilizadas regras fortes e universais para limitar o comportamento do agente independentemente do cenário processado. Como o tipo de trabalho exercido é analítico e não criativo, regras explícitas ajudam a reduzir alucinações, invenção de dados e perda de consistência estrutural.

```text
seção: PRINCÍPIOS OBRIGATÓRIOS
```

---

## CONTEXT-PRESERVATION

O agente representa a primeira camada de análise de incidentes, portanto toda informação fornecida deve ser preservada da forma mais fiel possível ao relato original, evitando arredondamentos, inferências excessivas, ocultamentos ou perda de detalhes técnicos.

```text
seção: REGRAS DE COMPLETUDE
```

---

## ACCEPTANCE-CRITERIA-GENERATION

Problemas reportados devem possuir critérios de aceite claros, objetivos e auditáveis. Critérios excessivamente genéricos ou não testáveis podem tornar a história impossível de validar operacionalmente.

```text
seção: REGRAS PARA CRITÉRIOS DE ACEITE
```

---

# Resultados Finais

## Dashboard público do LangSmith

https://smith.langchain.com/public/274c0f9a-7ef5-4570-90c9-396f9257b6c6/d

---

## Métricas Finais

| Métrica | Resultado |
|---|---|
| Clarity | 0.927 |
| F1-Score | 0.972 |
| Precision | 0.941 |

Todos os resultados ficaram acima do threshold mínimo de 0.9 exigido pelo desafio.

---

## Screenshots das Avaliações

- `results-img/run01.png`
- `results-img/run02.png`

---

## Comparação v1 vs v2

- `results-img/table1.png`
- Execuções 1, 2 e 3 representam o prompt ruim (v1)
- Execuções 4-7 representam o prompt otimizado (v2)

---

# Evidências no LangSmith

O projeto contém:

- dataset com 15 exemplos
- execuções repetidas dos prompts
- tracing detalhado
- métricas agregadas
- comparação entre versões
- experimentos oficiais utilizando `langsmith.evaluation.evaluate()`

---

# Testes de Validação

```bash
pytest tests/test_prompts.py
```

Testes implementados:

- validação do system prompt
- validação de role prompting
- validação de markdown
- validação de few-shot
- validação de TODOs
- validação de técnicas mínimas

---

# Considerações Finais

Durante o processo de otimização foi possível observar que:

- Few-shot Learning teve o maior impacto em estabilidade estrutural
- Role Prompting melhorou consistência semântica
- Constraint-Based Generation reduziu deriva do modelo
- Context Preservation aumentou significativamente o F1-Score
- Structured Output melhorou integração com pipelines automatizados
- Chain-of-Thought melhorou completude e cobertura

Também foi observado que prompts excessivamente longos aumentam:

- custo
- latência
- verbosity

Por isso foram realizados refinamentos iterativos buscando equilíbrio entre:

- completude
- precisão
- clareza
- concisão

