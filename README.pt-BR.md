# DocMind: assistente RAG para o mercado de ações brasileiro

🇺🇸 [Read in English](README.md)

[![Tests](https://github.com/miguel-piedade-cs/Chat_Bot_analise_financeira/actions/workflows/tests.yml/badge.svg)](https://github.com/miguel-piedade-cs/Chat_Bot_analise_financeira/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/miguel-piedade-cs/Chat_Bot_analise_financeira/blob/main/notebooks/CKP02_DocMind_RAG.ipynb)

Um chatbot educacional que responde perguntas sobre **análise de ações e mercado de capitais brasileiro**, fundamentando cada resposta em documentos oficiais da Comissão de Valores Mobiliários (CVM) e citando os trechos exatos que utilizou.

Desenvolvido com Python, LangChain, ChromaDB, Ollama, RAGAS e Gradio.

> **Aviso:** este projeto tem finalidade apenas educacional. Ele não fornece cotações em tempo real, recomendações personalizadas de investimento nem qualquer garantia de rentabilidade.

---

## Visão geral

O DocMind (dentro da aplicação, o assistente se chama **AnalistaBot**) é voltado a estudantes e investidores iniciantes que querem entender instrumentos financeiros, riscos e mecanismos de proteção ao investidor. Ele usa *Retrieval-Augmented Generation* (RAG): em vez de responder só com o que o modelo sabe, recupera trechos relevantes de uma base de documentos selecionada e gera a resposta apenas a partir deles.

Além do chatbot, o projeto é um pequeno **exercício de medição**: duas estratégias de chunking são comparadas com um framework de avaliação automática (RAGAS), as notas brutas de cada execução ficam versionadas em `resultados/` e a variação entre execuções é relatada em vez de escondida.

O pipeline é dividido em módulos reutilizáveis. A função `app.rag.buscar(consulta)` expõe a recuperação para que ela possa ser usada como ferramenta por um agente.

## Funcionalidades

- **Respostas fundamentadas com citações:** cada resposta cita IDs de chunks (por exemplo, `[512_000191]`) que apontam para arquivo, página e URL oficial. Respostas que citam um chunk não recuperado são rejeitadas.
- **Filtragem por metadados:** restringe a recuperação por categoria de documento usando filtros `where` do ChromaDB.
- **Reranking opcional:** reordena os trechos recuperados com o cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Interface Gradio:** uma aba RAG (respostas com fontes), uma aba conversacional com memória de sessão (cerca de 1.200 tokens) e uma aba de saída estruturada.
- **Saídas estruturadas:** schemas Pydantic para validação e rastreamento de proveniência.
- **Avaliação com RAGAS:** estratégias de chunking comparadas por *faithfulness* e *answer relevancy*.
- **Testes offline:** 15 testes com pytest que rodam sem chave de API nem chamadas pagas (veja [Testes](#testes)).

## Base de conhecimento

Cinco publicações públicas da CVM, armazenadas em `data/documentos/`:

| Documento | Tema |
|---|---|
| Day Trade | Operações de curtíssimo prazo e seus riscos |
| BDR | Brazilian Depositary Receipts |
| MRP | Mecanismo de Ressarcimento de Prejuízos |
| Suitability | Adequação de produtos ao perfil do investidor |
| Investidor 60+ | Educação e proteção do investidor idoso |

Juntas, somam **160 páginas (152 com texto extraível)**. Títulos, categorias e links oficiais estão em `data/fontes.json`; os hashes SHA-256 dos PDFs estão registrados em `resultados/verificacao_entrega.json`.

## Arquitetura

```text
Documentos PDF / TXT / MD
        ↓ load
Extração de texto + metadados
        ↓ split
RecursiveCharacterTextSplitter
        ↓ embed
nomic-embed-text (Ollama, local)
        ↓ store
ChromaDB (persistente, local)
        ↓ retrieve
Busca semântica + filtro opcional por metadados (+ reranking opcional)
        ↓ generate
Gemma 4 via Ollama Cloud (temperature = 0)
        ↓
Resposta fundamentada com citação das fontes
```

- **Ingestão e preparação:** `app/documentos.py`
- **Indexação, recuperação e geração:** `app/rag.py`
- **Avaliação:** `app/evaluation.py`
- **Separadores do splitter:** `["\n\n", "\n", ". ", " ", ""]`
- **Banco vetorial:** `chromadb.PersistentClient`, com uma coleção por configuração de chunking (`analise_de_acoes_chunk_256`, `analise_de_acoes_chunk_512`)
- **Embeddings:** `nomic-embed-text` (768 dimensões), executado localmente pelo Ollama
- **Geração:** Gemma 4 pelo Ollama Cloud. O modelo é configurado como `gemma4:cloud`; quando a aplicação chama a API da nuvem diretamente, usa o identificador remoto `gemma4:31b` (é esse o nome que aparece no notebook).

## Experimento de chunking e avaliação

Foram comparadas duas configurações de chunking, ambas com sobreposição de 12,5%, usando as mesmas seis perguntas de teste (`data/perguntas_teste.json`). As respostas foram avaliadas com o [RAGAS](https://docs.ragas.io/) em:

- **Faithfulness:** o quanto a resposta é sustentada pelo contexto recuperado
- **Answer relevancy:** o quanto a resposta atende à pergunta

| Configuração | `chunk_size` | `chunk_overlap` | Chunks |
|---|---:|---:|---:|
| A | 256 | 32 | 835 |
| **B (escolhida)** | **512** | **64** | **448** |

Critério de escolha: maior *faithfulness* médio, com *answer relevancy* como desempate. Todas as execuções foram feitas **sem reranking**, para isolar o efeito do tamanho dos chunks.

### Resultados entre execuções

O RAGAS usa um LLM como avaliador, então as notas mudam de uma execução para outra mesmo com `temperature = 0`. Três execuções independentes estão guardadas no repositório:

| Execução | Onde estão os dados brutos | Faithfulness 256 | Faithfulness 512 | Relevancy 256 | Relevancy 512 |
|---|---|---:|---:|---:|---:|
| Execução de referência (09/10/2026) | `resultados/` | 0,8958 | **0,9237** | 0,8486 | **0,8964** |
| Execução do notebook (Colab) | saídas de `notebooks/CKP02_DocMind_RAG.ipynb` | 0,8427 | **0,9220** | 0,8705 | **0,8976** |
| Execução inicial | `resultados/experimento_inicial/` | 0,7952 | **0,8913** | **0,8606** | 0,7288 |

**Conclusões**

- A configuração B (512/64) teve o maior *faithfulness* médio nas três execuções, então a escolha é estável.
- O *answer relevancy* oscila mais: na execução inicial, uma resposta do 512 recebeu nota 0,0 de relevância, o que puxou a média para baixo e fez o 256 vencer nessa métrica naquela execução.
- Com apenas seis perguntas, diferenças de poucos centésimos estão dentro da variação entre execuções e devem ser lidas como indicativas.

Arquivos em `resultados/` (execução de referência):

- `ragas_comparacao.csv`: métricas por pergunta e configuração (12 linhas)
- `ragas_medias.csv`: médias por configuração
- `resumo_avaliacao.md`: resumo do experimento
- `evidencias_respostas.json`: respostas, contextos recuperados e fontes
- `configuracao_vencedora.json`: configuração escolhida
- `verificacao_entrega.json`: verificações automáticas de consistência (quantidade de documentos, páginas, linhas do RAGAS, validade das citações)

## Como executar

**Requisitos:** Python 3.11 ou 3.12, [Ollama](https://ollama.com/) instalado, acesso à internet para o modelo na nuvem e uma `OLLAMA_API_KEY` válida.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Preencha `OLLAMA_API_KEY` no `.env` (nunca publique esse arquivo) e baixe o modelo de embeddings:

```powershell
ollama pull nomic-embed-text
```

Execute o pipeline:

```powershell
python -m scripts.baixar_fontes   # opcional: baixa os PDFs de origem
python -m scripts.indexar         # cria o índice vetorial
python -m scripts.avaliar         # roda a avaliação RAGAS
python -m app.main                # abre a interface Gradio
```

A interface fica disponível em http://127.0.0.1:7860. Os PDFs em `data/documentos/` podem ser reutilizados sem baixar de novo.

Para ativar o reranking (instala o PyTorch, um download grande):

```powershell
pip install -r requirements-rerank.txt
```

Depois, defina `RAG_RERANK=1` no `.env` ou marque a opção na interface.

## Testes

```powershell
python -m pytest -q
```

A suíte não precisa de chave de API e não faz chamadas de rede ao modelo. Ela cobre:

- estrutura do projeto: sintaxe do Python, parâmetros de chunking (sobreposição entre 10% e 15%), manifesto das fontes com URLs oficiais, perguntas de teste e notebook válido
- validadores Pydantic (campos vazios, URL de origem ausente)
- indexação, cache e filtragem por metadados no ChromaDB, usando embeddings falsos determinísticos
- verificação das citações: respostas que citam chunks não recuperados, ou nenhum chunk, são rejeitadas
- a interface Gradio é montada e o módulo do RAGAS é importado

A mesma suíte roda a cada push pelo GitHub Actions (`.github/workflows/tests.yml`).

## Notebook

O `notebooks/CKP02_DocMind_RAG.ipynb` reproduz o pipeline completo, da indexação à comparação RAGAS. Clique no selo **Open in Colab** no topo, cadastre a `OLLAMA_API_KEY` nos **Secrets** do Colab e execute todas as células; a primeira célula clona este repositório. Ele também pode ser executado localmente, a partir da raiz do projeto, com `python -m scripts.executar_notebook`.

## Como adicionar seus próprios documentos

1. Coloque um arquivo PDF com texto, TXT ou Markdown (UTF-8) em `data/documentos/`.
2. Registre-o em `data/fontes.json` com `arquivo`, `titulo`, `url`, `tipo`, `data`, `categoria` e `instituicao`.
3. Execute `python -m scripts.indexar` para atualizar o índice.
4. Se a base de conhecimento mudou, revise as perguntas de teste e execute novamente `python -m scripts.avaliar`.

PDFs apenas escaneados precisam passar por OCR antes da ingestão.

## Limitações

- As respostas se limitam aos cinco documentos indexados e podem não cobrir outros temas.
- A avaliação usa só seis perguntas, então as métricas são indicativas, não definitivas.
- A mesma família de modelos (Gemma 4) gera as respostas e atua como avaliadora no RAGAS, o que pode inflar as notas.
- Algumas publicações descrevem regras vigentes na data de publicação; a regulamentação atual deve ser consultada.
- Na aba RAG, cada pergunta deve ser autossuficiente, porque o contexto vem dos documentos e não do histórico do chat.

## Próximos passos

- Expor `app.rag.buscar` como ferramenta em um fluxo com agentes
- Ampliar a base de documentos e o conjunto de perguntas de avaliação
- Usar outro modelo como avaliador no RAGAS e relatar médias de várias execuções

## Sobre

Desenvolvido por **Miguel Piedade** ([@miguel-piedade-cs](https://github.com/miguel-piedade-cs)) como parte do curso de Ciência da Computação da FIAP (São Paulo, Brasil).
