import os
import json
import time
from dotenv import load_dotenv
from pageindex import PageIndexClient
from openai import OpenAI

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

pi_client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

EXPERT_RULES = """
Route queries to the correct module using these rules:

M1  Neural Network Refresher   -> backprop, activations, optimizers, PyTorch basics
M2  Hardware                   -> GPU, TPU, Apple Silicon, compute infrastructure
M3  Transformers 101           -> attention, self-attention, encoder-decoder, MHA
M4  Tokenization               -> BPE, WordPiece, SentencePiece, Byte Latent Transformers
M5  Finetuning Architectures   -> hands-on BERT/GPT/T5 finetuning, Hugging Face
M6  KV Cache & Attention       -> KV cache, Flash Attention, MQA, GQA, RoPE, vLLM
M7  Scaling Laws               -> Kaplan, Chinchilla, compute-optimal training
M8  Mixture of Experts         -> MoE, sparse computation, Mixture of Depths
M9  Modern LLM Finetuning      -> LoRA, QLoRA, SFT, DPO, PPO, RLHF, GRPO, ORPO,
                                  quantization, TRL, Unsloth, synthetic data,
                                  reasoning models, evaluation, deployment
M10 SLM                        -> small language models, pruning, when SLM vs LLM
M11 Knowledge Distillation     -> student-teacher, soft labels, DistilBERT, DeepSeek-R1
M12 Hybrid Architectures       -> Mamba, RWKV, SSMs, Jamba, Nemotron, beyond Transformers
M13 Vision Foundations         -> ViT, patch embeddings, CLIP, SigLIP, DINOv2
M14 Visual Language Models     -> VLM architecture, aligner, multimodal reasoning
M15 Stable Diffusion & DiT     -> DDPM, latent diffusion, FLUX.1, ControlNet, DreamBooth
M16 Embedding Models           -> dense, sparse, binary, Matryoshka, MRL, fine-tuning
M17 RAG                        -> chunking, BM25, ColBERT, hybrid RAG, rerankers,
                                  self/corrective/adaptive/agentic RAG, Graph RAG,
                                  multi-modal RAG, ColPali, RAG security
M18 Context Engineering        -> prompt vs context engineering, memory architecture,
                                  context compression, KV cache, agent context lifecycle
M19 DSPy                       -> signatures, modules, MIPROv2, self-optimizing RAG
M20 Agents                     -> ReAct, MCP, LangGraph, CrewAI, browser agents,
                                  A2A, guardrails, observability, evaluation
M21 RL                         -> PPO, GRPO, DAPO, GSPO, CISPO, reward models,
                                  RLHF vs RLVR, policy gradient, DeepSeek-R1 training

Cross-cutting rules:
- "learning path / where to start"     -> M1 -> M2 -> M3 in order
- "production / deployment / serving"  -> M9 (quantization) + M20 (agents)
- "fine-tuning vs RAG"                 -> M9 + M17 + M18
- "multimodal / vision + language"     -> M13 + M14 + M17 (multi-modal RAG)
- "reasoning models / test-time RL"    -> M9 (reasoning) + M21 (GRPO/DAPO)
"""


def upload_and_index(pdf_path: str) -> str:
    print(f"Uploading: {pdf_path}")
    result = pi_client.submit_document(pdf_path)
    doc_id = result["doc_id"]
    print(f"Document ID: {doc_id}")

    print("Building tree index...")
    while True:
        status_result = pi_client.get_document(doc_id)
        status = status_result.get("status")
        print(f"Status: {status}")
        if status == "completed":
            print("Tree index ready.")
            break
        elif status == "failed":
            raise RuntimeError("Document processing failed. Check your PDF format.")
        time.sleep(5)

    return doc_id


def get_tree(doc_id: str) -> list:
    tree_result = pi_client.get_tree(doc_id, node_summary=True)
    return tree_result.get("result", [])


def print_tree(nodes: list, indent: int = 0):
    for node in nodes:
        prefix = "  " * indent + ("- " if indent > 0 else "")
        page = node.get("page_index", "?")
        print(f"{prefix}[{node['node_id']}] {node['title']}  (p.{page})")
        if node.get("nodes"):
            print_tree(node["nodes"], indent + 1)


def count_nodes(nodes: list) -> int:
    total = len(nodes)
    for n in nodes:
        if n.get("nodes"):
            total += count_nodes(n["nodes"])
    return total


def _compress_tree(nodes: list) -> list:
    out = []
    for n in nodes:
        entry = {
            "node_id": n["node_id"],
            "title": n["title"],
            "page": n.get("page_index", "?"),
            "summary": n.get("text", "")[:150],
        }
        if n.get("nodes"):
            entry["children"] = _compress_tree(n["nodes"])
        out.append(entry)
    return out


def llm_tree_search(query: str, tree: list, model: str = "gpt-4o") -> dict:
    compressed_tree = _compress_tree(tree)

    prompt = f"""You are given a query and a document's tree structure (like a Table of Contents).
Your task: identify which node IDs most likely contain the answer to the query.
Think step-by-step about which sections are relevant.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Reply ONLY in this exact JSON format:
{{
  "thinking": "<your step-by-step reasoning>",
  "node_list": ["node_id1", "node_id2"]
}}"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def llm_tree_search_with_expert(
    query: str, tree: list, expert_rules: str, model: str = "gpt-4o"
) -> dict:
    compressed_tree = _compress_tree(tree)

    prompt = f"""You are a domain expert analyzing a document.
Find all node IDs that most likely contain the answer to the query.
Use the expert routing rules below to guide your reasoning.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Expert Routing Rules (follow these carefully):
{expert_rules}

Reply ONLY in this JSON format:
{{
  "thinking": "<your reasoning, referencing the expert rules>",
  "node_list": ["node_id1", "node_id2"]
}}"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def find_nodes_by_ids(tree: list, target_ids: list) -> list:
    found = []
    for node in tree:
        if node["node_id"] in target_ids:
            found.append(node)
        if node.get("nodes"):
            found.extend(find_nodes_by_ids(node["nodes"], target_ids))
    return found


def generate_answer(query: str, nodes: list, model: str = "gpt-4o") -> str:
    if not nodes:
        return "No relevant sections found in the document."

    context_parts = []
    for node in nodes:
        context_parts.append(
            f"[Section: '{node['title']}' | Page {node.get('page_index', '?')}]\n"
            f"{node.get('text', 'Content not available.')}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are an expert document analyst.
Answer the question using ONLY the provided context.
For every claim you make, cite the section title and page number in parentheses.
Be concise and precise.

Question: {query}

Context:
{context}

Answer:"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def vectorless_rag(query: str, tree: list, verbose: bool = True) -> str:
    if verbose:
        print(f"Query: {query}")

    search_result = llm_tree_search(query, tree)
    node_ids = search_result.get("node_list", [])

    if verbose:
        print(f"Reasoning: {search_result.get('thinking', '')[:200]}...")
        print(f"Retrieved node IDs: {node_ids}")

    nodes = find_nodes_by_ids(tree, node_ids)

    if verbose:
        print(f"Sections found: {[n['title'] for n in nodes]}")

    answer = generate_answer(query, nodes)

    if verbose:
        print(f"\nAnswer:\n{answer}")

    return answer


def expert_rag(query: str, tree: list, rules: str, verbose: bool = True) -> str:
    if verbose:
        print(f"Query: {query}")

    result = llm_tree_search_with_expert(query, tree, rules)
    node_ids = result.get("node_list", [])

    if verbose:
        print(f"Reasoning: {result.get('thinking', '')[:200]}...")
        print(f"Retrieved node IDs: {node_ids}")

    nodes = find_nodes_by_ids(tree, node_ids)

    if verbose:
        print(f"Sections found: {[n['title'] for n in nodes]}")

    answer = generate_answer(query, nodes)

    if verbose:
        print(f"\nAnswer:\n{answer}")

    return answer


conversation_history = []


def chat_with_doc(user_message: str, doc_id: str) -> str:
    global conversation_history

    conversation_history.append({"role": "user", "content": user_message})

    response = pi_client.chat_completions(
        messages=conversation_history,
        doc_id=doc_id,
    )

    assistant_reply = response["choices"][0]["message"]["content"]
    conversation_history.append({"role": "assistant", "content": assistant_reply})

    return assistant_reply


def reset_conversation():
    global conversation_history
    conversation_history = []


def load_local_tree(json_path: str) -> list:
    with open(json_path, "r") as f:
        return json.load(f)


def delete_document(doc_id: str):
    pi_client.delete_document(doc_id)
    print(f"Deleted document: {doc_id}")


if __name__ == "__main__":
    PDF_PATH = "./sample_document.pdf"

    doc_id = upload_and_index(PDF_PATH)
    tree = get_tree(doc_id)

    print(f"\nTotal nodes: {count_nodes(tree)}")
    print("\nDocument Structure:")
    print_tree(tree)

    queries = [
        "What are the syllabus covered in modern llm finetuning?",
        "What are the syllabus covered in RAG?",
        "Summarize the syllabus of Tokenization Deep Dive?",
    ]

    print("\n--- Vectorless RAG ---")
    for q in queries:
        ans = vectorless_rag(q, tree, verbose=False)
        print(f"Q: {q}")
        print(f"A: {ans[:300]}...")
        print("-" * 55)

    print("\n--- Expert RAG ---")
    expert_query = "Details of the syllabus of modern llm finetuning"
    expert_answer = expert_rag(expert_query, tree, EXPERT_RULES)
    print(expert_answer)

    print("\n--- Chat API ---")
    reset_conversation()
    reply = chat_with_doc("What are the key findings in this document?", doc_id)
    print(reply)
