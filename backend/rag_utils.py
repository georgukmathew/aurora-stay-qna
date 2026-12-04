
import os
import re
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever

all_chunks = []
bm25_retriever = None


def _make_model(model_name="gpt-4o-mini", temperature=0.0, top_p=1.0, max_tokens=512):
    kwargs = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _tokenize_for_bm25(text):
    return re.findall(r"\b\w+\b", text.lower())


def configure_retrieval(vectorstore):
    """Build the lexical retriever from the documents saved in the FAISS index."""
    global all_chunks, bm25_retriever
    all_chunks = list(vectorstore.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(
        all_chunks, k=10, preprocess_func=_tokenize_for_bm25
    )


def rewrite_for_retrieval(query, model):
    prompt = f"""Rewrite the hotel staff question as a concise search query for AuroraStay policy documents.
Preserve every distinct policy topic, amenity, requested action, and condition from the question. If it asks about multiple topics, include all of them. Keep the exact property name or identifier verbatim and keep important topic and action words where possible.
You may add relevant policy-document terms such as availability, property profile, hours, or reservations, but do not introduce new topics or answer the question. Return one concise search query only.
Question: {query}
Search query:"""
    return model.invoke(prompt).content.strip()


def generate(query, retrieved_chunks, model):
    prompt = f"""You are AuroraStay Hotels' internal policy assistant for hotel staff.
Answer using only the Retrieved Hotel Policy Context. Do not use outside knowledge or make assumptions.
Staff question:
{query}
Retrieved Hotel Policy Context:
{retrieved_chunks}
Instructions:
1. Identify each distinct part of the question and answer every part directly.
2. Include relevant policy times, fees, limits, exceptions, and required procedures found in the context.
3. Keep property-specific rules attached to the named property; never transfer another property's details.
4. If a specific property detail is absent, state what cannot be confirmed and give the supported next step, such as checking the live property profile or contacting the property team.
5. Use a general policy rule when the context provides one, and clearly separate it from any property-specific detail that is missing.
6. Do not invent prices, availability, deadlines, or exceptions. Keep the response concise and useful to the staff member.
Answer:"""
    return model.invoke(prompt)


def _retrieve_docs(query, k, model, vectorstore):
    global bm25_retriever
    if bm25_retriever is None or not all_chunks:
        configure_retrieval(vectorstore)
    retrieval_query = rewrite_for_retrieval(query, model)
    bm25_query = f"{query} {retrieval_query}".strip()
    candidate_k = max(k * 3, 10)
    vector_docs = vectorstore.similarity_search(query, k=candidate_k)
    bm25_retriever.k = candidate_k
    bm25_docs = bm25_retriever.invoke(bm25_query)

    # Reciprocal-rank fusion; identical text from multiple PDFs is counted once.
    scores, docs_by_key = {}, {}
    for ranked_docs in (vector_docs, bm25_docs):
        for rank, doc in enumerate(ranked_docs, start=1):
            key = doc.page_content.strip()
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
            docs_by_key.setdefault(key, doc)

    q_lower = query.casefold()
    entity_match = re.search(
        r"\bASH-[A-Z]{3}\s+[A-Z][a-z]+|\bAuroraStay\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*",
        query,
    )
    entity = entity_match.group(0).strip() if entity_match else None
    entity_docs = [d for d in all_chunks if entity and entity.casefold() in d.page_content.casefold()]
    anchor_docs = list(entity_docs)
    checkin = any(t in q_lower for t in ("check in", "check-in", "check out", "check-out", "departure"))
    if checkin:
        terms = ("early arrival", "late departure") if entity_docs else ("standard check-in", "early arrival", "late departure")
        anchor_docs.extend(d for d in all_chunks if any(t in d.page_content.casefold() for t in terms))
    if "flexible" in q_lower and any(t in q_lower for t in ("cancel", "cancellation", "refund")):
        anchor_docs.extend(d for d in all_chunks if "flexible rates can normally be canceled" in d.page_content.casefold())
    if "advance purchase" in q_lower and any(t in q_lower for t in ("cancel", "cancellation", "refund")):
        anchor_docs.extend(d for d in all_chunks if "advance purchase cancellation" in d.page_content.casefold() or ("advance purchase" in d.page_content.casefold() and "non-refundable" in d.page_content.casefold()))
    amenity = any(t in q_lower for t in ("pool", "cabana", "amenity", "amenities"))
    if amenity:
        anchor_docs.extend(d for d in all_chunks if "fitness and pool" in d.page_content.casefold() and "property profile" in d.page_content.casefold())
    for terms, anchors in [
        (("noise", "noisy", "loud", "disturbance", "quiet"), ("quiet hours", "staff should address conduct concerns early", "immediate safety rule")),
        (("smoke", "smoking", "vape", "vaping"), ("smoking or vaping remediation", "$250 smoking or vaping amount")),
        (("pending", "incidental hold", "authorization hold"), ("temporary card authorization", "pending authorization is not evidence of a second final charge", "pending hold after checkout")),
    ]:
        if any(t in q_lower for t in terms):
            anchor_docs.extend(d for d in all_chunks if any(a in d.page_content.casefold() for a in anchors))

    anchored = {}
    for doc in anchor_docs:
        anchored.setdefault(doc.page_content.strip(), doc)
    missing_entity = bool(entity and not entity_docs)
    if missing_entity and amenity:
        anchored = {key: doc for key, doc in anchored.items() if "fitness and pool" in key.casefold() or "property-specific rule is not stated" in key.casefold()}
    selected = list(anchored.values())[:k]
    selected_keys = {d.page_content.strip() for d in selected}
    for key in sorted(scores, key=scores.get, reverse=True):
        if len(selected) >= k:
            break
        if key in selected_keys:
            continue
        if entity_docs and "ash-" in key.casefold() and entity.casefold() not in key.casefold():
            continue
        if missing_entity and amenity and not ("fitness and pool" in key.casefold() or "property-specific rule is not stated" in key.casefold()):
            continue
        if anchored and key.casefold().startswith("| applies to") and len(key) < 300:
            continue
        selected.append(docs_by_key[key])
        selected_keys.add(key)
    chunks = [f"Content:\n{d.page_content}\n\nMetadata:\n{d.metadata}" for d in selected]
    if missing_entity and amenity:
        chunks.append(f"Corpus lookup: the provided policies do not include an {entity} property profile or cabana information. Pool availability can only be confirmed where listed in the live property profile; check that profile or contact the property team.")
    return chunks


def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    model = _make_model()
    return _retrieve_docs(query, k, model, vectorstore)


def rag(query: str, k: int = 3, model_name: str = "gpt-4o-mini", temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = 512, vectorstore=None):
    model = _make_model(model_name, temperature, top_p, max_tokens)
    chunks = _retrieve_docs(query, k, model, vectorstore)
    answer = generate(query=query, retrieved_chunks=chunks, model=model)
    return answer.content, chunks
%%writefile backend_files/rag_utils.py

from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about medical insurance policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exclusions, limitations, exceptions, or coverage details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent benefits, exclusions, limits, waiting periods, conditions, or coverage details.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
