# Project Overview

## The Problem

When you ask an AI assistant a question, it can only answer as well as the information it's given. Modern AI systems often work by retrieving relevant documents from a knowledge base and using those documents to compose an answer — this is called Retrieval-Augmented Generation, or RAG.

The problem is that most RAG systems fail in one of three ways:

**Failure 1: Wrong documents retrieved (keyword miss)**
If you search for "GPT-4o API pricing" using only meaning-based search, the system might miss a document that literally contains those exact words because the model treats it as a general topic rather than a specific product name. Keyword-based search would have caught it instantly.

**Failure 2: Wrong documents retrieved (semantic miss)**
If you search for "fast vehicle speed record" using only keyword search, you'll miss a document that talks about "high-velocity automobile performance benchmarks" — the meaning is the same but the words are different. Meaning-based search would have caught it.

**Failure 3: Right documents found, wrong order**
The system retrieves the correct documents, but ranks them in the wrong order. The AI only reads the top few, so if the most relevant document is ranked 8th, the answer will be based on less relevant information — or the AI will incorrectly say it doesn't know.

## The Solution

This project fixes all three failure modes in a single pipeline:

**Fix for Failures 1 & 2 — Hybrid Search**
Instead of choosing between keyword search and meaning-based search, we run both simultaneously and combine the results. A document that appears in both result lists — matching both keywords and meaning — gets a higher combined score. This is called Reciprocal Rank Fusion.

**Fix for Failure 3 — Reranking**
After retrieving 20-50 candidate documents from hybrid search, we run a second, more careful ranking pass. This second model reads the question and each document together, which lets it judge much more precisely whether the document actually answers the question. The top 3-5 documents after reranking go into the AI's prompt.

**Grounded Generation**
The AI is given a strict instruction: answer only from the provided documents, cite which document supports each claim, and say "I cannot find this in the provided documents" if the answer isn't there. This prevents the AI from making things up.

## What This Project Includes

- A complete end-to-end pipeline from raw documents to cited answers
- Controls for filtering out irrelevant documents before they reach the AI
- An evaluation framework with three types of tests: real user queries, automatically generated questions, and trick questions designed to break the system
- Measurement of how well the system performs and where it spends its time

## Who This Is For

Engineers who want to understand how production-grade information retrieval works before adding an AI layer on top, or who want a starting point for building a grounded question-answering system over their own documents.
