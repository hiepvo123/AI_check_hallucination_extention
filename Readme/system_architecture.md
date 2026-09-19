# C-FedRAG System Architecture

This document illustrates the 3-tier system architecture of the **C-FedRAG** (Confidential Federated Retrieval-Augmented Generation) project, which is designed to detect hallucinations in AI responses using Federated Learning, LoRA, and RAG.

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Tier1 [Tier 1: Chrome Extension (Frontend)]
        direction TB
        ContentJS[content.js & styles.css]
        UI[UI Panel in ChatGPT]
        HL[Text Highlight & Augmented Prompt]
        FB[Feedback Buttons: ✅ / ❌]
        
        ContentJS --- UI
        UI --- HL
        UI --- FB
    end

    subgraph Tier2 [Tier 2: Local Edge Node (Port 8000)]
        direction TB
        LocalAPI[local_agent.py - FastAPI]
        
        subgraph NLP_Engine [NLP Engine]
            NLI[NLI Detector\ncross-encoder/nli-MiniLM2]
            RAG[RAG Retriever\nsentence-transformers]
        end
        
        DB[(SQLite DB\nAtomic Facts & Logs)]
        
        subgraph FL_Client [Federated Learning Client]
            CT[client_training.py\nFedProx Training]
            SV[SecureVault\nAES Encryption]
        end
        
        LocalAPI <--> NLP_Engine
        LocalAPI -- Store Feedback --> DB
        RAG <--> DB
        DB -- "Trigger (10 feedbacks)" --> CT
        CT <--> SV
    end

    subgraph Tier3 [Tier 3: Global Server (Port 8001)]
        direction TB
        ServerAPI[server_brain.py - FastAPI]
        Agg[ILoRA QR Aggregation & FedProx]
        Notifier[Email Notifier / Telegram]
        GStore[(Global Storage\nModel Checkpoints)]
        
        ServerAPI --> Agg
        Agg --> GStore
        ServerAPI --> Notifier
    end

    %% Interactions between Tiers
    HL -- "POST /check-text\n(HTTP localhost:8000)" --> LocalAPI
    LocalAPI -- "{score, label, augmented_prompt}" --> HL
    
    FB -- "POST /submit-feedback" --> LocalAPI
    
    SV -- "Upload Encrypted Weights\n(HTTP localhost:8001)" --> ServerAPI
    ServerAPI -- "Distribute Global Model" --> CT

    classDef frontend fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:#000
    classDef edge fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px,color:#000
    classDef server fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#000
    classDef database fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,color:#000
    classDef component fill:#ffffff,stroke:#757575,stroke-width:1px,color:#000

    class Tier1 frontend
    class Tier2 edge
    class Tier3 server
    class DB,GStore database
    class ContentJS,UI,HL,FB,LocalAPI,NLI,RAG,CT,SV,ServerAPI,Agg,Notifier component
```

## Description of Tiers

1. **Tier 1: Chrome Extension (Frontend)**
   - Runs directly in the user's browser (e.g., interacting with the ChatGPT web interface).
   - Captures user-highlighted text and sends it to the Local Edge Node to check for hallucinations.
   - Displays the hallucination score, verification status, and an Augmented Prompt (using verified RAG facts).
   - Collects user feedback via Human-in-the-Loop (HITL) to later train the local model.

2. **Tier 2: Local Edge Node**
   - A local FastAPI server (`local_agent.py`) that handles requests from the extension.
   - Contains the **NLP Engine**: a Retriever to fetch facts from the SQLite DB and an NLI Detector to identify contradictions between the AI's response and the verified facts/original prompt.
   - Once sufficient user feedback is accumulated, it triggers background **Federated Learning (FL) training** (`client_training.py`).
   - Uses **SecureVault** to encrypt LoRA weights before sharing them with the Global Server.

3. **Tier 3: Global Server**
   - A central FastAPI server (`server_brain.py`) receiving locally updated LoRA weights from multiple clients.
   - Aggregates weights using **FedProx** and **ILoRA Concatenated QR Aggregation**.
   - Stores global model checkpoints and uses an Email Notifier to inform the coordinator/clients of system events.
