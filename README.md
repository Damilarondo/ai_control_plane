# AI Control Plane — Central AIOps Brain

The backend intelligence hub for the Web Server Troubleshooting Agent. Built with **FastAPI**, powered by **OCI Generative AI (Cohere Command R+)** via **LangGraph**, and enhanced with a **Machine-Learning root-cause classifier** and **anomaly-detection engine**.

> **Part of the [Web Server Troubleshooting Agent](https://github.com/Damilarondo/web-server-troubleshooting-agent) system.**

---

## Features

| Capability | Description |
|---|---|
| **Agentic Troubleshooting Loop** | LangGraph-based ReAct workflow: the LLM analyzes logs → generates a remediation command → the agent executes it → results are fed back for re-analysis, iterating up to 5 times or until the issue is marked resolved. |
| **ML Root-Cause Analysis** | TF-IDF + Random Forest pipeline classifies error logs into categories: *Configuration Error, Resource Exhaustion, Permission Denied, DDoS, Database Connection Failure*. |
| **Predictive Anomaly Detection** | Scikit-Learn Isolation Forest trains on system metrics (CPU, RAM, disk, network, process count) to predict imminent failures and generate a 0–100 health score. |
| **Multi-Tenant Isolation** | Every agent, incident, and metric is scoped to a `tenant_id`. Users cannot access or modify data belonging to another tenant. |
| **Real-Time WebSocket Events** | Live event broadcasting (error detected → analyzing → remediation sent → resolved) scoped per-tenant for dashboard consumption. |
| **Secure Authentication** | Bcrypt password hashing (with auto-upgrade from legacy SHA-256), JWT tokens, rate-limited login (5/min), and bearer-token WebSocket auth. |
| **Self-Provisioning API** | The `/api/provision` endpoint allows the agent installer to register a new tenant, user, and server in a single handshake. |
| **Configurable Remediation Modes** | `full_auto` (agent executes immediately), `semi_auto` (requires dashboard approval), or `manual` (analysis only, no commands sent). |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Application                   │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │ Auth &    │  │ Troubleshoot │  │ Metrics &        │ │
│  │ Provision │  │ Endpoint     │  │ Predictions      │ │
│  │ /login    │  │ /troubleshoot│  │ /metrics/system  │ │
│  │ /provision│  │ /report      │  │ /metrics/predict │ │
│  └─────┬─────┘  └──────┬───────┘  └────────┬─────────┘ │
│        │               │                    │           │
│        ▼               ▼                    ▼           │
│  ┌──────────┐  ┌───────────────┐  ┌─────────────────┐  │
│  │  JWT     │  │  LangGraph    │  │  ML Engines      │  │
│  │  Bcrypt  │  │  (Analyze →   │  │  • RCA Pipeline  │  │
│  │  Tenant  │  │   Remediate)  │  │  • IsolationForest│ │
│  │  Scope   │  │  OCI GenAI    │  │  • OCI Anomaly   │  │
│  └──────────┘  └───────────────┘  └─────────────────┘  │
│                        │                                │
│              ┌─────────▼──────────┐                     │
│              │   SQLite Database  │                     │
│              │ incidents │ agents │                     │
│              │ users │ metrics   │                     │
│              └────────────────────┘                     │
│                        │                                │
│              ┌─────────▼──────────┐                     │
│              │  WebSocket Manager │                     │
│              │  (tenant-scoped    │                     │
│              │   live broadcasts) │                     │
│              └────────────────────┘                     │
└─────────────────────────────────────────────────────────┘
```

---

## File Structure

| File | Purpose |
|---|---|
| `main.py` | FastAPI application — all API endpoints, LangGraph workflow, auth, WebSocket, and database schema |
| `oci_ml_engine.py` | Predictive anomaly detection engine (Isolation Forest + OCI Anomaly Detection fallback) |
| `train_rca_model.py` | Script to train the ML Root-Cause Analysis pipeline (TF-IDF + Random Forest) |
| `generate_dataset.py` | Synthetic dataset generator for training the RCA model (5 error categories, 1750 samples) |
| `requirements.txt` | Python dependencies |

---

## Prerequisites

- **Python 3.9+**
- **OCI Account** with Generative AI service enabled (Cohere Command R+ model access)
- **OCI CLI configured** (`~/.oci/config`) or Instance Principals on an OCI compute instance

---

## Installation

```bash
# Clone the repo
git clone https://github.com/Damilarondo/ai_control_plane.git
cd ai_control_plane

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Training the ML Model

The RCA classifier must be trained before it can classify incoming error logs. A synthetic dataset generator is included.

```bash
# 1. Generate the training dataset (1750 labeled error log samples)
python generate_dataset.py

# 2. Train the TF-IDF + Random Forest pipeline
python train_rca_model.py
```

This will create `models/rca_pipeline.pkl`, which the control plane auto-loads on startup.

---

## Configuration

Set the following environment variables before running:

| Variable | Description | Default |
|---|---|---|
| `OCI_COMPARTMENT_ID` | OCI compartment OCID for Generative AI | *(required)* |
| `OCI_REGION` | OCI region for the GenAI endpoint | `us-chicago-1` |
| `JWT_SECRET_KEY` | Secret for signing JWT tokens | *(auto-generated if unset — tokens won't survive restarts)* |
| `CORS_ORIGINS` | Comma-separated allowed origins | `https://fypagent.dpdns.org` |
| `SSL_CERT_PATH` | Path to SSL certificate file | *(optional — runs HTTP if unset)* |
| `SSL_KEY_PATH` | Path to SSL private key file | *(optional)* |
| `PORT` | Server listen port | `8000` |

---

## Running

```bash
# Development (HTTP)
python main.py

# Production (HTTPS)
SSL_CERT_PATH=/path/to/cert.pem SSL_KEY_PATH=/path/to/key.pem python main.py
```

The server starts at `http://0.0.0.0:8000` (or the configured port). API docs are available at `/docs` (Swagger UI).

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/login` | Authenticate and receive a JWT token |
| `POST` | `/api/provision` | Self-service tenant + user + agent registration |
| `GET`  | `/health` | Server health check |
| `POST` | `/api/troubleshoot` | Submit error logs for AI analysis and remediation |
| `POST` | `/api/report` | Agent reports execution results, triggers re-analysis loop |
| `POST` | `/api/incidents/{id}/approve` | Approve/reject/edit remediation (semi-auto mode) |
| `GET`  | `/api/incidents` | List incidents (paginated, filterable, searchable) |
| `GET`  | `/api/incidents/{id}` | Get incident details |
| `GET`  | `/api/metrics` | Dashboard KPIs (total incidents, MTTR, success rate, agent count) |
| `POST` | `/api/metrics/system` | Receive system metrics from agents |
| `GET`  | `/api/metrics/system` | Retrieve stored system metrics |
| `GET`  | `/api/metrics/predictions` | ML-based failure predictions and health score |
| `GET/POST` | `/api/config` | Get or update runtime configuration |
| `POST` | `/api/agents/heartbeat` | Agent heartbeat and registration |
| `GET`  | `/api/agents` | List registered agents |
| `DELETE` | `/api/agents/{id}` | Deregister an agent (auto-purges tenant on last agent) |
| `WS`   | `/api/ws?token=<jwt>` | Authenticated WebSocket for real-time event streaming |

---

## Database

Uses SQLite (`control_plane.db`, auto-created on startup) with the following tables:

- `incidents` — Error logs, AI analysis, remediation commands, workflow state, MTTR
- `agents` — Registered agents with heartbeat status
- `users` — Authentication credentials and tenant mapping
- `system_metrics` — Time-series system telemetry (7-day retention)
- `knowledge_base` — Error patterns and solution summaries *(planned)*

---

## License

Copyright © 2026 Damilarondo. All rights reserved.  
This software is proprietary and confidential. Unauthorized copying, distribution, or modification is strictly prohibited.
