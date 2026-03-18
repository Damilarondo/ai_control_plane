import os
import json
import uuid
import sqlite3
import logging
import uvicorn
import pickle
import hashlib
import bcrypt
import hmac
import base64
import time
import jwt
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any, TypedDict

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Query, Depends, Header, APIRouter, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# --- Professional Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ControlPlane")

from langchain_oci import ChatOCIGenAI
from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langchain_cohere import ChatCohere
from oci_ml_engine import PredictiveMLEngine
import hashlib as _hl

# --- Load ML RCA Model ---
RCA_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "rca_pipeline.pkl")
RCA_MODEL_HASH_PATH = RCA_MODEL_PATH + ".sha256"
rca_pipeline = None
if os.path.exists(RCA_MODEL_PATH):
    try:
        # Verify model integrity before loading
        with open(RCA_MODEL_PATH, "rb") as f:
            model_bytes = f.read()
        actual_hash = _hl.sha256(model_bytes).hexdigest()
        if os.path.exists(RCA_MODEL_HASH_PATH):
            expected_hash = open(RCA_MODEL_HASH_PATH).read().strip()
            if actual_hash != expected_hash:
                raise ValueError(f"Model integrity check failed: expected {expected_hash}, got {actual_hash}")
        else:
            # First run: create the hash file
            with open(RCA_MODEL_HASH_PATH, "w") as hf:
                hf.write(actual_hash)
            logger.info(f"Created model hash file: {actual_hash}")

        import io
        rca_pipeline = pickle.load(io.BytesIO(model_bytes))
        logger.info("ML Root Cause classifier loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load RCA model: {e}")

def sanitize_search(term: str) -> str:
    """Escape SQL LIKE wildcards in user input."""
    return term.replace("%", "\\%").replace("_", "\\_")

# --- Setup OCI Configuration ---
OCI_COMPARTMENT_ID = os.getenv("OCI_COMPARTMENT_ID", "")
OCI_REGION = os.getenv("OCI_REGION", "us-chicago-1")
if not OCI_COMPARTMENT_ID:
    logger.warning("OCI_COMPARTMENT_ID not set. OCI services will be unavailable.")

# --- Global Configuration (mutable at runtime via /config) ---
app_config = {
    "model_id": "cohere.command-r-plus-08-2024",
    "temperature": 0.1,
    "max_tokens": 1500,
    "remediation_mode": "full_auto",    # full_auto | semi_auto | manual
    "system_prompt": "You are a precise, security-conscious Linux and Windows troubleshooter. Use ONLY the facts provided in logs. Never assume file paths that do not appear in telemetry. Be extremely concise."
}

# --- Minimal JWT & Auth Setup ---
SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not SECRET_KEY or SECRET_KEY == "ai_agent_oracle_super_secret":
    SECRET_KEY = uuid.uuid4().hex + uuid.uuid4().hex  # 64-char random key
    logger.warning("JWT_SECRET_KEY not set. Generated ephemeral key — tokens will NOT survive restarts. Set JWT_SECRET_KEY env var for production.")

def hash_password(password: str) -> str:
    """Hash using bcrypt. Input is the client-side SHA-256 hex string."""
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def verify_password(plain_hash: str, stored_hash: str) -> bool:
    """Verify password. Supports both legacy SHA-256 and new bcrypt hashes."""
    if stored_hash.startswith("$2b$") or stored_hash.startswith("$2a$"):
        return bcrypt.checkpw(plain_hash.encode(), stored_hash.encode())
    else:
        # Legacy: direct SHA-256 comparison
        return plain_hash == stored_hash

def create_jwt(payload: dict) -> str:
    payload["exp"] = datetime.now(timezone.utc) + timedelta(days=1)
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")

def decode_jwt(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        logger.error("JWT Decode Error: Token expired")
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError as e:
        logger.error(f"JWT Decode Error: {e}")
        raise HTTPException(status_code=401, detail="Invalid token")

async def get_current_tenant(authorization: str = Header(...)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid Auth Header")
    token = authorization.split(" ")[1]
    payload = decode_jwt(token)
    
    # SECURITY: Verify user actually exists in the database (handles DB purges)
    conn = get_db()
    user = conn.execute("SELECT tenant_id FROM users WHERE id = ?", (payload.get("sub"),)).fetchone()
    conn.close()
    
    if not user:
        logger.warning(f"Purge detected: Token for user {payload.get('sub')} is no longer valid.")
        raise HTTPException(status_code=401, detail="Session invalid. Please log in again.")
        
    return user["tenant_id"]

# ======================= DATABASE =======================

DB_PATH = os.path.join(os.path.dirname(__file__), "control_plane.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS incidents (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            server TEXT NOT NULL,
            error_code TEXT,
            raw_logs TEXT,
            ai_analysis TEXT,
            remediation_commands TEXT,
            execution_result TEXT,
            mttr_seconds REAL,
            status TEXT DEFAULT 'detected',
            recommendations TEXT,
            root_cause TEXT,
            affected_services TEXT,
            tenant_id TEXT NOT NULL DEFAULT 'default',
            workflow_state TEXT  -- JSON string of AgentState
        );

        CREATE TABLE IF NOT EXISTS agents (
            id TEXT PRIMARY KEY,
            server_name TEXT NOT NULL,
            server_ip TEXT,
            last_heartbeat TEXT,
            status TEXT DEFAULT 'online',
            config TEXT,
            tenant_id TEXT NOT NULL DEFAULT 'default'
        );

        CREATE TABLE IF NOT EXISTS knowledge_base (
            id TEXT PRIMARY KEY,
            error_pattern TEXT NOT NULL,
            solution_summary TEXT,
            related_incidents TEXT,
            created_at TEXT,
            tenant_id TEXT NOT NULL DEFAULT 'default'
        );

        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            tenant_id TEXT NOT NULL,
            role TEXT DEFAULT 'user'
        );

        CREATE TABLE IF NOT EXISTS system_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            server TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            cpu_percent REAL,
            memory_percent REAL,
            disk_percent REAL,
            net_io TEXT,
            processes TEXT,
            services TEXT,
            tenant_id TEXT NOT NULL DEFAULT 'default'
        );
        CREATE INDEX IF NOT EXISTS idx_incidents_tenant ON incidents(tenant_id);
        CREATE INDEX IF NOT EXISTS idx_metrics_tenant ON system_metrics(tenant_id);
    """)
    conn.commit()
    
    # DB Migrations for Phase 6
    try:
        conn.execute("ALTER TABLE incidents ADD COLUMN root_cause TEXT;")
        conn.commit()
    except sqlite3.OperationalError:
        pass # Column already exists
        
    # DB Migrations for Phase 7 (Multi-Tenant)
    try:
        conn.execute("ALTER TABLE incidents ADD COLUMN tenant_id TEXT DEFAULT 'default';")
        conn.execute("ALTER TABLE agents ADD COLUMN tenant_id TEXT DEFAULT 'default';")
        conn.execute("ALTER TABLE system_metrics ADD COLUMN tenant_id TEXT DEFAULT 'default';")
        conn.commit()
    except sqlite3.OperationalError:
        pass # Columns already exist

    # DB Migrations for Phase 8 (Enriched ML Features)
    try:
        conn.execute("ALTER TABLE system_metrics ADD COLUMN net_io_total BIGINT;")
        conn.execute("ALTER TABLE system_metrics ADD COLUMN process_count INTEGER;")
        conn.commit()
    except sqlite3.OperationalError:
        pass # Columns already exist
        
    conn.close()

# ======================= WEBSOCKET MANAGER =======================

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[WebSocket, str] = {}  # ws -> tenant_id

    async def connect(self, websocket: WebSocket, tenant_id: str = ""):
        await websocket.accept()
        self.active_connections[websocket] = tenant_id

    def disconnect(self, websocket: WebSocket):
        self.active_connections.pop(websocket, None)

    async def broadcast(self, event: dict):
        """Broadcast to ALL connected clients (admin level)."""
        for connection in list(self.active_connections.keys()):
            try:
                await connection.send_json(event)
            except Exception:
                self.active_connections.pop(connection, None)

    async def broadcast_to_tenant(self, tenant_id: str, event: dict):
        """Broadcast ONLY to clients belonging to the specific tenant."""
        for connection, tid in list(self.active_connections.items()):
            if tid == tenant_id:
                try:
                    await connection.send_json(event)
                except Exception:
                    self.active_connections.pop(connection, None)

manager = ConnectionManager()

# ======================= LLM SETUP =======================

class AgentState(TypedDict):
    issue_description: str
    logs: str
    root_cause_prediction: str
    analysis: str
    remediation_plan: str
    os_family: str
    history: List[str]  # History of actions and results
    iteration: int      # To prevent infinite loops
    is_fixed: bool      # Exit condition

def get_llm():
    return ChatOCIGenAI(
        model_id=app_config["model_id"],
        service_endpoint=f"https://inference.generativeai.{OCI_REGION}.oci.oraclecloud.com",
        compartment_id=OCI_COMPARTMENT_ID,
        model_kwargs={
            "temperature": app_config["temperature"],
            "max_tokens": app_config["max_tokens"]
        }
    )

def analyze_node(state: AgentState):
    logger.info(f"Agent Loop [{state.get('iteration', 1)}]: Analyzing state...")
    llm = get_llm()
    history_str = "\n".join(state.get('history', []))
    
    prompt = f"""
    You are an autonomous AIOps Engineer. 
    Current Issue: {state.get('issue_description')}
    Telemetry: {state.get('logs')}
    History of attempts: {history_str}
    
    Task: Diagnose the current state. 
    If previously failed, explain why and what to try next.
    If the logs show the problem is resolved, output: "RESOLVED".
    Otherwise, provide a ONE SENTENCE technical diagnosis.
    """
    res = llm.invoke(prompt).content
    is_fixed = "RESOLVED" in res.upper()
    return {"analysis": res, "is_fixed": is_fixed, "iteration": state.get('iteration', 0) + 1}

def remediate_node(state: AgentState):
    if state.get('is_fixed'): return {}
    
    logger.info("Agent Loop: Generating next action...")
    llm = get_llm()
    prompt = f"""
    Diagnosis: {state.get('analysis')}
    History: {" | ".join(state.get('history', []))}
    
    Task: Output EXACTLY ONE shell command to attempt a fix.
    Rules: 
    1. RAW command only. No markdown.
    2. One line only.
    3. If you have tried everything and it still fails, output 'ABORT'.
    """
    res = llm.invoke(prompt).content.strip()
    return {"remediation_plan": res}

workflow = StateGraph(AgentState)
workflow.add_node("analyze", analyze_node)
workflow.add_node("remediate", remediate_node)
workflow.add_edge(START, "analyze")

def check_finished(state: AgentState):
    if state.get('is_fixed') or state.get('iteration', 0) > 5 or "ABORT" in state.get('remediation_plan', ''):
        return END
    return "remediate"

workflow.add_conditional_edges("analyze", check_finished)
workflow.add_edge("remediate", END)
ai_troubleshooter = workflow.compile()

# ======================= FASTAPI APP =======================

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Initial cleanup of old metrics
    try:
        conn = get_db()
        # Retention: Delete metrics older than 7 days
        conn.execute("DELETE FROM system_metrics WHERE timestamp < datetime('now', '-7 days')")
        conn.commit()
        conn.close()
        logger.info("Executed system metrics data retention cleanup (7 days).")
    except Exception as e:
        logger.error(f"Data retention cleanup failed: {e}")
    yield

app = FastAPI(
    title="AI Control Plane API",
    description="Central brain for the AI Network Troubleshooting Agent",
    lifespan=lifespan
)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

api_router = APIRouter(prefix="/api")

ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", "https://fypagent.dpdns.org").split(",")

# CSRF Mitigation Note (S12):
# 1. Restricted CORS origins (S4) prevents cross-site requests to this API.
# 2. Bearer Token Auth (JWT) is used instead of cookies. Browser-initiated 
#    CSRF attacks cannot attach the required Authorization header.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================= REQUEST/RESPONSE MODELS =======================

class SystemMetrics(BaseModel):
    cpu_percent: float
    memory_percent: float
    disk_percent: float
    net_io: dict
    net_io_total: Optional[int] = 0
    process_count: Optional[int] = 0
    processes: Optional[List[Dict[str, Any]]] = None
    services: Optional[Dict[str, Any]] = None
    server: str = "unknown"

class LoginRequest(BaseModel):
    username: str
    password: str

class TroubleRequest(BaseModel):
    issue: str
    logs: str
    affected_services: Optional[List[str]] = None
    server: str = "unknown"
    os_family: str = "linux"

class ReportRequest(BaseModel):
    incident_id: str
    execution_result: str
    success: bool

class ConfigUpdate(BaseModel):
    model_id: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    remediation_mode: Optional[str] = None
    system_prompt: Optional[str] = None

class AgentControl(BaseModel):
    action: str   # start | stop | restart | update_config

class ApprovalAction(BaseModel):
    action: str   # approve | reject | edit
    edited_commands: Optional[str] = None

class HeartbeatRequest(BaseModel):
    agent_id: str
    status: str
    server_name: Optional[str] = "unknown"
    server_ip: Optional[str] = "127.0.0.1"
    hostname: Optional[str] = None
    os_family: Optional[str] = None
    os_version: Optional[str] = None
    metrics: Optional[dict] = None

class ProvisionRequest(BaseModel):
    username: str
    password: str
    server_id: str
    server_name: str

class TestInjectRequest(BaseModel):
    error_type: str = "segfault"
    custom_log: Optional[str] = None

# ======================= ENDPOINTS =======================

# --- Auth ---
@api_router.post("/login")
@limiter.limit("5/minute")
def login(req: LoginRequest, request: Request):
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE username = ?", (req.username,)).fetchone()
    conn.close()
    
    # Clients send pre-hashed (SHA-256) passwords; verify against stored hash
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    # Auto-upgrade legacy SHA-256 hashes to bcrypt on successful login
    if not user["password_hash"].startswith("$2b$"):
        new_hash = hash_password(req.password)
        conn2 = get_db()
        conn2.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user["id"]))
        conn2.commit()
        conn2.close()
        logger.info(f"Auto-upgraded password hash to bcrypt for user: {req.username}")
        
    token = create_jwt({
        "sub": user["id"],
        "username": user["username"],
        "tenant_id": user["tenant_id"],
        "role": user["role"]
    })
    return {
        "access_token": token,
        "token_type": "bearer",
        "tenant_id": user["tenant_id"],
        "role": user["role"]
    }

# Provision rate limiter (max 5 per minute per IP)
_provision_attempts: Dict[str, list] = {}

@api_router.post("/provision")
async def provision_tenant(req: ProvisionRequest, request: Request):
    """
    Handshake for new managed servers.
    Manufactures a new tenant and user based on client-side generated credentials.
    """
    # Rate limiting
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    attempts = _provision_attempts.get(client_ip, [])
    attempts = [t for t in attempts if now - t < 60]
    if len(attempts) >= 5:
        raise HTTPException(status_code=429, detail="Too many provision attempts. Try again later.")
    attempts.append(now)
    _provision_attempts[client_ip] = attempts

    conn = get_db()
    
    # Check if user already exists
    existing = conn.execute("SELECT id FROM users WHERE username = ?", (req.username,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(status_code=400, detail="Username already registered")
        
    tenant_id = f"TENANT-{uuid.uuid4().hex[:8]}"
    user_id = uuid.uuid4().hex
    
    try:
        # Create User & Tenant Link
        hashed_password = hash_password(req.password)
        conn.execute(
            "INSERT INTO users (id, username, password_hash, tenant_id, role) VALUES (?, ?, ?, ?, ?)",
            (user_id, req.username, hashed_password, tenant_id, "admin")
        )
        
        # Register Agent
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO agents (id, server_name, last_heartbeat, status, tenant_id) VALUES (?, ?, ?, ?, ?)",
            (req.server_id, req.server_name, now, "online", tenant_id)
        )
        
        conn.commit()
    except Exception as e:
        conn.close()
        logger.error(f"Provisioning failed: {e}")
        raise HTTPException(status_code=500, detail="Provisioning registration failed")
        
    conn.close()
    
    # Generate initial token for the installer to verify
    token = create_jwt({
        "sub": user_id,
        "username": req.username,
        "tenant_id": tenant_id,
        "role": "admin"
    })
    
    logger.info(f"Provisioned new tenant: {tenant_id} for server: {req.server_name}")
    
    return {
        "status": "provisioned",
        "tenant_id": tenant_id,
        "access_token": token
    }

# --- Health ---
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "message": "OCI Control Plane is running and ready to accept logs.",
        "config": {
            "model": app_config["model_id"],
            "mode": app_config["remediation_mode"]
        }
    }

# --- Metrics Collection & ML ---
ml_engine = PredictiveMLEngine()

@api_router.post("/metrics/system")
async def receive_system_metrics(metrics: SystemMetrics, current_tenant: str = Depends(get_current_tenant)):
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO system_metrics (server, cpu_percent, memory_percent, disk_percent, net_io, net_io_total, process_count, processes, services, tenant_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (metrics.server, metrics.cpu_percent, metrics.memory_percent, metrics.disk_percent, json.dumps(metrics.net_io), metrics.net_io_total, metrics.process_count, json.dumps(metrics.processes), json.dumps(metrics.services), current_tenant)
        )
        conn.commit()
        conn.close()
        
        # Trigger an inline train if needed, or predict asynchronously
        # We can trigger training periodically, but for now we let predict_latest_status handle it
        return {"status": "ok"}
    except Exception as e:
        print(f"Error saving metrics: {e}")
        return {"status": "error", "message": str(e)}

@api_router.get("/metrics/system")
async def get_system_metrics(limit: int = 50, tenant_id: str = Depends(get_current_tenant)):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM system_metrics WHERE tenant_id = ? ORDER BY timestamp DESC LIMIT ?",
        (tenant_id, limit)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@api_router.get("/metrics/predictions")
async def get_predictions(tenant_id: str = Depends(get_current_tenant)):
    # Attempt to train the model and get the latest status
    try:
        if not ml_engine.is_trained:
            ml_engine.train_local_model()
            
        prediction = ml_engine.predict_latest_status()
        return prediction
    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- Core Troubleshooting ---
@api_router.post("/troubleshoot")
@limiter.limit("10/minute")
async def troubleshoot_endpoint(req: TroubleRequest, request: Request, current_tenant: str = Depends(get_current_tenant)):
    incident_id = f"INC-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    detected_time = datetime.now(timezone.utc)

    # ML Root Cause Pipeline Prediction
    predicted_rca = "Unknown"
    if rca_pipeline and req.logs and req.logs.strip():
        try:
            predicted_rca = rca_pipeline.predict([req.logs])[0]
            logger.info(f"ML Pipeline Root Cause Prediction: {predicted_rca}")
        except Exception as e:
            logger.error(f"RCA Prediction Error: {e}")

    # Broadcast "detected" event
    await manager.broadcast_to_tenant(current_tenant, {
        "type": "error_detected",
        "incident_id": incident_id,
        "server": req.server,
        "timestamp": detected_time.isoformat(),
        "preview": req.logs[:200],
        "root_cause": predicted_rca
    })

    # Run LangGraph
    await manager.broadcast_to_tenant(current_tenant, {"type": "analyzing", "incident_id": incident_id})

    try:
        initial_state = {
            "issue_description": req.issue,
            "logs": req.logs,
            "root_cause_prediction": predicted_rca,
            "analysis": "",
            "remediation_plan": "",
            "os_family": req.os_family
        }
        final_state = ai_troubleshooter.invoke(initial_state)
        analysis = final_state.get("analysis", "No analysis generated.")
        remediation = final_state.get("remediation_plan", "")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCI AI Service Error: {str(e)}")

    # Initialize AgentState for the recursive loop
    initial_state = {
        "issue_description": req.issue_description,
        "logs": req.logs,
        "root_cause_prediction": predicted_rca,
        "os_family": req.os_family,
        "analysis": "",
        "remediation_plan": "",
        "iteration": 0,
        "history": [],
        "is_fixed": False
    }

    try:
        final_state = ai_troubleshooter.invoke(initial_state)
        analysis = final_state.get("analysis", "No analysis")
        remediation = final_state.get("remediation_plan", "")
        is_fixed = final_state.get("is_fixed", False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agentic Loop Error: {str(e)}")

    # Determine status
    if is_fixed:
        status = "resolved"
    else:
        status = "remediation_sent"

    # Save to database including state for next iteration
    conn = get_db()
    conn.execute("""
        INSERT INTO incidents (id, timestamp, server, error_code, raw_logs, root_cause, ai_analysis,
                             remediation_commands, status, recommendations, 
                             affected_services, tenant_id, workflow_state)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        incident_id, detected_time.isoformat(), req.server,
        _extract_error_code(req.logs), req.logs, predicted_rca, analysis,
        remediation, status, "", 
        json.dumps(req.affected_services), current_tenant, json.dumps(final_state)
    ))
    conn.commit()
    conn.close()

    # Broadcast analysis result
    await manager.broadcast_to_tenant(current_tenant, {
        "type": "analysis_ready",
        "incident_id": incident_id,
        "analysis": analysis,
        "remediation_plan": remediation
    })
    
    # Broadcast status update
    await manager.broadcast_to_tenant(current_tenant, {
        "type": "analysis_complete" if mode != "semi_auto" else "pending_approval",
        "incident_id": incident_id,
        "server": req.server,
        "root_cause": predicted_rca,
        "analysis_preview": analysis[:300],
        "mttr": mttr,
        "status": status
    })

    response = {
        "analysis": analysis, 
        "incident_id": incident_id, 
        "status": status, 
        "root_cause": predicted_rca
    }

    # Only send remediation commands if not manual mode
    if mode != "manual":
        response["remediation"] = remediation

    return response

# --- Agent Reports Back ---
@api_router.post("/report")
async def report_endpoint(req: ReportRequest, current_tenant: str = Depends(get_current_tenant)):
    conn = get_db()
    incident = conn.execute("SELECT * FROM incidents WHERE id = ? AND tenant_id = ?", (req.incident_id, current_tenant)).fetchone()
    
    if not incident:
        conn.close()
        raise HTTPException(status_code=404, detail="Incident not found")

    # Load existing state
    state = json.loads(incident["workflow_state"]) if incident["workflow_state"] else {}
    if not state:
        # Fallback for old records
        state = {
            "issue_description": "Legacy incident",
            "logs": incident["raw_logs"],
            "root_cause_prediction": incident["root_cause"],
            "os_family": "linux",
            "iteration": 0,
            "history": [],
            "is_fixed": False
        }

    # Append current result to history
    status_label = "SUCCESS" if req.success else "FAILED"
    state["history"].append(f"Action: {incident['remediation_commands']} | Result: {status_label} | Output: {req.execution_result[:200]}")
    
    # Resume agent loop
    try:
        new_state = ai_troubleshooter.invoke(state)
    except Exception as e:
        logger.error(f"Loop recursive error: {e}")
        new_state = state
        new_state["is_fixed"] = False

    # Update DB with new state
    is_fixed = new_state.get("is_fixed", False)
    status = "resolved" if is_fixed else "remediation_sent"
    remediation = new_state.get("remediation_plan", "")
    analysis = new_state.get("analysis", "Analyzing result...")

    # Calculate MTTR if newly fixed
    mttr = None
    if is_fixed and not incident["mttr_seconds"]:
        try:
            detected_time = datetime.fromisoformat(incident["timestamp"])
            mttr = (datetime.now(timezone.utc) - detected_time).total_seconds()
        except Exception:
            pass

    conn.execute("""
        UPDATE incidents SET 
            status = ?, 
            ai_analysis = ?, 
            remediation_commands = ?, 
            workflow_state = ?,
            execution_result = ?,
            mttr_seconds = COALESCE(?, mttr_seconds)
        WHERE id = ? AND tenant_id = ?
    """, (status, analysis, remediation, json.dumps(new_state), req.execution_result, mttr, req.incident_id, current_tenant))
    
    conn.commit()
    conn.close()

    # Broadcast updated state
    await manager.broadcast_to_tenant(current_tenant, {
        "type": status,
        "incident_id": req.incident_id,
        "analysis": analysis,
        "remediation": remediation if not is_fixed else None,
        "is_fixed": is_fixed
    })
    
    return {"status": status, "is_fixed": is_fixed}

# --- Approval (Semi-Auto Mode) ---
@api_router.post("/incidents/{incident_id}/approve")
async def approve_incident(incident_id: str, action: ApprovalAction, current_tenant: str = Depends(get_current_tenant)):
    conn = get_db()
    incident = conn.execute("SELECT * FROM incidents WHERE id = ? AND tenant_id = ?", (incident_id, current_tenant)).fetchone()
    
    if not incident:
        conn.close()
        raise HTTPException(status_code=404, detail="Incident not found")
        
    if incident["status"] != "pending_approval":
        conn.close()
        raise HTTPException(status_code=400, detail="Incident is not in pending_approval state")

    if action.action == "approve":
        command_to_run = action.edited_commands or incident["remediation_commands"]
        await manager.broadcast_to_tenant(current_tenant, {"type": "approved", "incident_id": incident_id})
        
        # Trigger agent via long-poll/webhook or here we just update DB and wait for agent's next check? 
        # In this simplistic architecture, we update DB.
        conn.execute("UPDATE incidents SET status = 'approved', remediation_commands = ? WHERE id = ?", (command_to_run, incident_id))
        conn.commit()
        conn.close()
        return {"status": "approved", "remediation": command_to_run}

    elif action.action == "edit":
        edited = action.edited_commands or incident["remediation_commands"]
        conn.execute("""
            UPDATE incidents SET status = 'approved', remediation_commands = ? WHERE id = ?
        """, (edited, incident_id))
        await manager.broadcast_to_tenant(current_tenant, {"type": "approved", "incident_id": incident_id})
        conn.commit()
        conn.close()
        return {"status": "approved", "remediation": edited}

    else:  # reject
        conn.execute("UPDATE incidents SET status = 'rejected' WHERE id = ?", (incident_id,))
        await manager.broadcast_to_tenant(current_tenant, {"type": "rejected", "incident_id": incident_id})
        conn.commit()
        conn.close()
        return {"status": "rejected"}

# --- Incident History ---
@api_router.get("/incidents")
def list_incidents(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
    server: Optional[str] = None,
    search: Optional[str] = None,
    tenant_id: str = Depends(get_current_tenant)
):
    conn = get_db()
    query = "SELECT * FROM incidents WHERE tenant_id = ?"
    params = [tenant_id]

    if status:
        query += " AND status = ?"
        params.append(status)
    if server:
        query += " AND server = ?"
        params.append(server)
    if search:
        sanitized = sanitize_search(search)
        query += " AND (raw_logs LIKE ? ESCAPE '\\' OR ai_analysis LIKE ? ESCAPE '\\' OR error_code LIKE ? ESCAPE '\\')"
        params.extend([f"%{sanitized}%"] * 3)

    query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
    params.extend([per_page, (page - 1) * per_page])

    rows = conn.execute(query, params).fetchall()

    # Get total count (S7/Bugfix: Include search filters in count)
    count_query = "SELECT COUNT(*) FROM incidents WHERE tenant_id = ?"
    count_params = [tenant_id]
    if status:
        count_query += " AND status = ?"
        count_params.append(status)
    if server:
        count_query += " AND server = ?"
        count_params.append(server)
    if search:
        sanitized = sanitize_search(search)
        count_query += " AND (raw_logs LIKE ? ESCAPE '\\' OR ai_analysis LIKE ? ESCAPE '\\' OR error_code LIKE ? ESCAPE '\\')"
        count_params.extend([f"%{sanitized}%"] * 3)
        
    total = conn.execute(count_query, count_params).fetchone()[0]

    conn.close()
    return {
        "incidents": [dict(r) for r in rows],
        "total": total,
        "page": page,
        "per_page": per_page
    }

@api_router.get("/incidents/{incident_id}")
def get_incident(incident_id: str, tenant_id: str = Depends(get_current_tenant)):
    conn = get_db()
    row = conn.execute("SELECT * FROM incidents WHERE id = ? AND tenant_id = ?", (incident_id, tenant_id)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Incident not found in your tenant")
    return dict(row)

# --- Metrics ---
@api_router.get("/metrics")
def get_metrics(tenant_id: str = Depends(get_current_tenant)):
    conn = get_db()
    # Auto-update offline agents
    conn.execute("UPDATE agents SET status = 'offline' WHERE strftime('%s', 'now') - strftime('%s', last_heartbeat) > 30")
    conn.commit()
    
    total = conn.execute("SELECT COUNT(*) FROM incidents WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]
    resolved = conn.execute("SELECT COUNT(*) FROM incidents WHERE status = 'resolved' AND tenant_id = ?", (tenant_id,)).fetchone()[0]
    avg_mttr = conn.execute("SELECT AVG(mttr_seconds) FROM incidents WHERE status = 'resolved' AND tenant_id = ?", (tenant_id,)).fetchone()[0]
    agents_online = conn.execute("SELECT COUNT(*) FROM agents WHERE status = 'online' AND tenant_id = ?", (tenant_id,)).fetchone()[0]
    agents_total = conn.execute("SELECT COUNT(*) FROM agents WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]

    # Recent incidents for sparkline
    recent = conn.execute("""
        SELECT DATE(timestamp) as day, COUNT(*) as count
        FROM incidents WHERE tenant_id = ? GROUP BY day ORDER BY day DESC LIMIT 7
    """, (tenant_id,)).fetchall()

    conn.close()
    return {
        "total_incidents": total,
        "resolved_incidents": resolved,
        "success_rate": round((resolved / total * 100), 1) if total > 0 else 100.0,
        "avg_mttr_seconds": round(avg_mttr, 1) if avg_mttr else 0,
        "agents_online": agents_online,
        "agents_total": agents_total,
        "daily_trend": [dict(r) for r in recent]
    }

# --- Configuration ---
@api_router.get("/config")
def get_config(tenant_id: str = Depends(get_current_tenant)):
    return app_config

@api_router.post("/config")
def update_config(update: ConfigUpdate, tenant_id: str = Depends(get_current_tenant)):
    if update.model_id is not None:
        app_config["model_id"] = update.model_id
    if update.temperature is not None:
        app_config["temperature"] = update.temperature
    if update.max_tokens is not None:
        app_config["max_tokens"] = update.max_tokens
    if update.remediation_mode is not None:
        if update.remediation_mode not in ("full_auto", "semi_auto", "manual"):
            raise HTTPException(status_code=400, detail="Invalid mode")
        app_config["remediation_mode"] = update.remediation_mode
    if update.system_prompt is not None:
        app_config["system_prompt"] = update.system_prompt
    return {"status": "updated", "config": app_config}

# --- Agent Management ---
@api_router.post("/agents/heartbeat")
async def agent_heartbeat(req: HeartbeatRequest, current_tenant: str = Depends(get_current_tenant)):
    conn = get_db()
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("""
        INSERT INTO agents (id, server_name, server_ip, last_heartbeat, status, tenant_id)
        VALUES (?, ?, ?, ?, 'online', ?)
        ON CONFLICT(id) DO UPDATE SET last_heartbeat = ?, status = 'online', server_ip = ?, tenant_id = ?
    """, (req.agent_id, req.server_name, req.server_ip, now, current_tenant, now, req.server_ip, current_tenant))
    conn.commit()
    conn.close()
    return {"status": "ok", "config": app_config}

@api_router.get("/agents")
def list_agents(tenant_id: str = Depends(get_current_tenant)):
    conn = get_db()
    conn.execute("UPDATE agents SET status = 'offline' WHERE strftime('%s', 'now') - strftime('%s', last_heartbeat) > 30")
    conn.commit()
    rows = conn.execute("SELECT * FROM agents WHERE tenant_id = ? ORDER BY last_heartbeat DESC", (tenant_id,)).fetchall()
    conn.close()
    
    return {"agents": [dict(r) for r in rows]}

@api_router.delete("/agents/{agent_id}")
async def deregister_agent(agent_id: str, current_tenant: str = Depends(get_current_tenant)):
    conn = get_db()
    # Check if agent belongs to tenant
    agent = conn.execute("SELECT id FROM agents WHERE id = ? AND tenant_id = ?", (agent_id, current_tenant)).fetchone()
    if not agent:
        conn.close()
        raise HTTPException(status_code=404, detail="Agent not found or unauthorized")
    
    conn.execute("DELETE FROM agents WHERE id = ?", (agent_id,))
    
    # Check if this was the last agent for the tenant. If so, purge user/tenant data.
    remaining = conn.execute("SELECT COUNT(*) FROM agents WHERE tenant_id = ?", (current_tenant,)).fetchone()[0]
    if remaining == 0:
        logger.info(f"Last agent for tenant {current_tenant} deregistered. Purging user and tenant data.")
        conn.execute("DELETE FROM users WHERE tenant_id = ?", (current_tenant,))
        conn.execute("DELETE FROM incidents WHERE tenant_id = ?", (current_tenant,))
        conn.execute("DELETE FROM system_metrics WHERE tenant_id = ?", (current_tenant,))
        conn.commit()
        conn.close()
        return {"status": "account_purged", "agent_id": agent_id}
    
    conn.commit()
    conn.close()
    return {"status": "deregistered", "agent_id": agent_id}

# --- Test & Internal Tools ---
# Removed mock test injection endpoints for production security.

# --- WebSocket ---
@api_router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, token: str = Query(None)):
    # Verify JWT token before accepting connection
    if not token:
        await websocket.close(code=1008, reason="Missing token")
        return
    try:
        payload = decode_jwt(token)
        conn = get_db()
        user = conn.execute("SELECT tenant_id FROM users WHERE id = ?", (payload.get("sub"),)).fetchone()
        conn.close()
        if not user:
            await websocket.close(code=1008, reason="Invalid token")
            return
    except HTTPException:
        await websocket.close(code=1008, reason="Invalid token")
        return

    await manager.connect(websocket, tenant_id=user["tenant_id"])
    try:
        while True:
            data = await websocket.receive_text()
            logger.info(f"WebSocket Message: {data}")
            # Client can send ping to keep alive
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket Error: {e}")
        manager.disconnect(websocket)

# ======================= HELPERS =======================

def _extract_error_code(logs: str) -> str:
    """Extract error codes like AH00052 or generic ERROR-XXX."""
    import re
    # Apache codes
    match = re.search(r'AH\d{5}', logs)
    if match: return match.group(0)
    # Generic status codes
    match = re.search(r'HTTP/\d\.\d"\s+(\d{3})', logs)
    if match: return f"HTTP-{match.group(1)}"
    return "GENERIC-ERR"

app.include_router(api_router)

# ======================= ENTRY POINT =======================

if __name__ == "__main__":
    init_db()
    
    ssl_cert = os.getenv("SSL_CERT_PATH")
    ssl_key = os.getenv("SSL_KEY_PATH")
    port = int(os.getenv("PORT", 8000))
    
    if ssl_cert and ssl_key and os.path.exists(ssl_cert) and os.path.exists(ssl_key):
        logger.info(f"Starting OCI Control Plane with SSL support on port {port}")
        uvicorn.run(app, host="0.0.0.0", port=port, ssl_certfile=ssl_cert, ssl_keyfile=ssl_key)
    else:
        logger.warning(f"Starting OCI Control Plane in plaintext HTTP mode on port {port}")
        uvicorn.run(app, host="0.0.0.0", port=port)
