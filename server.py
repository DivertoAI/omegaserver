#!/usr/bin/env python3
"""
Omega Backend Server - FastAPI wrapper for AI App Generator
Serves the AI generator as an API for the Next.js frontend
"""

import os
import sys
import json
import asyncio
import shutil
import tempfile
import zipfile
import uuid
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Import your AI generator (assuming it's in the same directory)
# Adjust the import based on your file structure
try:
    from ai_generator import Config, AIFirstGenerator, ensure_dir, write_text
except ImportError:
    print("Error: ai_generator.py not found. Place it in the same directory.", file=sys.stderr)
    sys.exit(1)

load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

WORKSPACE_DIR = Path("omega_workspace")
JOBS_DIR = WORKSPACE_DIR / "jobs"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
MAX_CONCURRENT_JOBS = 3  # Limit concurrent generations on laptop

# Ensure directories exist
for d in [WORKSPACE_DIR, JOBS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Models
# ============================================================================

class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="App description")
    target: str = Field(default="flutter", description="Target framework")
    app_name: Optional[str] = Field(default=None, description="App name")
    
class GenerateResponse(BaseModel):
    job_id: str
    status: str
    message: str
    
class JobStatus(BaseModel):
    job_id: str
    status: str  # pending, running, completed, failed
    progress: int  # 0-100
    current_step: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str

# ============================================================================
# Job Manager
# ============================================================================

class JobManager:
    def __init__(self):
        self.jobs: Dict[str, JobStatus] = {}
        self.running_count = 0
        
    def create_job(self, prompt: str, target: str) -> str:
        job_id = str(uuid.uuid4())[:8]
        now = datetime.utcnow().isoformat()
        
        self.jobs[job_id] = JobStatus(
            job_id=job_id,
            status="pending",
            progress=0,
            current_step="Queued",
            created_at=now,
            updated_at=now
        )
        return job_id
    
    def update_job(self, job_id: str, **kwargs):
        if job_id in self.jobs:
            job = self.jobs[job_id]
            for key, value in kwargs.items():
                if hasattr(job, key):
                    setattr(job, key, value)
            job.updated_at = datetime.utcnow().isoformat()
    
    def get_job(self, job_id: str) -> Optional[JobStatus]:
        return self.jobs.get(job_id)
    
    def can_run_job(self) -> bool:
        return self.running_count < MAX_CONCURRENT_JOBS

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="Omega Builder API",
    version="1.0.0",
    description="AI-powered app generation service"
)

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # Next.js dev
        "http://localhost:3001",  # Alternative port
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        # Add your laptop's local IP if needed
        # "http://192.168.1.100:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Job manager instance
job_manager = JobManager()

# ============================================================================
# Helper Functions
# ============================================================================

def create_zip_from_directory(source_dir: Path, output_path: Path) -> int:
    """Create a zip file from a directory and return size in KB"""
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in source_dir.rglob('*'):
            if file_path.is_file():
                arcname = file_path.relative_to(source_dir)
                zipf.write(file_path, arcname)
    
    return int(output_path.stat().st_size / 1024)

async def run_generator(job_id: str, prompt: str, target: str, app_name: str):
    """Run the AI generator in background"""
    try:
        # Update status
        job_manager.running_count += 1
        job_manager.update_job(job_id, status="running", progress=5, current_step="Planning")
        
        # Prepare output directory
        job_dir = JOBS_DIR / job_id
        output_dir = job_dir / "generated_app"
        ensure_dir(output_dir)
        
        # Configure generator
        config = Config(
            app_name=app_name,
            description=prompt,
            output_dir=output_dir,
            min_files=30,  # Reduced for demo/laptop
            max_files=60,   # Reduced for demo/laptop
            batch_size=5,
            do_heal=True
        )
        
        # Custom progress reporting wrapper
        class ProgressGenerator(AIFirstGenerator):
            def __init__(self, cfg, job_id):
                super().__init__(cfg)
                self.job_id = job_id
                
            async def run(self):
                # Phase 1: Architecture
                job_manager.update_job(self.job_id, progress=10, current_step="Planning architecture")
                arch = self.client.plan_architecture(self.cfg.description)
                write_text(self.cfg.output_dir / ".logs" / "architecture.json", json.dumps(arch, indent=2))
                
                # Phase 2: File Plan
                job_manager.update_job(self.job_id, progress=25, current_step="Planning files")
                plan = self.client.plan_files(arch)
                
                # Normalize and limit files
                normalized = []
                for it in plan[:self.cfg.max_files]:
                    normalized.append({
                        "path": it.get("path", ""),
                        "type": it.get("type", "text"),
                        "purpose": it.get("purpose", ""),
                        "deps": it.get("deps", []),
                        "priority": it.get("priority", 999)
                    })
                normalized = [x for x in normalized if x["path"]]
                normalized.sort(key=lambda x: x["priority"])
                
                # Phase 3: Generation
                job_manager.update_job(self.job_id, progress=40, current_step="Generating code")
                total_files = len(normalized)
                
                for i in range(0, total_files, self.cfg.batch_size):
                    batch = normalized[i:i+self.cfg.batch_size]
                    
                    # Update progress
                    progress = 40 + int((i / total_files) * 40)
                    job_manager.update_job(
                        self.job_id, 
                        progress=progress, 
                        current_step=f"Generating files {i+1}-{min(i+len(batch), total_files)}/{total_files}"
                    )
                    
                    for item in batch:
                        rel = item["path"]
                        try:
                            code = self.client.generate_file(arch, item)
                            write_text(self.cfg.output_dir / rel, code)
                        except Exception as e:
                            print(f"Error generating {rel}: {e}")
                
                # Phase 4: Package
                job_manager.update_job(self.job_id, progress=85, current_step="Packaging")
                
                # Add README
                readme = f"""# {self.cfg.app_name}

{self.cfg.description}

## Generated by Omega Builder

### Quick Start

**Backend (if FastAPI):**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

**Frontend (if Flutter):**
```bash
cd frontend
flutter pub get
flutter run
```

**Frontend (if Next.js):**
```bash
cd frontend
npm install
npm run dev
```

Generated on: {datetime.utcnow().isoformat()}
"""
                write_text(self.cfg.output_dir / "README.md", readme)
        
        # Run generator
        gen = ProgressGenerator(config, job_id)
        await gen.run()
        
        # Create zip
        job_manager.update_job(job_id, progress=95, current_step="Creating zip")
        zip_path = OUTPUTS_DIR / f"{job_id}.zip"
        size_kb = create_zip_from_directory(output_dir, zip_path)
        
        # Complete
        result = {
            "zip_path": str(zip_path),
            "zip_url": f"/api/download/{job_id}",
            "size_kb": size_kb,
            "files_count": len(list(output_dir.rglob("*")))
        }
        
        job_manager.update_job(
            job_id, 
            status="completed", 
            progress=100, 
            current_step="Complete",
            result=result
        )
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        job_manager.update_job(
            job_id,
            status="failed",
            error=error_msg[:500]  # Limit error message size
        )
    finally:
        job_manager.running_count -= 1

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    return {
        "service": "Omega Builder API",
        "status": "online",
        "endpoints": [
            "/api/generate",
            "/api/status/{job_id}",
            "/api/download/{job_id}"
        ]
    }

@app.post("/api/generate", response_model=GenerateResponse)
async def generate_app(request: GenerateRequest, background_tasks: BackgroundTasks):
    """Start app generation job"""
    
    # Validate API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=500, detail="Server not configured with API key")
    
    # Check if we can run another job
    if not job_manager.can_run_job():
        raise HTTPException(status_code=503, detail="Server at capacity, try again later")
    
    # Extract app name from prompt if not provided
    app_name = request.app_name
    if not app_name:
        # Simple extraction: take first few words
        words = request.prompt.split()[:3]
        app_name = "_".join(words)[:20]
        app_name = "".join(c if c.isalnum() or c == "_" else "_" for c in app_name)
    
    # Create job
    job_id = job_manager.create_job(request.prompt, request.target)
    
    # Start generation in background
    background_tasks.add_task(
        run_generator,
        job_id,
        request.prompt,
        request.target,
        app_name
    )
    
    return GenerateResponse(
        job_id=job_id,
        status="started",
        message=f"Generation started for {app_name}"
    )

@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    """Get job status"""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return job

@app.get("/api/download/{job_id}")
async def download_result(job_id: str):
    """Download generated app zip"""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.status != "completed":
        raise HTTPException(status_code=400, detail=f"Job status: {job.status}")
    
    zip_path = OUTPUTS_DIR / f"{job_id}.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=f"omega_{job_id}.zip"
    )

@app.get("/api/jobs")
async def list_jobs(limit: int = 10):
    """List recent jobs"""
    jobs = sorted(
        job_manager.jobs.values(),
        key=lambda x: x.created_at,
        reverse=True
    )[:limit]
    
    return {"jobs": jobs}

# ============================================================================
# Server Runner
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("🚀 OMEGA BUILDER BACKEND")
    print("=" * 70)
    print("✓ API: http://localhost:8000")
    print("✓ Docs: http://localhost:8000/docs")
    print("✓ CORS enabled for localhost:3000 (Next.js)")
    print("\nPress Ctrl+C to stop")
    print("=" * 70)
    
    uvicorn.run(
        app,
        host="0.0.0.0",  # Listen on all interfaces
        port=8000,
        reload=True
    )