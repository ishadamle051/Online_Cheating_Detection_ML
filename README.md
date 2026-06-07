# Online Cheating Detection – ML Mini‑Project
> **Detecting academic dishonesty in real‑time using computer‑vision & machine‑learning.**  
> A lightweight, container‑ready web app that streams webcam video, extracts facial‑gaze & head‑pose features, runs a pre‑trained classifier, and displays a live “cheating‑risk” dashboard.
---  
## Table of Contents
1. [Overview](#overview)  
2. [Features](#features)  
3. [Architecture Diagram](#architecture-diagram)  
4. [Prerequisites](#prerequisites)  
5. [Installation & Setup](#installation--setup)  
6. [Running the Application](#running-the-application)  
7. [API Reference](#api-reference)  
8. [Testing](#testing)  
9. [Contributing](#contributing)  
10. [License](#license)  
---  
## Overview
Academic integrity is a growing concern for online education. This project showcases a proof‑of‑concept system that:
- Captures webcam frames in the browser.  
- Sends succinct feature vectors (gaze direction, head pose, eye‑blink frequency) to a Flask‑based inference service.  
- Classifies the risk of cheating in **real‑time** (≈ 15 fps).  
- Visualises the risk score on an interactive dashboard (see `dashboard.html`).  
The codebase combines **vanilla HTML/JS**, **Docker Compose**, and a **PostgreSQL** store for session logs, making it portable and easy to extend.
---  
## Features
| ✅ | Description |
|---|-------------|
| **Real‑time video streaming** | Browser‑side capture using the MediaDevices API. |
| **Lightweight feature extraction** | `client/cli-client.js` extracts gaze & pose via TensorFlow.js; only ~20 KB per frame is transmitted. |
| **Scalable inference service** | Flask + scikit‑learn model served behind a fast API endpoint. |
| **Dockerised stack** | `docker‑compose.yml` wires up the web server, inference service, and PostgreSQL. |
| **Persisted session logs** | `db/schema.sql` defines tables for raw features & classification results. |
| **Rich dashboard UI** | `dashboard.html` shows live risk score, session timeline, and aggregated stats. |
| **Extensible plugin system** | Future detectors (e.g., audio**README.md** (place this file in the root of your project, e.g. `c:\Users\Dell\OneDrive\Desktop\coding\files\README.md`)
```markdown
# Online Cheating Detection – ML Mini‑Project
> **Detecting academic dishonesty in real‑time using computer‑vision & machine‑learning.**  
> A lightweight, container‑ready web app that streams webcam video, extracts facial‑gaze & head‑pose features, runs a pre‑trained classifier, and displays a live “cheating‑risk” dashboard.
---  
## Table of Contents
1. [Overview](#overview)  
2. [Features](#features)  
3. [Architecture Diagram](#architecture-diagram)  
4. [Prerequisites](#prerequisites)  
5. [Installation & Setup](#installation--setup)  
6. [Running the Application](#running-the-application)  
7. [API Reference](#api-reference)  
8. [Testing](#testing)  
9. [Contributing](#contributing)  
10. [License](#license)  
---  
## Overview
Academic integrity is a growing concern for online education. This project showcases a proof‑of‑concept system that:
- Captures webcam frames in the browser.  
- Sends succinct feature vectors (gaze direction, head pose, eye‑blink frequency) to a Flask‑based inference service.  
- Classifies the risk of cheating in **real‑time** (≈ 15 fps).  
- Visualises the risk score on an interactive dashboard (see `dashboard.html`).  
The codebase combines **vanilla HTML/JS**, **Docker Compose**, and a **PostgreSQL** store for session logs, making it portable and easy to extend.
---  
## Features
| ✅ | Description |
|---|-------------|
| **Real‑time video streaming** | Browser‑side capture using the MediaDevices API. |
| **Lightweight feature extraction** | `client/cli-client.js` extracts gaze & pose via TensorFlow.js; only ~20 KB per frame is transmitted. |
| **Scalable inference service** | Flask + scikit‑learn model served behind a fast API endpoint. |
| **Dockerised stack** | `docker‑compose.yml` wires up the web server, inference service, and PostgreSQL. |
| **Persisted session logs** | `db/schema.sql` defines tables for raw features & classification results. |
| **Rich dashboard UI** | `dashboard.html` shows live risk score, session timeline, and aggregated stats. |
| **Extensible plugin system** | Future detectors (e.g., audio analysis) can be added as separate micro‑services. |
---  
## Architecture Diagram
```mermaid
graph TD
    subgraph Client
        A[Browser UI] -->|WebSocket| B[Live Dashboard]
        A -->|MediaDevices API| C[Feature Extractor (client.js)]
    end
    subgraph Backend
        D[Flask Inference Service] -->|POST /predict| E[ML Model (sklearn)]
        D -->|Writes logs| F[PostgreSQL (db)]
    end
    C -->|POST /features| D
    B -->|GET /stats| D
    style Client fill:#2B2D42,color:#fff
    style Backend fill:#8D99AE,color:#fff
Prerequisites
Docker Desktop (or Docker Engine) – ≥ 20.10
Node.js (optional, only for local JS linting) – ≥ 18.x
Git – for cloning the repo
Python 3.10+ (if you prefer to run the inference service outside Docker)
Installation & Setup
bash
# 1️⃣ Clone the repository
git clone https://github.com/ishadamle051/Online_Cheating_Detection_ML.git
cd Online_Cheating_Detection_ML
# 2️⃣ Build and start the containers
docker compose up --build -d
# 3️⃣ Apply the database schema (run once)
docker exec -i $(docker ps -qf "name=postgres") psql -U postgres -f /app/db/schema.sql
All paths are relative to the repo root. The docker-compose.yml file mounts the client/ and db/ directories into the containers, so any change you make locally is reflected instantly.

Running the Application
Open your browser and navigate to http://localhost:3000.
Allow webcam access when prompted.
The dashboard will display a live “Cheating Risk” score (0 – 100).
Session data is saved to PostgreSQL and can be inspected via http://localhost:5432 (use any SQL client).
Quick Commands
Command	Effect
docker compose logs -f web	Stream the Flask server logs.
docker compose down	Stop and remove all containers.
docker compose exec db psql -U postgres	Open an interactive psql shell.
API Reference
Endpoint	Method	Payload	Returns
/features	POST	{features: [...], session_id: "uuid"}	{risk_score: 0‑100}
/stats	GET	session_id query param	{average_score, duration, timestamps}
/sessions	GET	–	List of stored sessions.
Full OpenAPI spec lives in api/openapi.yaml.

Testing
bash
# Unit tests (Python)
docker exec -it $(docker ps -qf "name=web") pytest tests/
# End‑to‑end UI sanity (use Playwright or Cypress)
npm run test:e2e
Coverage > 85 % is required for any new contribution.

Contributing
Fork the repo and create a feature branch.
Follow the coding style defined in .editorconfig and flake8/eslint configs.
Write unit tests for every new function.
Update the README and architecture diagram if you add new components.
Submit a pull request with a concise description and screenshots (if UI changes).
See CONTRIBUTING.md for detailed guidelines.

License
This project is licensed under the MIT License – see the LICENSE file for details.

🎉 Happy hacking!
Feel free to open an issue if you encounter bugs or have ideas for extensions.
