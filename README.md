# ProcTecht

ProcTecht helps security teams review incidents captured on CCTV. A React dashboard shows camera feeds with YOLOv8 detections overlaid on the video. When a detection meets the reporting criteria, the system saves a snapshot, creates an incident, and notifies station staff.

[How it works](#how-it-works) · [Detection models](#detection-models) · [Local setup](#local-setup) · [First run](#first-run)

## How it works

```mermaid
flowchart LR
    A[Camera or sample video] --> B[Video server]
    B -->|Frames and detections over WebSocket| C[React dashboard]
    B -->|Qualifying detection| D[Incident manager]
    D -->|JPEG snapshot| E[(Amazon S3)]
    D -->|Incident and image URL| F[FastAPI backend]
    F -->|Incidents and notifications| G[(MongoDB)]
    C <-->|Review and update incidents| F
```

For example, when an operator enables fire detection on a feed, the [video server](video-server/video_server.py) samples every 40th frame by default. A prediction labeled `fire` with at least 40% confidence qualifies for a report. The [incident manager](video-server/incident_manager.py) suppresses repeat reports of the same type from the same camera for 120 seconds.

Operators can review the snapshot in **Detected Incidents**, update the incident status, or flag inaccurate detections for annotation. The [backend](Backend/src/endpoints/incidents_endp.py) also accepts photo reports through `POST /incidents/user_incident`.

> **Monitoring scope** — Each WebSocket connection starts its own video worker. Closing the connection stops that worker. Unattended monitoring would require a separate process to keep feeds running.

## Detection models

The [video server](video-server/models) uses OpenCV to read frames and Ultralytics YOLOv8 to run the enabled detectors. These five paths can create incidents in the main streaming loop.

| Detector | Model weights | Reporting behavior |
| --- | --- | --- |
| Fire and smoke | [fire_smoke.pt](trained_models/fire_smoke.pt) | Only the fire label triggers a report |
| Road accidents | [realtime_accident.pt](trained_models/realtime_accident.pt) | Flags suspected collisions |
| Weapons | [guns_knives.pt](trained_models/guns_knives.pt) | Flags guns and knives |
| Climbing | [climber.pt](trained_models/climber.pt) | Flags climbing activity |
| Cracks | [cracks_dents.pt](trained_models/cracks_dents.pt) | Flags selected crack labels |

Fight, face, anomaly, and camera-tampering detection have experimental or incomplete reporting paths. [Crowd monitoring](Backend/crowd_server.py) runs separately.

### Fire and smoke validation

<p align="center">
  <img src="trained_models/models_results/detect/fire_smoke_new/val_batch0_pred.jpg" width="560" alt="Validation frames with predicted fire and smoke regions, class labels, and confidence scores">
</p>

The [recorded training run](trained_models/models_results/detect/fire_smoke_new/results.csv) reports the following validation metrics at epoch 30. They describe this run only. Camera conditions and frame sampling can change performance on live footage.

| Precision | Recall | mAP@0.50 | mAP@0.50–0.95 |
| ---: | ---: | ---: | ---: |
| 78.85% | 62.29% | 69.04% | 32.78% |

Explore the [training notebook](trained_models/training_code/models_training_code_new.ipynb), [evaluation plots](trained_models/models_results/detect/), and [sample videos](video-server/samples/cached/).

## Local setup

Use Python with `venv`, Node.js with npm, a MongoDB Atlas development database, and an Amazon S3 bucket for test snapshots. The commands below use Bash or Zsh. Run each service in a separate terminal from the repository root.

```bash
git clone https://github.com/adithya04dev/ProcTecht.git
cd ProcTecht
```

### 1. Configure the services

> [!WARNING]
> Before using credentials, remove the connection-string print statement from [establish_db_connection.py](Backend/src/establish_db_connection.py). It writes the database username and password to the terminal. Keep credentials out of Git and use test footage you have permission to process.

Create these local files. Both Python services read their settings at import time, so provide all listed keys even if you plan to use only one detector.

| File | Required settings |
| --- | --- |
| [Backend](Backend/src/config.py) — `Backend/.env` | `USER`, `PASSWORD`, `DB_URL`, `API_KEY`, `AWS_KEY`, `SECRET_KEY_AWS`, `GOOGLE_MAPS_API_KEY` |
| [Video server](video-server/config.py) — `video-server/.env` | `USER`, `PASSWORD`, `DB_URL`, `API_KEY`, `AWS_KEY`, `SECRET_KEY_AWS`, `ROBOFLOW_API_KEY` |
| Dashboard — `Frontend/.env.local` | `VITE_BACKEND_URL=http://127.0.0.1:5000` and a public `VITE_MAPBOX_TOKEN` for maps, each on its own line |

- **MongoDB** — Set `DB_URL` to the Atlas cluster hostname only. The backend builds the URI and selects the `Rakshak` database. If your shell exports `USER`, it takes precedence over the value in `.env`. Use `unset USER` in the service terminals before starting Python to use the file value.
- **S3** — Change `S3_BUCKET_NAME` in both Python configuration files to your development bucket. The services need permission to upload snapshots. The dashboard must be able to read the resulting image URLs.
- **Model paths** — The detector modules contain absolute Windows paths. Replace each enabled detector’s `YOLO(...)` path with the local path to its weights from the table above. For example, in [fire.py](video-server/models/fire.py), use `YOLO("../trained_models/fire_smoke.pt")` when starting from `video-server/`. Preserve the existing device selection.

### 2. Start the incident API

```bash
cd Backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --port 5000
```

Open the [interactive API documentation](http://127.0.0.1:5000/docs) to check that the backend started.

### 3. Start the video server

```bash
cd video-server
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python video_server.py
```

The [dashboard stream client](Frontend/src/components/CctvStream/CCTVStream.tsx) connects to `ws://localhost:5005/ws` and supplies the camera details and detector flags.

### 4. Start the dashboard

```bash
cd Frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) or the URL printed by Vite.

## First run

1. In the [API documentation](http://127.0.0.1:5000/docs), use `POST /auth/create_admin` with an `admin_name`, `station_name`, and test password. Save the generated ID from `SUCCESS.id`.
2. Sign in with that ID and password. Open **Station Surveillance** or **Public Surveillance** and enable a detector. Confirm that frames appear before checking for alerts.
3. For a repeatable fire test, open the [camera list](Frontend/src/apis/cctvs.json) and set a test camera’s `streamUrl` to `fire_sample.mp4`. The [video cache](video-server/video_cache.py) resolves the filename to the bundled [sample clip](video-server/samples/cached/fire_sample.mp4).
4. If a detection qualifies, check **Detected Incidents** for a pending record and verify that its snapshot loads.

**Station routing:** Automatic reports currently use `Narsinghi` as the station and `CCTV` as the source. Use that station name for the test account. Per-camera routing and coordinates need to be wired up before using multiple stations.
