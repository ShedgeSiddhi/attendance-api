import logging
from fastapi import FastAPI, Depends, File, UploadFile, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from geopy.distance import geodesic
import face_recognition
import pickle
import numpy as np
import models, database
import shutil
import os
from datetime import datetime, timedelta
from PIL import Image, ImageOps 
import io
import traceback

# --- 1. SETUP LOGGING ---
# This configures the logs to show Time, Level (INFO/ERROR), and the Message
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()] # Prints to Terminal
)
logger = logging.getLogger(__name__)

# Init DB
models.Base.metadata.create_all(bind=database.engine)

app = FastAPI()

os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

frontend_path = "../frontend"
if os.path.exists(frontend_path):
    app.mount("/frontend", StaticFiles(directory=frontend_path, html=True), name="frontend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GLOBAL EXCEPTION HANDLER ---
# This catches any crash and prints the EXACT error to your terminal
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_msg = f"CRITICAL SERVER ERROR: {str(exc)}\n{traceback.format_exc()}"
    logger.error(error_msg)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal Server Error", "error": str(exc)}
    )

# --- HELPERS ---
def get_india_time():
    return datetime.utcnow() + timedelta(hours=5, minutes=30)

def save_upload_file(upload_file: UploadFile, emp_code: str):
    try:
        india_time = get_india_time()
        timestamp_str = india_time.strftime("%Y%m%d_%H%M%S")
        filename = f"emp_{emp_code}_{timestamp_str}.jpg"
        file_path = f"uploads/{filename}"
        
        logger.info(f"Saving file: {filename}")
        
        # Smart Rotation Fix
        content = upload_file.file.read()
        image = Image.open(io.BytesIO(content))
        image = ImageOps.exif_transpose(image)
        if image.mode != 'RGB': image = image.convert('RGB')
        image.save(file_path, quality=80)
        
        logger.info(f"File saved successfully: {file_path}")
        return filename
    except Exception as e:
        logger.error(f"Error saving file: {e}")
        raise e

def check_face_match(known_encoding, unknown_encodings):
    logger.info("Comparing faces...")
    match_score = face_recognition.face_distance([known_encoding], unknown_encodings[0])[0]
    logger.info(f"Face Match Score: {match_score} (Threshold: 0.40)")
    
    if match_score < 0.40: 
        return True, match_score
    return False, match_score

# --- ROUTES ---

@app.post("/app_login/")
def app_login(
    employee_code: str = Form(...),
    password: str = Form(...),
    device_id: str = Form(...),
    db: Session = Depends(database.get_db)
):
    logger.info(f"LOGIN ATTEMPT: User={employee_code} | Device={device_id}")
    
    user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    
    if not user:
        logger.warning(f"Login Failed: User {employee_code} not found")
        raise HTTPException(status_code=404, detail="User not found")
    
    if user.password != password:
        logger.warning(f"Login Failed: Incorrect password for {employee_code}")
        raise HTTPException(status_code=401, detail="Incorrect Password")
        
    user.active_device_id = device_id
    db.commit()
    
    logger.info(f"Login Success: {user.username}")
    return {
        "status": "Success", 
        "username": user.username, 
        "employee_code": user.employee_code,
        "role_setup": user.can_add_location
    }

@app.post("/get_my_history/")
def get_my_history(employee_code: str = Form(...), db: Session = Depends(database.get_db)):
    logger.info(f"Fetching history for: {employee_code}")
    
    user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    if not user: 
        logger.warning("History fetch failed: User not found")
        return []
    
    # 1. Get all logs for this user, sorted by Time (Oldest first)
    logs = db.query(models.AttendanceLog).filter(models.AttendanceLog.user_id == user.id)\
             .order_by(models.AttendanceLog.timestamp.asc()).all()
    
    logger.info(f"Found {len(logs)} raw logs. Processing...")

    # 2. Group by Date
    daily_groups = {}
    for log in logs:
        date_str = log.timestamp.strftime("%Y-%m-%d")
        if date_str not in daily_groups:
            daily_groups[date_str] = []
        daily_groups[date_str].append(log)

    # 3. Filter: Find Earliest "IN" and Latest "OUT" separately
    history = []
    for date_str, day_logs in daily_groups.items():
        
        in_punches = [l for l in day_logs if l.claimed_status == "IN"]
        out_punches = [l for l in day_logs if l.claimed_status == "OUT"]

        if in_punches:
            earliest_in = in_punches[0]
            history.append({
                "date": earliest_in.timestamp.strftime("%Y-%m-%d"),
                "time": earliest_in.timestamp.strftime("%I:%M %p"),
                "status": "IN"
            })

        if out_punches:
            latest_out = out_punches[-1]
            history.append({
                "date": latest_out.timestamp.strftime("%Y-%m-%d"),
                "time": latest_out.timestamp.strftime("%I:%M %p"),
                "status": "OUT"
            })

    logger.info(f"Returning {len(history)} processed history entries.")
    return history[::-1]

@app.post("/mark_attendance/")
async def mark_attendance(
    employee_code: str = Form(...), 
    claimed_status: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    device_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(database.get_db)
):
    logger.info(f"--- ATTENDANCE REQUEST START ---")
    logger.info(f"User: {employee_code} | Status: {claimed_status}")
    logger.info(f"GPS: {latitude}, {longitude} | Device: {device_id}")

    user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    if not user: 
        logger.error("User not found in DB")
        return {"status": "Rejected", "reason": "Invalid Employee Code"}

    if user.active_device_id != device_id:
        logger.warning(f"Device Mismatch! Expected: {user.active_device_id}, Got: {device_id}")
        return {"status": "Logout", "reason": "Logged in on another device"}

    # --- LOCATION LOGIC WITH LOGGING ---
    if not user.locations:
        logger.warning("User has no allowed locations set.")
        return {"status": "Rejected", "reason": "No Registered Locations"}

    closest_location = None
    min_distance = float('inf')

    logger.info(f"Checking {len(user.locations)} allowed locations...")

    for i, loc in enumerate(user.locations):
        dist = geodesic((latitude, longitude), (loc.latitude, loc.longitude)).meters
        logger.info(f"Location #{i+1} (Radius: {loc.radius}m) is {dist:.2f}m away.")
        
        if dist < min_distance:
            min_distance = dist
            closest_location = loc

    # Decision Logic
    is_near = False
    if closest_location and min_distance <= closest_location.radius:
        is_near = True
        logger.info(f"Location Match! Inside {closest_location.radius}m radius.")
    else:
        allowed = int(closest_location.radius) if closest_location else 0
        logger.warning(f"Location Failed. Closest is {int(min_distance)}m away. Allowed: {allowed}m")
        return {"status": "Rejected", "reason": f"Too far! You are {int(min_distance)}m away. Max allowed: {allowed}m"}

    if not user.face_encoding: 
        logger.warning("No face encoding found for user.")
        return {"status": "Rejected", "reason": "No Face Registered"}

    # --- FACE PROCESSING ---
    logger.info("Processing uploaded image...")
    filename = save_upload_file(file, employee_code)
    
    try:
        unknown_image = face_recognition.load_image_file(f"uploads/{filename}")
        unknown_encodings = face_recognition.face_encodings(unknown_image)
    except Exception as e: 
        logger.error(f"Face Recognition Lib Error: {e}")
        return {"status": "Rejected", "reason": "Bad Image"}
    
    if not unknown_encodings: 
        logger.warning("No face detected in the photo.")
        return {"status": "Rejected", "reason": "No Face Found"}

    known_face = pickle.loads(user.face_encoding)
    is_match, score = check_face_match(known_face, unknown_encodings)

    if is_match:
        logger.info(f"Face Match SUCCESS. Score: {score}")
        log = models.AttendanceLog(user_id=user.id, status="Present", claimed_status=claimed_status, image_path=filename, timestamp=get_india_time())
        db.add(log)
        db.commit()
        logger.info("Attendance Saved to DB.")
        return {"status": "Marked Present", "confidence": f"{(1-score)*100:.1f}%"}
    else:
        logger.warning(f"Face Match FAILED. Score: {score}")
        os.remove(f"uploads/{filename}")
        return {"status": "Rejected", "reason": "Face Verification Failed"}

@app.post("/add_location/")
async def add_location(
    employee_code: str = Form(...), 
    latitude: float = Form(...), 
    longitude: float = Form(...), 
    radius: float = Form(50.0), 
    file: UploadFile = File(...), 
    db: Session = Depends(database.get_db)
):
    logger.info(f"ADD LOCATION REQUEST: User={employee_code} | Radius={radius}")
    
    user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    if not user: 
        raise HTTPException(status_code=404, detail="User not found")

    # --- SECURITY FIX: Check if Setup is Allowed ---
    if not user.can_add_location:
        logger.warning(f"Security Alert: User {employee_code} tried to add location but is LOCKED.")
        raise HTTPException(status_code=403, detail="Setup Locked. Ask Admin to unlock.")
    
    try:
        logger.info("Scanning face for setup...")
        image_data = face_recognition.load_image_file(file.file)
        encodings = face_recognition.face_encodings(image_data)
    except Exception as e:
        logger.error(f"Image load error: {e}")
        raise HTTPException(status_code=400, detail="Bad Im   age")
    
    if not encodings: 
        logger.warning("No face found in setup photo.")
        raise HTTPException(status_code=400, detail="No face found")
        
    if user.face_encoding is None: 
        logger.info("Registering initial face encoding for user.")
        user.face_encoding = pickle.dumps(encodings[0])
    
    new_loc = models.AllowedLocation(user_id=user.id, latitude=latitude, longitude=longitude, radius=radius)
    db.add(new_loc)
    
    # OPTIONAL: Auto-lock after adding one location (Uncomment if you want this)
    # user.can_add_location = False 

    db.commit()
    
    logger.info("Location added successfully.")
    return {"message": f"Location Secured (Radius: {int(radius)}m)"}

@app.post("/register_user/")
def create_user(username: str = Form(...), employee_code: str = Form(...), password: str = Form(...), db: Session = Depends(database.get_db)):
    logger.info(f"Registering User: {username} ({employee_code})")
    existing_user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    if existing_user: 
        logger.warning("User already exists.")
        raise HTTPException(status_code=400, detail="Code exists!")
    
    user = models.User(username=username, employee_code=employee_code, password=password, can_add_location=True)
    db.add(user)
    db.commit()
    logger.info("User created.")
    return {"message": "User created."}

# ... (Keep get_users, update_radius, etc. - adding simple logs if you want) ...

@app.get("/users/")
def get_users(db: Session = Depends(database.get_db)):
    logger.info("Fetching all users...")
    users = db.query(models.User).all()
    results = []
    for u in users:
        user_locations = []
        for loc in u.locations:
            user_locations.append({"id": loc.id, "latitude": loc.latitude, "longitude": loc.longitude, "radius": loc.radius})
        results.append({
            "id": u.id, "employee_code": u.employee_code, "username": u.username,
            "can_add_location": u.can_add_location, "has_face": u.face_encoding is not None, "locations": user_locations
        })
    return results

@app.post("/update_radius/")
def update_radius(employee_code: str = Form(...), new_radius: float = Form(...), db: Session = Depends(database.get_db)):
    logger.info(f"Updating radius for {employee_code} to {new_radius}")
    user = db.query(models.User).filter(models.User.employee_code == employee_code).first()
    if not user: raise HTTPException(status_code=404, detail="User not found")
    for loc in user.locations: loc.radius = new_radius
    db.commit()
    return {"message": "Updated"}

@app.post("/update_location_radius/")
def update_location_radius(location_id: int = Form(...), new_radius: float = Form(...), db: Session = Depends(database.get_db)):
    logger.info(f"Updating Location ID {location_id} to {new_radius}m")
    loc = db.query(models.AllowedLocation).filter(models.AllowedLocation.id == location_id).first()
    if not loc: raise HTTPException(status_code=404, detail="Not Found")
    loc.radius = new_radius
    db.commit()
    return {"message": "Updated"}

@app.post("/toggle_role/{user_id}")
def toggle_role(user_id: int, db: Session = Depends(database.get_db)):
    logger.info(f"Toggling role for user ID: {user_id}")
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if user:
        user.can_add_location = not user.can_add_location
        db.commit()
    return {"status": "Updated"}

@app.get("/attendance_logs/")
def get_attendance_logs(db: Session = Depends(database.get_db)):
    logger.info("Admin fetching attendance logs...")
    # (Existing logic unchanged, just logging added)
    logs = db.query(models.AttendanceLog, models.User.username, models.User.employee_code).join(models.User, models.AttendanceLog.user_id == models.User.id).order_by(models.AttendanceLog.timestamp.desc()).all()
    results = []
    for l, u, e in logs:
        results.append({
            "id": l.id, "username": u, "employee_code": e, "status_html": l.claimed_status,
            "date": l.timestamp.strftime("%Y-%m-%d"), "time": l.timestamp.strftime("%I:%M %p"),
            "image_url": f"/uploads/{l.image_path}" if l.image_path else None
        })
    return results

@app.get("/")
async def read_index():
    return FileResponse('../frontend/index.html')