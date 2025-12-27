from sqlalchemy import Column, Integer, String, Boolean, Float, ForeignKey, DateTime, LargeBinary
from sqlalchemy.orm import relationship
from database import Base
import datetime

def get_india_time():
    return datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    employee_code = Column(String, unique=True, index=True)
    username = Column(String)
    password = Column(String) # NEW: Store password
    active_device_id = Column(String, nullable=True) # NEW: For single device enforcement
    face_encoding = Column(LargeBinary, nullable=True) 
    can_add_location = Column(Boolean, default=True)

    locations = relationship("AllowedLocation", back_populates="owner")
    logs = relationship("AttendanceLog", back_populates="user")

class AllowedLocation(Base):
    __tablename__ = "allowed_locations"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    latitude = Column(Float)
    longitude = Column(Float)
    radius = Column(Float, default=50.0) 
    owner = relationship("User", back_populates="locations")

class AttendanceLog(Base):
    __tablename__ = "attendance_logs"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    timestamp = Column(DateTime, default=get_india_time)
    claimed_status = Column(String, default="Unknown") 
    status = Column(String) 
    image_path = Column(String, nullable=True)
    user = relationship("User", back_populates="logs")