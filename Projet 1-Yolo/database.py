# database.py
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True)
    nom = Column(String)
    email = Column(String)
    role = Column(String)

class Video(Base):
    __tablename__ = 'videos'
    id = Column(Integer, primary_key=True)
    titre = Column(String)
    chemin = Column(String)
    fps = Column(Float)
    date_ajout = Column(DateTime, default=datetime.now)

class Run(Base):
    __tablename__ = 'runs'
    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey('videos.id'))
    date_lancement = Column(DateTime, default=datetime.now)
    modele_yolo = Column(String)
    conf_seuil = Column(Float)
    
    video = relationship("Video")

class DetectionEvent(Base):
    __tablename__ = 'detection_events'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    frame = Column(Integer)
    objet_classe = Column(String) # ex: car, person
    track_id = Column(Integer)
    box_coords = Column(String) # stocké comme texte "[x1, y1, x2, y2]"

class CountSummary(Base):
    __tablename__ = 'count_summaries'
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey('runs.id'))
    classe = Column(String)
    direction = Column(String) # ex: "in", "out" ou "total"
    total = Column(Integer)

# Configuration SQLite
ENGINE = create_engine('sqlite:///vision_app.db')
Session = sessionmaker(bind=ENGINE)

def init_db():
    Base.metadata.create_all(ENGINE)

def get_session():
    return Session()