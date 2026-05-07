from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash, send_file
import cv2
import os
import numpy as np
import sqlite3
import pandas as pd
from datetime import datetime
import base64
import json
import hashlib
import secrets
import io
from functools import wraps

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

# CONFIG
DB_PATH = 'attendance.db'
MODELS_DIR = 'models'
UPLOAD_FOLDER = 'static/faces'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# DATABASE
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.executescript('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        nim TEXT UNIQUE,
        role TEXT,
        face_data BLOB
    );
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        nim TEXT,
        name TEXT,
        date TEXT,
        time TEXT
    );
    CREATE TABLE IF NOT EXISTS admins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        password TEXT
    );
    ''')
    pwd = hashlib.sha256('admin123'.encode()).hexdigest()
    c.execute("INSERT OR IGNORE INTO admins (id,username,password) VALUES (1,'admin',?)",(pwd,))
    conn.commit()
    conn.close()

# FACE
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

MODEL_FILE = os.path.join(MODELS_DIR, 'face_model.yml')
LABELS_FILE = os.path.join(MODELS_DIR, 'labels.json')

model_loaded = False
label_map = {}

def train_model():
    global model_loaded, label_map
    conn = get_db()
    users = conn.execute("SELECT id, face_data FROM users WHERE face_data IS NOT NULL").fetchall()
    conn.close()

    if not users:
        return False

    faces, labels = [], []
    label_map = {}

    for idx, u in enumerate(users):
        arr = np.frombuffer(u['face_data'], dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            faces.append(cv2.resize(img, (200,200)))
            labels.append(idx)
            label_map[idx] = u['id']

    if not faces:
        return False

    face_recognizer.train(faces, np.array(labels))
    face_recognizer.save(MODEL_FILE)

    with open(LABELS_FILE,'w') as f:
        json.dump(label_map,f)

    model_loaded = True
    return True

def load_model():
    global model_loaded, label_map
    if os.path.exists(MODEL_FILE) and os.path.exists(LABELS_FILE):
        face_recognizer.read(MODEL_FILE)
        with open(LABELS_FILE) as f:
            label_map = {int(k):v for k,v in json.load(f).items()}
        model_loaded = True

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(gray,1.1,5)

def recognize_face(frame):
    if not model_loaded:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(frame)

    if len(faces)==0:
        return None

    x,y,w,h = faces[0]
    roi = gray[y:y+h,x:x+w]
    roi = cv2.resize(roi,(200,200))

    label, conf = face_recognizer.predict(roi)

    if conf < 80:
        return label_map.get(label)

    return None

# AUTH
def login_required(f):
    @wraps(f)
    def wrap(*args,**kwargs):
        if 'admin' not in session:
            return redirect('/login')
        return f(*args,**kwargs)
    return wrap

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        u=request.form['username']
        p=hashlib.sha256(request.form['password'].encode()).hexdigest()

        conn=get_db()
        admin=conn.execute("SELECT * FROM admins WHERE username=? AND password=?",(u,p)).fetchone()
        conn.close()

        if admin:
            session['admin']=u
            return redirect('/')
        flash('Login gagal')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# DASHBOARD
@app.route('/')
@login_required
def index():
    return render_template('index.html')

# REGISTER
@app.route('/register',methods=['GET','POST'])
@login_required
def register():
    if request.method=='POST':
        name=request.form['name']
        nim=request.form['nim']
        img=request.form['image_data']

        header,encoded=img.split(',')
        data=base64.b64decode(encoded)

        arr=np.frombuffer(data,np.uint8)
        frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)

        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces=face_cascade.detectMultiScale(gray,1.1,5)

        if len(faces)==0:
            return jsonify({'success':False})

        x,y,w,h=faces[0]
        face=gray[y:y+h,x:x+w]
        face=cv2.resize(face,(200,200))

        _,buf=cv2.imencode('.png',face)

        conn=get_db()
        conn.execute("INSERT INTO users (name,nim,face_data) VALUES (?,?,?)",(name,nim,buf.tobytes()))
        conn.commit()
        conn.close()

        train_model()

        return jsonify({'success':True})

    return render_template('register.html')

# RECOGNIZE
@app.route('/recognize')
@login_required
def recognize():
    return render_template('recognize.html')

@app.route('/api/recognize',methods=['POST'])
@login_required
def api_recognize():
    data=request.json
    img=data['image']

    header,encoded=img.split(',')
    data=base64.b64decode(encoded)

    arr=np.frombuffer(data,np.uint8)
    frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)

    user_id=recognize_face(frame)

    if user_id is None:
        return jsonify({'success':False})

    conn=get_db()
    user=conn.execute("SELECT * FROM users WHERE id=?",(user_id,)).fetchone()

    today=datetime.now().strftime('%Y-%m-%d')
    time=datetime.now().strftime('%H:%M:%S')

    conn.execute("INSERT INTO attendance (user_id,nim,name,date,time) VALUES (?,?,?,?,?)",
                 (user_id,user['nim'],user['name'],today,time))
    conn.commit()
    conn.close()

    return jsonify({'success':True,'name':user['name']})

# REPORT
@app.route('/reports')
@login_required
def reports():
    conn=get_db()
    data=conn.execute("SELECT * FROM attendance").fetchall()
    conn.close()
    return render_template('reports.html',data=data)

@app.route('/export')
@login_required
def export():
    conn=get_db()
    df=pd.read_sql_query("SELECT * FROM attendance",conn)
    conn.close()

    output=io.BytesIO()
    with pd.ExcelWriter(output,engine='openpyxl') as writer:
        df.to_excel(writer,index=False)

    output.seek(0)
    return send_file(output,download_name='report.xlsx',as_attachment=True)

# INIT
init_db()
load_model()

if __name__ == "__main__":
    port=int(os.environ.get("PORT",8000))
    app.run(host="0.0.0.0",port=port)