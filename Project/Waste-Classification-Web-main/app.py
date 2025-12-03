# app.py
import os
import shutil
import logging
import base64
import json
from datetime import datetime

import numpy as np
from PIL import Image
from flask import Flask, request, render_template, url_for, redirect, session, flash
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy

# tensorflow imports (cẩn thận với phiên bản TF)
import tensorflow as tf
import tensorflow_hub as hub

# ----- Cấu hình cơ bản -----
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "your_secret_key")

# ✅ Giới hạn kích thước file upload (MB) - configurable via env UPLOAD_MAX_MB
UPLOAD_MAX_MB = int(os.environ.get('UPLOAD_MAX_MB', '50'))  # default 50 MB
app.config['MAX_CONTENT_LENGTH'] = UPLOAD_MAX_MB * 1024 * 1024 *1024
app.secret_key = os.environ.get("FLASK_SECRET", "your_secret_key")

# Thư mục upload & static
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
STATIC_UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(STATIC_UPLOAD_FOLDER, exist_ok=True)

# Database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'waste_classification.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# MODEL PATH (có thể override qua biến môi trường)
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(BASE_DIR, 'model.h5'))
app.config['MODEL_PATH'] = MODEL_PATH

# ----- Mappings & dữ liệu -----
waste_categories = {
    "recyclable": ["paper", "plastic", "metal", "brown-glass", "green-glass", "white-glass", "cardboard"],
    "organic": ["biological"],
    "non_recyclable": ["trash", "shoes"],
    "hazardous": ["battery"],
    "special": ["clothes"]
}

def get_recyclability(waste_type):
    for category, items in waste_categories.items():
        if waste_type in items:
            if category == "recyclable":
                return "Có thể tái chế"
            elif category == "organic":
                return "Hữu cơ"
            elif category == "non_recyclable":
                return "Không tái chế được"
            elif category == "hazardous":
                return "Nguy hại"
            elif category == "special":
                return "Đặc biệt"
    return "Không xác định"

recyclability_descriptions = {
    "Có thể tái chế": "Các loại rác như giấy, nhựa, kim loại và thủy tinh có thể tái chế để sử dụng lại. Phân loại đúng sẽ giúp bảo vệ môi trường.",
    "Hữu cơ": "Rác hữu cơ bao gồm thức ăn thừa, rau củ và các vật liệu phân hủy sinh học. Loại rác này có thể dùng để làm phân hữu cơ.",
    "Không tái chế được": "Các loại rác như túi nilon, hộp xốp và giày dép không thể tái chế được. Cần giảm thiểu việc sử dụng loại rác này.",
    "Nguy hại": "Pin, hóa chất và các loại rác độc hại cần được xử lý đặc biệt để tránh gây hại cho môi trường và sức khỏe.",
    "Đặc biệt": "Quần áo cũ và các vật dụng tương tự có thể được quyên góp hoặc tái sử dụng thay vì vứt bỏ."
}

waste_types = {
    0: 'battery',
    1: 'biological',
    2: 'brown-glass',
    3: 'cardboard',
    4: 'clothes',
    5: 'green-glass',
    6: 'metal',
    7: 'paper',
    8: 'plastic',
    9: 'shoes',
    10: 'trash',
    11: 'white-glass'
}

# ----- Models DB -----
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), nullable=False, unique=True)
    points = db.Column(db.Integer, default=0)

class CustomerData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    email = db.Column(db.String(150), nullable=True)
    phone = db.Column(db.String(20), nullable=True)
    address = db.Column(db.String(255), nullable=True)
    user = db.relationship("User", backref="customer_data")

class UserActivity(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    action = db.Column(db.String(255), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship("User", backref="activities")

with app.app_context():
    db.create_all()

# ----- Load waste_info.json (đường dẫn tuyệt đối theo file này) -----
def get_waste_info():
    json_path = os.path.join(BASE_DIR, 'waste_info.json')
    if not os.path.exists(json_path):
        logger.warning("waste_info.json not found at %s", json_path)
        return {}
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.exception("Error loading waste_info.json: %s", e)
        return {}

waste_info = get_waste_info()

# ----- Model loading -----
model = None

def load_model_safe(model_path):
    global model
    if not os.path.exists(model_path):
        logger.error("Model file does not exist: %s", model_path)
        return None
    try:
        # nếu model có KerasLayer trong lúc save, thêm custom_objects
        model = tf.keras.models.load_model(model_path, custom_objects={"KerasLayer": hub.KerasLayer})
        logger.info("Model loaded from %s", model_path)
        return model
    except Exception as e:
        logger.exception("Error loading model: %s", e)
        return None

# Thử load model khi import nếu có (không exit nếu fail)
try:
    load_model_safe(MODEL_PATH)
except Exception:
    logger.exception("Initial model load failed.")

# ----- Helpers -----
def get_current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    return db.session.get(User, user_id)

# classify_image robust: hỗ trợ model 1-input hoặc 2-input
def classify_image(image_path):
    global model
    try:
        if model is None:
            logger.error("Model not loaded; cannot classify.")
            return None

        img = Image.open(image_path).convert("RGB").resize((224, 224))
        arr = np.array(img).astype(np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)  # (1,224,224,3)

        # detect model input signature
        inputs = getattr(model, "inputs", None)
        try:
            if isinstance(inputs, (list, tuple)) and len(inputs) >= 2:
                preds = model.predict([arr, arr])
            else:
                preds = model.predict(arr)
        except Exception as e:
            logger.warning("predict with two inputs failed, trying single input. Error: %s", e)
            preds = model.predict(arr)

        preds = np.asarray(preds)
        # handle typical shapes
        if preds.ndim == 2:
            class_idx = int(np.argmax(preds[0], axis=-1))
        elif preds.ndim == 1:
            class_idx = int(np.argmax(preds, axis=-1))
        else:
            # fallback
            class_idx = int(np.argmax(preds, axis=-1))
            if isinstance(class_idx, (list, np.ndarray)):
                class_idx = int(class_idx[0])

        label = waste_types.get(class_idx)
        if label is None:
            logger.error("Predicted index %s not in waste_types mapping", class_idx)
            return None
        logger.info("Classification result: index=%s label=%s", class_idx, label)
        return label
    except Exception as e:
        logger.exception("Error during classify_image: %s", e)
        return None

# ----- Routes -----
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        phone = request.form.get('phone', '').strip()
        address = request.form.get('address', '').strip()
        if not username:
            flash("Username cannot be empty!", "danger")
            return redirect('/register')
        if User.query.filter_by(username=username).first():
            flash("Username already exists!", "danger")
            return redirect('/register')
        new_user = User(username=username)
        db.session.add(new_user)
        db.session.commit()
        customer_data = CustomerData(user_id=new_user.id, email=email, phone=phone, address=address)
        db.session.add(customer_data)
        db.session.commit()
        flash("Registration successful! You can now log in.", "success")
        return redirect('/login')
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        user = User.query.filter_by(username=username).first()
        if not user:
            flash("Username does not exist!", "danger")
            return redirect('/login')
        session['user_id'] = user.id
        flash(f"Welcome {username}, you have successfully logged in!", "success")
        return redirect('/home')
    return render_template('login.html')

@app.route('/logout')
def logout():
    user = get_current_user()
    if user:
        activity = UserActivity(user_id=user.id, action="Logged out")
        db.session.add(activity)
        db.session.commit()
    session.pop('user_id', None)
    flash("Successfully logged out!", "info")
    return redirect('/login')

@app.route('/home')
def home():
    user = get_current_user()
    if not user:
        return redirect('/login')
    is_admin = (user.username == "admin")
    return render_template('home.html', is_admin=is_admin, user=user)

@app.route('/', methods=['GET', 'POST'])
def upload_image():
    user = get_current_user()
    if not user:
        flash("Vui lòng đăng nhập để sử dụng tính năng này!", "warning")
        return redirect('/login')
    is_admin = (user.username == "admin")

    if request.method == 'POST':
        # xử lý ảnh chụp base64
        captured_image = request.form.get('captured_image')
        if captured_image:
            try:
                # có thể là "data:image/png;base64,xxxxx" hoặc chỉ base64
                if ',' in captured_image:
                    header, b64 = captured_image.split(',', 1)
                else:
                    b64 = captured_image
                image_data = base64.b64decode(b64)
                filename = f"captured_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
                temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                with open(temp_path, "wb") as f:
                    f.write(image_data)
                dest_path = os.path.join(STATIC_UPLOAD_FOLDER, filename)
                shutil.move(temp_path, dest_path)
                result = classify_image(dest_path)
                if result:
                    user.points += 10
                    db.session.commit()
                    activity = UserActivity(user_id=user.id, action=f"Phân loại: {result}")
                    db.session.add(activity)
                    db.session.commit()

                    waste_details = waste_info.get(result, {})
                    description = waste_details.get("description", "Thông tin không khả dụng.")
                    environmental_impact = waste_details.get("environmental_impact", "Không có thông tin về tác động môi trường.")
                    tips = waste_details.get("tips", "Không có mẹo xử lý.")
                    recycle_centers = waste_details.get("recycle_centers", [])

                    recyclability = get_recyclability(result)
                    recyclability_description = recyclability_descriptions.get(recyclability, "Không có thông tin chi tiết.")

                    return render_template('result.html',
                                           result=result,
                                           description=description,
                                           environmental_impact=environmental_impact,
                                           tips=tips,
                                           recycle_centers=recycle_centers,
                                           image_url=url_for('static', filename=f'uploads/{filename}'),
                                           recyclability=recyclability,
                                           recyclability_description=recyclability_description,
                                           is_admin=is_admin)
                else:
                    flash("Không phân loại được ảnh (model trả về None).", "danger")
            except Exception as e:
                logger.exception("Error processing captured image: %s", e)
                flash(f"Lỗi xử lý ảnh từ camera: {e}", "danger")
            return redirect('/')

        # xử lý upload file bình thường
        file = request.files.get('file')
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(temp_path)
            dest_path = os.path.join(STATIC_UPLOAD_FOLDER, filename)
            if not os.path.exists(dest_path):
                shutil.move(temp_path, dest_path)
            else:
                os.remove(temp_path)  # nếu trùng tên, bỏ file tạm

            result = classify_image(dest_path)
            if result:
                user.points += 10
                db.session.commit()
                activity = UserActivity(user_id=user.id, action=f"Phân loại: {result}")
                db.session.add(activity)
                db.session.commit()

                waste_details = waste_info.get(result, {})
                description = waste_details.get("description", "Thông tin không khả dụng.")
                environmental_impact = waste_details.get("environmental_impact", "Không có thông tin về tác động môi trường.")
                tips = waste_details.get("tips", "Không có mẹo xử lý.")
                recycle_centers = waste_details.get("recycle_centers", [])

                recyclability = get_recyclability(result)
                recyclability_description = recyclability_descriptions.get(recyclability, "Không có thông tin chi tiết.")

                return render_template('result.html',
                                       result=result,
                                       description=description,
                                       environmental_impact=environmental_impact,
                                       tips=tips,
                                       recycle_centers=recycle_centers,
                                       image_url=url_for('static', filename=f'uploads/{filename}'),
                                       recyclability=recyclability,
                                       recyclability_description=recyclability_description,
                                       is_admin=is_admin)
            else:
                flash("Xảy ra lỗi trong quá trình phân loại. Vui lòng thử lại!", "danger")
        else:
            flash("Chưa chọn tệp hoặc chụp ảnh!", "danger")

    return render_template('upload.html', is_admin=is_admin, user=user)

@app.route('/leaderboard')
def leaderboard():
    users = User.query.order_by(User.points.desc()).all()
    current_user = get_current_user()
    is_admin = (current_user is not None and current_user.username == "admin")
    return render_template('leaderboard.html', users=users, is_admin=is_admin)

@app.route('/history')
def history():
    user = get_current_user()
    if not user:
        flash("Please log in to view activity history!", "warning")
        return redirect('/login')
    activities = UserActivity.query.filter_by(user_id=user.id).order_by(UserActivity.timestamp.desc()).all()
    is_admin = (user.username == "admin")
    return render_template('history.html', activities=activities, is_admin=is_admin)
@app.route('/admin')
def admin_dashboard():
    user = get_current_user()
    if not user:
        return redirect('/login')
    if user.username != "admin":
        return "You do not have access!", 403

    # 1. Danh sách người dùng + điểm
    users = User.query.all()

    # 2. Thông tin khách hàng
    customer_data = CustomerData.query.all()

    # 3. THỐNG KÊ LOẠI RÁC (mới)
    from collections import Counter

    # Lấy tất cả hành động "Phân loại: xxx"
    actions = db.session.query(UserActivity.action).all()
    waste_list = []
    for (action,) in actions:
        if action.startswith("Phân loại: "):
            waste_type = action.replace("Phân loại: ", "").strip()
            waste_list.append(waste_type)

    waste_counts = Counter(waste_list)

    # Tên tiếng Việt
    vn_names = {
        'cardboard': 'Bìa cứng',
        'paper': 'Giấy',
        'plastic': 'Nhựa',
        'metal': 'Kim loại',
        'brown-glass': 'Thủy tinh nâu',
        'green-glass': 'Thủy tinh xanh',
        'white-glass': 'Thủy tinh trắng',
        'biological': 'Rác hữu cơ',
        'trash': 'Rác khác',
        'shoes': 'Giày dép',
        'clothes': 'Quần áo',
        'battery': 'Pin'
    }

    waste_stats = [
        {
            'waste_type': wt,
            'waste_type_vn': vn_names.get(wt, wt.replace('-', ' ').title()),
            'count': count
        }
        for wt, count in waste_counts.items()
    ]
    waste_stats.sort(key=lambda x: x['count'], reverse=True)

    # CHỈ CÓ MỘT LẦN return duy nhất!
    return render_template(
        'admin.html',
        users=users,
        customer_data=customer_data,
        waste_stats=waste_stats,   # Truyền thống kê rác
        is_admin=True
    )

# ----- Run app -----
if __name__ == "__main__":
    # Nếu model chưa load lúc import, thử load lại
    if model is None:
        logger.info("Model not loaded yet — attempting to load from %s", MODEL_PATH)
        loaded = load_model_safe(MODEL_PATH)
        if loaded is None:
            logger.warning("Model still not loaded. The app will run but classification will not work until a valid model is placed at MODEL_PATH.")
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
