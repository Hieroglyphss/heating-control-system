# app.py
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import threading
import time
import socket
import numpy as np

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Глобальний екземпляр симуляції
simulation = None
# Історія для графіків (обмежуємо до 500 точок)
temperature_history = {
    'time': [],
    'rooms': {}
}

def add_to_history():
    """Додає поточні дані в історію для графіків"""
    global temperature_history
    
    if not simulation:
        return
    
    current_time = time.time() - simulation.start_time
    
    # Обмежуємо історію до 500 точок (≈8 хвилин при 1 точці/сек)
    max_points = 500
    if len(temperature_history['time']) >= max_points:
        temperature_history['time'].pop(0)
        for room_id in temperature_history['rooms']:
            temperature_history['rooms'][room_id]['avg'].pop(0)
            for i in range(4):
                temperature_history['rooms'][room_id]['sensors'][i].pop(0)
    
    temperature_history['time'].append(current_time)
    
    for r in simulation.rooms:
        if r.room_id not in temperature_history['rooms']:
            temperature_history['rooms'][r.room_id] = {
                'avg': [],
                'sensors': [[], [], [], []]
            }
        
        temps = [s.read_temperature(r.field, r) for s in r.sensors]
        avg_temp = float(np.mean(temps))
        
        temperature_history['rooms'][r.room_id]['avg'].append(avg_temp)
        for i in range(4):
            temperature_history['rooms'][r.room_id]['sensors'][i].append(temps[i])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/graphs')
def graphs():
    return render_template('graphs.html')

@app.route('/api/history')
def get_history():
    """Отримати історію температур для графіків"""
    return jsonify(temperature_history)

@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    """Очистити історію даних"""
    global temperature_history
    temperature_history = {
        'time': [],
        'rooms': {}
    }
    return jsonify({'success': True})

@app.route('/api/heatmap/<int:room_id>')
def get_heatmap(room_id):
    """Отримати температурну сітку кімнати для візуалізації"""
    if not simulation:
        return jsonify({'error': 'Simulation not started'}), 500
    
    room = next((r for r in simulation.rooms if r.room_id == room_id), None)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    
    # Конвертуємо numpy масив у список для JSON
    # Перевертаємо по вертикалі для правильного відображення
    field_data = room.field[::-1].tolist()
    
    return jsonify({
        'room_id': room_id,
        'field': field_data,
        'width': room.field.shape[1],
        'height': room.field.shape[0],
        'min_temp': float(room.field.min()),
        'max_temp': float(room.field.max()),
        'avg_temp': float(room.avg_temp())
    })

@app.route('/api/status')
def get_status():
    """Отримати поточний стан всіх кімнат"""
    if not simulation:
        return jsonify({'error': 'Simulation not started'}), 500
    
    data = []
    for r in simulation.rooms:
        data.append({
            'room_id': r.room_id,
            'avg_temp': r.avg_temp(),
            'target_temp': r.target_temp,
            'heater_active': r.heater.active,
            'ac_active': r.ac.active,
            'auto_mode': r.auto_mode,
            'sensors': [s.last_value for s in r.sensors]
        })
    return jsonify({
        'rooms': data,
        'outside_temp': simulation.outside_temp
    })

@app.route('/api/control', methods=['POST'])
def control():
    """Керування приладами"""
    data = request.json
    room_id = data.get('room_id')
    action = data.get('action')
    
    room = next((r for r in simulation.rooms if r.room_id == room_id), None)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    
    if action == 'heater_on':
        room.heater.active = True
        room.ac.active = False
        room.auto_mode = False
    elif action == 'heater_off':
        room.heater.active = False
    elif action == 'ac_on':
        room.ac.active = True
        room.heater.active = False
        room.auto_mode = False
    elif action == 'ac_off':
        room.ac.active = False
    elif action == 'auto_on':
        room.auto_mode = True
    elif action == 'auto_off':
        room.auto_mode = False
    
    return jsonify({'success': True})

@app.route('/api/set_target', methods=['POST'])
def set_target():
    """Встановити цільову температуру"""
    data = request.json
    room_id = data.get('room_id')
    target = data.get('target_temp')
    
    room = next((r for r in simulation.rooms if r.room_id == room_id), None)
    if room:
        room.target_temp = float(target)
        return jsonify({'success': True})
    return jsonify({'error': 'Room not found'}), 404

@app.route('/api/set_outside', methods=['POST'])
def set_outside():
    """Встановити зовнішню температуру"""
    data = request.json
    simulation.outside_temp = float(data.get('temp'))
    return jsonify({'success': True})

@app.route('/api/set_power', methods=['POST'])
def set_power():
    """Встановити потужність приладів"""
    data = request.json
    room_id = data.get('room_id')
    power = data.get('power')
    
    room = next((r for r in simulation.rooms if r.room_id == room_id), None)
    if room:
        room.heater.power = float(power)
        room.ac.power = float(power)
        return jsonify({'success': True})
    return jsonify({'error': 'Room not found'}), 404

# WebSocket для real-time оновлень
@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connected', {'data': 'Connected to server'})

def broadcast_updates():
    """Відправляє оновлення всім підключеним клієнтам"""
    while True:
        if simulation:
            # Додаємо дані в історію
            add_to_history()
            
            data = []
            for r in simulation.rooms:
                data.append({
                    'room_id': r.room_id,
                    'avg_temp': round(r.avg_temp(), 2),
                    'target_temp': r.target_temp,
                    'heater_active': r.heater.active,
                    'ac_active': r.ac.active,
                    'auto_mode': r.auto_mode,
                    'heater_power': r.heater.power,
                    'sensors': [round(s.last_value, 2) for s in r.sensors]
                })
            socketio.emit('update', {
                'rooms': data,
                'outside_temp': simulation.outside_temp,
                'timestamp': time.time()
            })
        socketio.sleep(1)

def get_local_ip():
    """Отримати IP адрес комп'ютера без netifaces"""
    import socket
    ips = []
    try:
        # Основний IP (через Google DNS)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.append(s.getsockname()[0])
        s.close()
    except:
        pass

    # Якщо не вдалося — fallback
    if not ips:
        ips.append("127.0.0.1")
    return ips


def generate_qr_code(url):
    """Генерує ASCII QR-код для термінала"""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make()
        qr.print_ascii(invert=True)
    except ImportError:
        print("💡 Встановіть qrcode для QR-коду: pip install qrcode[pil]")

if __name__ == '__main__':
    from simulation import SimulationApp
    
    print("=" * 70)
    print("🚀 ЗАПУСК СИСТЕМИ КЕРУВАННЯ ОПАЛЕННЯМ")
    print("=" * 70)
    
    # Запуск симуляції
    print("🔄 Ініціалізація симуляції...")
    simulation = SimulationApp()
    
    sim_thread = threading.Thread(target=simulation.run_headless, daemon=True)
    sim_thread.start()
    
    socketio.start_background_task(broadcast_updates)
    
    # Отримуємо локальні IP адреси
    local_ips = get_local_ip()
    
    print("\n" + "=" * 70)
    print("📱 СПОСОБИ ПІДКЛЮЧЕННЯ:")
    print("=" * 70)
    
    # Локальні адреси
    print(f"\n1️⃣  ЛОКАЛЬНА МЕРЕЖА (WiFi):")
    for ip in local_ips:
        print(f"   http://{ip}:5000")
    print(f"   └─ Підключіться до тієї ж WiFi мережі")
    
    if '192.168.137' in str(local_ips):
        print(f"   💡 Виявлено WiFi Hotspot: http://192.168.137.1:5000")
    
    # Спроба запустити Ngrok
    public_url = None
    try:
        from pyngrok import ngrok
        import atexit
        
        print(f"\n2️⃣  ПУБЛІЧНИЙ ДОСТУП (Інтернет):")
        print(f"   🔄 Створення публічного URL...")
        
        public_url = ngrok.connect(5000)
        
        print(f"   ✅ {public_url}")
        print(f"   └─ Працює з будь-якого місця, навіть без WiFi!")
        
        # QR-код для публічного URL
        print(f"\n📱 QR-КОД ДЛЯ СКАНУВАННЯ:")
        generate_qr_code(str(public_url))
        
        atexit.register(ngrok.disconnect, public_url)
        
    except ImportError:
        print(f"\n2️⃣  ПУБЛІЧНИЙ ДОСТУП (вимкнено):")
        print(f"   💡 Встановіть ngrok для публічного доступу:")
        print(f"   pip install pyngrok")
    except Exception as e:
        print(f"\n2️⃣  ПУБЛІЧНИЙ ДОСТУП (помилка):")
        print(f"   ⚠️  {e}")
    
    # QR-код для локального URL
    if not public_url:
        print(f"\n📱 QR-КОД (локальна мережа):")
        primary_url = f"http://{local_ips[0]}:5000" if local_ips else "http://127.0.0.1:5000"
        generate_qr_code(primary_url)
    
    print("\n" + "=" * 70)
    print("💡 ІНСТРУКЦІЯ ДЛЯ КОМІСІЇ:")
    print("=" * 70)
    print("1. Відскануйте QR-код камерою телефону")
    print("2. Відкриється веб-інтерфейс керування")
    print("3. Можна керувати обігрівачами, змінювати температуру")
    print("4. Зміни відображаються на всіх пристроях в реальному часі")
    print("=" * 70)
    
    print(f"\n✅ Сервер запущено!")
    print(f"🛑 Для зупинки натисніть Ctrl+C\n")
    
    # Запуск Flask
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
