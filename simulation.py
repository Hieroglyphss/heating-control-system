import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.widgets import Button, Slider, RadioButtons, CheckButtons
import random
import numpy as np
import csv
import time

# -------------------------
# Параметри / налаштування
# -------------------------
GRID_SIZE = 28         # розмір сітки в кімнаті
DIFF_COEFF = 0.12       # коефіцієнт дифузії
OUTER_COUPLING = 0.0008  # вплив зовнішньої температури
HEATER_BLUR = 2.2       # радіус впливу приладу (менше — локальніше)
DEFAULT_POWER = 18.0    # базова потужність приладів (можна збільшувати слайдером)

# -------------------------
# PID контролер
# -------------------------
class PID:
    def __init__(self, kp=2.5, ki=0.08, kd=0.05, dt=0.4, out_min=-10.0, out_max=10.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.integral = 0.0
        self.prev_err = 0.0
        self.out_min = out_min
        self.out_max = out_max

    def update(self, error):
        self.integral += error * self.dt
        deriv = (error - self.prev_err) / self.dt if self.dt != 0 else 0.0
        out = self.kp * error + self.ki * self.integral + self.kd * deriv
        self.prev_err = error
        out = max(self.out_min, min(self.out_max, out))
        return out

# -------------------------
# Класи
# -------------------------
class Sensor:
    def __init__(self, sensor_type, x, y):
        self.sensor_type = sensor_type
        self.x = x
        self.y = y
        self.last_value = 0.0

    def read_temperature(self, field, room):
        # перетворення глобальних координат сенсора у локальні індекси сітки кімнати
        rel_x = (self.x - room.x) / room.w
        rel_y = (self.y - room.y) / room.h
        i = int(rel_x * (field.shape[1] - 1))
        j = int(rel_y * (field.shape[0] - 1))
        i = max(0, min(field.shape[1] - 1, i))
        j = max(0, min(field.shape[0] - 1, j))
        true_temp = field[j, i]
        # похибка залежно від типу
        if self.sensor_type == "DHT22":
            error = random.uniform(-0.5, 0.5)
        elif self.sensor_type == "DS18B20":
            error = random.uniform(-0.5, 0.5)
        elif self.sensor_type == "BME280":
            error = random.uniform(-0.3, 0.3)
        else:
            error = random.uniform(-1, 1)
        self.last_value = true_temp + error
        return self.last_value

class DeviceBase:
    def __init__(self, x, y, power=DEFAULT_POWER):
        self.x = x
        self.y = y
        self.power = power
        self.active = False

    def apply(self, field, room):
        raise NotImplementedError

    def _apply_gaussian(self, field, room, amplitude):
        # локальні координати центру
        rel_x = (self.x - room.x) / room.w
        rel_y = (self.y - room.y) / room.h
        cx = rel_x * (field.shape[1] - 1)
        cy = rel_y * (field.shape[0] - 1)
        xx = np.arange(field.shape[1])
        yy = np.arange(field.shape[0])
        X, Y = np.meshgrid(xx, yy)
        dist2 = (X - cx) ** 2 + (Y - cy) ** 2
        sigma2 = HEATER_BLUR ** 2
        kernel = np.exp(-dist2 / (2 * sigma2))
        kernel = kernel / (kernel.sum() + 1e-9)
        # amplitude означає знак впливу (позитивний - нагрів, негативний - охолодження)
        field += amplitude * kernel * self.power

class Heater(DeviceBase):
    def apply(self, field, room):
        if self.active:
            # для нагріву amplitude позитивне
            self._apply_gaussian(field, room, +1.0)

class AirConditioner(DeviceBase):
    def apply(self, field, room):
        if self.active:
            # для охолодження amplitude негативне
            self._apply_gaussian(field, room, -1.0)

class Room:
    def __init__(self, room_id, x, y, w, h, base_temp=20.0):
        self.room_id = room_id
        self.x, self.y, self.w, self.h = x, y, w, h
        self.base_temp = base_temp
        self.grid_size = GRID_SIZE
        self.field = np.ones((self.grid_size, self.grid_size)) * base_temp
        self.sensors = []
        # позиції приладів всередині кімнати (глобальні координати)
        self.heater = Heater(x + 0.5 * w, y + 0.25 * h, power=DEFAULT_POWER)
        self.ac = AirConditioner(x + 0.5 * w, y + 0.75 * h, power=DEFAULT_POWER)
        # PID і параметри контролю
        self.pid = PID()
        self.target_temp = base_temp
        self.auto_mode = False

    def add_default_sensors(self):
        # 4 датчики всередині кімнати (усередині)
        self.sensors = [
            Sensor("DHT22", self.x + 0.25 * self.w, self.y + 0.25 * self.h),
            Sensor("DS18B20", self.x + 0.75 * self.w, self.y + 0.25 * self.h),
            Sensor("BME280", self.x + 0.25 * self.w, self.y + 0.75 * self.h),
            Sensor("DHT22", self.x + 0.75 * self.w, self.y + 0.75 * self.h),
        ]

    def update_field(self, outside_temp):
        # простий дискретний оператор Лапласа для дифузії
        lap = (
            np.roll(self.field, 1, axis=0)
            + np.roll(self.field, -1, axis=0)
            + np.roll(self.field, 1, axis=1)
            + np.roll(self.field, -1, axis=1)
            - 4 * self.field
        )
        self.field = self.field + DIFF_COEFF * lap
        # Вплив зовнішньої температури
        self.field += (outside_temp - self.field) * OUTER_COUPLING

        # Автоматичний контроль через PID (вирішує включити heater/AC)
        if self.auto_mode:
            err = self.target_temp - float(np.mean(self.field))
            ctrl = self.pid.update(err)
            # поріг, щоб уникнути дрібних переключень
            if ctrl > 0.5:
                self.heater.active = True
                self.ac.active = False
            elif ctrl < -0.5:
                self.ac.active = True
                self.heater.active = False
            else:
                self.heater.active = False
                self.ac.active = False

        # Застосувати прилади (їх сила = self.power, радіус = HEATER_BLUR)
        self.heater.apply(self.field, self)
        self.ac.apply(self.field, self)

    def avg_temp(self):
        return float(np.mean(self.field))


# -------------------------
# Симуляція + GUI
# -------------------------
class SimulationApp:
    def __init__(self):
        self.rooms = [
            Room(1, 0.0, 1.0, 1.0, 1.0, base_temp=18.0),
            Room(2, 1.0, 1.0, 1.0, 1.0, base_temp=18.0),
            Room(3, 0.0, 0.0, 1.0, 1.0, base_temp=18.0),
        ]
        for r in self.rooms:
            r.add_default_sensors()

        self.outside_temp = 5.0
        self.history = []
        self.start_time = time.time()
        self.graph_window = None  # Посилання на вікно графіків

        # 🔹 constrained_layout гарантує, що нічого не обріжеться
        self.fig = plt.figure(figsize=(14, 8), constrained_layout=True)

        # Розбиваємо на блоки: карта, легенда, панель керування
        gs = self.fig.add_gridspec(
            2, 3, 
            width_ratios=[1.4, 0.02, 1], 
            height_ratios=[1, 0.25]  # збільшив нижній блок
        )
        self.ax_map = self.fig.add_subplot(gs[0, 0])
        self.ax_legend = self.fig.add_subplot(gs[0, 2])
        self.ax_controls = self.fig.add_subplot(gs[1, :])

        self._init_plot()
        self._init_controls()


    def _init_plot(self):
        ax = self.ax_map
        ax.clear()
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.5, 2.5)
        ax.set_title("План кімнат — візуалізація температури")
        ax.set_aspect('equal')

        # прямокутники кімнат
        self.rects = []
        for r in self.rooms:
            rect = patches.Rectangle((r.x, r.y), r.w, r.h, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            self.rects.append(rect)

        # heatmaps
        self.heatmaps = []
        for r in self.rooms:
            hm = ax.imshow(
                r.field,
                extent=(r.x, r.x + r.w, r.y, r.y + r.h),
                origin='lower',
                cmap='coolwarm',
                alpha=0.75,
                vmin=-10,
                vmax=30,
                interpolation='bilinear',
                zorder=0
            )
            self.heatmaps.append(hm)

        # середні тексти
        self.room_texts = []
        for r in self.rooms:
            txt = ax.text(r.x + 0.5 * r.w, r.y + 0.5 * r.h, f"{r.avg_temp():.1f}°C",
                          ha='center', va='center', fontsize=11, weight='bold', color='black', zorder=6)
            self.room_texts.append(txt)

        # прилади
        self.device_markers = []
        for r in self.rooms:
            h_marker, = ax.plot(r.heater.x, r.heater.y, marker='s', color='red', markersize=9, zorder=7)
            ac_marker, = ax.plot(r.ac.x, r.ac.y, marker='s', color='green', markersize=9, zorder=7)
            self.device_markers.append((h_marker, ac_marker))

        # датчики і підписи поруч
        self.sensor_markers = []
        self.sensor_labels = []
        for r in self.rooms:
            for s in r.sensors:
                m, = ax.plot(s.x, s.y, marker='o', color='blue', markersize=6, zorder=8)
                lbl = ax.text(s.x + 0.03, s.y + 0.03, "", fontsize=8, zorder=9)
                self.sensor_markers.append(m)
                self.sensor_labels.append(lbl)

        # легенда праворуч
        self.ax_legend.clear()
        self.ax_legend.axis('off')
        self.sensor_texts = []
        # --- легенда праворуч (тепер малюємо у ax_map, а не ax_legend) ---
        self.sensor_texts = []
        # Визначимо стартову позицію праворуч від кімнат
        x_base = 2.7   # відступ по X (можна трохи змінити під ширину)
        y_base = 2.2   # верхня точка списку
        dy = 0.15      # крок між рядками

        for i in range(len(self.rooms) * 4):
            t = self.ax_map.text(
                x_base, 
                y_base - i * dy, 
                "", 
                fontsize=10, 
                ha='left', 
                va='top'
            )
            self.sensor_texts.append(t)


    def _init_controls(self):
        # Очищаємо попереднє
        self.ax_controls.clear()
        self.ax_controls.axis('off')

        # Відступи
        block_w = 0.22
        block_h = 0.22
        start_x = 0.72
        start_y = 0.9
        gap_y = 0.25

        self.buttons = []
        self.auto_buttons = []
        self.target_sliders = []
        self.power_sliders = []
        self.kp_sliders = []
        self.ki_sliders = []
        self.kd_sliders = []

        ax_graph_btn = self.fig.add_axes([0.8, 0.02, 0.1, 0.04])
        self.btn_graph = Button(ax_graph_btn, "Графік", color='lightcoral')
        self.btn_graph.on_clicked(self.open_graph_window)


        for idx, r in enumerate(self.rooms):
            block_y = start_y - idx * gap_y

            # Кнопки
            axh = self.fig.add_axes([start_x, block_y, 0.07, 0.04])
            bh = Button(axh, "Heater")
            axac = self.fig.add_axes([start_x+0.08, block_y, 0.07, 0.04])
            bac = Button(axac, "AC")
            axauto = self.fig.add_axes([start_x+0.16, block_y, 0.07, 0.04])
            baut = Button(axauto, "Auto")
            self.buttons.append((idx, bh, bac))
            self.auto_buttons.append((idx, baut))

            # Слайдер цілі
            ax_ts = self.fig.add_axes([start_x, block_y-0.05, 0.22, 0.02])
            s_target = Slider(ax_ts, f"Tgt R{r.room_id}", 5.0, 30.0, valinit=r.target_temp)
            self.target_sliders.append((idx, s_target))

            # Слайдер потужності
            ax_ps = self.fig.add_axes([start_x, block_y-0.08, 0.22, 0.02])
            s_power = Slider(ax_ps, f"Pwr R{r.room_id}", 0.5, 8.0, valinit=r.heater.power)
            self.power_sliders.append((idx, s_power))

            # PID слайдери
            ax_kp = self.fig.add_axes([start_x, block_y-0.11, 0.22, 0.02])
            s_kp = Slider(ax_kp, f"Kp R{r.room_id}", 0.0, 5.0, valinit=r.pid.kp)
            self.kp_sliders.append((idx, s_kp))

            ax_ki = self.fig.add_axes([start_x, block_y-0.14, 0.22, 0.02])
            s_ki = Slider(ax_ki, f"Ki R{r.room_id}", 0.0, 1.0, valinit=r.pid.ki)
            self.ki_sliders.append((idx, s_ki))

            ax_kd = self.fig.add_axes([start_x, block_y-0.17, 0.22, 0.02])
            s_kd = Slider(ax_kd, f"Kd R{r.room_id}", 0.0, 1.0, valinit=r.pid.kd)
            self.kd_sliders.append((idx, s_kd))

        # Зовнішня температура внизу
        ax_slider = self.fig.add_axes([0.15, 0.05, 0.5, 0.03])
        self.slider_out = Slider(ax_slider, 'Outside °C', -20.0, 30.0, valinit=self.outside_temp)
        self.slider_out.on_changed(self._on_outside_change)

        # Підключення кнопок і слайдерів
        for idx, bh, bac in self.buttons:
            bh.on_clicked(self._make_toggle_heater(idx, bh))
            bac.on_clicked(self._make_toggle_ac(idx, bac))
        for idx, baut in self.auto_buttons:
            baut.on_clicked(self._make_toggle_auto(idx, baut))
        for idx, s in self.target_sliders:
            s.on_changed(self._make_target_change(idx))
        for idx, s in self.power_sliders:
            s.on_changed(self._make_power_change(idx))
        for idx, s in self.kp_sliders:
            s.on_changed(lambda val, i=idx: setattr(self.rooms[i].pid, "kp", float(val)))
        for idx, s in self.ki_sliders:
            s.on_changed(lambda val, i=idx: setattr(self.rooms[i].pid, "ki", float(val)))
        for idx, s in self.kd_sliders:
            s.on_changed(lambda val, i=idx: setattr(self.rooms[i].pid, "kd", float(val)))



    # callbacks
    def _on_outside_change(self, val):
        self.outside_temp = float(val)

    def _make_toggle_heater(self, idx, button):
        def toggle(event):
            r = self.rooms[idx]
            r.auto_mode = False
            r.heater.active = not r.heater.active
            button.label.set_text(f"R{r.room_id} Heater {'ON' if r.heater.active else 'OFF'}")
            self.fig.canvas.draw_idle()
        return toggle

    def _make_toggle_ac(self, idx, button):
        def toggle(event):
            r = self.rooms[idx]
            r.auto_mode = False
            r.ac.active = not r.ac.active
            button.label.set_text(f"R{r.room_id} AC {'ON' if r.ac.active else 'OFF'}")
            self.fig.canvas.draw_idle()
        return toggle

    def _make_toggle_auto(self, idx, button):
        def toggle(event):
            r = self.rooms[idx]
            r.auto_mode = not r.auto_mode
            button.label.set_text(f"R{r.room_id} AUTO {'ON' if r.auto_mode else 'OFF'}")
            self.fig.canvas.draw_idle()
        return toggle

    def _make_target_change(self, idx):
        def changed(val):
            self.rooms[idx].target_temp = float(val)
        return changed

    def _make_power_change(self, idx):
        def changed(val):
            # сила приладу впливає на амплітуду гаусівського поля
            self.rooms[idx].heater.power = float(val)
            self.rooms[idx].ac.power = float(val)
        return changed

    def _make_kp_change(self, idx):
        def changed(val):
            self.rooms[idx].pid.kp = float(val)
        return changed

    def _make_ki_change(self, idx):
        def changed(val):
            self.rooms[idx].pid.ki = float(val)
        return changed

    def _make_kd_change(self, idx):
        def changed(val):
            self.rooms[idx].pid.kd = float(val)
        return changed

    # основні кроки симуляції
    def step(self):
        for r in self.rooms:
            r.update_field(self.outside_temp)
        # зберігаємо час і середні температури
        t = time.time() - self.start_time
        self.history.append((t, [r.avg_temp() for r in self.rooms]))

    def update_plot(self, frame):
        self.step()
        # оновлення heatmap, текстів, приладів
        for i, r in enumerate(self.rooms):
            self.heatmaps[i].set_data(r.field)
            self.room_texts[i].set_text(f"{r.avg_temp():.1f}°C")
            h_marker, ac_marker = self.device_markers[i]
            h_marker.set_marker('s' if r.heater.active else 'o')
            ac_marker.set_marker('s' if r.ac.active else 'o')

        # оновлення сенсорів
        k = 0
        for i, r in enumerate(self.rooms):
            for j, s in enumerate(r.sensors):
                val = s.read_temperature(r.field, r)
                # підписи поруч із сенсорами на мапі
                self.sensor_labels[k].set_text(f"{val:.1f}°C")
                # список праворуч
                self.sensor_texts[k].set_text(f"Room {r.room_id} Sensor {j+1} ({s.sensor_type}): {val:.1f}°C")
                k += 1

        # Оновлюємо вікно графіків, якщо воно відкрите
        if self.graph_window is not None and hasattr(self.graph_window, 'update_data'):
            self.graph_window.update_data()

        return []

    def run(self):
        self.ani = animation.FuncAnimation(self.fig, self.update_plot, interval=350, blit=False)
        plt.show()
        self.save_history()

    def save_history(self, filename='simulation.csv'):
        if not self.history:
            return
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['time_s'] + [f"Room{r.room_id}" for r in self.rooms]
            writer.writerow(header)
            for t, temps in self.history:
                writer.writerow([f"{t:.2f}"] + [f"{x:.3f}" for x in temps])

    def run_headless(self):
        """Запуск симуляції без matplotlib GUI для веб-інтерфейсу"""
        import time
        while True:
            self.step()
            
            # Оновлюємо показання датчиків
            for r in self.rooms:
                for s in r.sensors:
                    s.read_temperature(r.field, r)
            
            time.sleep(0.35)  # Той самий інтервал, що й у анімації
    
    def open_graph_window(self, event):
        # Закриваємо старе вікно, якщо воно відкрите
        if self.graph_window is not None:
            try:
                plt.close(self.graph_window.fig)
            except:
                pass
            self.graph_window = None
        
        # Створюємо нове вікно графіків
        self.graph_window = GraphWindow(self)


class GraphWindow:
    def __init__(self, sim_app):
        self.sim_app = sim_app
        
        # Створюємо окреме вікно
        self.fig = plt.figure(figsize=(11, 5))
        self.fig.canvas.manager.set_window_title("Графіки температури")
        
        gs = self.fig.add_gridspec(1, 2, width_ratios=[4, 1])
        self.ax = self.fig.add_subplot(gs[0, 0])
        panel_ax = self.fig.add_subplot(gs[0, 1])
        panel_ax.axis("off")

        # Налаштування графіка
        self.ax.set_title("Температури в реальному часі — Room 1")
        self.ax.set_xlabel("Час (с)")
        self.ax.set_ylabel("Температура (°C)")

        # Панель управління (зміщено правіше)
        radio_ax = self.fig.add_axes([0.82, 0.65, 0.16, 0.25], facecolor="lightgray")
        radio_labels = [f"Room {r.room_id}" for r in self.sim_app.rooms] + ["Всі кімнати"]
        self.radio = RadioButtons(radio_ax, radio_labels)

        cb_ax = self.fig.add_axes([0.82, 0.25, 0.16, 0.35], facecolor="lightgray")
        self.line_labels = ["Avg", "Sensor 1", "Sensor 2", "Sensor 3", "Sensor 4"]
        self.check = CheckButtons(cb_ax, self.line_labels, [True] * len(self.line_labels))

        # Лінії графіку
        colors = ["black", "red", "green", "blue", "orange"]
        self.lines = []
        for c, lbl in zip(colors, self.line_labels):
            ln, = self.ax.plot([], [], color=c, label=lbl, linewidth=1.5)
            self.lines.append(ln)
        self.ax.legend(loc="upper left")

        # Дані для графіків
        self.data = {r.room_id: {"time": [], "avg": [], "sensors": [[], [], [], []]} 
                     for r in self.sim_app.rooms}
        self.current = {"idx": 0, "all": False}

        # Підключення обробників
        self.radio.on_clicked(self.on_room_change)
        self.check.on_clicked(self.on_check)

        plt.tight_layout()
        plt.show(block=False)

    def on_room_change(self, label):
        if label == "Всі кімнати":
            self.current["all"] = True
        else:
            self.current["all"] = False
            self.current["idx"] = int(label.split()[-1]) - 1
        self.ax.set_title(f"Температури в реальному часі — {label}")
        self.fig.canvas.draw_idle()

    def on_check(self, label):
        i = self.line_labels.index(label)
        self.lines[i].set_visible(not self.lines[i].get_visible())
        self.fig.canvas.draw_idle()

    def update_data(self):
        """Оновлює дані графіків (викликається з головної анімації)"""
        try:
            if not plt.fignum_exists(self.fig.number):
                # Вікно закрите
                self.sim_app.graph_window = None
                return
                
            t = time.time() - self.sim_app.start_time
            
            # Збираємо дані з сенсорів
            for r in self.sim_app.rooms:
                temps = [s.read_temperature(r.field, r) for s in r.sensors]
                avg_t = float(np.mean(temps))
                d = self.data[r.room_id]
                d["time"].append(t)
                d["avg"].append(avg_t)
                for i in range(4):
                    d["sensors"][i].append(temps[i])

            # Оновлюємо лінії графіка
            if self.current["all"]:
                # Режим "всі кімнати" — показуємо тільки середні
                for i, r in enumerate(self.sim_app.rooms):
                    d = self.data[r.room_id]
                    if i < len(self.lines):
                        self.lines[i].set_data(d["time"], d["avg"])
                for j in range(len(self.sim_app.rooms), len(self.lines)):
                    self.lines[j].set_data([], [])
                self.ax.legend([f"Room {r.room_id}" for r in self.sim_app.rooms], loc="upper left")
            else:
                # Одна кімната
                rid = self.sim_app.rooms[self.current["idx"]].room_id
                d = self.data[rid]
                self.lines[0].set_data(d["time"], d["avg"])
                for i in range(4):
                    self.lines[i + 1].set_data(d["time"], d["sensors"][i])
                self.ax.legend(self.line_labels, loc="upper left")

            self.ax.relim()
            self.ax.autoscale_view()
            self.fig.canvas.draw_idle()
            
        except Exception as e:
            print(f"Помилка оновлення графіків: {e}")
            self.sim_app.graph_window = None



# -------------------------
# Запуск
# -------------------------
if __name__ == "__main__":
    app = SimulationApp()
    app.run()
