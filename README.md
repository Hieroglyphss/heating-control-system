Структура проекту:
├── simulation.py          # Фізична модель та PID-регулятор
├── app.py                 # Flask сервер та API
├── templates/
│   ├── index.html        # Головний інтерфейс з heatmap
│   └── graphs.html       # Візуалізація історії
├── requirements.txt      # Залежності Python
└── README.md            # Документація
Ключові модулі:
А.1 simulation.py (618 рядків)
Реалізація PID-регулятора, моделювання теплових процесів 
через рівняння теплопровідності, класи датчиків та приладів.
А.2 app.py (256 рядків)  
Flask веб-сервер з REST API, WebSocket для real-time оновлень,
інтеграція з ngrok для публічного доступу.
[далі аналогічно для інших файлів]

Інструкція з запуску:
1. pip install -r requirements.txt
2. python app.py
3. Відкрити http://localhost:5000
