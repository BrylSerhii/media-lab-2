import os
import imageio_ffmpeg
os.environ["FFMPEG_BINARY"] = imageio_ffmpeg.get_ffmpeg_exe()

# === 1. Конвертація MP3 → WAV ===
from pydub import AudioSegment
import librosa
from pydub import AudioSegment
import librosa
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.cm as cm

# === 1. Конвертація MP3 → WAV ===
try:
    song_full = AudioSegment.from_mp3("imperial-march.mp3")
    
    # !!! ТЕСТОВИЙ РЕЖИМ: Беремо лише перші 10 секунд (10000 мс) для швидкої перевірки
    song = song_full[:10000] 

    # song = song_full 

    song.export("song.wav", format="wav")
    
except Exception as e:
    print(f"Помилка при конвертації MP3. Переконайтеся, що у вас є файл 'imperial-march.mp3'")
    print(f"Також переконайтеся, що у вас встановлено 'ffmpeg' (pydub його потребує).")
    print(f"Деталі помилки: {e}")
    exit()


# === 2. Завантаження аудіо ===
try:
    y, sr = librosa.load("song.wav", sr=None)
except FileNotFoundError:
    print("Не вдалося знайти 'song.wav'. Переконайтеся, що крок 1 пройшов успішно.")
    exit()

# === 3. Налаштування анімації ===
chunk_size = 2048        # кількість семплів за кадр
hop_size = 512           # зсув для наступного кадру
num_chunks = (len(y) - chunk_size) // hop_size

# Це синхронізує швидкість відео з аудіо
video_fps = sr / hop_size

print(f"Загальна тривалість аудіо: {len(y)/sr:.2f} сек.")
print(f"Частота дискретизації (sr): {sr} Hz")
print(f"Кількість кадрів (num_chunks): {num_chunks}")
print(f"Розрахований FPS для відео: {video_fps:.2f}")


fig, ax = plt.subplots(figsize=(14, 6))
freqs = np.fft.rfftfreq(chunk_size, d=1/sr)
max_freq = 5000
mask = freqs <= max_freq
freqs = freqs[mask]

# Ініціалізуємо стовпчики нулями
bars = ax.bar(freqs, np.zeros_like(freqs), width=20, color='blue', edgecolor='black')
ax.set_xlim(0, max_freq)
ax.set_ylim(0, 1)  # Нормовані дані будуть від 0 до 1
ax.set_xlabel("Частота (Hz)")
ax.set_ylabel("Нормована амплітуда")
ax.set_title("Музичний еквалайзер: Imperial March")

# Колірна карта для градієнта
cmap = plt.get_cmap('plasma')


# === 4. Функція оновлення для анімації ===
def update(frame):
    
    # Друкуємо прогрес кожні 100 кадрів, щоб бачити, що код працює
    if frame % 100 == 0:
        print(f"Обробка кадру: {frame} / {num_chunks} ({frame/num_chunks*100:.1f}%)")

    start = frame * hop_size
    end = start + chunk_size
    chunk = y[start:end]
    
    # Доповнюємо останній чанк нулями, якщо він коротший
    if len(chunk) < chunk_size:
        chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

    # Розрахунок спектру
    spectrum = np.abs(np.fft.rfft(chunk))
    
    max_spec = np.max(spectrum)
    if max_spec == 0:
        max_spec = 1  # Уникаємо ділення на нуль
        
    spectrum = spectrum / max_spec
    spectrum = spectrum[mask]
    
    # Оновлюємо висоту та колір кожного стовпчика
    for i, bar in enumerate(bars):
        bar.set_height(spectrum[i])
        bar.set_color(cmap(spectrum[i]))
        
    return bars

# === 5. Створення анімації ===
# interval=30 тут не дуже важливий, оскільки fps у ani.save має вищий пріоритет
ani = FuncAnimation(fig, update, frames=num_chunks, blit=True, interval=30)

# === 6. Збереження у mp4 ===
print("\n=============================================")
print("Починаємо збереження анімації...")
print("Це може зайняти ДУЖЕ БАГАТО ЧАСУ (10-60+ хвилин для повного треку).")
print("Слідкуйте за прогресом у терміналі.")
print("=============================================")

try:
    ani.save("imperial_equalizer.mp4", writer="ffmpeg", fps=video_fps)
    print("\nАнімація успішно збережена у imperial_equalizer.mp4")
    
    # === 7. Додавання звуку до відео ===
    print("Додавання аудіо до відео...")
    from moviepy.editor import VideoFileClip, AudioFileClip
    
    video_clip = VideoFileClip("imperial_equalizer.mp4")
    audio_clip = AudioFileClip("song.wav") # Використовуємо конвертований WAV-файл
    
    # Перевіряємо, чи аудіо довший за відео, і обрізаємо аудіо, якщо потрібно
    if audio_clip.duration > video_clip.duration:
        audio_clip = audio_clip.subclip(0, video_clip.duration)
    
    final_clip = video_clip.set_audio(audio_clip)
    
    # Зберігаємо фінальне відео з аудіо-доріжкою
    final_output_filename = "imperial_equalizer_with_audio.mp4"
    final_clip.write_videofile(final_output_filename, codec="libx264", audio_codec="aac")
    
    print(f"\nФінальне відео зі звуком збережено у {final_output_filename}")
    
except Exception as e:
    print(f"\nСталася помилка під час збереження анімації або додавання звуку:")
    print("Переконайтеся, що у вас встановлено 'ffmpeg' та 'moviepy'.")
    print(f"Деталі помилки: {e}")