import os
import shutil
import pandas as pd
from PIL import Image

# Rutas
DATASET_PATH = r"C:\Users\isay\.cache\kagglehub\datasets\warcoder\mexican-sign-language-dataset\versions\1\Mexican sign language dataset\MSLwords1"
OUTPUT_PATH = r"C:\Users\isay\Desktop\lsm-sign-language-classifier\data\processed"
XLSX_PATH = os.path.join(DATASET_PATH, "classes.xlsx")

# Leer mapeo de clases
df = pd.read_excel(XLSX_PATH)

# 50 palabras más útiles para comunicación real
SELECTED_WORDS = {
    # Saludos (7)
    1: "buenos_dias",
    2: "buenas_tardes",
    3: "buenas_noches",
    4: "gracias",
    5: "por_favor",
    6: "nos_vemos",
    7: "adios",
    # Familia (8)
    50: "familia",
    53: "hijo",
    54: "hija",
    55: "hombre",
    56: "mujer",
    57: "papa",
    58: "mama",
    52: "hermano",
    # Pronombres (6)
    170: "yo",
    171: "tu",
    172: "el",
    173: "ella",
    180: "alguien",
    178: "ustedes",
    # Verbos comunes (12)
    181: "abrazar",
    182: "amar",
    184: "asustar",
    185: "ayudar",
    188: "cerrar",
    190: "comer",
    191: "parar",
    192: "dormir",
    195: "jugar",
    197: "llorar",
    199: "escuchar",
    202: "reir",
    # Adjetivos (6)
    88: "nino",
    89: "bebe",
    91: "bonito",
    95: "fuerte",
    99: "buena_persona",
    101: "debil",
    # Lugares (5)
    71: "casa",
    160: "cine",
    163: "hospital",
    165: "mercado",
    167: "restaurante",
    # Profesiones (6)
    208: "doctor",
    209: "maestro",
    210: "mesero",
    211: "policia",
    207: "bombero",
    214: "carpintero",
}

print(f"Total de palabras seleccionadas: {len(SELECTED_WORDS)}")
print("=" * 50)

# Crear carpetas de salida
if os.path.exists(OUTPUT_PATH):
    shutil.rmtree(OUTPUT_PATH)

total_copied = 0

for class_num, word_name in SELECTED_WORDS.items():
    class_dir = os.path.join(DATASET_PATH, f"{class_num:03d}")

    if not os.path.isdir(class_dir):
        print(f"  ADVERTENCIA: No se encontró carpeta {class_num:03d} ({word_name})")
        continue

    output_dir = os.path.join(OUTPUT_PATH, word_name)
    os.makedirs(output_dir, exist_ok=True)

    img_count = 0
    for person_dir in sorted(os.listdir(class_dir)):
        person_path = os.path.join(class_dir, person_dir)
        if not os.path.isdir(person_path):
            continue

        for img_file in os.listdir(person_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                src = os.path.join(person_path, img_file)
                dst = os.path.join(output_dir, f"{word_name}_{img_count:04d}.jpg")

                try:
                    img = Image.open(src).convert('RGB')
                    img.save(dst)
                    img_count += 1
                except Exception as e:
                    print(f"  Error: {src} -> {e}")

    total_copied += img_count
    print(f"  {word_name}: {img_count} imágenes")

print("=" * 50)
print(f"Total imágenes copiadas: {total_copied}")
print(f"Total clases: {len(SELECTED_WORDS)}")
print(f"Promedio por clase: {total_copied // len(SELECTED_WORDS)}")
print(f"\nDataset listo en: {OUTPUT_PATH}")