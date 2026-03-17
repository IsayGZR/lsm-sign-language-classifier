import os
from PIL import Image

dataset_path = r"C:\Users\isay\.cache\kagglehub\datasets\warcoder\mexican-sign-language-dataset\versions\1\Mexican sign language dataset\MSLwords1"

# Contar clases y total de imágenes
classes = sorted(os.listdir(dataset_path))
print(f"Total de clases (palabras): {len(classes)}")
print(f"Primeras 10: {classes[:10]}")
print(f"Últimas 10: {classes[-10:]}")

total_images = 0
min_imgs = float('inf')
max_imgs = 0
imgs_per_class = []

for cls in classes:
    cls_path = os.path.join(dataset_path, cls)
    if not os.path.isdir(cls_path):
        continue
    count = 0
    for person_dir in os.listdir(cls_path):
        person_path = os.path.join(cls_path, person_dir)
        if os.path.isdir(person_path):
            count += len([f for f in os.listdir(person_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    total_images += count
    imgs_per_class.append((cls, count))
    min_imgs = min(min_imgs, count)
    max_imgs = max(max_imgs, count)

print(f"\nTotal de imágenes: {total_images}")
print(f"Promedio por clase: {total_images // len(classes)}")
print(f"Mínimo por clase: {min_imgs}")
print(f"Máximo por clase: {max_imgs}")

# Ver una imagen de ejemplo
first_class = classes[0]
first_person = os.listdir(os.path.join(dataset_path, first_class))[0]
first_person_path = os.path.join(dataset_path, first_class, first_person)
first_img = [f for f in os.listdir(first_person_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][0]
img = Image.open(os.path.join(first_person_path, first_img))
print(f"\nEjemplo de imagen:")
print(f"  Tamaño: {img.size}")
print(f"  Modo: {img.mode}")
print(f"  Ruta: {first_class}/{first_person}/{first_img}")