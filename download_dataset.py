import kagglehub
import os

# Descargar dataset
path = kagglehub.dataset_download("warcoder/mexican-sign-language-dataset")
print("Dataset descargado en:", path)
print("=" * 50)

# Explorar recursivamente
def explore(directory, level=0):
    items = sorted(os.listdir(directory))
    for item in items:
        full_path = os.path.join(directory, item)
        if os.path.isdir(full_path):
            num_files = len([f for f in os.listdir(full_path) if os.path.isfile(os.path.join(full_path, f))])
            num_dirs = len([f for f in os.listdir(full_path) if os.path.isdir(os.path.join(full_path, f))])
            print(f"{'  ' * level} {item}/ ({num_files} archivos, {num_dirs} subcarpetas)")
            if level < 3:
                explore(full_path, level + 1)
        else:
            if level < 2:
                print(f"{'  ' * level} {item}")

explore(path)