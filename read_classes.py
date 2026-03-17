import pandas as pd

xlsx_path = r"C:\Users\isay\.cache\kagglehub\datasets\warcoder\mexican-sign-language-dataset\versions\1\Mexican sign language dataset\MSLwords1\classes.xlsx"

df = pd.read_excel(xlsx_path)
print(df.to_string())