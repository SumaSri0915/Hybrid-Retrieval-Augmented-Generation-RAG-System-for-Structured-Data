import pandas as pd
import os
from PyPDF2 import PdfReader
from docx import Document
import io

class DataProcessor:
    def __init__(self):
        self.df = None
        self.documents = []
        self.required_columns = ["Player", "Team", "Wins", "Losses", "Draws", "Ranking", "Position", "Points"]

    def read_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.csv':
            return pd.read_csv(file_path)
        elif ext in ['.xls', '.xlsx']:
            return pd.read_excel(file_path)
        elif ext == '.txt':
            # Try to read as CSV first, if it fails read as text
            try:
                return pd.read_csv(file_path, sep=None, engine='python')
            except:
                with open(file_path, 'r') as f:
                    content = f.read()
                return pd.DataFrame([{"Content": content}])
        elif ext == '.pdf':
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            return pd.DataFrame([{"Content": text}])
        elif ext == '.docx':
            doc = Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            return pd.DataFrame([{"Content": text}])
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def validate_data(self, df):
        missing = [col for col in self.required_columns if col not in df.columns]
        return missing

    def add_derived_features(self, df):
        df_copy = df.copy()
        if all(col in df_copy.columns for col in ["Wins", "Losses", "Draws"]):
            df_copy['Total Matches'] = df_copy['Wins'] + df_copy['Losses'] + df_copy['Draws']
            df_copy['Win Rate'] = (df_copy['Wins'] / df_copy['Total Matches']).fillna(0) * 100
            df_copy['Win Rate'] = df_copy['Win Rate'].round(2)
        return df_copy

    def convert_to_documents(self, df, include_derived=False, mode="Tabular"):
        docs = []
        for _, row in df.iterrows():
            if mode == "Tabular" and all(col in df.columns for col in self.required_columns):
                doc = f"{row['Player']} from team {row['Team']} is a {row['Position']}. " \
                      f"They have {row['Wins']} wins, {row['Losses']} losses, {row['Draws']} draws, " \
                      f"is ranked {row['Ranking']}, and has {row['Points']} points."
                
                if include_derived and 'Win Rate' in row:
                    doc += f" Their win rate is {row['Win Rate']}% over {row['Total Matches']} matches."
                docs.append(doc)
            else:
                # Generic processing for non-tabular files or when forced
                if "Content" in row:
                    text = str(row["Content"])
                    # Simple chunking for long text
                    chunks = self._chunk_text(text)
                    docs.extend(chunks)
                else:
                    # Fallback for other tabular structures
                    doc = " ".join([f"{k}: {v}" for k, v in row.items() if pd.notna(v)])
                    docs.append(doc)
        return docs

    def _chunk_text(self, text, chunk_size=500, overlap=50):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def merge_datasets(self, dataframes):
        if not dataframes:
            return None
        # Check if they are compatible (tabular) or generic
        return pd.concat(dataframes, ignore_index=True, sort=False)
