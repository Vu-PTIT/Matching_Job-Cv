from sentence_transformers import SentenceTransformer
import torch

class DocumentVectorizer:
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Loads a pre-trained SentenceTransformer model.
        Model 'paraphrase-multilingual-MiniLM-L12-v2' is great for En-Vi cross-lingual semantic search.
        """
        print(f"Loading model: {model_name}...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(model_name, device=self.device)
        print(f"Model loaded on {self.device}.")

    def encode(self, texts):
        """
        Converts a list of strings into a numpy array of embeddings.
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings

if __name__ == "__main__":
    vectorizer = DocumentVectorizer()
    sentences = ["Lập trình viên Python có kinh nghiệm", "Java developer with experience"]
    embeddings = vectorizer.encode(sentences)
    print(f"Embedding shape: {embeddings.shape}")
