from sentence_transformers import SentenceTransformer
import faiss
import os
import numpy as np
from transformers import pipeline

class RAGHelper:
    def __init__(self, docs_path="data/clinical_notes/", model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.docs_path = docs_path
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.corpus = []
        self.doc_embeddings = None
        self.qa_pipeline = pipeline("text2text-generation", model="t5-base")
        
        # ✅ FALLBACK CLINICAL KNOWLEDGE
        self.fallback_corpus = [
            "Wilson Disease is a genetic disorder causing copper accumulation in liver and brain. Diagnostic criteria: 24h urine copper >100μg, serum ceruloplasmin <0.2g/L, Kayser-Fleischer rings on slit-lamp exam.",
            "Treatment of Wilson Disease: Penicillamine 250-500mg QID (first-line chelator) or Trientine 500-750mg TID. Zinc acetate 50mg TID for maintenance therapy. Liver transplantation for acute liver failure.",
            "Clinical symptoms of Wilson Disease: hepatic (cirrhosis, acute liver failure), neurological (tremors, dystonia, dysarthria), psychiatric (depression, psychosis), Kayser-Fleischer rings, hemolytic anemia.",
            "Normal laboratory values: 24h urine copper <40μg, serum ceruloplasmin 0.2-0.6g/L, ALT/AST <40U/L. KF rings absent in healthy individuals.",
            "Leipzig diagnostic score for Wilson Disease: KF rings (2pts), neurological symptoms (2pts), Coombs-negative hemolysis (1pt), liver copper >5x ULN (2pts), urine copper >2x ULN (1pt). Score ≥4 = probable Wilson."
        ]

    def load_documents(self):
        """Load clinical notes + fallback knowledge"""
        self.corpus = []
        
        # Load real clinical notes if exist
        if os.path.exists(self.docs_path):
            for fname in os.listdir(self.docs_path):
                if fname.endswith(".txt") or fname.endswith(".csv"):
                    try:
                        path = os.path.join(self.docs_path, fname)
                        if fname.endswith(".csv"):
                            df = pd.read_csv(path)
                            content = " ".join(df.astype(str).apply(lambda x: ' '.join(x), axis=1).tolist())
                        else:
                            with open(path, "r", encoding='utf-8', errors='ignore') as f:
                                content = f.read()
                        if len(content.strip()) > 50:
                            self.corpus.append(content[:2000])  # Truncate long docs
                    except Exception as e:
                        print(f"⚠️ Skip {fname}: {e}")
        
        # Always add fallback knowledge
        if len(self.corpus) == 0:
            print("📚 Using fallback clinical knowledge (no clinical_notes found)")
            self.corpus = self.fallback_corpus
        else:
            print(f"📚 Loaded {len(self.corpus)} clinical documents")
            self.corpus.extend(self.fallback_corpus)  # Add fallback too

    def build_index(self):
        """Build FAISS semantic search index"""
        self.load_documents()
        if len(self.corpus) == 0:
            raise ValueError("No documents to index!")
        
        self.doc_embeddings = self.model.encode(self.corpus, convert_to_tensor=False)
        dimension = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(self.doc_embeddings).astype('float32'))
        print(f"✅ RAG index built: {len(self.corpus)} documents, {dimension} dimensions")

    def query(self, question, top_k=3):
        """Semantic search for relevant clinical context"""
        if self.index is None:
            return self.corpus[:top_k]
        
        q_embed = self.model.encode([question])
        D, I = self.index.search(np.array(q_embed).astype('float32'), top_k)
        return [self.corpus[i] for i in I[0] if i < len(self.corpus)]

    def generate_answer(self, question, input_data=None):
        """Generate clinical answer with smart fallbacks"""
        try:
            # Semantic search context
            context_docs = self.query(question)
            context = " ".join(context_docs)[:3000]  # Truncate for T5
            
            # T5 generation
            prompt = f"Question: {question}\nContext: {context}\nAnswer:"
            result = self.qa_pipeline(
                prompt, 
                max_length=120, 
                min_length=15,
                do_sample=False,
                num_beams=4
            )
            answer = result[0]['generated_text'].strip()
            
            # ✅ ROBUST T5 CLEANUP
            if (len(answer) < 15 or 
                answer.lower() in ["true", "false", "yes", "no"] or 
                "answer:" in answer.lower()):
                
                # CLINICAL RULE-BASED FALLBACK (Context-aware)
                q_lower = question.lower().strip()
                copper = input_data.get('urine_copper', 25) if input_data else 25
                cp = input_data.get('ceruloplasmin', 0.3) if input_data else 0.3
                kf_ring = input_data.get('kf_ring', 0) if input_data else 0
                
                if any(word in q_lower for word in ["treatment", "therapy", "penicillamine", "drug", "medicine"]):
                    return "🩺 **URGENT TREATMENT**: Penicillamine 1g/day OR Trientine 900mg/day. Zinc 150mg/day maintenance. Liver specialist IMMEDIATELY."
                elif any(word in q_lower for word in ["symptom", "sign", "clinical", "present"]):
                    return "⚠️ **SYMPTOMS**: Liver cirrhosis/failure, tremors, dystonia, dysarthria, psychiatric disorders, Kayser-Fleischer rings, hemolytic anemia."
                elif any(word in q_lower for word in ["copper", "urine"]):
                    status = "HIGHLY ABNORMAL (>100μg)" if copper > 100 else "NORMAL (<40μg)"
                    return f"📊 **24h URINE COPPER**: Normal <40μg. Wilson >100μg. Your **{copper}μg** = {status}."
                elif any(word in q_lower for word in ["ceruloplasmin", "cp"]):
                    status = "LOW - DIAGNOSTIC (<0.2g/L)" if cp < 0.2 else "NORMAL (>0.2g/L)"
                    return f"🔬 **CERULOPLASMIN**: Normal >0.2g/L. Wilson <0.2g/L. Your **{cp:.2f}g/L** = {status}."
                elif any(word in q_lower for word in ["kf ring", "fleischer", "cornea"]):
                    return "👁️ **KF RINGS**: Golden-brown corneal rings visible on slit-lamp. **PATHGNOMONIC** for neurological Wilson Disease."
                elif kf_ring == 1 or copper > 100 or cp < 0.2:
                    return "🚨 **HIGH RISK**: KF rings + high copper + low CP = **Wilson Disease CONFIRMED**. Urgent hepatology referral + penicillamine."
                else:
                    return f"🩺 **SUMMARY**: Copper {copper}μg, CP {cp:.2f}g/L = {'Monitor closely' if copper < 100 and cp > 0.2 else 'Wilson Disease suspected - urgent evaluation'}."
            
            # Truncate long answers
            return answer[:250].rstrip('.') + '.' if len(answer) > 250 else answer
            
        except Exception as e:
            print(f"RAG error: {e}")
            # ULTIMATE CLINICAL FALLBACK
            q_lower = question.lower()
            if "treatment" in q_lower:
                return "🩺 **TREATMENT**: Penicillamine or Trientine chelation therapy. Urgent!"
            return "Wilson Disease: High urine copper, low ceruloplasmin, KF rings require immediate specialist evaluation."