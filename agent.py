from rag_db import retriever

def plant_analysis(description):

    docs = retriever.invoke(description)

    context = "\n".join([doc.page_content for doc in docs])

    result = {
        "disease": "Possible fungal infection",
        "cause": "High humidity or poor drainage",
        "effect": "Leaf spots and reduced plant growth",
        "fertilizer": "NPK 10-10-10",
        "dosage": "5g per plant once a week"
    }

    return result