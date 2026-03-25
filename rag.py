import os
from semanticscholar import SemanticScholar
from openai import OpenAI

# Initialize clients
# If you have an API key for Semantic Scholar, pass it: SemanticScholar(api_key='YOUR_KEY')
sch = SemanticScholar()
client = OpenAI(api_key="YOUR_OPENAI_API_KEY")

def get_scientific_papers(query, limit=3):
    """Searches Semantic Scholar and returns paper titles and abstracts."""
    print(f"Searching for: {query}...")
    
    # We request specific fields: title and abstract are crucial for RAG
    results = sch.search_paper(query, limit=limit, fields=['title', 'abstract', 'venue', 'year'])
    
    papers_context = []
    for item in results:
        # Some papers may not have abstracts available
        abstract = item.abstract if item.abstract else "No abstract available."
        papers_context.append({
            "title": item.title,
            "abstract": abstract,
            "year": item.year,
            "venue": item.venue
        })
    return papers_context

def generate_summary(query, papers):
    """Generates a grounded summary using the retrieved papers as context."""
    
    # Format the context for the prompt
    context_text = ""
    for i, p in enumerate(papers):
        context_text += f"Source [{i+1}]: {p['title']} ({p['year']})\nAbstract: {p['abstract']}\n\n"

    prompt = f"""
    You are a scientific research assistant. Use the following paper abstracts to answer the user's query.
    
    Query: {query}
    
    Context from Semantic Scholar:
    {context_text}
    
    Instructions:
    - Summarize the key findings related to the query.
    - Use in-text citations like [1], [2] based on the sources provided.
    - If the context doesn't contain enough info, state that.
    """

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": "You are a helpful research assistant."},
                  {"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content

