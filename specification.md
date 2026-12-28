

Build me a rag solution for answer questions about dataset.md with the following specifications:


-ollama lfm 3.1.7b for local inference and groq as a failover.

-chromadb in memory for the vector database

-an open source embbeding model from hugging face of your choice, a small and updated one.

-finally create evals with deepeval and an html with the overview. showing faithfulness, recall@k precision and key metrics including negative answers.

-use fastapi

acceptane criteria:

rag solution working and tested with the evals.

-split the tasks using subagents at least 3 for a faster development and test