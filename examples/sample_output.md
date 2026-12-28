# Sample run

Offline mode (no API key), `PYTHONPATH=src python -m rag_doc_qa demo`:

```text
Indexed 3 documents into 11 chunks (embedder: hashing-offline).

Q: How many days per week can employees work remotely?
Employees may work remotely up to three days per week. [1] New employees work on site for their first thirty days so they can meet the team and complete onboarding. [1] Full-time employees receive twenty days of paid time off per year, plus public holidays. [2]

Sources:
  [1] employee-handbook.md > Remote work (score 0.294)
  [2] employee-handbook.md > Paid time off (score 0.138)
  [3] employee-handbook.md > Equipment (score 0.098)
  [4] onboarding-checklist.md > First week (score 0.086)

(embedder: hashing-offline | answer: mock-extractive | retrieval: vector)

Q: What is the deadline for submitting expense reports?
Expense reports must be submitted within thirty days of the purchase date. [1] Reports submitted after the thirty-day deadline are reimbursed in the following pay cycle only with finance approval. [1] Receipts are required for any single expense over twenty-five dollars. [1]

Sources:
  [1] employee-handbook.md > Expenses (score 0.244)

(embedder: hashing-offline | answer: mock-extractive | retrieval: vector)

Q: How does API rate limiting work for the reporting service?
The reporting service allows six hundred requests per minute per API key. [1] All requests to the reporting service require an API key sent in the X-Api-Key header. [2] When the limit is exceeded, the service returns HTTP 429 with a Retry-After header indicating how many seconds to wait before retrying. [1]

Sources:
  [1] reporting-api-guide.md > Rate limiting (score 0.207)
  [2] reporting-api-guide.md > Authentication (score 0.188)

(embedder: hashing-offline | answer: mock-extractive | retrieval: vector)

Q: What is the capital of France?
I could not find anything in the indexed documents that answers that. Try rephrasing, or index documents that cover the topic.

(embedder: hashing-offline | answer: mock-extractive | retrieval: vector)

```
