![Bocconi AI Buddy — Campus questions with source citations](cover.svg)

<p align="center">
  <a href="#try-a-question"><strong>Try a question</strong></a> &nbsp; · &nbsp;
  <a href="../SAMPLE_QUESTIONS.md">Sample questions</a> &nbsp; · &nbsp;
  <a href="../backend/main.py">API</a> &nbsp; · &nbsp;
  <a href="../DEPLOY.md">Deployment</a>
</p>

**Where can I find housing in Milan?** Bocconi AI Buddy answers student questions using a collection of university documents. Each response includes a topic and the paths of any supporting files, so readers can check the answer against its sources.

Built for the **OpenAI × Bocconi Hackathon** in May 2026, the prototype covers relocation, campus life, study abroad and careers.

> [!NOTE]
> The [document collection](../backend/data/README.md) is a snapshot. Check current university guidance before relying on deadlines or eligibility rules. The included React page is a starter template. Use the API to try the assistant.

## Try a question

With Docker Desktop running, copy `.env.example` to `.env` and set `OPENAI_API_KEY` locally. From the repository root, start the backend and wait for it to be ready.

```sh
docker compose -f docker-compose.dev.yml up -d backend
curl http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I find housing in Milan?"}'
```

The first request builds a local FAISS index from roughly 1,600 documents. Indexing and answering questions use the OpenAI API and may incur charges.

## Check the response

| Field | What to inspect |
| --- | --- |
| `answer` | Read the reply. The assistant can abstain when it lacks evidence. |
| `sources` | Resolve each returned path relative to [the backend](../backend/) and check the cited text. |
| `verticale` | Check which of the four topics the system selected. Housing belongs to `relocation`. |

Try an unanswerable prompt from the [sample questions](../SAMPLE_QUESTIONS.md) and inspect how the reply changes.

[Full project guide](../README.md) · [Retrieval and generation](../backend/main.py) · [Deployment guide](../DEPLOY.md)
