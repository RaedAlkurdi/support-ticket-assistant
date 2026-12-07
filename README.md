# Support ticket assistant

This project classifies support tickets, retrieves fictional shop policies, and drafts a reply for human review. Approved replies are saved to a local mock ticket store.

The classifier supports six intents: `cancel_order`, `change_order`, `change_shipping_address`, `track_order`, `contact_human_agent`, and `get_refund`. The training data is synthetic, so the results do not establish performance on real customer messages. See [RESULTS.md](RESULTS.md) for experiments and workflow checks.

## Setup

These commands use PowerShell on Windows. Run them from the project folder. Python 3.13 was used in the existing environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py -3.13` cannot find Python, use the path to your Python 3.13 executable followed by `-m venv .venv`.

## Model files

The following local artifacts are required by `loading.py`:

```text
artifacts/
  distilbert_intents/        saved classifier and tokenizer
  tfidf_baseline.joblib      saved TF-IDF pipeline
temprature.txt               fitted temperature value
```

The `artifacts` directory is ignored by Git. Restore the saved artifacts or recreate them using the training and save cells in `notebook.ipynb`. The retrieval model, `sentence-transformers/all-MiniLM-L6-v2`, is downloaded or loaded from the local Hugging Face cache when the script starts.

## LM Studio

Load `qwen2.5-coder-7b-instruct` in LM Studio and start its local server at `http://127.0.0.1:1234`. The script sends draft requests to the OpenAI-compatible `/v1/chat/completions` endpoint. If the server is unavailable, the workflow records a drafting failure for manual review.

## Run a ticket

The current demo uses a ticket ID and message written in `approval_demo.py`. For a new ticket, set `thread_id` in `config` and `ticket_id` in the input to the same unused value, then edit the message. Keep the ID unchanged while reviewing the ticket.

```powershell
.\.venv\Scripts\python.exe approval_demo.py
```

Run the command again when the workflow pauses. Confirm an uncertain intent or enter `human_review`. When a draft is ready, review its supporting passages and choose `approve`, `edit`, or `reject`. The workflow saves pending state in `checkpoints.sqlite` and mock updates in `tickets.sqlite`.

The complete workflow has not yet been tested from a clean checkout.
