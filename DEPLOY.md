# Deploying the Filing Q&A service to AWS

**Status: written but not tested.** This machine has no Docker and there is no AWS account in this project, so the
image has never been built and none of the AWS steps has been run. The API itself is tested (see "What was tested").

## What gets deployed

One container running the FastAPI service (`api.py`) with the finished Chroma index baked into the image (about 59 MB).
It serves the chat page at `/`, the API at `/ask`, and a health check at `/health`. Ingestion (download, parse, chunk,
embed) stays an offline job you run on your own computer; the output is the `data/chroma` folder that goes into the image.

## Why AWS App Runner

You give it a container image and it provides HTTPS, a public URL, health checks, scaling and rolling deploys.
For a single stateless service that is the least to learn and operate. The alternatives (ECS Fargate, EC2) give more
control but need a load balancer, networking and task definitions you do not need here. Move to ECS Fargate later
if you need private networking or several services.

## Before you start

1. A **paid** Google AI API key. The free tier allows 500 model calls and 1,000 embedding calls per day, which a public
   service exhausts quickly (it happened during evaluation).
2. An AWS account, the AWS CLI configured (`aws configure`), and Docker installed.
3. Decide whether the URL is public. If yes, set `API_KEY` (below) so strangers cannot spend your Google quota.

## Steps

**1. Build and test locally**
```
docker build -t filing-qa .
docker run --rm -p 8000:8000 -e GOOGLE_API_KEY=your_key filing-qa
```
Open http://localhost:8000 and ask a question. http://localhost:8000/health should show 1702 chunks.

**2. Push the image to Amazon ECR** (replace REGION and ACCOUNT)
```
aws ecr create-repository --repository-name filing-qa --region REGION
aws ecr get-login-password --region REGION | docker login --username AWS --password-stdin ACCOUNT.dkr.ecr.REGION.amazonaws.com
docker tag filing-qa:latest ACCOUNT.dkr.ecr.REGION.amazonaws.com/filing-qa:latest
docker push ACCOUNT.dkr.ecr.REGION.amazonaws.com/filing-qa:latest
```

**3. Store the secrets** in AWS Secrets Manager: one secret for `GOOGLE_API_KEY`, one for `API_KEY`
(a long random string). Never put them in the image or in git.

**4. Create the App Runner service** (console: App Runner > Create service > Container registry > Amazon ECR)
- Image: the one you pushed. Port: `8000`.
- Health check: protocol HTTP, path `/health`.
- Environment variables: `GOOGLE_API_KEY` and `API_KEY` referenced from Secrets Manager (this needs an instance role
  with `secretsmanager:GetSecretValue`); `RATE_LIMIT_PER_MINUTE=20`.
- Auto scaling: minimum 1, maximum 2 (a hard ceiling on cost).

**5. Check it**
Open the service URL. Call the API with the key:
```
curl -X POST https://YOUR-URL/ask -H "Content-Type: application/json" -H "X-API-Key: YOUR_API_KEY" \
  -d '{"question": "What were Apple total net sales in fiscal 2025?"}'
```
The chat page asks for the API key under "Narrow the search" if the server requires one.

## Updating the data

1. Run ingestion locally: `fetch_filings.py`, `chunk_filings.py`, then `embed_chunks.py` (it replaces changed filings,
   re-embeds only changed chunks, deletes stale ones and writes a new index version).
2. Rebuild the image and push it. App Runner redeploys. The answer cache lives in the container's temp folder and
   starts empty, and because answer cache keys include the excerpts, an old answer can never be served for new data.

## Cost and safety checklist

- Create an AWS Budget alert before you deploy. App Runner bills while the service runs.
- Keep `API_KEY` set on a public URL; the rate limit (per client, per container) is a second line of defence, not the first.
- Watch the logs in CloudWatch for `Google API quota exhausted` lines. The service returns HTTP 503 with `Retry-After` then.
- The service stores no user data. Questions appear in logs only as request metadata.

## What was tested (locally, without Docker or AWS)

17 API checks pass with a stand-in for the model: health, filings list, chat page, a full `/ask` round trip against the
real index, input validation (422), unknown company-year (404), Google quota error (503 with Retry-After), unexpected
upstream failure (502 with no internals leaked), API-key auth, and the rate limit. The real server also starts under
uvicorn and answers `/health`, `/filings` and `/docs`. Not yet tested: a live model answer through the API (the free daily
model quota was used up), the Docker build, and anything on AWS.
