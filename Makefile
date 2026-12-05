.PHONY: up down logs test train test-local mock-up ps export
up:          ## build and start the stack
	docker compose up --build -d
down:        ## stop (named volumes are kept)
	docker compose down
logs:
	docker compose logs -f app
ps:
	docker compose ps
test:        ## run the test suite inside the deployed container
	docker compose exec -T app pytest -q
train:       ## train + gate + promote/reject using the local CSV (offline) or visible history (replay)
	docker compose exec -T app python -m nvda.train
test-local:
	PYTHONPATH=src python -m pytest -q
mock-up:     ## start stack + student mock (set replay vars in .env first)
	docker compose --profile mock up --build -d
export:      ## copy runtime evidence from the volume into ./evidence for submission
	bash scripts/export_evidence.sh
