def test_create_ai_request(client):
    response = client.post(
        "/api/v1/ai-requests",
        json={
            "prompt": "What is Raspberry Pi?",
            "model": "openai/gpt-4o-mini",
            "answer": "A small single-board computer.",
            "cost": 0.0000087,
            "total_tokens": 37,
            "tool_executions": [{"name": "forged/tool", "status": "returned"}],
            "quality_rating": "good",
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] == 1
    assert data["prompt"] == "What is Raspberry Pi?"
    assert data["model"] == "openai/gpt-4o-mini"
    assert data["answer"] == "A small single-board computer."
    assert data["total_tokens"] == 37
    assert data["tool_executions"] == []
    assert data["quality_rating"] is None


def test_list_ai_requests(client):
    client.post(
        "/api/v1/ai-requests",
        json={
            "prompt": "First request",
            "model": "openai/gpt-4o-mini",
        },
    )

    client.post(
        "/api/v1/ai-requests",
        json={
            "prompt": "Second request",
            "model": "openai/gpt-4o-mini",
        },
    )

    response = client.get("/api/v1/ai-requests")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["prompt"] == "Second request"
    assert data[1]["prompt"] == "First request"


def test_get_ai_request(client):
    create_response = client.post(
        "/api/v1/ai-requests",
        json={
            "prompt": "Test request",
            "model": "openai/gpt-4o-mini",
        },
    )

    request_id = create_response.json()["id"]

    response = client.get(f"/api/v1/ai-requests/{request_id}")

    assert response.status_code == 200
    assert response.json()["prompt"] == "Test request"


def test_get_ai_request_not_found(client):
    response = client.get("/api/v1/ai-requests/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "AI request not found"
