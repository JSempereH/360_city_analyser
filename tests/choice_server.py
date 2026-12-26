"""An OpenAI-compatible server that answers closed questions with a chosen option; it knows nothing about buildings."""

import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from city_analyser.attributes.choice import QUESTIONS


class ChoiceServer:
    def __init__(self, answers, logprobs=True):
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, code, payload):
                content = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if body.get("logprobs") and not logprobs:
                    self.reply(400, {"error": "logprobs are not supported"})
                    return
                owner.requests.append(body)
                prompt = next(part["text"] for part in body["messages"][0]["content"] if part["type"] == "text")
                attribute = next((name for name, question in QUESTIONS.items() if question.text in prompt), None)
                if attribute is None:  # the field-notes prompt
                    self.reply(200, {"choices": [{"message": {"content": '{"observations": "test", "floors": 7}'}}]})
                    return
                letters = {option: letter for letter, option in re.findall(r"^([A-Z]): (.+)$", prompt, re.M)}
                letter = letters[answers.get(attribute, "not visible")]
                choice = {"message": {"content": letter}}
                if body.get("logprobs"):
                    other = next(value for value in letters.values() if value != letter)
                    choice["logprobs"] = {"content": [{"token": letter, "top_logprobs": [{"token": letter, "logprob": math.log(0.8)}, {"token": other, "logprob": math.log(0.2)}]}]}
                self.reply(200, {"choices": [choice]})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
